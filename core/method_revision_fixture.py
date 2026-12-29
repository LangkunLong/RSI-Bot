"""Mock-only opt-in author lane. Original native sender and coordinator are untouched."""

from time import monotonic
from pathlib import Path
import httpx
from core.recurrent_stage import Boundary, H, m, t, require, limit
from core.researcher_method_contract import (
    J,
    H as byte_hash,
    canonical,
    author_response_schema,
    assess,
    METHOD,
)

MODE = "method-memory-mock/v1"
SYSTEM = (
    "Return only the typed method edit or NO_CHANGE object. Treat the supplied "
    "development memory as evidence, separate audit facts from durable methods, "
    "and respect immutable rules. Do not prescribe any trading action."
)


def build(parent, packet):
    """One pure builder used by stage seal and mock sender, never sends."""
    require(packet["parent_sha256"] == H(parent))
    require(packet["method"] == {k: parent[k] for k in METHOD})
    task = packet["task"]
    require(task in ("D1", "D2") and packet["contract"] == "research-method-offline/v2")
    # The exact method is already in the agent envelope. No duplicate method bytes.
    body = dict(packet)
    del body["method"]
    q = m._context(
        dict(phase="self_revision", generation=int(task[1]), mode=MODE, packet_sha256=H(packet), evidence_packet=body)
    )
    require(len(canonical(dict(agent=parent, request=q))) <= m.MAX_REQUEST_BYTES)
    schema = author_response_schema(packet)
    approval = limit(True)
    wire = canonical(
        {
            "model": approval["model"],
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": canonical(dict(agent=parent, request=q)).decode()},
            ],
            "provider": {
                "only": [approval["endpoint"]],
                "allow_fallbacks": False,
                "require_parameters": True,
                "max_price": {
                    "prompt": float(approval["input_usd_per_million"]),
                    "completion": float(approval["output_usd_per_million"]),
                    "request": 0,
                },
            },
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "method_memory_mock", "strict": True, "schema": schema},
            },
            "reasoning": {"effort": "medium", "exclude": True},
            "max_tokens": approval["output_tokens_per_call"],
            "usage": {"include": True},
            "tools": [],
            "plugins": [],
        }
    )
    return q, schema, wire


def read_mock_response(payload, approval, elapsed):
    """Validate native-shaped fixture receipt; existing Ledger meters locked caps."""
    require(isinstance(payload, dict))
    require(payload.get("provider") == "KT" and payload.get("model") in (approval["model"], approval["model_snapshot"]))
    require(isinstance(payload.get("id"), str) and payload["id"])
    usage = payload["usage"]
    a, b = usage["prompt_tokens"], usage["completion_tokens"]
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    require(type(a) is int and type(b) is int and type(cached) is int and a > 0 and b > 0 and 0 <= cached <= a)
    cost = usage["cost"]
    require(type(cost) in (float, int))
    cost = t.Decimal(str(cost))
    require(cost.is_finite() and cost >= 0)
    choices = payload["choices"]
    require(isinstance(choices, list) and len(choices) == 1)
    choice = choices[0]
    require(choice.get("finish_reason") == "stop" and not choice["message"].get("tool_calls"))
    raw = choice["message"]["content"]
    require(isinstance(raw, str) and len(raw.encode()) <= m.MAX_RESPONSE_BYTES)
    result = dict(
        status="complete",
        response=J(raw),
        response_text=raw,
        provider_response_id=payload["id"],
        provider="KT",
        route=approval["endpoint"],
        catalog_attested_snapshot=approval["model_snapshot"],
        response_model=payload["model"],
        usage=dict(input_tokens=a, output_tokens=b, cached_input_tokens=cached),
        provider_cost_usd=str(cost),
        elapsed_seconds=elapsed,
    )
    return result


class MockAuthorSender:
    """Separate native-shaped fixture path, with no possible real transport."""

    def __init__(self, ledger, plan, path, packet, stack):
        require(callable(ledger.handler) and ledger.permit is None)
        self.l, self.plan, self.path, self.packet = ledger, plan, path, packet
        self.boundary = Boundary(ledger, plan, path, stack)
        self.stack = stack
        self.consumed = False

    def before(self, call, agent, request):
        self.boundary.bound()
        q, schema, wire = build(agent, self.packet)
        require(
            q == request
            and H(q) == self.plan["request"]
            and H(schema) == self.plan["schema"]
            and byte_hash(wire) == self.plan["wire"]
            and self.plan["purpose"] == MODE
            and self.plan["call"] == call
            and H(agent) == self.plan["researcher_sha256"]
        )
        self.call, self.agent, self.request = call, H(agent), H(q)
        self.digest = t._native_dispatch_digest(
            agent,
            request,
            call_id=call,
            source=self.plan["source"],
            plan_sha256=self.plan["plan_sha256"],
            reasoning_effort="medium",
        )
        self.l.ready(self.boundary.stage, 1)
        self.started = monotonic()
        self.client = self.stack.enter_context(
            httpx.Client(transport=httpx.MockTransport(self.l.handler), timeout=90, **t.NATIVE_TRANSPORT_POLICY)
        )
        require(type(self.client._transport) is httpx.MockTransport)
        catalog = self.client.get("models/" + self.plan["approval"]["model"] + "/endpoints")
        catalog.raise_for_status()
        provider = t._openrouter_route(catalog.json(parse_float=t.Decimal), limit(True), require_zero_request_fee=True)
        require(provider == "KT")
        self.l.reserve(self.boundary.stage, call, self.digest)

    def send(self, agent, request, *, runtime, worker_dir):
        self.boundary.bound()
        require(not self.consumed and type(self.client._transport) is httpx.MockTransport)
        self.consumed = True
        q, schema, wire = build(agent, self.packet)
        require(
            q == request
            and H(q) == self.request
            and H(agent) == self.agent
            and H(schema) == self.plan["schema"]
            and byte_hash(wire) == self.plan["wire"]
        )
        journal = m.CampaignJournal(self.path)
        (intent,) = journal.find("dispatch_intent", "call_id", self.call)
        require(intent["payload"]["request"] == request and intent["payload"]["agent"] == agent)
        claim = Path(self.plan["paid_execution"]["claim"]) / "once.jsonl"
        require(J(claim.read_bytes().splitlines()[-1]) == {"intent_sha256": H(intent)})
        self.l.post(self.digest, wire)
        response = self.client.post("chat/completions", content=wire, headers={"Content-Type": "application/json"})
        response.raise_for_status()
        result = read_mock_response(J(response.content), limit(True), monotonic() - self.started)
        self.l.settle(self.digest, result, journal)
        return result


def candidate(parent, packet, proposal, reviewer):
    """Audit stays outside the M1 artifact; fixture review is not real authority."""
    result = assess(packet, proposal)
    receipt = None
    if result["disposition"] == "semantic_review_required":
        receipt = reviewer(packet, proposal, result["review_target"])
        result = assess(packet, proposal, receipt)
    child = None
    if result["disposition"] == "method_candidate_offline":
        # Only durable method + neutral provenance fields. No case IDs or rationale.
        from core.price_volume_episodes import ResearcherArtifact

        child = ResearcherArtifact.from_agent(
            {
                **result["candidate"],
                "parent_agent_hash": parent.sha256,
                "evidence_ids": [],
                "rationale": "Method-only fixture; audit retained separately.",
            }
        )
        require(child.sha256 != parent.sha256)
    return child, {"proposal": proposal, "synthetic_review_only": receipt, "assessment": result}
