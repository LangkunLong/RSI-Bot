"""Opt-in method/memory revision at the actual recurrent coordinator's author seam.

No CLI for real execution, no authority, credentials, historical data loading or deployment.
"""

import tempfile
import json
from contextlib import ExitStack
from core.researcher_method_contract import project, immutable_rules, METHOD, PROMPT, REVIEW_NOTICE, H as byte_hash
from core.method_revision_fixture import MODE, build, MockAuthorSender, candidate
from scripts.recurrent_dev import Run, root, R0, save, BASE, H, m, Ledger, c, require, limit

ADDITIVE = (
    "core/researcher_method_contract.py",
    "core/method_revision_fixture.py",
    "scripts/recurrent_method_fixture.py",
)


def method_root(worlds, folder):
    spec = root(worlds, folder, fixture=True)
    spec["mode"] = MODE
    spec["files"].update({f: m.file_hash(BASE / f) for f in ADDITIVE})
    return spec


class MethodRun(Run):
    def __init__(self, worlds, reveal, folder, *, handler=None, reviewer=None):
        # Never inherit a real capability or permit. Callables are trusted local
        # synthetic fixtures, not a provider or authenticated reviewer.
        require(callable(handler) and callable(reviewer) and folder.is_absolute())
        self.worlds, self.reveal, self.folder, self.reviewer = worlds, reveal, folder, reviewer
        self.spec = method_root(worlds, folder)
        self.pin = H(self.spec)
        self.l = Ledger(folder, self.pin, handler)
        save(folder / "root.json", self.spec)
        self.active, self.seals = R0, {}

    def check_root(self):
        require(
            self.l.permit is None
            and callable(self.l.handler)
            and H(method_root(self.worlds, self.folder)) == self.pin
            and m.file_hash(self.folder / "root.json") == self.pin
        )

    def author_packet(self, task):
        self.check_root()
        require(task in ("D1", "D2"))
        stage = task + "-active"
        path = self.folder / stage
        report = m.canonical_json_bytes(json.loads((path / "report.json").read_bytes()))
        require(report == (path / "report.json").read_bytes() and byte_hash(report) == self.seals[task, "active"])
        r = json.loads(report)
        plan = json.loads((self.folder / (stage + ".json")).read_bytes())
        journal = m.CampaignJournal(path)
        before = m.file_hash(journal.database)
        require(
            r["journal"] == before
            and r["parent"] == self.active.sha256
            and r["task"] == task
            and r["role"] == "active"
            and r["plan"] == plan["plan_sha256"]
            and plan["task"] == task
            and plan["role"] == "active"
            and plan["root"] == self.pin
            and plan["researcher_sha256"] == self.active.sha256
            and H({k: v for k, v in plan.items() if k != "plan_sha256"}) == plan["plan_sha256"]
        )
        self.l.verify(stage, journal)
        events = [(e["event_type"], e["payload"]) for e in journal.read()]
        rows = project(task, events, plan, r, self.active.contents)
        rules = immutable_rules(plan, self.spec, events)
        require(m.file_hash(journal.database) == before)
        return {
            "contract": "research-method-offline/v2",
            "task": task,
            "parent_sha256": self.active.sha256,
            "method": {k: self.active.agent[k] for k in METHOD},
            "revision_task": PROMPT,
            "scope_review_notice": REVIEW_NOTICE,
            "immutable_protocol": {
                "stage": stage,
                "root_sha256": self.pin,
                "plan_sha256": plan["plan_sha256"],
                "closed_report_sha256": byte_hash(report),
                "closed_journal_sha256": before,
                "researcher_sha256": self.active.sha256,
                "rules": rules,
            },
            "development_memory": rows,
        }

    def author(self, task):
        packet = self.author_packet(task)
        a = self.active
        request, schema, wire = build(a.agent, packet)
        call = f"self_revision:g{int(task[1])}:{a.sha256}"
        path, p = self.child(
            task,
            "revision",
            a,
            dict(
                dev=self.seals[task, "active"],
                request=H(request),
                schema=H(schema),
                wire=byte_hash(wire),
                call=call,
                purpose=MODE,
                evidence=H(packet),
                mock_only=True,
            ),
        )
        with c._paid_journal(path, p) as (j, identity, mark), ExitStack() as stack:
            sender = MockAuthorSender(self.l, p, path, packet, stack)

            def before():
                require(self.author_packet(task) == packet and self.active.sha256 == a.sha256)
                sender.before(call, a.agent, request)

            def send(*args, **kwargs):
                mark()
                return sender.send(*args, **kwargs)

            result = m._dispatch_once(
                j,
                call_id=call,
                agent=a.agent,
                request=request,
                runtime=dict(
                    approval=limit(True),
                    model=limit(True)["model"],
                    reasoning_effort="medium",
                    worker_dir_factory=lambda: tempfile.mkdtemp(dir=self.folder / "scratch"),
                    cleanup_worker_dirs=True,
                ),
                worker=send,
                comparison_limit=1,
                before_dispatch=before,
            )
            self.l.verify(task + "-revision", j)
            require(result["status"] == "complete" and self.author_packet(task) == packet)
            child, audit = candidate(a, packet, result["response"], self.reviewer)
            save(
                path / "method-audit.json",
                dict(
                    mock_only=True,
                    parent=a.sha256,
                    packet=H(packet),
                    request=H(request),
                    schema=H(schema),
                    wire=byte_hash(wire),
                    result=H(result),
                    audit=audit,
                    candidate=None if child is None else child.sha256,
                ),
            )
        return child
