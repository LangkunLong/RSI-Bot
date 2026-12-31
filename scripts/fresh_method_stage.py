"""Offline two-cycle recurrent research fixture; no live approval or provider access."""

from decimal import Decimal
import re

from core.method_revision_native import MODE, AUTHOR_REQUEST_BYTES, run_author, scope_target, scoped_candidate
from core.recurrent_stage import CAPS, Ledger, _admitted
from core.researcher_method_contract import J
from scripts.recurrent_dev import BASE, H, R0, c, compare, m, require, root, save
from scripts.stage_entry import RUNTIME, Preview, Steps, closure, inventory

FILES = (
    "scripts/fresh_learning_worlds.py", "scripts/fresh_method_stage.py",
    "core/method_revision_native.py", "core/researcher_method_contract.py",
)
LIMIT = {"calls": 50, "usd": "19.28"}
KINDS = {"paid", "scope-reject"}


def check_scope(scope):
    """Synthetic fixture scope; never a live approval."""
    require(scope == fixture_scope())


def fixture_scope():
    return dict(prompt_message_id="fixture-prompt", owner_message_id="fixture-owner",
        decision="Fixture only", purpose=MODE, limits=LIMIT, runtime=RUNTIME, author_request_bytes=AUTHOR_REQUEST_BYTES)


class ReviewPending(Exception):
    """No qualification stage can be sealed before external adjudication."""


class FreshSteps(Steps):
    def __init__(self, worlds, reveal, folder, *, registry, scope, handler=None, reviews=None):
        check_scope(scope)
        require(folder.is_absolute() and folder == folder.resolve() and not folder.is_symlink())
        require(isinstance(registry, str) and re.fullmatch(r"[0-9a-f]{64}", registry))
        require(callable(handler) and scope == fixture_scope())
        self.worlds, self.reveal, self.folder, self.handler, self.reviews = worlds, reveal, folder, handler, reviews
        self.scope = scope
        spec = root(worlds, folder, fixture=True, evidence_provenance=True)
        spec.update(schema=MODE, registry=registry, platform=RUNTIME, caps_by_stage=CAPS,
                    authority="synthetic-fixture-grant-only/v1", owner_scope_sha256=H(scope),
                    mode="fixture", unsigned=True, author_request_bytes=scope["author_request_bytes"])
        spec["files"].update({p: m.file_hash(BASE / p) for p in FILES})
        self.spec, self.pin = spec, H(spec)
        self.done, self.prev, self.count = closure(folder, self.pin)
        self.preview, self.current, self.active = True, None, R0
        self.seals, self.gates = {}, []
        self.pending_scope, self.pending_reviews, self.pending_disposition = None, None, "paid"
        self.needs_review = None
        self.claims = folder.with_name(folder.name + ".admissions")
    def check_root(self):
        require(H(self.spec) == self.pin and H(self.scope) == self.spec["owner_scope_sha256"])
        if not self.preview:
            require(m.file_hash(self.folder / "root.json") == self.pin)
        require(all(m.file_hash(BASE / k) == v for k, v in self.spec["files"].items()))

    def finish_plan(self, path, stage, plan):
        require(stage in CAPS and stage not in self.done and not path.exists())
        plan.update(previous=self.prev, ordinal=len(self.done), lineage=self.active.sha256,
                    gates=list(self.gates), scope_review=self.pending_scope,
                    semantic_reviews_sha256=None if self.pending_reviews is None else H(self.pending_reviews),
                    disposition=self.pending_disposition, owner_scope_sha256=H(self.scope))
        plan["plan_sha256"] = H(plan)
        if self.preview:
            raise Preview(plan)
        require(plan == self.current)
        save(self.folder / (stage + ".json"), plan)
        return path, plan

    def sequence(self):
        self.visited = []
        used_review_input = False
        seen = {H({k: R0.agent[k] for k in ("instruction", "research_notes")})}
        for i in ("1", "2"):
            d, q = "D" + i, "Q" + i
            self.prior(d, "active", self.active)
            name = d + "-revision"
            if name not in self.done:
                run_author(self, d)
                raise AssertionError("revision was not sealed")
            self.visited.append(name)
            from core.method_revision_native import packet_for

            audit = J((self.folder / name / "method-audit.json").read_bytes())
            stored = J((self.folder / (name + ".json")).read_bytes())
            require(audit["packet"] == packet_for(self, d) and audit["parent"] == self.active.sha256
                    and audit["request"] == stored["request"] and audit["wire"] == stored["wire"]
                    and audit["schema"] == stored["schema"] and H(audit["packet"]) == stored["evidence"])
            kind = audit["assessment"]["disposition"]
            if kind != "semantic_review_required":
                self.gates.append(dict(task=q, disposition="skip-" + kind, retained=self.active.sha256))
                continue
            target = scope_target(self, audit)
            if target["method_sha256"] in seen:
                self.gates.append(dict(task=q, disposition="skip-duplicate-method", retained=self.active.sha256))
                continue
            parent_slot = q + "-parent"
            if parent_slot in self.done:
                authority = J((self.folder / (parent_slot + ".authority")).read_bytes())
                reviews = authority["semantic_reviews"]
            elif self.reviews is None or used_review_input:
                self.needs_review = {"audit": audit, "target": target}
                raise ReviewPending
            else:
                reviews = self.reviews
                used_review_input = True
            child, reasons = scoped_candidate(self, audit, reviews)
            self.pending_reviews = reviews
            self.pending_scope = target["method_sha256"] if child is None else child.sha256
            if child is None:
                self.pending_disposition = "scope-reject"
                if parent_slot not in self.done:
                    self.path(q, "parent", self.active)  # child seal only; no backtest/read of Q outcomes
                    raise AssertionError("refusal was not sealed")
                rec = J((self.folder / f"close-{self.done.index(parent_slot)}.json").read_bytes())
                require(rec.get("disposition") == "scope-reject" and authority["candidate"] == self.pending_scope)
                self.visited.append(parent_slot)
                self.gates.append(dict(task=q, disposition="retain-scope", reasons=reasons, retained=self.active.sha256))
            else:
                require(parent_slot not in self.done or authority["candidate"] == child.sha256)
                seen.add(target["method_sha256"])
                self.candidate = child
                left = self.prior(q, "parent", self.active)
                right = self.prior(q, "challenger", child)
                decision = compare(left, right)
                if decision == "accept":
                    self.active = child
                self.gates.append(dict(task=q, disposition=decision, arms=[H(left), H(right)], retained=self.active.sha256))
            self.pending_scope, self.pending_reviews, self.pending_disposition = None, None, "paid"
        if self.active.sha256 != R0.sha256:
            self.prior("Q3", "original", R0)
            self.prior("Q3", "retained", self.active)

    def next(self):
        require(self.preview and self.current is None)
        try:
            self.sequence()
        except Preview as e:
            self.current = e.args[0]
        except ReviewPending:
            pass
        require(self.visited == self.done)
        return self.current

    def execute(self, grant, *, approved_root, approved_child, grant_sha256, observed_runtime):
        """Apply a trusted external grant once, after checking every exact binding."""
        p = self.current
        require(self.preview and p is not None and H(grant) == grant_sha256)
        require(approved_root == self.pin and approved_child == p["plan_sha256"])
        require(observed_runtime == RUNTIME and p["disposition"] in KINDS)
        require(p["plan_sha256"] == H({k: v for k, v in p.items() if k != "plan_sha256"}))
        task, role = p["task"], p["role"]
        stage = task + "-" + role
        reject = p["disposition"] == "scope-reject"
        cap = 0 if reject else CAPS[stage]
        require(self.count + cap <= LIMIT["calls"])
        require(isinstance(grant, dict) and isinstance(grant.get("grant_id"), str)
                and re.fullmatch(r"[0-9a-f]{32}", grant["grant_id"]))
        verification = grant.get("verification_sha256")
        require(isinstance(verification, str) and re.fullmatch(r"[0-9a-f]{64}", verification))
        require(self.handler is not None or verification != "0" * 64)
        expected = dict(
            grant_id=grant["grant_id"], verification_sha256=verification,
            owner_scope_sha256=H(self.scope), owner_message_id=self.scope["owner_message_id"],
            root_sha256=self.pin, child_sha256=p["plan_sha256"], previous=self.prev, stage=stage,
            platform=RUNTIME, parent=p["lineage"], candidate=p["scope_review"],
            semantic_reviews=self.pending_reviews, max_calls=cap, prior_calls=self.count,
            decision="scope-reject" if reject else "dispatch",
        )
        if reject:
            require(role == "parent" and task in ("Q1", "Q2") and self.pending_reviews is not None)
            expected["reason"] = "non-method-change"
        require(grant == expected and closure(self.folder, self.pin) == (self.done, self.prev, self.count))
        for previous in self.done:
            old = J((self.folder / (previous + ".authority")).read_bytes())
            require(old["owner_scope_sha256"] == H(self.scope) and old["grant_id"] != grant["grant_id"])
            require(old["stage"] == previous and old["root_sha256"] == self.pin)
        permit = None
        marker = _admitted.set(permit)
        try:
            return self._execute(grant, permit, task, role, stage, reject)
        finally:
            _admitted.reset(marker)

    def _execute(self, grant, permit, task, role, stage, reject):
        self.preview = False
        p = self.current
        if not reject:
            self.l = Ledger(self.folder, self.pin, self.handler, permit=permit, previous=self.count if self.done else None)
            if not self.done:
                save(self.folder / "root.json", self.spec)
                (self.folder / "scratch").mkdir()
        else:
            require(bool(self.done))
            if permit is not None:
                permit.check(self.pin, self.folder, p["plan_sha256"], stage)
        save(self.folder / (stage + ".intent"), dict(pin=p["plan_sha256"], prior=self.prev))
        save(self.folder / (stage + ".authority"), grant)
        if reject:
            save(self.folder / (stage + ".json"), p)
            rec = dict(previous=self.prev, stage=stage, count=self.count, inventory=inventory(self.folder),
                       disposition="scope-reject", authority=H(grant))
        else:
            if role == "revision":
                audit = run_author(self, task)
                save(self.folder / stage / "method-audit.json", audit)
            else:
                agent = self.candidate if role == "challenger" else R0 if role == "original" else self.active
                self.path(task, role, agent)
            require(self.count < self.l.count <= self.count + CAPS[stage])
            rec = dict(previous=self.prev, stage=stage, count=self.l.count, inventory=inventory(self.folder))
        save(self.folder / f"close-{len(self.done)}.json", rec)
        c._sync_directory(self.folder)
        require(closure(self.folder, self.pin) == ([*self.done, stage], H(rec), rec["count"]))
        return H(rec)

    def status(self):
        cost = Decimal("0")
        if self.done:
            import sqlite3

            with sqlite3.connect((self.folder / "global.sqlite3").as_uri() + "?mode=ro&immutable=1", uri=True) as db:
                values = db.execute("SELECT cost FROM calls").fetchall()
            require(len(values) == self.count)
            cost = sum((Decimal(v[0]) for v in values), Decimal("0"))
            require(cost.is_finite() and Decimal("0") <= cost <= Decimal(self.spec["caps"]["usd"]))
        return dict(root=self.spec, root_sha256=self.pin, next=self.current, previous=self.prev,
            needs_scope_review=self.needs_review, complete=self.current is None and self.needs_review is None,
            stages=self.done, gates=self.gates, retained=self.active.sha256, calls=self.count, cost_usd=str(cost))


