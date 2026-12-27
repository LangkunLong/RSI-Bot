"""Private custody, plan and explicit-approval entry point for continuous #204 replay."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from core import price_volume_agents as m1
from core import price_volume_model
from core.price_volume_episodes import ResearcherArtifact
from core.price_volume_research import (
    INPUT_FILES,
    load_existing_data,
    prepare_research_prefix,
    research_prefix_digest,
)
from core.selection import continuous

CORPUS = {
    "bundle_manifest.json": "cf7a88642a5381f6cf57ad2e43f2350752a8308199ea2487e6e9addd79e01b8b",
    "pit_bundle.sqlite3": "19e215841f3c470621ebe2e9bee165e4c4adeda3d6bffd772da4578c0ceb30c1",
    "pit_price_identity_map.csv": "02f50f6ca0c0d9ef712c5421bf6472c2d488384ada1bcbdcf9ea1ab11bd4f15e",
    "prices_provenance.json": "5bb4c0a505032807b7fe14572bf6e394dd0f3a7092d083ac514022cc80349950",
}
RESEARCHER = "d8ade1c65898d20fa7dc39fe3276b14c54d9a2d3c3ba8073b36577d4c11cf0d9"
QUARTERS = (
    ("2023-01-03", "2023-03-31", 62), ("2023-04-03", "2023-06-30", 62),
    ("2023-07-03", "2023-09-29", 63), ("2023-10-02", "2023-12-29", 63),
    ("2024-01-02", "2024-03-28", 61), ("2024-04-01", "2024-06-28", 63),
    ("2024-07-01", "2024-09-30", 64), ("2024-10-01", "2024-12-31", 64),
)
WARMUP_SESSIONS = 756
APPROVAL = {
    "provider": "openrouter", "model": "moonshotai/kimi-k3.1-pro",
    "model_snapshot": "moonshotai/kimi-k3.1-pro-20261023", "endpoint": "kt/mxfp4",
    "input_tokens_per_call": 1_048_576, "output_tokens_per_call": 2_048, "seconds_per_call": 90,
    "input_usd_per_million": "0.35", "output_usd_per_million": "9",
    "total_tokens": 22_063_104, "total_worker_seconds": 1_890, "total_usd": "8.0941056",
}
CHECKOUT = Path(__file__).resolve().parents[1]
REGISTRY = "prefix_registry.json"


def _disjoint(*paths: Path) -> None:
    for i, left in enumerate(paths):
        for right in paths[i + 1:]:
            if left.is_relative_to(right) or right.is_relative_to(left):
                raise ValueError("checkout, custody, artifact, output and scratch must be separate")


def _hash_inputs(root: Path) -> dict[str, str]:
    def plain(path: Path) -> bool:
        return path.is_file() and not path.is_symlink()

    names = set(INPUT_FILES)
    if root.is_symlink() or set(p.name for p in root.iterdir()) != names or any(
        not plain(root / key) for key in names
    ):
        raise m1.CampaignBlocked("custody requires exactly four regular bundle files and no SQLite sidecars")
    return {name: m1.file_hash(root / name) for name in INPUT_FILES}


def _source() -> dict[str, str]:
    def git(*args):
        return subprocess.check_output(["git", "-C", str(CHECKOUT), *args], text=True).strip()

    if git("status", "--porcelain", "--untracked-files=normal"):
        raise m1.CampaignBlocked("native replay requires a clean committed source tree")
    commit, tree = git("rev-parse", "HEAD", "HEAD^{tree}").splitlines()
    return {"commit": commit, "tree": tree, "adapter_sha256": m1.file_hash(Path(__file__))}


def _read_registry(custody: Path) -> dict[str, Any]:
    if custody.is_symlink() or {p.name for p in custody.iterdir()} != {REGISTRY, *(q[1] for q in QUARTERS)}:
        raise m1.CampaignBlocked("unexpected contents in the registered prefix custody directory")
    path = custody / REGISTRY
    if path.is_symlink() or not path.is_file():
        raise m1.CampaignBlocked("missing plain prefix registry")
    contents = path.read_bytes()
    registry = json.loads(contents)
    if not isinstance(registry, dict) or contents != m1.canonical_json_bytes(registry):
        raise m1.CampaignBlocked("expected canonical prefix registry bytes")
    return registry


def _study_calendar(warmup: tuple[str, ...], windows: tuple[continuous.Window, ...]) -> None:
    if (
        len(warmup) != WARMUP_SESSIONS or warmup[-1] >= QUARTERS[0][0]
        or tuple((w.sessions[0], w.sessions[-1], len(w.sessions)) for w in windows) != QUARTERS
    ):
        raise m1.CampaignBlocked("registered sessions differ from the full-warmup 2023–24 development study")


def prepare(corpus: Path, custody: Path) -> dict[str, Any]:
    """Trusted offline custody operation; use only the exact bounded development source."""
    corpus, custody = corpus.absolute(), custody.absolute()
    if corpus != corpus.resolve() or custody != custody.resolve():
        raise ValueError("use literal custody and corpus paths, not aliases")
    _disjoint(CHECKOUT, corpus, custody)
    if custody.exists():
        raise ValueError("place prepared prefixes in a fresh custody directory")
    if _hash_inputs(corpus) != CORPUS:
        raise m1.CampaignBlocked("development corpus does not match the registered four-file identity")

    source = _source()
    custody.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".continuous-custody-", dir=custody.parent) as temporary:
        stage = Path(temporary) / "ready"
        stage.mkdir()
        warmup = ()
        windows = []
        records = []
        for first, end, _ in QUARTERS:
            if _hash_inputs(corpus) != CORPUS:
                raise m1.CampaignBlocked("development corpus changed during custody preparation")
            target = stage / end
            prepare_research_prefix(corpus, target, end=end, retrospective_smoke=True)
            data = load_existing_data(target)
            if not warmup:
                warmup = tuple(day for day in data["sessions"] if day < first)
            window = continuous.Window(
                tuple(day for day in data["sessions"] if first <= day <= end), research_prefix_digest(data, end),
            )
            windows.append(window)
            expected = warmup + tuple(day for item in windows for day in item.sessions)
            continuous._prefix(data, expected, tuple(windows))
            records.append({
                "cutoff": end, "sessions": list(window.sessions), "prefix_sha256": window.prefix_sha256,
                "files": _hash_inputs(target),
            })
        _study_calendar(warmup, tuple(windows))
        if _hash_inputs(corpus) != CORPUS or _source() != source:
            raise m1.CampaignBlocked("corpus or source changed during custody preparation")
        registry = {
            "schema": "rsi-204-prefix-custody/v1", "corpus": CORPUS, "source": source,
            "warmup": list(warmup), "prefixes": records, "retrospective_development_only": True,
        }
        (stage / REGISTRY).write_bytes(m1.canonical_json_bytes(registry))
        stage.rename(custody)
    return registry


def _locked_inputs(
    custody: Path, artifact: Path, output: Path, *, optional_probes: bool = False, recover_commitments: bool = False,
):
    if recover_commitments and not optional_probes:
        raise ValueError("commitment recovery requires the optional-probe mode")
    source = _source()
    if custody != custody.resolve() or artifact != artifact.resolve():
        raise ValueError("use literal custody and researcher artifact paths, not aliases")
    execution = continuous.paid_execution(output)
    _disjoint(CHECKOUT, custody, artifact, output, Path(execution["claim"]))
    if not artifact.is_file() or artifact.stat().st_size > m1.MAX_REQUEST_BYTES:
        raise m1.CampaignBlocked("missing or oversized frozen researcher artifact")
    researcher = ResearcherArtifact(artifact.read_bytes())
    if researcher.sha256 != RESEARCHER or m1.file_hash(artifact) != RESEARCHER:
        raise m1.CampaignBlocked("the exact accepted M1 researcher bytes are required")
    registry = _read_registry(custody)
    if (
        set(registry) != {"schema", "corpus", "source", "warmup", "prefixes", "retrospective_development_only"}
        or registry["schema"] != "rsi-204-prefix-custody/v1" or registry["retrospective_development_only"] is not True
        or registry["corpus"] != CORPUS or registry["source"] != source
    ):
        raise m1.CampaignBlocked("custody was not prepared for this exact source and bounded development corpus")
    warmup = tuple(registry["warmup"])
    windows = []
    for row, (_, end, _) in zip(registry["prefixes"], QUARTERS, strict=True):
        if (
            set(row) != {"cutoff", "sessions", "prefix_sha256", "files"}
            or row["cutoff"] != end or _hash_inputs(custody / end) != row["files"]
        ):
            raise m1.CampaignBlocked(f"registered prefix files differ at {end}")
        windows.append(continuous.Window(tuple(row["sessions"]), row["prefix_sha256"]))
    windows = tuple(windows)
    _study_calendar(warmup, windows)
    plan = continuous._plan(warmup, windows, researcher)
    if plan["max_dispatches"] != 21:
        raise m1.CampaignBlocked("native campaign must reserve at most 21 calls")
    plan.update(
        mode="native_development_replay", source=source, custody=registry, approval=APPROVAL, paid_execution=execution,
        route={
            "provider": APPROVAL["provider"], "model": APPROVAL["model"],
            "model_snapshot": APPROVAL["model_snapshot"], "endpoint": APPROVAL["endpoint"],
            "reasoning_effort": "medium", "allow_fallbacks": False,
        },
        max_provider_cost_usd=APPROVAL["total_usd"],
        final_call_reservation=price_volume_model.budget_reservation(APPROVAL, plan["max_dispatches"] - 1),
        transport_policy=dict(price_volume_model.NATIVE_TRANSPORT_POLICY),
        transport_versions={name: version(name) for name in ("httpx", "httpcore", "anyio", "h11", "certifi")},
    )
    if optional_probes:
        plan["mode"] = continuous.NATIVE_OPTIONAL_MODE
        plan["max_probe_attempts_per_decision"] = plan.pop("probes_per_decision")
    if recover_commitments:
        plan.update(mode=continuous.NATIVE_RECOVERY_MODE, commitment_recovery=continuous.RECOVERY_POLICY.copy())
    plan["plan_sha256"] = m1.content_hash(plan)
    return plan, warmup, windows, researcher


def plan_replay(
    custody: Path, artifact: Path, *, output: Path, optional_probes: bool = False, recover_commitments: bool = False,
) -> dict[str, Any]:
    """Offline: compute the approval candidate without parsing later price rows."""
    return _locked_inputs(
        custody.absolute(), artifact.absolute(), output.absolute(), optional_probes=optional_probes,
        recover_commitments=recover_commitments,
    )[0]


def run_replay(
    output: Path, *, custody: Path, artifact: Path, scratch: Path, approved_plan_sha256: str,
    optional_probes: bool = False, recover_commitments: bool = False,
):
    """Run only an exact separately approved native plan. Never inject a worker or reveal callback."""
    output, custody, artifact, scratch = (p.absolute() for p in (output, custody, artifact, scratch))
    if any(p != p.resolve() for p in (output, custody, artifact, scratch)):
        raise ValueError("use literal native paths, not aliases")
    claim = continuous.paid_execution(output)["claim"]
    _disjoint(CHECKOUT, output, custody, artifact, scratch, Path(claim))
    plan, warmup, windows, researcher = _locked_inputs(
        custody, artifact, output, optional_probes=optional_probes, recover_commitments=recover_commitments,
    )
    if approved_plan_sha256 != plan["plan_sha256"]:
        raise m1.CampaignBlocked("native replay requires the exact separately approved canonical plan digest")
    registered = {row["cutoff"]: row["files"] for row in plan["custody"]["prefixes"]}

    def check_source():
        if _source() != plan["source"]:
            raise m1.CampaignBlocked("source changed after the approved plan was checked")

    def reveal(end):
        check_source()
        path = custody / end
        if end not in registered or _hash_inputs(path) != registered[end]:
            raise m1.CampaignBlocked("registered prefix changed before reveal")
        data = load_existing_data(path)
        if data["input_hashes"] != registered[end] or _hash_inputs(path) != registered[end]:
            raise m1.CampaignBlocked("registered prefix changed during reveal")
        return data

    # The existing controller calls this hook before writing any reservation or
    # dispatch intent. A catalog failure therefore cannot become a paid attempt.
    # Retain that exact client through the durable sibling claim and POST.
    with ExitStack() as transport:
        prepared = None

        def before_dispatch(call_id, agent, request):
            nonlocal prepared
            check_source()
            prepared = transport.enter_context(price_volume_model.prepare_native_openrouter(
                APPROVAL, agent=agent, request=request, call_id=call_id, source=plan["source"],
                plan_sha256=plan["plan_sha256"], reasoning_effort=plan["route"]["reasoning_effort"],
            ))
            check_source()

        def worker(agent, request, *, runtime, worker_dir):
            nonlocal prepared
            try:
                check_source()
                return price_volume_model.invoke_openrouter(
                    agent, request, runtime={
                        **runtime, "native_transport": prepared, "native_source": plan["source"],
                        "native_plan_sha256": plan["plan_sha256"],
                    }, worker_dir=worker_dir,
                )
            finally:
                prepared = None
                transport.close()

        return continuous._run_locked(
            output, plan, warmup, windows, researcher, approved_plan_sha256,
            reveal, worker, scratch, APPROVAL, before_dispatch=before_dispatch,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)
    for command in ("prepare", "plan", "run"):
        task = sub.add_parser(command)
        task.add_argument("--custody", type=Path, required=True)
        if command == "prepare":
            task.add_argument("--corpus", type=Path, required=True)
        else:
            task.add_argument("--researcher", type=Path, required=True)
            task.add_argument("--optional-probes", action="store_true", help="use the separately approved optional mode")
            task.add_argument("--recover-commitments", action="store_true",
                              help="opt into v3 commitment recovery with --optional-probes")
            task.add_argument("--output", type=Path, required=True, help="same literal journal directory in plan and run")
        if command == "run":
            task.add_argument("--scratch", type=Path, required=True)
            task.add_argument("--approved-plan-sha256", required=True)
    args = parser.parse_args()
    if args.operation == "prepare":
        result = prepare(args.corpus, args.custody)
    elif args.operation == "plan":
        result = plan_replay(
            args.custody, args.researcher, output=args.output, optional_probes=args.optional_probes,
            recover_commitments=args.recover_commitments,
        )
    else:
        result = run_replay(
            args.output, custody=args.custody, artifact=args.researcher, scratch=args.scratch,
            approved_plan_sha256=args.approved_plan_sha256, optional_probes=args.optional_probes,
            recover_commitments=args.recover_commitments,
        )
    sys.stdout.buffer.write(m1.canonical_json_bytes(result))


if __name__ == "__main__":
    main()
