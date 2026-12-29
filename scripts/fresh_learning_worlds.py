"""Fresh deterministic synthetic market prefixes for the recurrent research pilot."""

from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path

import pandas as pd

from core import price_volume_agents as m
from core.price_volume_research import research_prefix_digest
from core.selection import continuous as c
from scripts.recurrent_dev import FILES, R0, TASKS

WARMUP = 253
WINDOW_SIZE = 63
# Start, ticker stem, anchor price, local signal indexes, percent moves by window.
# None generates no signal, not a missing panel. Dates are synthetic weekdays.
# Public fixture-only examples; not the sealed market cases from completed studies.
SPECS = {
    "D1": ("2001-01-02", "PAA", 35, (9, 16, 23), (7, 9, -8)),
    "D2": ("2003-01-02", "PBB", 45, (11, 19, 14), (6, None, None)),
    "Q1": ("2005-01-03", "PCC", 60, (8, 19, 12), (6, -7, 9)),
    "Q2": ("2007-01-02", "PDD", 45, (12, 17, 22), (7, 9, 6)),
    "Q3": ("2009-01-02", "PEE", 68, (16, 13, 19), (5, -7, -9)),
}


def _check(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def _reveal(task: str, *, days: tuple[str, ...], cutoffs: tuple[str, ...], end: str) -> dict:
    _check(end in cutoffs, "unregistered synthetic cutoff")
    _, stem, anchor, local_signals, moves = SPECS[task]
    names = tuple(stem + suffix for suffix in "ABC")
    sessions = days[: days.index(end) + 1]
    rows = []
    for index, day in enumerate(sessions):
        for j, (symbol, offset, move) in enumerate(zip(names, local_signals, moves, strict=True)):
            base = float(anchor + j * 9)
            signal = WARMUP + j * WINDOW_SIZE + offset
            entry = 1.08 * base
            target = entry * (1.0 + move / 100) if move is not None else entry
            price, volume = base, 1000.0
            if move is not None and index >= signal:
                if index <= signal + 1:
                    price = entry
                elif index < signal + 16:
                    price = target
                else:
                    price = target * 0.98
                if index == signal:
                    volume = 2500.0
            rows.append((day, symbol, price, price * 1.001, price * 0.999, price, volume, True))
        spy = 100.0 + index * 0.04
        rows.append((day, "SPY", spy, spy * 1.001, spy * 0.999, spy, 1000.0, True))
    return {
        "sessions": sessions,
        "bars": pd.DataFrame(
            rows, columns=("date", "ticker", "open", "high", "low", "close", "volume", "bar_valid")
        ),
        "membership": pd.DataFrame(
            [(days[0], symbol, 1) for symbol in names], columns=("effective_date", "ticker", "member")
        ),
        "identity_map": [],
        "input_hashes": {},
        "metadata": {"data_cutoff": end, "non_tradable_reference_symbols": ["IWM", "QQQ", "SPY"]},
        "coverage_warnings": {"invalid_ohlcv_rows": 0, "zero_volume_rows": 0},
    }


def world(task: str) -> tuple:
    days = tuple(pd.bdate_range(SPECS[task][0], periods=WARMUP + 3 * WINDOW_SIZE).strftime("%Y-%m-%d"))
    starts = range(WARMUP, WARMUP + 3 * WINDOW_SIZE, WINDOW_SIZE)
    cutoffs = tuple(days[j + WINDOW_SIZE - 1] for j in starts)
    loader = partial(_reveal, task, days=days, cutoffs=cutoffs)

    def reveal(end: str) -> dict:
        return loader(end=end)

    windows = tuple(
        c.Window(days[j : j + WINDOW_SIZE], research_prefix_digest(reveal(end), end))
        for j, end in zip(starts, cutoffs, strict=True)
    )
    return days[:WARMUP], windows, reveal


def assemble() -> tuple[dict, dict, dict]:
    sources = {}
    source_root = Path(__file__).resolve().parents[1]
    for relative in (*FILES, "scripts/fresh_learning_worlds.py"):
        sources[relative] = m.file_hash(source_root / relative)
    worlds, loaders, plans = {}, {}, {}
    dates: set[str] = set()
    for task in TASKS:
        warmup, windows, loaders[task] = world(task)
        world_days = set(warmup).union(*(w.sessions for w in windows))
        _check(len(world_days) == WARMUP + 3 * WINDOW_SIZE and not dates & world_days, "overlapping world dates")
        dates.update(world_days)
        worlds[task] = (warmup, windows)
        plans[task] = {"warmup": list(warmup), "windows": [{"sessions": list(w.sessions), "prefix_sha256": w.prefix_sha256} for w in windows]}
    registry = {
        "schema": "fresh-synthetic-recurrent-markets/v1",
        "warning": "Generated inputs only. No live/forward data, market results or execution authority.",
        "warmup_sessions": WARMUP,
        "scored_sessions_per_window": WINDOW_SIZE,
        "researcher_sha256": R0.sha256,
        "ordered_tasks": list(TASKS),
        "sources": sources,
        "world_plans": plans,
    }
    return worlds, loaders, registry


def seal(registry: Path) -> str:
    _, _, descriptor = assemble()
    with registry.open("xb") as f:
        f.write(m.canonical_json_bytes(descriptor))
    return m.file_hash(registry)


def load(registry: Path, *, expected_sha256: str) -> tuple[dict, dict, dict]:
    _check(registry.is_file() and not registry.is_symlink(), "expected a plain frozen registry")
    raw = registry.read_bytes()
    import hashlib

    _check(hashlib.sha256(raw).hexdigest() == expected_sha256, "synthetic registry digest mismatch")
    worlds, reveals, regenerated = assemble()
    _check(raw == m.canonical_json_bytes(regenerated), "synthetic registry does not regenerate exactly")
    return worlds, reveals, json.loads(raw)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("registry", type=Path)
    print(seal(parser.parse_args().registry))
