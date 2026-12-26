"""Project a synthetic journal using the verified historical evaluator."""
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

from scripts.research_replay._frozen import _run

SOURCE_REVISION = "1c2d51e9e31dfa25654bcba2f4b09390b65c69ad"
SOURCE_TREE = "86ec98986189967a5ff9ea4d1c6ec1079915098e"
SOURCE_HASHES_SHA256 = "18f0d7a32380ea699b3dfff7af1b2b121817e1d82316b3c595fc90c8230247a9"
ARM_NAMES = {"incumbent": "P0 incumbent", "candidate": "Candidate", "search": "Seeded control"}
MAX_EVENT_ROWS = 4096
KEYS = [f"{arm}:{scenario}" for arm in ARM_NAMES for scenario in ("base", "stress")]

_PROJECT = """\
from pathlib import Path
from core.price_volume_agents import canonical_json_bytes
from scripts.research_replay.project import snapshot
sys.stdout.buffer.write(canonical_json_bytes(snapshot(Path(sys.argv[1]))))
"""


def cent(value):
    return Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def snapshot(database: Path):
    return _run(_PROJECT, str(database.absolute()))
