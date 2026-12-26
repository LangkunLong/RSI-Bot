"""Create a frozen synthetic journal using the verified historical evaluator."""
from argparse import ArgumentParser
import json
from pathlib import Path

from scripts.research_replay._frozen import _run

_GENERATE = """\
from pathlib import Path
from scripts.research_replay.generate import generate
print(json.dumps(str(generate(Path(sys.argv[1]), **json.loads(sys.argv[2])))))
"""


def generate(directory: Path, *, gap=False, retry_gap=False, open_lot=False):
    options = {"gap": gap, "retry_gap": retry_gap, "open_lot": open_lot}
    return Path(_run(_GENERATE, str(directory.absolute()), json.dumps(options)))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Fresh directory, outside the checkout.")
    parser.add_argument("--open-lot", action="store_true", help="Generate the open-position test control.")
    args = parser.parse_args()
    print(generate(args.output.resolve(), open_lot=args.open_lot))
