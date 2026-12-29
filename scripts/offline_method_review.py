"""Project closed development evidence or assess a proposal, entirely offline."""

import argparse
import sys
from pathlib import Path

from core.researcher_method_contract import (
    Block,
    J,
    assess,
    author_response_schema,
    canonical,
    context,
)


def read_json(path: Path):
    if path.stat().st_size > 32_768:
        raise Block("bounded JSON input exceeded")
    return J(path.read_bytes())


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command", choices=("evidence", "schema", "assess"))
    cli.add_argument("--archive", type=Path, required=True)
    cli.add_argument("--archive-sha256", required=True)
    cli.add_argument("--root-sha256", required=True)
    cli.add_argument("--task", choices=("D1", "D2"), required=True)
    cli.add_argument("--parent", type=Path, required=True)
    cli.add_argument("--proposal", type=Path)
    cli.add_argument("--synthetic-review", type=Path, help="Fixture only; confers no authorization.")
    args = cli.parse_args(argv)
    if (args.command == "assess") != bool(args.proposal) or (args.command != "assess" and args.synthetic_review):
        cli.error("--proposal is required for assess only; --synthetic-review is optional for assess only")
    try:
        if args.parent.stat().st_size > 32_768:
            raise Block("bounded parent file exceeded")
        packet = context(args.archive, args.archive_sha256, args.root_sha256, args.task, args.parent.read_bytes())
        if args.command == "evidence":
            result = packet
        elif args.command == "schema":
            result = author_response_schema(packet)
        else:
            review = read_json(args.synthetic_review) if args.synthetic_review else None
            result = assess(packet, read_json(args.proposal), review=review)
        sys.stdout.buffer.write(canonical(result))
    except (ValueError, TypeError, KeyError, AttributeError, IndexError, OSError) as error:
        cli.exit(2, f"offline method review blocked ({type(error).__name__})\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
