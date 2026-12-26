"""Run the historical synthetic replay under its verified source-only snapshot."""

from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
from tempfile import TemporaryDirectory
from zipfile import ZipFile

_ARCHIVE = Path(__file__).with_name("frozen-v1.zip")
_ARCHIVE_SHA256 = "96df25414b869c0fafea193f2868927aee12f81048d913847087736451816858"
# This complete legacy checkout has the original hashed evaluator plus the
# synthetic replay programs and fixtures (which landed after the evaluator pin).
_ARCHIVE_REVISION = b"f2f10ff0b7ffd2bf9c8c292b7dae09aa8ecae66f"

_BOOTSTRAP = """\
import json
import sys
sys.path.insert(0, sys.argv.pop(1))
sys.path.extend(json.loads(sys.argv.pop(1)))
"""


def _run(program: str, *args: str):
    """Run trusted replay code with input paths passed only as arguments."""
    raw = _ARCHIVE.read_bytes()
    if sha256(raw).hexdigest() != _ARCHIVE_SHA256:
        raise ValueError("Frozen replay source archive does not match its pin.")

    with TemporaryDirectory(prefix="rsi-frozen-replay-") as directory:
        root = Path(directory) / "source"
        with ZipFile(BytesIO(raw)) as bundle:
            if bundle.comment != _ARCHIVE_REVISION:
                raise ValueError("Frozen replay archive revision does not match its pin.")
            # Extract only the byte-for-byte verified archive, never caller input.
            bundle.extractall(root)
        # Make these formerly implicit namespace packages exclusive to the
        # snapshot, even when another repo revision is installed in site-packages.
        for package in ("core", "scripts"):
            (root / package / "__init__.py").touch()
        scratch = Path(directory) / "scratch"
        scratch.mkdir()
        env = {key: value for key, value in os.environ.items()
               if key.upper() in {"SYSTEMROOT", "WINDIR", "LANG", "LC_ALL"}}
        env.update({key: str(scratch) for key in ("HOME", "USERPROFILE", "TMPDIR", "TMP", "TEMP")})
        dependencies = sorted({sysconfig.get_path(key) for key in ("purelib", "platlib")})
        completed = subprocess.run(
            [sys.executable, "-I", "-S", "-B", *(["-O"] if sys.flags.optimize else []), "-c", _BOOTSTRAP + program,
             str(root), json.dumps(dependencies), *args],
            cwd=root, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, check=True, timeout=180,
        )
        return json.loads(completed.stdout)
