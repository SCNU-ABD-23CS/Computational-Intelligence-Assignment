"""Play official games with the submission in an isolated read-only directory."""

from argparse import ArgumentParser
import csv
import io
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory

from . import HERE


def submission_sources(repo):
    """Root modules for the default player package."""
    optional_nnue = {"Team19_nnue.py", "Team19_nnue_weights.py"}
    return sorted(path for path in repo.glob("Team19*.py") if path.name not in optional_nnue)


_ISOLATED = r"""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from time import perf_counter

root = Path.cwd()
sys.path.insert(0, str(root))
assert not (root / "tools").exists()
def write_denied(path):
    try:
        with path.open("ab"):
            pass
    except PermissionError:
        return
    raise AssertionError(f"The isolated workspace allowed writing {path.name}")

write_denied(root / "write-probe")
modules = sorted(root.glob("Team19*.py"))
assert modules and (root / "Tablut.py").is_file()
legacy_nnue = {"Team19_nnue", "Team19_nnue_weights"}
assert not any((root / (name + ".py")).exists() for name in legacy_nnue)
for file in [*modules, root / "Tablut.py"]:
    write_denied(file)

legacy_imports = []

def observe_legacy_imports(event, args):
    if event == "import" and args[0] in legacy_nnue:
        legacy_imports.append(args[0])

sys.addaudithook(observe_legacy_imports)

import Tablut
import Team19
from numba.core.event import install_recorder

assert Path(Tablut.__file__).resolve().parent == root

class Observer:
    def __init__(self):
        self.player = Team19.Player()
        assert self.player._native is not None, self.player.native_init_error
        self.depths = []
        self.book_hits = 0

    def play(self, callback, board):
        move = callback(board)
        assert self.player.last_error is None, self.player.last_error
        if getattr(self.player, "last_book_hit", False):
            self.book_hits += 1
        else:
            result = self.player.last_search
            assert result and not result.fallback, result
            self.depths.append(result.depth)
        return move

    def play_attacker(self, board):
        return self.play(self.player.play_attacker, board)

    def play_defender(self, board):
        return self.play(self.player.play_defender, board)

    def summary(self):
        return {
            "moves": self.book_hits + len(self.depths),
            "bookHits": self.book_hits,
            "bookEnabled": getattr(self.player, "_book_enabled", False),
            "halfkpEnabled": getattr(self.player, "_halfkp_enabled", False),
            "nnueEnabled": getattr(self.player, "_nnue_enabled", False),
            "warmupSeconds": self.player.warmup_seconds,
            "playerRemaining": self.player.remaining,
        }

results = []
for budget in (10.0, 60.0):
    Tablut.TIME_BUDGET = budget
    started = perf_counter()
    attacker, defender = Observer(), Observer()
    referee = Tablut.Tablut()
    output = StringIO()
    with install_recorder("numba:compile") as compilations, redirect_stdout(output):
        referee.play(attacker, defender)
    assert not compilations.buffer, f"{len(compilations.buffer)} JIT events during play"
    lines = output.getvalue().splitlines()
    if any(word in output.getvalue() for word in ("exceeded time limit", "Illegal move by", "Exception caught")):
        raise AssertionError("\n".join(lines[-8:]))
    depths = attacker.depths + defender.depths
    assert attacker.depths and defender.depths and min(depths) >= 1
    results.append({"budget": budget, "winner": referee.winner,
                    "plies": len(depths) + attacker.book_hits + defender.book_hits,
                    "players": {"A": attacker.summary(), "D": defender.summary()},
                    "lastMessages": lines[-2:], "elapsed": perf_counter() - started,
                    "minDepth": min(depths), "meanDepth": sum(depths) / len(depths),
                    "jitEventsDuringPlay": len(compilations.buffer),
                    "fallbacks": 0, "exceptions": 0, "timeouts": 0, "illegalMoves": 0})

names = sorted(name for name in sys.modules if name.startswith("Team19"))
assert all(Path(sys.modules[name].__file__).resolve().parent == root for name in names)
assert not legacy_imports and not legacy_nnue.intersection(sys.modules), legacy_imports
assert not any(name.split(".")[0] in ("tools", "torch") for name in sys.modules)
cache_files = list(root.rglob("*.pyc")) + list(root.rglob("*.nbc")) + list(root.rglob("*.nbi"))
assert not cache_files, cache_files
print(json.dumps({"directory": str(root), "writeAccessDenied": True, "toolsPresent": False,
                  "localModules": names, "legacyNnueImportAttempts": len(legacy_imports),
                  "cacheFiles": len(cache_files), "games": results}))
"""


def _windows_acl(directory, deny):
    identity = subprocess.check_output(
        ("whoami", "/user", "/fo", "csv", "/nh"), text=True,
    )
    sid = next(csv.reader(io.StringIO(identity)))[1]
    if deny:
        command = ("icacls", str(directory), "/deny", f"*{sid}:(OI)(CI)(WD,AD,WEA,WA)")
    else:
        command = ("icacls", str(directory), "/remove:d", f"*{sid}", "/T")
    subprocess.run(command, check=True, capture_output=True)


def _set_read_only(directory, deny):
    if os.name == "nt":
        _windows_acl(directory, deny)
    else:
        if not deny:
            directory.chmod(stat.S_IRWXU)
        for path in directory.iterdir():
            path.chmod(0o444 if deny else 0o600)
        if deny:
            directory.chmod(0o555)


def verify(repo, scratch, *, referee=None):
    scratch.mkdir(parents=True, exist_ok=True)
    scratch = scratch.resolve(strict=True)
    with TemporaryDirectory(prefix="tablut-readonly-", dir=scratch) as temp:
        directory = Path(temp).resolve()
        if directory.parent != scratch:
            raise RuntimeError("The isolated copy is outside the selected scratch directory")
        for path in submission_sources(repo):
            shutil.copyfile(path, directory / path.name)
        # The grading framework supplies the referee separately from the Team19 modules.
        shutil.copyfile(repo / "Tablut.py" if referee is None else referee, directory / "Tablut.py")
        try:
            _set_read_only(directory, True)
            output = subprocess.check_output(
                (sys.executable, "-I", "-B", "-c", _ISOLATED), cwd=directory, text=True,
            )
        finally:
            _set_read_only(directory, False)
    return json.loads(output)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=HERE.parents[1])
    parser.add_argument("--scratch", type=Path, default=HERE / "results")
    parser.add_argument("--referee", type=Path, help="Path to the course-provided Tablut.py")
    args = parser.parse_args()
    result = verify(args.repo, args.scratch, referee=args.referee)
    path = HERE / "results" / "team19-v2-readonly.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(path, flush=True)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
