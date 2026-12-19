"""CI check: the holdout may only be unlocked after the preregistration was committed.

Let H be the prereg hash recorded in HOLDOUT_UNLOCK and U the commit that first added it.
Fails (exit 1) if HOLDOUT_UNLOCK is tracked and either H is not a strict ancestor of U, or H is not
the last PREREGISTRATION.md commit before U. Later edits to the prereg do not matter.
"""

import subprocess
import sys
from pathlib import Path

PREREG = "PREREGISTRATION.md"
UNLOCK = "HOLDOUT_UNLOCK"


def git(root: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True)


def main(root: Path) -> int:
    if git(root, "ls-files", "--error-unmatch", UNLOCK).returncode != 0:
        print("HOLDOUT_UNLOCK not tracked: ok")
        return 0
    lines = (root / UNLOCK).read_text().splitlines()
    h = lines[0].strip() if lines else ""
    added = git(root, "log", "--diff-filter=A", "--format=%H", "--reverse", "--", UNLOCK).stdout.split()
    if not added:
        print("HOLDOUT_UNLOCK is tracked but has no adding commit", file=sys.stderr)
        return 1
    u = added[0]
    if not h or h == u or git(root, "merge-base", "--is-ancestor", h, u).returncode != 0:
        print(f"FAIL: prereg hash {h!r} is not a strict ancestor of unlock commit {u}", file=sys.stderr)
        return 1
    last = git(root, "log", "-1", "--format=%H", f"{u}^", "--", PREREG).stdout.strip()
    if last != h:
        print(f"FAIL: prereg hash {h} is not the last prereg commit before unlock ({last or 'none'})", file=sys.stderr)
        return 1
    print("unlock order ok")
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]))
