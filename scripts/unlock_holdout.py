"""Write HOLDOUT_UNLOCK, recording the committed PREREGISTRATION.md hash.

Refuses if PREREGISTRATION.md is uncommitted, modified, or has no commit.
"""

import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

PREREG = "PREREGISTRATION.md"


def git(root: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=True).stdout.strip()


def main(root: Path) -> int:
    if git(root, "status", "--porcelain", PREREG):
        print(f"refusing: {PREREG} is uncommitted or modified", file=sys.stderr)
        return 1
    h = git(root, "log", "-1", "--format=%H", "--", PREREG)
    if not h:
        print(f"refusing: {PREREG} has no commit", file=sys.stderr)
        return 1
    stamp = datetime.now(UTC).isoformat(timespec="seconds")
    (root / "HOLDOUT_UNLOCK").write_text(f"{h}\n{stamp}\n")
    print(f"wrote HOLDOUT_UNLOCK ({h} at {stamp}); commit it to publish the unlock")
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]))
