import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_unlock_order.py"


def git(repo, *args):
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false", *args],
        cwd=repo, capture_output=True, text=True, check=True,
    ).stdout.strip()


def commit(repo, name, text, msg):
    (repo / name).write_text(text)
    git(repo, "add", name)
    git(repo, "commit", "-m", msg)
    return git(repo, "rev-parse", "HEAD")


def run_check(repo):
    return subprocess.run([sys.executable, str(SCRIPT), str(repo)], capture_output=True, text=True).returncode


def make_repo(tmp_path):
    git(tmp_path, "init", "-q")
    commit(tmp_path, "README.md", "x", "init")
    return tmp_path


def test_same_commit_fails(tmp_path):
    repo = make_repo(tmp_path)
    (repo / "PREREGISTRATION.md").write_text("p")
    (repo / "HOLDOUT_UNLOCK").write_text("0" * 40 + "\n")  # a commit cannot contain its own hash
    git(repo, "add", ".")
    git(repo, "commit", "-m", "both")
    assert run_check(repo) == 1


def test_unlock_first_fails(tmp_path):
    repo = make_repo(tmp_path)
    commit(repo, "HOLDOUT_UNLOCK", "0" * 40 + "\n", "unlock")
    commit(repo, "PREREGISTRATION.md", "p", "prereg")
    assert run_check(repo) == 1


def test_correct_order_passes(tmp_path):
    repo = make_repo(tmp_path)
    h = commit(repo, "PREREGISTRATION.md", "p", "prereg")
    commit(repo, "HOLDOUT_UNLOCK", h + "\n", "unlock")
    assert run_check(repo) == 0


def test_prereg_edited_after_unlock_passes(tmp_path):
    repo = make_repo(tmp_path)
    h = commit(repo, "PREREGISTRATION.md", "p", "prereg")
    commit(repo, "HOLDOUT_UNLOCK", h + "\n", "unlock")
    commit(repo, "PREREGISTRATION.md", "p typo fixed", "typo")
    assert run_check(repo) == 0


def test_prereg_edited_twice_before_unlock_passes(tmp_path):
    repo = make_repo(tmp_path)
    commit(repo, "PREREGISTRATION.md", "p1", "prereg 1")
    h = commit(repo, "PREREGISTRATION.md", "p2", "prereg 2")
    commit(repo, "HOLDOUT_UNLOCK", h + "\n", "unlock")
    assert run_check(repo) == 0


def test_untracked_unlock_is_ignored(tmp_path):
    repo = make_repo(tmp_path)
    (repo / "HOLDOUT_UNLOCK").write_text("junk")
    assert run_check(repo) == 0
