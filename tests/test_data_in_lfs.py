import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
POINTER = b"version https://git-lfs.github.com/spec/v1"


def git(*args):
    """Output of a git command run in the repo root, as bytes."""
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, check=True).stdout


def test_every_tracked_data_file_is_stored_as_a_git_lfs_pointer():
    """No tracked file under data/ is real content, so each one is a short LFS pointer."""
    try:
        tracked = [f for f in git("ls-files", "data").decode().splitlines() if f != "data/.gitkeep"]
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    raw = [f for f in tracked
           if int(git("cat-file", "-s", f":{f}")) > 1024 or not git("cat-file", "-p", f":{f}").startswith(POINTER)]
    assert not raw
