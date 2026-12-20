"""Tests for the authorship git hooks in ``.githooks/``.

Each test runs real ``git commit`` / ``git push`` commands in a throwaway
repository wired to this project's hooks, so the shell scripts are exercised
exactly as git invokes them.
"""

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

HOOKS_DIR = Path(__file__).resolve().parents[1] / ".githooks"
CONF = (HOOKS_DIR / "authorship.conf").read_text(encoding="utf-8")
EXPECTED_EMAIL = re.search(r'^EXPECTED_EMAIL="([^"]+)"', CONF, re.MULTILINE).group(1)

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")


def _git(repo: Path, *args: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    full_env = {**os.environ, **(env or {})}
    return subprocess.run(
        ["git", *args], cwd=repo, env=full_env, capture_output=True, text=True, check=False
    )


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """Repository using the project's hooks, with a bare remote named origin."""
    work = tmp_path / "work"
    remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "-q", "--bare", str(remote)], check=True)
    subprocess.run(["git", "init", "-q", "-b", "main", str(work)], check=True)
    shutil.copytree(HOOKS_DIR, work / ".githooks")
    for key, value in [
        ("user.name", "Valentin"),
        ("user.email", EXPECTED_EMAIL),
        ("core.hooksPath", ".githooks"),
        ("commit.gpgsign", "false"),
    ]:
        _git(work, "config", key, value)
    _git(work, "remote", "add", "origin", str(remote))
    return work


def _commit(repo: Path, message: str, *, verify: bool = True, **env: str):
    args = ["commit", "-q", "--allow-empty", "-m", message]
    if not verify:
        args.append("--no-verify")
    return _git(repo, *args, env=env)


# --- commit-msg -----------------------------------------------------------------


@pytest.mark.parametrize(
    "message",
    ["feat: add grouped splits", "docs: update CLAUDE.md conventions"],
)
def test_commit_msg_accepts_clean_messages(repo: Path, message: str):
    assert _commit(repo, message).returncode == 0


@pytest.mark.parametrize(
    "message",
    [
        "feat: x\n\nCo-Authored-By: Claude Opus <noreply@anthropic.com>",
        "chore: generated with Claude Code",
        "fix: contact noreply@anthropic.com",
    ],
)
def test_commit_msg_rejects_ai_attribution(repo: Path, message: str):
    result = _commit(repo, message)
    assert result.returncode != 0
    assert "forbidden AI attribution" in result.stderr


def test_commit_msg_rejects_foreign_author(repo: Path):
    result = _commit(repo, "feat: x", GIT_AUTHOR_EMAIL="someone@example.com")
    assert result.returncode != 0
    assert "author email" in result.stderr


def test_commit_msg_rejects_foreign_committer(repo: Path):
    result = _commit(repo, "feat: x", GIT_COMMITTER_EMAIL="bot@example.com")
    assert result.returncode != 0
    assert "committer email" in result.stderr


# --- pre-push -------------------------------------------------------------------


def test_pre_push_allows_clean_history(repo: Path):
    _commit(repo, "feat: first")
    _commit(repo, "docs: mention CLAUDE.md")
    assert _git(repo, "push", "-q", "origin", "main").returncode == 0


def test_pre_push_blocks_commits_that_bypassed_commit_msg(repo: Path):
    _commit(repo, "feat: first")
    assert _git(repo, "push", "-q", "origin", "main").returncode == 0

    _commit(repo, "feat: x\n\nCo-Authored-By: Claude <noreply@anthropic.com>", verify=False)
    _commit(repo, "feat: y", verify=False, GIT_AUTHOR_EMAIL="other@example.com")
    result = _git(repo, "push", "-q", "origin", "main")

    assert result.returncode != 0
    assert "message contains AI attribution" in result.stderr
    assert "author 'other@example.com'" in result.stderr
