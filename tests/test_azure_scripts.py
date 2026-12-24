"""Confirmation guard of the owner-run scripts that change Azure (scripts/azure/).

Every script that changes something asks first, and the answer is read from the controlling
terminal (/dev/tty), never from stdin, so ``yes | bash scripts/azure/bootstrap.sh`` cannot
run it. Checked two ways:

- statically: each script asks (``confirm`` / ``confirm_typed``) before its first changing
  command, and nothing in scripts/azure reads user input from stdin;
- by running the helpers of ``common.sh`` alone, never a whole script: ``az`` and ``gh`` are
  replaced by shell functions that abort (functions take precedence over any executable on
  PATH, and the harness checks it), and the CLI configuration directories point to empty
  folders, so the real CLIs are neither called nor usable.
"""

from __future__ import annotations

import os
import re
import select
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
AZURE = ROOT / "scripts" / "azure"
COMMON = AZURE / "common.sh"
SCRIPTS = sorted(p for p in AZURE.glob("*.sh") if p.name != "common.sh")

# Commands that change Azure or GitHub (first line of a command, continuations joined).
CHANGING = re.compile(
    r"\baz\s+(?:[\w-]+\s+)*?"
    r"(?:create|update|delete|set|upload|disable|enable|register|purge|start|stop|restart)\b"
    r"|\bassign_role\b"
    r"|\bgh\s+(?:secret|variable)\s+(?:set|delete)\b"
    r"|\bgh\s+api\b.*(?:-X|--method)\s*(?:POST|PUT|PATCH|DELETE)\b"
)
ASKS = re.compile(r"^\s*(?:confirm|confirm_typed)\s")


def _logical_lines(path: Path) -> list[str]:
    """Return the script's lines with continuations joined, comments and blanks dropped."""
    lines: list[str] = []
    pending = ""
    for raw in path.read_text(encoding="utf-8").splitlines():
        if not pending and raw.lstrip().startswith("#"):
            continue
        if raw.endswith("\\"):
            pending += raw[:-1] + " "
            continue
        line = pending + raw
        pending = ""
        if line.strip():
            lines.append(line)
    return lines


def test_every_script_is_checked() -> None:
    assert {p.name for p in SCRIPTS} >= {
        "bootstrap.sh",
        "teardown.sh",
        "upload_model.sh",
        "set_api_key.sh",
        "kill_switch.sh",
    }


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.name)
def test_script_asks_before_its_first_change(script: Path) -> None:
    lines = _logical_lines(script)
    asks = [i for i, line in enumerate(lines) if ASKS.match(line)]
    changes = [i for i, line in enumerate(lines) if CHANGING.search(line)]
    assert changes, f"{script.name}: no changing command found (is the pattern out of date?)"
    assert asks, f"{script.name} changes Azure without asking (use confirm/confirm_typed)"
    assert asks[0] < changes[0], (
        f"{script.name} changes something before asking: {lines[changes[0]].strip()!r}"
    )


@pytest.mark.parametrize("script", [*SCRIPTS, COMMON], ids=lambda p: p.name)
def test_no_input_is_read_from_stdin(script: Path) -> None:
    for line in _logical_lines(script):
        if not re.search(r"\bread\s+-", line):
            continue
        # Allowed: parsing a variable (here-string), a process substitution, or the terminal.
        assert re.search(r"<<<|<\s*<\(|</dev/tty\b", line), (
            f"{script.name} reads input from stdin: {line.strip()!r}"
        )


# --- running the helpers ----------------------------------------------------------------

# $1: path of common.sh; $2: helper call to run; stdin: whatever the test pipes in.
HARNESS = r"""
az() { echo "harness: real az must never be reached" >&2; exit 97; }
gh() { echo "harness: real gh must never be reached" >&2; exit 97; }
[ "$(type -t az)" = function ] && [ "$(type -t gh)" = function ] || exit 98
source "$1"
eval "$2"
echo "CONFIRMED"
"""


def _bash() -> str | None:
    """Return a bash that understands /dev/tty (Git Bash on Windows, never WSL's)."""
    if os.name != "nt":
        return shutil.which("bash")
    git = shutil.which("git")
    if git is None:
        return None
    for parent in Path(git).resolve().parents:
        candidate = parent / "bin" / "bash.exe"
        if candidate.exists():
            return str(candidate)
    return None


BASH = _bash()
needs_bash = pytest.mark.skipif(BASH is None, reason="bash not available")


def _env(tmp_path: Path) -> dict[str, str]:
    """Environment in which the real CLIs, if ever reached, have no credentials."""
    env = {k: v for k, v in os.environ.items() if k not in {"GH_TOKEN", "GITHUB_TOKEN"}}
    for name in ("AZURE_CONFIG_DIR", "GH_CONFIG_DIR"):
        folder = tmp_path / name.lower()
        folder.mkdir(exist_ok=True)
        env[name] = str(folder)
    return env


def _run_without_terminal(call: str, piped: str, tmp_path: Path) -> subprocess.CompletedProcess:
    """Run a helper with ``piped`` on stdin and no controlling terminal."""
    kwargs: dict = {}
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.DETACHED_PROCESS
    else:
        kwargs["start_new_session"] = True  # setsid(): drops the controlling terminal
    return subprocess.run(
        [BASH, "-c", HARNESS, "harness", COMMON.as_posix(), call],
        input=piped,
        capture_output=True,
        text=True,
        timeout=60,
        env=_env(tmp_path),
        check=False,
        **kwargs,
    )


@needs_bash
@pytest.mark.parametrize(
    ("call", "piped"),
    [
        ('confirm "test summary"', "yes\n"),
        ('confirm_typed "the resource group name" rg-dferrite', "rg-dferrite\n"),
    ],
    ids=["confirm", "confirm_typed"],
)
def test_piped_answer_is_refused_without_a_terminal(call: str, piped: str, tmp_path) -> None:
    result = _run_without_terminal(call, piped, tmp_path)
    assert result.returncode == 1, result.stderr
    assert "CONFIRMED" not in result.stdout
    assert "no terminal to confirm on" in result.stderr
    assert "real az" not in result.stderr and "real gh" not in result.stderr


def _run_on_terminal(call: str, piped: str, typed: str, tmp_path: Path) -> tuple[int, str]:
    """Run a helper on a pseudo-terminal: ``typed`` goes to the terminal, ``piped`` to stdin."""
    import pty  # POSIX only

    script = f'printf "%s\\n" {piped!r} | ( {call}; echo CONFIRMED )'
    env = _env(tmp_path)
    pid, master = pty.fork()
    if pid == 0:  # child: the pty is its controlling terminal
        try:
            os.execve(BASH, [BASH, "-c", HARNESS, "harness", str(COMMON), script], env)
        finally:
            os._exit(127)
    os.write(master, typed.encode() + b"\n")
    output = b""
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        ready, _, _ = select.select([master], [], [], 1)
        if not ready:
            continue
        try:
            chunk = os.read(master, 4096)
        except OSError:  # EIO: the child closed the terminal
            break
        if not chunk:
            break
        output += chunk
    else:
        os.kill(pid, signal.SIGKILL)
    _, status = os.waitpid(pid, 0)
    os.close(master)
    return os.waitstatus_to_exitcode(status), output.decode(errors="replace")


posix_only = pytest.mark.skipif(sys.platform == "win32", reason="needs a POSIX pseudo-terminal")


@needs_bash
@posix_only
def test_answer_typed_on_the_terminal_is_accepted(tmp_path) -> None:
    code, output = _run_on_terminal('confirm "test summary"', "no", "yes", tmp_path)
    assert code == 0, output
    assert "CONFIRMED" in output
    assert "test summary" in output  # the question is shown on the terminal


@needs_bash
@posix_only
def test_stdin_is_ignored_even_with_a_terminal(tmp_path) -> None:
    code, output = _run_on_terminal('confirm "test summary"', "yes", "no", tmp_path)
    assert code == 1, output
    assert "CONFIRMED" not in output
    assert "cancelled" in output


@needs_bash
@posix_only
def test_typed_name_must_match_on_the_terminal(tmp_path) -> None:
    call = 'confirm_typed "the resource group name" rg-dferrite'
    ok, output = _run_on_terminal(call, "wrong", "rg-dferrite", tmp_path)
    assert ok == 0 and "CONFIRMED" in output, output
    bad, output = _run_on_terminal(call, "rg-dferrite", "rg-other", tmp_path)
    assert bad == 1 and "cancelled" in output, output
