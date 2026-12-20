"""Guard the .gitignore: data and weights stay out, source code stays in."""

import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.skipif(
    shutil.which("git") is None or not (REPO_ROOT / ".git").exists(),
    reason="requires a git checkout",
)


def _is_ignored(rel_path: str) -> bool:
    result = subprocess.run(
        ["git", "check-ignore", "--no-index", "-q", rel_path],
        cwd=REPO_ROOT,
        check=False,
    )
    return result.returncode == 0


@pytest.mark.parametrize(
    "path",
    [
        "data/raw/uhcsdb/micrographs.zip",
        "data/processed/uhcsdb/labels.csv",
        "models/best.pt",
        "export/model.onnx",
        "mlruns/0/meta.yaml",
        ".env",
        ".claude/settings.local.json",
    ],
)
def test_artifacts_are_ignored(path: str):
    assert _is_ignored(path)


@pytest.mark.parametrize(
    "path",
    [
        "src/dferrite/data/__init__.py",
        "src/dferrite/data/download.py",
        "configs/data/uhcsdb.yaml",
        ".claude/settings.json",
        ".env.example",
    ],
)
def test_source_files_are_not_ignored(path: str):
    assert not _is_ignored(path)
