"""Tests for dataset download and integrity utilities (no network access)."""

import hashlib
import zipfile
from pathlib import Path

import pytest

from dferrite.data.download import (
    DatasetSpec,
    FileSpec,
    IntegrityError,
    download_file,
    fetch_dataset,
    load_dataset_spec,
    safe_extract_zip,
    sha256sum,
    verify_file,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def test_sha256sum_matches_hashlib(tmp_path: Path):
    f = _write(tmp_path / "a.bin", b"microstructure" * 1000)
    assert sha256sum(f) == hashlib.sha256(b"microstructure" * 1000).hexdigest()


def test_verify_file_rejects_wrong_size(tmp_path: Path):
    f = _write(tmp_path / "a.bin", b"12345")
    with pytest.raises(IntegrityError, match="size"):
        verify_file(f, size_bytes=4, sha256=None)


def test_verify_file_rejects_wrong_checksum(tmp_path: Path):
    f = _write(tmp_path / "a.bin", b"12345")
    with pytest.raises(IntegrityError, match="sha256"):
        verify_file(f, size_bytes=5, sha256="0" * 64)


def test_verify_file_returns_digest(tmp_path: Path):
    f = _write(tmp_path / "a.bin", b"12345")
    assert verify_file(f, size_bytes=5, sha256=None) == hashlib.sha256(b"12345").hexdigest()


def test_download_file_from_file_url(tmp_path: Path):
    src = _write(tmp_path / "src.bin", b"payload")
    dest = tmp_path / "out" / "dest.bin"
    download_file(src.as_uri(), dest)
    assert dest.read_bytes() == b"payload"
    assert not dest.with_name("dest.bin.part").exists()


def test_safe_extract_zip_extracts_regular_members(tmp_path: Path):
    archive = tmp_path / "ok.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("micrographs/m1.tif", b"img1")
        zf.writestr("micrographs/m2.png", b"img2")
    files = safe_extract_zip(archive, tmp_path / "out")
    assert sorted(p.name for p in files) == ["m1.tif", "m2.png"]
    assert (tmp_path / "out" / "micrographs" / "m1.tif").read_bytes() == b"img1"


@pytest.mark.parametrize("member", ["../evil.txt", "a/../../evil.txt"])
def test_safe_extract_zip_rejects_path_traversal(tmp_path: Path, member: str):
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("fine.txt", b"ok")
        zf.writestr(member, b"pwned")
    out = tmp_path / "out"
    with pytest.raises(IntegrityError, match="unsafe member path"):
        safe_extract_zip(archive, out)
    # Validation happens before any write: nothing is extracted.
    assert not (tmp_path / "evil.txt").exists()
    assert not out.exists() or not any(out.iterdir())


def test_fetch_dataset_end_to_end_with_local_files(tmp_path: Path):
    payload = _write(tmp_path / "remote" / "meta.sqlite", b"sqlite-bytes")
    archive = tmp_path / "remote" / "imgs.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("micrographs/m1.png", b"img")
    meta_sha = hashlib.sha256(b"sqlite-bytes").hexdigest()
    spec = DatasetSpec(
        name="toy",
        raw_dir="raw/toy",
        files=(
            FileSpec("meta.sqlite", payload.as_uri(), 12, meta_sha),
            FileSpec("imgs.zip", archive.as_uri(), archive.stat().st_size, None, extract=True),
        ),
    )
    digests = fetch_dataset(spec, tmp_path / "data")
    assert set(digests) == {"meta.sqlite", "imgs.zip"}
    assert (tmp_path / "data" / "raw" / "toy" / "micrographs" / "m1.png").exists()


def test_uhcsdb_config_parses():
    spec = load_dataset_spec(REPO_ROOT / "configs" / "data" / "uhcsdb.yaml")
    assert spec.name == "uhcsdb"
    assert {f.filename for f in spec.files} == {"microstructures.sqlite", "micrographs.zip"}
    assert all(f.size_bytes for f in spec.files)
