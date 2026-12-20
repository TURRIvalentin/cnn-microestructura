"""Download dataset files declared in a YAML config and verify their integrity.

The config lists, per file, its URL, expected size and (optionally) a pinned
SHA-256. Archives are treated as untrusted input: they are integrity-tested and
extracted with path-traversal protection.
"""

from __future__ import annotations

import hashlib
import shutil
import sys
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

USER_AGENT = "dferrite-downloader/0.1"
CHUNK_SIZE = 1 << 20  # 1 MiB


class IntegrityError(RuntimeError):
    """Raised when a downloaded file or archive fails an integrity check."""


@dataclass(frozen=True)
class FileSpec:
    """One downloadable file of a dataset.

    Attributes:
        filename: Name the file is saved under, inside the dataset raw directory.
        url: Source URL.
        size_bytes: Expected size in bytes, or None to skip the size check.
        sha256: Pinned SHA-256 hex digest, or None if not pinned yet.
        extract: Whether the file is a zip archive to extract after download.
    """

    filename: str
    url: str
    size_bytes: int | None = None
    sha256: str | None = None
    extract: bool = False


@dataclass(frozen=True)
class DatasetSpec:
    """Download specification of a dataset, as declared in its YAML config."""

    name: str
    raw_dir: str
    files: tuple[FileSpec, ...]


def load_dataset_spec(config_path: Path) -> DatasetSpec:
    """Parse a dataset YAML config into a :class:`DatasetSpec`.

    Args:
        config_path: Path to the YAML config.

    Returns:
        The parsed specification.
    """
    raw: dict[str, Any] = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    files = tuple(FileSpec(**entry) for entry in raw["files"])
    return DatasetSpec(name=raw["name"], raw_dir=raw["raw_dir"], files=files)


def sha256sum(path: Path) -> str:
    """Return the SHA-256 hex digest of a file, read in chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_file(path: Path, size_bytes: int | None, sha256: str | None) -> str:
    """Check a file against its expected size and pinned checksum.

    Args:
        path: File to verify.
        size_bytes: Expected size, or None to skip.
        sha256: Expected SHA-256, or None to skip.

    Returns:
        The file's actual SHA-256 (useful to pin it the first time).

    Raises:
        IntegrityError: If the size or the checksum does not match.
    """
    actual_size = path.stat().st_size
    if size_bytes is not None and actual_size != size_bytes:
        raise IntegrityError(f"{path.name}: size {actual_size} B, expected {size_bytes} B")
    actual_sha = sha256sum(path)
    if sha256 is not None and actual_sha != sha256.lower():
        raise IntegrityError(f"{path.name}: sha256 {actual_sha}, expected {sha256}")
    return actual_sha


def download_file(url: str, dest: Path, *, timeout: float = 120.0) -> None:
    """Stream ``url`` to ``dest`` atomically (via a ``.part`` file).

    Args:
        url: Source URL (``https://`` or ``file://``).
        dest: Destination path; parent directories are created.
        timeout: Socket timeout in seconds.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_name(dest.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response, partial.open("wb") as out:
        total = int(response.headers.get("Content-Length") or 0)
        done = 0
        for chunk in iter(lambda: response.read(CHUNK_SIZE), b""):
            out.write(chunk)
            done += len(chunk)
            if total and sys.stderr.isatty():
                sys.stderr.write(f"\r  {dest.name}: {done / total:6.1%} of {total / 2**20:.1f} MiB")
        if total and sys.stderr.isatty():
            sys.stderr.write("\n")
    partial.replace(dest)


def safe_extract_zip(archive: Path, dest: Path) -> list[Path]:
    """Integrity-test a zip archive and extract it without path traversal.

    Args:
        archive: Zip file to extract.
        dest: Directory to extract into.

    Returns:
        Paths of the extracted regular files.

    Raises:
        IntegrityError: If a member fails its CRC check or would be written
            outside ``dest`` (absolute path, ``..`` component, drive letter).
    """
    dest = dest.resolve()
    extracted: list[Path] = []
    with zipfile.ZipFile(archive) as zf:
        bad_member = zf.testzip()
        if bad_member is not None:
            raise IntegrityError(f"{archive.name}: CRC check failed for {bad_member!r}")
        for member in zf.infolist():
            target = (dest / member.filename).resolve()
            if not target.is_relative_to(dest):
                raise IntegrityError(f"{archive.name}: unsafe member path {member.filename!r}")
        for member in zf.infolist():
            target = (dest / member.filename).resolve()
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member) as src, target.open("wb") as out:
                shutil.copyfileobj(src, out)
            extracted.append(target)
    return extracted


def fetch_dataset(spec: DatasetSpec, data_root: Path, *, force: bool = False) -> dict[str, str]:
    """Download, verify and (where declared) extract every file of a dataset.

    Existing files are re-verified instead of re-downloaded unless ``force``.

    Args:
        spec: Dataset specification.
        data_root: Root data directory (``raw_dir`` is resolved under it).
        force: Re-download files even if present.

    Returns:
        Mapping filename -> SHA-256 of the verified file.
    """
    raw_dir = data_root / spec.raw_dir
    digests: dict[str, str] = {}
    for file in spec.files:
        path = raw_dir / file.filename
        if force or not path.exists():
            print(f"downloading {file.filename}")
            download_file(file.url, path)
        digests[file.filename] = verify_file(path, file.size_bytes, file.sha256)
        print(f"verified    {file.filename} sha256={digests[file.filename]}")
        if file.extract:
            members = safe_extract_zip(path, raw_dir)
            print(f"extracted   {file.filename}: {len(members)} files")
    return digests
