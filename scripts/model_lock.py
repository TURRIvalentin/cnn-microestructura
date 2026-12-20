"""Write or check ``deploy/model.lock.json``: the SHA-256 and size of every bundle file.

The lock is committed (digests are not secret; the files are never committed). Deployment
passes the digests to the app, which refuses a bundle that does not match, and the
post-deploy smoke test compares ``/health`` with ``files["model.onnx"].sha256``.

Usage:
    python scripts/model_lock.py            # write the lock from data/models/<name>/
    python scripts/model_lock.py --check    # fail if the local bundle differs from the lock
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from dferrite.infer.bundle import BUNDLE_FILES, META_FILE, sha256_file

LOCK = Path("deploy/model.lock.json")


def build_lock(directory: Path) -> dict[str, object]:
    """Lock content for a bundle directory."""
    meta = json.loads((directory / META_FILE).read_text(encoding="utf-8"))
    return {
        "name": meta["name"],
        "version": meta.get("version", meta["name"]),
        "files": {
            name: {
                "sha256": sha256_file(directory / name),
                "size_bytes": (directory / name).stat().st_size,
            }
            for name in BUNDLE_FILES
        },
    }


def main() -> None:
    """Write or check the lock."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="resnet18_logreg_v1")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    lock = build_lock(args.data_root / "models" / args.name)
    text = json.dumps(lock, indent=2) + "\n"
    if args.check:
        if not LOCK.exists() or json.loads(LOCK.read_text(encoding="utf-8")) != lock:
            sys.exit(f"{LOCK} does not match the local bundle")
        print(f"{LOCK} matches the local bundle")
        return
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    LOCK.write_text(text, encoding="utf-8")
    print(f"wrote {LOCK}")


if __name__ == "__main__":
    main()
