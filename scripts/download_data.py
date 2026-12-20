"""Download a dataset declared in a YAML config into the (git-ignored) data directory.

Usage:
    python scripts/download_data.py --config configs/data/uhcsdb.yaml

Files whose SHA-256 is not pinned in the config are reported so it can be pinned.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from dferrite.data.download import fetch_dataset, load_dataset_spec


def main() -> None:
    """Parse arguments and fetch the dataset."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/data/uhcsdb.yaml"))
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--force", action="store_true", help="re-download existing files")
    args = parser.parse_args()

    spec = load_dataset_spec(args.config)
    digests = fetch_dataset(spec, args.data_root, force=args.force)

    unpinned = [f.filename for f in spec.files if f.sha256 is None]
    if unpinned:
        print("\nSHA-256 not pinned in config for:")
        for name in unpinned:
            print(f"  {name}: {digests[name]}")


if __name__ == "__main__":
    main()
