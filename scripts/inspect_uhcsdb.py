"""Inspect the raw UHCSDB metadata and images before building the manifest.

The SQLite database is opened strictly read-only. The ``user`` table holds
contributor personal data (names, emails): it is never queried, printed or
exported; only its existence is acknowledged.

Usage:
    python scripts/inspect_uhcsdb.py --raw-dir data/raw/uhcsdb
"""

from __future__ import annotations

import argparse
import sqlite3
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

EXCLUDED_TABLES = {"user"}  # personal data: never read


def connect_read_only(db_path: Path) -> sqlite3.Connection:
    """Open a SQLite database in read-only mode (URI ``mode=ro`` + ``query_only``)."""
    conn = sqlite3.connect(f"file:{db_path.resolve().as_posix()}?mode=ro", uri=True)
    conn.execute("PRAGMA query_only = ON")
    return conn


def describe_tables(conn: sqlite3.Connection) -> None:
    """Print table names, columns and row counts, skipping excluded tables."""
    names = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")]
    print("== tables")
    for name in sorted(names):
        if name in EXCLUDED_TABLES:
            print(f"  {name}: (excluded: personal data, not inspected)")
            continue
        cols = [r[1] for r in conn.execute(f"PRAGMA table_info('{name}')")]
        (count,) = conn.execute(f"SELECT COUNT(*) FROM '{name}'").fetchone()
        print(f"  {name}: {count} rows | columns: {', '.join(cols)}")


def cramers_v(table: pd.DataFrame) -> float:
    """Bias-uncorrected Cramér's V of a contingency table (0 = independent, 1 = determined)."""
    observed = table.to_numpy(dtype=float)
    n = observed.sum()
    expected = observed.sum(1, keepdims=True) * observed.sum(0, keepdims=True) / n
    chi2 = ((observed - expected) ** 2 / np.where(expected == 0, 1, expected)).sum()
    k = min(observed.shape) - 1
    return float(np.sqrt(chi2 / (n * k))) if k > 0 else float("nan")


def main() -> None:
    """Run the inspection and print a plain-text report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/uhcsdb"))
    args = parser.parse_args()
    pd.set_option("display.width", 200, "display.max_columns", 50, "display.max_rows", 200)

    conn = connect_read_only(args.raw_dir / "microstructures.sqlite")
    describe_tables(conn)

    # Explicit column list: no contributor fields, no join with the user table.
    micro = pd.read_sql_query(
        "SELECT micrograph_id, path, micron_bar, micron_bar_units, micron_bar_px, "
        "magnification, detector, sample_key, primary_microconstituent FROM micrograph",
        conn,
    )
    samples = pd.read_sql_query("SELECT * FROM sample", conn)
    conn.close()

    label = micro["primary_microconstituent"].replace("", pd.NA)
    micro = micro.assign(label=label)
    labeled = micro[micro["label"].notna()]
    print(f"\n== micrographs: {len(micro)} total, {len(labeled)} labeled")
    print("\nnulls per column (all micrographs):")
    print(micro.isna().sum().to_string())

    print("\n== per class (labeled only)")
    per_class = labeled.groupby("label").agg(
        n_images=("micrograph_id", "size"),
        n_samples=("sample_key", "nunique"),
        n_no_sample=("sample_key", lambda s: int(s.isna().sum())),
        max_images_one_sample=(
            "sample_key",
            lambda s: int(s.value_counts().max()) if s.notna().any() else 0,
        ),
    )
    print(per_class.sort_values("n_images", ascending=False).to_string())

    shared = labeled.dropna(subset=["sample_key"]).groupby("sample_key")["label"].nunique()
    print(f"\nsamples with >1 class among their images: {(shared > 1).sum()} of {len(shared)}")

    raw_mag = labeled["magnification"].astype("string")
    print(
        "\nraw magnification formats:",
        raw_mag.str.replace(r"\d", "#", regex=True).value_counts(dropna=False).to_dict(),
    )
    mag = pd.to_numeric(raw_mag.str.strip().str.rstrip("xX"), errors="coerce")
    mag_bin = pd.cut(
        mag,
        bins=[0, 200, 1000, 3000, 10000, np.inf],
        labels=["<200x", "200-1000x", "1000-3000x", "3000-10000x", ">10000x"],
    )
    labeled = labeled.assign(
        mag_x=mag,
        mag_bin=mag_bin.astype("string").fillna("NA"),
        detector=labeled["detector"].fillna("NA"),
    )
    print(f"distinct normalized magnifications: {labeled['mag_x'].nunique()}")

    for col in ["mag_bin", "detector"]:
        table = pd.crosstab(labeled["label"], labeled[col])
        known = table.drop(columns="NA", errors="ignore")
        print(
            f"\n== class x {col}  (Cramér's V = {cramers_v(table):.2f} with NA, "
            f"{cramers_v(known):.2f} without NA)"
        )
        print(table.to_string())
        print("row-normalized (%):")
        print((table.div(table.sum(1), axis=0) * 100).round(0).astype(int).to_string())

    no_sample = labeled["sample_key"].isna()
    print("\n== micrographs without sample_key, by magnification bin:")
    print(
        pd.crosstab(labeled.loc[no_sample, "label"], labeled.loc[no_sample, "mag_bin"]).to_string()
    )

    print("\n== sample table")
    print(samples.head(10).to_string())
    cool_counts = samples["cool_method"].value_counts(dropna=False).to_dict()
    print(f"... {len(samples)} samples; cool_method counts: {cool_counts}")

    # Image files: map DB paths to extracted files and read headers only.
    files = {
        p.name: p
        for p in args.raw_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"}
    }
    print(f"\n== image files on disk: {len(files)}")
    print("extensions:", dict(Counter(Path(n).suffix.lower() for n in files)))
    db_names = micro["path"].map(lambda p: Path(str(p)).name)
    print(f"DB paths found on disk: {db_names.isin(files).sum()} / {len(micro)}")
    print("example DB paths:", micro["path"].head(3).tolist())
    print("example files:", sorted(files)[:3])

    sizes, modes = Counter(), Counter()
    for name in db_names[db_names.isin(files)]:
        with Image.open(files[name]) as im:
            sizes[im.size] += 1
            modes[im.mode] += 1
    print("image sizes (w, h):", sizes.most_common(8))
    print("image modes:", dict(modes))


if __name__ == "__main__":
    main()
