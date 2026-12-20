"""Tests for the UHCSDB manifest builder, using a small synthetic database."""

import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd
import pytest

from dferrite.data.manifest import validate_manifest
from dferrite.data.uhcsdb import (
    build_manifest,
    connect_read_only,
    parse_magnification,
    pixel_size_um,
    read_micrographs,
)

# micrograph_id, path, micron_bar, units, bar_px, magnification, detector, sample_key, label
ROWS = [
    (1, "m1.tif", 10.0, "um", 100, "1910X", "SE", 1, "spheroidite"),
    (2, "m2.tif", 10.0, "um", 100, None, "SE", 1, "spheroidite"),  # magnification imputed
    (3, "m3.tif", 1000.0, "nm", 100, "19100x", "BSE", 2, "network"),  # nm units
    (4, "m4.tif", 10.0, "um", 100, "1910x", None, None, "network"),  # no sample -> excluded
    (5, "m5.tif", 10.0, "um", 100, "1910X", "SE", 3, "martensite"),  # class excluded
]


@pytest.fixture
def db(tmp_path: Path) -> Path:
    path = tmp_path / "microstructures.sqlite"
    with closing(sqlite3.connect(path)) as conn:
        conn.executescript(
            """
            CREATE TABLE user (user_id INTEGER PRIMARY KEY, email TEXT);
            INSERT INTO user VALUES (1, 'secret@example.com');
            CREATE TABLE sample (sample_id INTEGER PRIMARY KEY, label TEXT);
            CREATE TABLE micrograph (
                micrograph_id INTEGER PRIMARY KEY, path TEXT, micron_bar REAL,
                micron_bar_units TEXT, micron_bar_px INTEGER, magnification TEXT,
                detector TEXT, sample_key INTEGER, contributor_key INTEGER,
                primary_microconstituent TEXT);
            """
        )
        conn.executemany(
            "INSERT INTO micrograph VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?)",
            ROWS,
        )
        conn.commit()
    return path


def test_connection_is_read_only(db: Path):
    with closing(connect_read_only(db)) as conn, pytest.raises(sqlite3.OperationalError):
        conn.execute("DELETE FROM micrograph")


def test_personal_data_table_cannot_be_read(db: Path):
    with closing(connect_read_only(db)) as conn:
        for query in ["SELECT * FROM user", "SELECT email FROM user", "SELECT COUNT(*) FROM user"]:
            with pytest.raises(sqlite3.DatabaseError, match="not authorized|prohibited"):
                conn.execute(query).fetchall()
        joined = (
            "SELECT m.path, u.email FROM micrograph m JOIN user u ON m.contributor_key = u.user_id"
        )
        with pytest.raises(sqlite3.DatabaseError):
            conn.execute(joined).fetchall()


def test_read_micrographs_has_no_contributor_fields(db: Path):
    with closing(connect_read_only(db)) as conn:
        df = read_micrographs(conn)
    assert "contributor_key" not in df.columns
    assert len(df) == len(ROWS)


def test_parse_magnification_handles_case_and_missing():
    parsed = parse_magnification(pd.Series(["1964X", "98x", " 49x ", None, "abc"]))
    assert parsed.tolist()[:3] == [1964, 98, 49]
    assert parsed[3:].isna().all()


def test_pixel_size_converts_nm():
    df = pd.DataFrame(
        {
            "micron_bar": [10.0, 1000.0],
            "micron_bar_units": ["um", "nm"],
            "micron_bar_px": [100, 100],
        }
    )
    assert pixel_size_um(df).tolist() == pytest.approx([0.1, 0.01])


def test_build_manifest_filters_imputes_and_reports(db: Path):
    with closing(connect_read_only(db)) as conn:
        result = build_manifest(read_micrographs(conn), classes=("spheroidite", "network"))
    m = result.manifest

    assert m["filename"].tolist() == [
        "micrographs/m1.tif",
        "micrographs/m2.tif",
        "micrographs/m3.tif",
    ]
    assert m["sample_id"].tolist() == ["uhcsdb-1", "uhcsdb-1", "uhcsdb-2"]
    assert result.calibration == pytest.approx(191.0)
    assert result.n_magnification_imputed == 1
    assert m.loc[1, "magnification"] == 1910  # 191 / 0.1 um/px
    assert m.loc[2, "um_per_px"] == pytest.approx(0.01)

    ex = result.exclusions
    assert ex.loc["network", "no_sample_id"] == 1
    assert ex.loc["martensite", "excluded_class"] == 1
    assert (ex["total"] == ex["no_sample_id"] + ex["excluded_class"] + ex["kept"]).all()
    assert validate_manifest(m, classes=("spheroidite", "network")).ok
