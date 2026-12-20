# Data card — UHCSDB

## Source

| | |
|---|---|
| Dataset | *Ultrahigh Carbon Steel Micrographs* (UHCSDB) |
| Authors | M.D. Hecht, B.L. DeCost, T. Francis, E.A. Holm, Y.N. Picard, B.A. Webler (Carnegie Mellon University) |
| Original record | NIST Materials Data Repository, handle [11256/940](http://hdl.handle.net/11256/940) (accessioned 2017-04-17) |
| License | [Creative Commons Attribution 3.0 United States (CC BY 3.0 US)](http://creativecommons.org/licenses/by/3.0/us/) |
| Content | 961 SEM micrographs of one ultrahigh carbon steel under systematically varied heat treatments, plus a SQLite metadata database |

### Required citation

> B.L. DeCost, M.D. Hecht, T. Francis, Y.N. Picard, B.A. Webler & E.A. Holm,
> *UHCSDB (UltraHigh Carbon Steel micrograph DataBase): tools for exploring large heterogeneous
> microstructure datasets*. Integrating Materials and Manufacturing Innovation, 6(2):197–205, 2017.
> doi: [10.1007/s40192-017-0097-0](https://doi.org/10.1007/s40192-017-0097-0)

The license (`dc.rights = Attribution 3.0 United States`, `dc.rights.uri =
http://creativecommons.org/licenses/by/3.0/us/`) was read from the archived NIST item page and its
`license_rdf` bitstream (permits reproduction, distribution and derivative works; requires
attribution and notice). The sibling record 11256/964 (*Microconstituent Annotations*, CC BY-SA 3.0)
is a different dataset and is **not** used.

## Provenance: why the Internet Archive

As of 2026-12-20 the original NIST DSpace repository is offline: the item handle returns HTTP 404
and `materialsdata.nist.gov` now serves a different system (MDCS). The CMU explorer
(`uhcsdb.materials.cmu.edu`) is unreachable. The files are therefore downloaded from
Internet Archive snapshots of the **original NIST bitstreams** (captured 2020-12-06), which CC BY
allows. Only the two files the pipeline needs are fetched; the precomputed representations (1 GB)
and figures (466 MB) are not.

## Integrity

**NIST never published official checksums for this record.** The integrity evidence is:

1. **Size**: each downloaded file matches, to the byte, the size listed on the archived NIST item
   page (`micrographs.zip` = 257.2 MB, `microstructures.sqlite` = 116 KB).
2. **Zip CRC**: every member of `micrographs.zip` passes its CRC-32 check.
3. **Content**: the database has the expected tables and 961 micrographs, as reported in the papers.
4. **SHA-256 of our download**: the digests below were **computed from the files we downloaded**,
   not provided by NIST. They are pinned in `configs/data/uhcsdb.yaml` so that any later download
   is verified to be byte-identical to the one used in this project.

| File | Size (bytes) | SHA-256 (of our download) |
|---|---|---|
| `microstructures.sqlite` | 118 784 | `665fbcabc89fcb5ece4adfe75f1236bac3f42d8a86ac0264dd10545efad71d44` |
| `micrographs.zip` | 269 726 289 | `18bd7f00836a8a927a5d604f35072e3eb71284031b588b749da135e05d05956b` |

## Personal data

The database's `user` table contains contributor names and email addresses. The pipeline opens the
database read-only and never queries, prints or exports that table; contributor fields are excluded
from every derived file.

## Known properties and pitfalls (from `scripts/inspect_uhcsdb.py`)

- **Images**: 961 files (915 TIFF grayscale `L`, 46 PNG palette `P`), all 645×522 px; every DB path
  maps to a file.
- **SEM data bar**: rows 484–521 (38 px) are the microscope's data bar. Besides the scale bar it
  prints the magnification, detector and, in many images, the **sample/heat-treatment name**.
  It must be cropped before any modelling (usable area: 645×484), otherwise a model can read
  the answer.
- **Labels**: all 961 micrographs have `primary_microconstituent` (7 classes); labels are per image,
  and 39 of the 43 referenced samples contain images of more than one class.
- **Missing sample**: 158 micrographs (16 %) have no `sample_key`; they cannot be assigned to a group
  for leakage-free splitting without an explicit decision (see Phase 1 discussion).
- **Magnification**: stored as free text (`1964X`, `1964x`, ...), 113 missing. The scale bar
  (`micron_bar / micron_bar_px`, no missing values) is consistent with it
  (magnification × µm/px ≈ 191 for 840 of 848 images), so pixel size is the reliable scale field.
- **Confounding**: class and magnification are strongly associated (Cramér's V ≈ 0.60 on known
  values): 87 % of `network` images are below 200x and 96 % of images below 200x are `network`.
  Detector association is weaker (V ≈ 0.26). Both are checked again in the interpretability phase.

## Reproduce

```bash
python scripts/download_data.py --config configs/data/uhcsdb.yaml   # -> data/raw/uhcsdb/
python scripts/inspect_uhcsdb.py --raw-dir data/raw/uhcsdb          # read-only report
```

## Manifest contract

*To be completed in Phase 1 (manifest and validation steps).*
