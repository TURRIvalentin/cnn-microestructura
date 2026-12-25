#!/usr/bin/env bash
# Take the README screenshots of the demo page with Edge headless (no Playwright):
#   docs/figures/demo/demo_cold_start.png  the page while the service wakes up
#   docs/figures/demo/demo_result.png      the page after classifying one micrograph
#
# Needs: Git Bash on Windows with Microsoft Edge, the project's .venv active, the UHCSDB data
# in data/raw/uhcsdb, and the API running locally with the demo enabled, for example:
#   MODEL_DIR=data/models/resnet18_logreg_v1 DEMO_ENABLED=true FORWARDED_HOPS=0 \
#   CORS_ORIGINS=http://localhost:8092 API_KEYS="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')" \
#   python -m uvicorn dferrite.api.app:app --host 127.0.0.1 --port 8088
#
# The sample is chosen by a fixed rule, not for its result: the UHCSDB micrograph with the
# lowest id among those without a sample id (never used for training) whose label is one of
# the five classes. The page is a temporary copy of web/ with one extra script
# (capture.js) that selects that file and submits the form; nothing in web/ changes.
#
# Usage: bash scripts/demo_capture/capture.sh

set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

API="${API:-http://localhost:8088}"
PORT="${PORT:-8092}"
EDGE="${EDGE:-/c/Program Files (x86)/Microsoft/Edge/Application/msedge.exe}"
OUT="docs/figures/demo"

[ -x "$EDGE" ] || { echo "error: Edge not found at $EDGE (set EDGE)" >&2; exit 1; }
curl -sf "$API/health" >/dev/null || { echo "error: the API at $API is not ready (see the header)" >&2; exit 1; }

WORK="$(mktemp -d)"
SERVER_PID=""
cleanup() {
  if [ -n "$SERVER_PID" ]; then
    kill "$SERVER_PID" 2>/dev/null || true
  fi
  rm -rf "$WORK"
}
trap cleanup EXIT
mkdir -p "$WORK/site" "$WORK/profile" "$OUT"
cp -r web/. "$WORK/site/"
cp scripts/demo_capture/capture.js "$WORK/site/"
sed -i 's|  <script src="app.js"></script>|  <script src="app.js"></script>\n  <script src="capture.js"></script>|' \
  "$WORK/site/index.html"
grep -q 'capture.js' "$WORK/site/index.html" || { echo "error: could not inject capture.js" >&2; exit 1; }

# Sample by the fixed rule, converted losslessly to PNG (the page cannot preview TIFF).
read -r NAME MAG < <(python - "$WORK/site/sample.png" <<'EOF'
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from dferrite.data.uhcsdb import connect_read_only, parse_magnification, read_micrographs

micrographs = read_micrographs(connect_read_only(Path("data/raw/uhcsdb/microstructures.sqlite")))
classes = set(pd.read_csv("data/processed/uhcsdb/labels.csv")["label"])
pool = micrographs[micrographs.sample_key.isna() & micrographs.primary_microconstituent.isin(classes)]
row = pool.sort_values("micrograph_id").iloc[0]
image = Image.open(Path("data/raw/uhcsdb/micrographs") / row.path)
image.save(sys.argv[1], optimize=True)
assert np.array_equal(np.asarray(image), np.asarray(Image.open(sys.argv[1])))
magnification = parse_magnification(pd.Series([row.magnification])).iloc[0]
print(Path(row.path).stem + ".png", "" if pd.isna(magnification) else f"{magnification:g}")
EOF
)
echo "Sample: $NAME (magnification ${MAG:-unknown})"

python -m http.server "$PORT" --bind 127.0.0.1 --directory "$WORK/site" >/dev/null 2>&1 &
SERVER_PID=$!
for _ in $(seq 1 20); do curl -sf "http://127.0.0.1:$PORT/" >/dev/null && break; sleep 0.5; done

shoot() {  # shoot <output> <height> <virtual time ms> <url>
  "$EDGE" --headless=new --disable-gpu --hide-scrollbars --no-first-run \
    --no-default-browser-check --user-data-dir="$WORK/profile" --window-size="1100,$2" \
    --virtual-time-budget="$3" --screenshot="$1" "$4" >/dev/null 2>&1
  [ -s "$1" ] || { echo "error: Edge wrote no screenshot to $1" >&2; exit 1; }
}

# Cold start: point the page at a closed port, so it keeps waiting for the service.
printf 'window.DFERRITE_API = "http://127.0.0.1:9";\n' > "$WORK/site/config.js"
shoot "$WORK/cold.png" 2100 6000 "http://localhost:$PORT/"

printf 'window.DFERRITE_API = "%s";\n' "$API" > "$WORK/site/config.js"
shoot "$WORK/result.png" 2900 20000 \
  "http://localhost:$PORT/?capture=result&name=$NAME&magnification=$MAG"

# Trim the empty page bottom; save without metadata.
python - "$WORK" "$OUT" <<'EOF'
import sys

import numpy as np
from PIL import Image

work, out = sys.argv[1], sys.argv[2]
for src, dst in (("cold.png", "demo_cold_start.png"), ("result.png", "demo_result.png")):
    image = Image.open(f"{work}/{src}").convert("RGB")
    pixels = np.asarray(image).astype(int)
    content = np.where((np.abs(pixels - pixels[-1, -1]).sum(axis=2) > 12).any(axis=1))[0]
    bottom = min(pixels.shape[0], int(content.max()) + 40)
    image.crop((0, 0, image.width, bottom)).save(f"{out}/{dst}", optimize=True)
    print(f"wrote {out}/{dst}")
EOF
