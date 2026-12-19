"""Write the CTG features once as CSV, so notebooks can read them without an Excel reader.

Reads CTG.xls with the same `load()` as make_split.py (needs xlrd, which the door-03 env has) and
writes data/ctg/features.csv: row, recording, nsp and the 21 features (AC, FM, UC, DL, DS, DP as
per-second rates). Row numbers match splits/ctg/splits.csv. The file stays in data/, which git ignores.

Usage:
  uv run python splits/ctg/export_features.py
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from make_split import FEATURES, META, XLS, file_sha256, load  # noqa: E402

OUT = HERE.parents[1] / "data" / "ctg" / "features.csv"

if file_sha256(XLS) != json.loads(META.read_text())["xls_sha256"]:
    sys.exit(f"MISMATCH: {XLS.name} is not the file the split was built on.")
raw, X = load()
table = X[FEATURES].copy()
table.insert(0, "nsp", raw["NSP"].astype(int))
table.insert(0, "recording", raw["FileName"].astype(str))
table.insert(0, "row", range(len(table)))
table.to_csv(OUT, index=False)
print(f"wrote {OUT}: {len(table):,} rows, {len(FEATURES)} features, sha256 {file_sha256(OUT)[:12]}")
