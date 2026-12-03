"""Copy a validated calibration from staging to <SSD>/calibration/<version>/.

    python -m pipeline.publish 2026.12.0
Refuses anything that fails pipeline.validate (contract + re-scoring).
"""
import json
import shutil
import sys

from .paths import CALIBRATION, PUBLISHED
from .validate import rescore, validate

version = sys.argv[1]
src, dst = CALIBRATION / version, PUBLISHED / version
validate(json.loads((src / "calibration.json").read_text()), src)
err = rescore(src / "calibration.json", 2000)
if err > 1e-6:
    sys.exit(f"rescore mismatch {err}")
dst.mkdir(parents=True, exist_ok=True)
for f in ("classical_tfidf.joblib", "calibration.json"):  # json last: it makes it visible
    shutil.copy2(src / f, dst / f)
print(f"published {dst} (rescore max |dp| {err:.1e})")
