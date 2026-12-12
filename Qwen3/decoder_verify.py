"""Verify a candidate decoder against saved PyTorch outputs and promote it only if every case passes."""
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

candidate, final = Path(sys.argv[1]), Path(sys.argv[3])
if final.exists():
    raise SystemExit(f"Refusing to overwrite {final}")
data = np.load(sys.argv[2])
options = ort.SessionOptions()
options.log_severity_level = 3
session = ort.InferenceSession(str(candidate), options, providers=["CPUExecutionProvider"])
failures = 0
for key in [k for k in data.files if k.startswith("codes_")]:
    suffix = key[len("codes_"):]
    expected = data[f"wav_{suffix}"]
    actual = session.run(None, {"audio_codes": data[key]})[0]
    same = actual.shape == expected.shape
    error = float(np.max(np.abs(actual - expected))) if same else float("inf")
    ok = same and error < 1e-3
    failures += not ok
    print(f"batch_frames {suffix:>7}: onnx {actual.shape} torch {expected.shape} max error {error:.2e} {'ok' if ok else 'FAIL'}")
del session
if failures:
    raise SystemExit(f"{failures} cases failed; candidate left at {candidate}")
candidate.replace(final)
print(f"verified and wrote {final}")
