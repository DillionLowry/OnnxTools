"""Verify a candidate encoder against PyTorch codes and promote it only if every code matches."""
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

candidate, final = Path(sys.argv[1]), Path(sys.argv[3])
if final.exists():
    raise SystemExit(f"Refusing to overwrite {final}")
data = np.load(sys.argv[2])
wav = data["wav"]
options = ort.SessionOptions()
options.log_severity_level = 3
session = ort.InferenceSession(str(candidate), options, providers=["CPUExecutionProvider"])
failures = 0
for key in sorted((k for k in data.files if k.startswith("codes_")), key=lambda k: int(k[6:])):
    length = int(key[6:])
    expected = data[key].astype(np.int64)
    actual = session.run(None, {"audio": wav[:length][None, None]})[0][0].astype(np.int64)
    ok = np.array_equal(actual, expected)
    match = float(np.mean(actual == expected) * 100) if actual.shape == expected.shape else 0.0
    failures += not ok
    print(f"samples {length:6d}: onnx {actual.shape} torch {expected.shape} codes matching {match:6.2f}% {'ok' if ok else 'FAIL'}")
del session
if failures:
    raise SystemExit(f"{failures} cases failed; candidate left at {candidate}")
candidate.replace(final)
print(f"verified and wrote {final}")
