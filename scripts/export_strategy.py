"""Export the solved 1-die equilibrium to a compact JSON for the browser demo (docs/)."""
import json
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[1]
z = np.load(root / "results" / "cfr_strategy.npz")
out = {}
for k in z.files:
    S = z[k]
    rows = []
    for r in range(S.shape[0]):
        p = np.where(S[r] < 1e-3, 0.0, S[r])
        p = p / p.sum()
        rows.append({str(a): round(float(v), 4) for a, v in enumerate(p) if v > 0})
    out[k] = rows
(root / "docs" / "strategy.js").write_text("window.EQ_STRATEGY=" + json.dumps(out, separators=(",", ":")) + ";\n")
