"""Exploratory 2D section distance only; not official F1 or a 3D validation."""
import json
import math
import sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
p = Path(sys.argv[1])
ref = json.loads((p / "reference_wall_section_z1000.json").read_text(encoding="utf-8"))
pairs = json.loads((p / "wall_pairs_001.json").read_text(encoding="utf-8"))["pairs"]
origin = np.array(json.loads((p / "arch_wall_candidates.json").read_text(encoding="utf-8"))["origin_mm"])
ref_segments = [np.array(s["points_mm"], dtype=float) for s in ref["segments"]]
edges = []
for item in pairs:
    x0, y0, x1, y1 = np.array(item["box_mm"]) - np.tile(origin, 2)
    corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    edges.extend(np.stack([corners, np.roll(corners, -1, axis=0)], axis=1))
def sample(segments, step):
    pts, weights = [], []
    for seg in segments:
        a, b = np.asarray(seg, dtype=float)
        length = np.linalg.norm(b - a)
        if length <= 1e-9:
            continue
        n = max(1, math.ceil(length / step))
        t = (np.arange(n) + 0.5) / n
        pts.append(a + (b - a) * t[:, None])
        weights.append(np.full(n, length / n))
    if not pts:
        raise ValueError("no nondegenerate segments")
    return np.concatenate(pts), np.concatenate(weights)
a, aw = sample(edges, 20.0)
b, bw = sample(ref_segments, 20.0)
da = cKDTree(b).query(a)[0]
db = cKDTree(a).query(b)[0]
result = {"scope": "2D boundary samples, z=1000 mm; not official F1", "step_mm": 20, "candidate_samples": len(a), "reference_samples": len(b)}
result["limitations"] = "Rectangle internal edges and duplicate reference segments are counted; registration and section routine are not independently verified."
result["fractions_within_mm"] = {str(t): {"candidate_to_reference": float(np.average(da <= t, weights=aw)), "reference_to_candidate": float(np.average(db <= t, weights=bw))} for t in (50, 100, 200)}
out = p / "section_distance_diagnostic_z1000.json"
if out.exists(): raise FileExistsError(out)
out.write_text(json.dumps(result, indent=2), encoding="utf-8")
print(json.dumps(result, indent=2))
