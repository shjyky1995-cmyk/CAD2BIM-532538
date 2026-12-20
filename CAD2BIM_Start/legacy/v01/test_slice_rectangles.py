# Diagnostic only: test IFC mesh slices against known rectangle boundaries.
import json
import sys
from collections import defaultdict
from pathlib import Path
import ifcopenshell
p = Path(sys.argv[1])
pairs = json.loads((p / "wall_pairs_001.json").read_text(encoding="utf-8"))["pairs"]
origin = json.loads((p / "arch_wall_candidates.json").read_text(encoding="utf-8"))["origin_mm"]
section = json.loads((p / "candidate_section_check_z1000.json").read_text(encoding="utf-8"))["segments"]
model = ifcopenshell.open(str(p / "wall_fragments_provisional_z0_3900.ifc"))
walls = {e.GlobalId: int(e.Name.split("-")[1]) - 1 for e in model.by_type("IfcWall")}
groups = defaultdict(list)
for segment in section:
    groups[segment["guid"]].append(segment["points_mm"])
assert set(groups) == set(walls), "missing or unexpected wall slices"
assert sorted(walls.values()) == list(range(len(pairs))), "fragment indices do not match pairs"
eps = 0.01
for guid, index in walls.items():
    x0, y0, x1, y1 = pairs[index]["box_mm"]
    x0, x1 = x0 - origin[0], x1 - origin[0]
    y0, y1 = y0 - origin[1], y1 - origin[1]
    edges = [(0, x0, y0, y1), (0, x1, y0, y1), (1, y0, x0, x1), (1, y1, x0, x1)]
    bins = [[] for _ in edges]
    for a, b in groups[guid]:
        matches = [k for k, (axis, fixed, lo, hi) in enumerate(edges) if abs(a[axis] - fixed) < eps and abs(b[axis] - fixed) < eps]
        assert len(matches) == 1, (guid, a, b, matches)
        k = matches[0]
        axis, fixed, lo, hi = edges[k]
        interval = sorted((a[1 - axis], b[1 - axis]))
        assert lo - eps <= interval[0] <= interval[1] <= hi + eps, (guid, interval)
        bins[k].append(interval)
    for edge, intervals in zip(edges, bins):
        assert intervals, (guid, edge)
        intervals.sort()
        cursor = edge[2]
        for start, end in intervals:
            assert abs(start - cursor) < eps, (guid, edge, intervals)
            cursor = end
        assert abs(cursor - edge[3]) < eps, (guid, edge, intervals)
print(f"Validated {len(walls)} rectangle perimeters at z=1000 mm, tolerance {eps} mm; diagnostic only.")
