"""Provisional parallel-line wall hypotheses, not wall classification."""
import argparse
import itertools
import json
from collections import Counter
from pathlib import Path
parser = argparse.ArgumentParser()
parser.add_argument("input")
parser.add_argument("output")
parser.add_argument("--widths", nargs="+", type=float, required=True)
parser.add_argument("--axis-tol", type=float, default=1.0)
parser.add_argument("--width-tol", type=float, default=1.0)
parser.add_argument("--min-length", type=float, default=100.0)
parser.add_argument("--min-overlap", type=float, default=100.0)
args = parser.parse_args()
if min(args.widths + [args.axis_tol, args.width_tol, args.min_length, args.min_overlap]) <= 0: parser.error("parameters must be positive")
data = json.loads(Path(args.input).read_text(encoding="utf-8"))
segments = [(k, min(a[k], b[k]), max(a[k], b[k]), (a[1-k]+b[1-k])/2, line["handle"]) for line in data["lines"] for a, b in [(line["start_mm"], line["end_mm"])] for k in (0, 1) if abs(a[1-k]-b[1-k]) < args.axis_tol and abs(a[k]-b[k]) > args.min_length]
candidates = [(a, b) for a, b in itertools.combinations(segments, 2) if a[0] == b[0] and min(a[2], b[2]) - max(a[1], b[1]) >= args.min_overlap and any(abs(abs(a[3]-b[3])-w) < args.width_tol for w in args.widths)]
box = lambda a, b: [max(a[1], b[1]), min(a[3], b[3]), min(a[2], b[2]), max(a[3], b[3])] if a[0] == 0 else [min(a[3], b[3]), max(a[1], b[1]), max(a[3], b[3]), min(a[2], b[2])]
pairs = [{"handles": [a[4], b[4]], "axis": a[0], "thickness_mm": abs(a[3]-b[3]), "box_mm": box(a, b)} for a, b in candidates]
counts = Counter(h for pair in pairs for h in pair["handles"])
result = {"note": "Provisional geometry only; ambiguous handles require review.", "parameters": vars(args), "axis_line_count": len(segments), "ambiguous_handles": {h: n for h, n in counts.items() if n > 1}, "pairs": pairs}
with Path(args.output).open("x", encoding="utf-8") as f: json.dump(result, f, indent=2)
print("axis lines:", len(segments), "pairs:", len(pairs), "ambiguous handles:", len(result["ambiguous_handles"]))
