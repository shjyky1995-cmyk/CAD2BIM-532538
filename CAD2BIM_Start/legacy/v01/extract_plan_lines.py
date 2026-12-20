"""Extract only top-level modelspace LINEs inside an explicit ROI; not wall classification."""
import argparse
import json
import math
from pathlib import Path
import ezdxf
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("input")
parser.add_argument("output")
parser.add_argument("--layer", required=True)
parser.add_argument("--bbox", nargs=4, type=float, required=True, metavar=("XMIN", "YMIN", "XMAX", "YMAX"))
args = parser.parse_args()
xmin, ymin, xmax, ymax = args.bbox
if not all(math.isfinite(x) for x in args.bbox) or xmin >= xmax or ymin >= ymax: parser.error("invalid bbox")
doc = ezdxf.readfile(args.input)
if doc.header.get("$INSUNITS", 0) != 4: parser.error("DXF must declare millimetres (INSUNITS=4); no scaling applied")
def inside(p): return xmin <= p.x <= xmax and ymin <= p.y <= ymax
lines = [{"handle": e.dxf.handle, "start_mm": list(e.dxf.start), "end_mm": list(e.dxf.end)} for e in doc.modelspace().query("LINE") if e.dxf.layer == args.layer and inside(e.dxf.start) and inside(e.dxf.end)]
result = {"note": "Top-level modelspace LINE entities only; both endpoints inside inclusive ROI. Not wall classification.", "source": args.input, "layer": args.layer, "bbox_mm": args.bbox, "lines": lines}
with Path(args.output).open("x", encoding="utf-8") as f: json.dump(result, f, indent=2, ensure_ascii=False)
print("extracted lines:", len(lines), "output:", args.output)
