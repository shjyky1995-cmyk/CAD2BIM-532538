"""Synthetic checks for extract_plan_lines.py; not wall classification tests."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path
import ezdxf
tmp = tempfile.TemporaryDirectory()
root = Path(tmp.name)
doc = ezdxf.new()
doc.header["$INSUNITS"] = 4
m = doc.modelspace()
inside = m.add_line((1, 1), (9, 9), dxfattribs={"layer": "WALL"})
boundary = m.add_line((0, 0), (10, 10), dxfattribs={"layer": "WALL"})
m.add_line((-1, 5), (5, 5), dxfattribs={"layer": "WALL"})
m.add_line((-1, 6), (11, 6), dxfattribs={"layer": "WALL"})
m.add_line((1, 2), (3, 4), dxfattribs={"layer": "OTHER"})
block = doc.blocks.new("B")
block.add_line((2, 2), (8, 8), dxfattribs={"layer": "WALL"})
m.add_blockref("B", (0, 0))
source = root / "fixture.dxf"
out = root / "out.json"
doc.saveas(source)
cmd = [sys.executable, str(Path(__file__).with_name("extract_plan_lines.py")), str(source), str(out), "--layer", "WALL", "--bbox", "0", "0", "10", "10"]
subprocess.run(cmd, check=True)
result = json.loads(out.read_text(encoding="utf-8"))
assert len(result["lines"]) == 2
assert {x["handle"] for x in result["lines"]} == {inside.dxf.handle, boundary.dxf.handle}
assert result["bbox_mm"] == [0, 0, 10, 10] and result["layer"] == "WALL"
before = out.read_bytes()
again = subprocess.run(cmd, capture_output=True)
assert again.returncode != 0 and out.read_bytes() == before
bad_box = cmd.copy()
bad_box[3] = str(root / "bad_box.json")
bad_box[-4:] = ["10", "0", "0", "10"]
bad = subprocess.run(bad_box, capture_output=True)
assert bad.returncode != 0 and not (root / "bad_box.json").exists()
print("synthetic extraction checks passed")
