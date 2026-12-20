import json
import subprocess
import sys
import tempfile
from pathlib import Path
script = Path(__file__).with_name("pair_wall_lines_prototype.py")
lines = [
    {"handle": "h1", "start_mm": [1000, 0], "end_mm": [0, 0]},
    {"handle": "h2", "start_mm": [200, 240], "end_mm": [800, 240]},
    {"handle": "h3", "start_mm": [200, -240], "end_mm": [800, -240]},
    {"handle": "v1", "start_mm": [2000, 1000], "end_mm": [2000, 0]},
    {"handle": "v2", "start_mm": [2120, 300], "end_mm": [2120, 900]},
    {"handle": "s1", "start_mm": [4000, 0], "end_mm": [4200, 0]},
    {"handle": "s2", "start_mm": [4150, 240], "end_mm": [4350, 240]},
    {"handle": "diag", "start_mm": [5000, 0], "end_mm": [5500, 500]},

]
with tempfile.TemporaryDirectory() as tmp:
    inp = Path(tmp) / "input.json"
    out = Path(tmp) / "output.json"
    inp.write_text(json.dumps({"lines": lines}), encoding="utf-8")
    cmd = [sys.executable, str(script), str(inp), str(out), "--widths", "120", "240"]
    subprocess.run(cmd, check=True)
    result = json.loads(out.read_text(encoding="utf-8"))
    pairs = {frozenset(p["handles"]): p["box_mm"] for p in result["pairs"]}
    assert result["axis_line_count"] == 7
    assert len(pairs) == 3
    assert result["ambiguous_handles"] == {"h1": 2}
    assert pairs[frozenset(("h1", "h2"))] == [200, 0, 800, 240]
    assert pairs[frozenset(("h1", "h3"))] == [200, -240, 800, 0]
    assert pairs[frozenset(("v1", "v2"))] == [2000, 300, 2120, 900]
    before = out.read_bytes()
    assert subprocess.run(cmd, capture_output=True).returncode != 0
    assert out.read_bytes() == before
    print("synthetic pairing and no-overwrite checks passed")
    