"""Diagnostic IFC wall mesh section. Not an official score."""
import json
import sys
from pathlib import Path
import xml.etree.ElementTree as ET
import ifcopenshell
import ifcopenshell.geom
import numpy as np

src = Path(sys.argv[1])
cad = Path(sys.argv[2])
out = Path(sys.argv[3])
z = float(sys.argv[4])
d = json.loads(cad.read_text(encoding="utf-8"))
origin = d["origin_mm"]
model = ifcopenshell.open(str(src))
settings = ifcopenshell.geom.settings()
settings.set(settings.USE_WORLD_COORDS, True)
segments = []
for e in model.by_type("IfcWall"):
    if not e.Representation: continue
    sh = ifcopenshell.geom.create_shape(settings, e)
    v = np.asarray(sh.geometry.verts).reshape(-1, 3) * 1000
    faces = np.asarray(sh.geometry.faces).reshape(-1, 3)
    for face in faces:
        pts = []
        for i, j in ((0, 1), (1, 2), (2, 0)):
            a, b = v[face[i]], v[face[j]]
            if (a[2] <= z < b[2]) or (b[2] <= z < a[2]):
                pts.append((a[:2] + (b[:2] - a[:2]) * ((z - a[2]) / (b[2] - a[2]))).tolist())
        if len(pts) == 2 and np.linalg.norm(np.asarray(pts[0]) - pts[1]) > 0.01: segments.append({"guid": e.GlobalId, "points_mm": pts})
out.write_text(json.dumps({"source_ifc": str(src), "z_mm": z, "segments": segments}, indent=2), encoding="utf-8")
tree = ET.parse(cad.with_suffix(".svg"))
root = tree.getroot()
ns = "{http://www.w3.org/2000/svg}"
group = ET.SubElement(root, ns + "g", stroke="red", fill="none")
group.set("stroke-width", "25")
for item in segments:
    a, b = item["points_mm"]
    ET.SubElement(group, ns + "line", x1=str(a[0] + origin[0]), y1=str(-a[1] - origin[1]), x2=str(b[0] + origin[0]), y2=str(-b[1] - origin[1]))
tree.write(out.with_suffix(".svg"), encoding="unicode")
print("section segments:", len(segments))
