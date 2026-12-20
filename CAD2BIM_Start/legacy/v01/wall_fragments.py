"""Provisional wall fragments; not a complete building or a competition submission."""
import argparse
import json
from pathlib import Path
import numpy as np
from ifcopenshell.api import project, root, unit, context, geometry, aggregate, spatial
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("pairs", type=Path)
p.add_argument("cad", type=Path)
p.add_argument("out", type=Path)
p.add_argument("z0", type=float, help="provisional bottom in mm")
p.add_argument("z1", type=float, help="provisional top in mm")
a = p.parse_args()
if a.z1 <= a.z0: raise ValueError("z1 must exceed z0")
if a.out.exists(): raise FileExistsError(a.out)
pairs = json.loads(a.pairs.read_text(encoding="utf-8"))["pairs"]
origin = json.loads(a.cad.read_text(encoding="utf-8"))["origin_mm"]
f = project.create_file(version="IFC4")
def new(c, n): return root.create_entity(f, ifc_class="Ifc" + c, name=n)
pr = new("Project", "CAD2BIM provisional wall fragments")
unit.assign_unit(f, units=[unit.add_si_unit(f, unit_type="LENGTHUNIT", prefix="MILLI")])
ctx = context.add_context(f, context_type="Model")
body = context.add_context(f, context_type="Model", context_identifier="Body", target_view="MODEL_VIEW", parent=ctx)
parent = pr
for typ in ("Site", "Building", "BuildingStorey"):
    obj = new(typ, typ)
    aggregate.assign_object(f, products=[obj], relating_object=parent)
    geometry.edit_object_placement(f, product=obj)
    parent = obj
parent.Elevation = 0
for i, item in enumerate(pairs, 1):
    x0, y0, x1, y1 = item["box_mm"]
    if x1 <= x0 or y1 <= y0: raise ValueError("invalid box")
    wall = new("Wall", f"fragment-{i:03d}-" + "-".join(item["handles"]))
    spatial.assign_container(f, products=[wall], relating_structure=parent)
    rep = geometry.add_wall_representation(f, context=body, length=(x1-x0)/1000, thickness=(y1-y0)/1000, height=(a.z1-a.z0)/1000)
    geometry.assign_representation(f, product=wall, representation=rep)
    mat = np.eye(4)
    mat[:3, 3] = [x0-origin[0], y0-origin[1], a.z0]
    geometry.edit_object_placement(f, product=wall, matrix=mat, is_si=False)
f.write(str(a.out))
print("provisional fragments:", len(pairs), "z range mm:", a.z0, a.z1)
