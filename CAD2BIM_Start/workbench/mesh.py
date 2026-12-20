"""Read-only preview. IFC geometry is converted from SI metres to world millimetres."""
import gzip
import hashlib
import json
import threading
import os
import sys
import subprocess
from pathlib import Path

import ifcopenshell.geom
import ifcopenshell.util.unit
import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cad2bim.evaluator import _build_parent_map, _classify_element, _has_body_representation

lock = threading.Lock()


def build(path):
    model = ifcopenshell.open(str(path))
    parents = _build_parent_map(model)
    unit = ifcopenshell.util.unit.calculate_unit_scale(model) * 1000
    storeys = {s.id(): (s.Name or f"#{s.id()}", round((s.Elevation or 0)*unit, 2))
               for s in model.by_type("IfcBuildingStorey")}
    containers = {e.id(): r.RelatingStructure for r in model.by_type("IfcRelContainedInSpatialStructure")
                  for e in r.RelatedElements}

    def floor(e):
        seen = set()
        while e and e.id() not in seen:
            seen.add(e.id())
            if e.id() in storeys:
                return storeys[e.id()]
            e = containers.get(e.id()) or parents.get(e.id())
        return ("未归层", None)

    targets = {}
    for e in model.by_type("IfcElement"):
        cat = _classify_element(e, parents)
        if cat and _has_body_representation(e):
            targets[e.id()] = (e, cat)
    if not targets:
        raise ValueError("没有可显示的八类 Body")
    cfg = ifcopenshell.geom.settings()
    cfg.set("use-world-coords", True)
    it = ifcopenshell.geom.iterator(cfg, model, 4, include=[e for e, _ in targets.values()])
    items = []
    if it.initialize():
        while True:
            shape = it.get()
            e, cat = targets[shape.id]
            g = shape.geometry
            xyz = np.asarray(g.verts).reshape(-1, 3) * 1000
            if len(xyz) and g.faces and np.isfinite(xyz).all():
                level, z = floor(e)
                items.append(dict(id=e.id(), guid=e.GlobalId, name=e.Name or "", type=e.is_a(),
                                  cat=cat, level=level, z=z,
                                  box=np.round([xyz.min(0), xyz.max(0)], 3).tolist(),
                                  v=xyz.ravel().round(3).tolist(), f=g.faces, edges=g.edges))
            if not it.next():
                break
    if not items:
        raise ValueError("三角化失败")
    items.sort(key=lambda item: item["id"])
    return {"items": items, "missing": sorted(targets.keys() - {o["id"] for o in items})}


def write_mesh(path, target):
    data = json.dumps(build(path), ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    tmp = target.with_suffix(f".{os.getpid()}.tmp")
    try:
        tmp.write_bytes(gzip.compress(data.encode(), compresslevel=3))
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)


def convert(path, target):
    # Native triangulation may hold the Python interpreter lock for many seconds.
    result = subprocess.run([sys.executable, "-X", "utf8", __file__, path, target],
                            cwd=Path(__file__).resolve().parent, capture_output=True)
    if result.returncode:
        raise ValueError("网格转换失败，请检查 IFC 的八类 Body 几何和可用内存")


def cached(path, directory):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    target = directory / f"mesh1_{ifcopenshell.version}_{digest}.json.gz"
    if not target.exists():
        with lock:
            if not target.exists():
                directory.mkdir(parents=True, exist_ok=True)
                convert(path, target)
    return target.read_bytes()


if __name__ == "__main__":
    write_mesh(Path(sys.argv[1]), Path(sys.argv[2]))
