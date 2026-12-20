"""Clean, schema-valid IFC4 exporter with closed 3D Body solids for all 8 competition categories.

Supports arbitrary closed polygons (L/T/circular columns, multi-wing slabs with voids),
stepped 3D stair flights + landings aggregated under IfcStair, and horizontal/sloped railings.
"""
from __future__ import annotations

import math
from cad2bim.guards import enabled
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import ifcopenshell
import numpy as np
from ifcopenshell.api import aggregate, context, geometry, project, root, spatial, unit
from shapely.geometry import Polygon


def _clean_ring(pts: Sequence[Tuple[float, float]]) -> Optional[List[Tuple[float, float]]]:
    """Return a clean, non-degenerate CCW 2D polygon ring without duplicate closing vertex."""
    if len(pts) < 3:
        return None
    p = Polygon(pts)
    if not p.is_valid:
        p = p.buffer(0)
    if p.geom_type == "MultiPolygon":
        p = max(p.geoms, key=lambda g: g.area)
    if p.geom_type != "Polygon" or p.area < 100.0:
        return None
    # Simplify tiny collinear noise (< 1 mm)
    p = p.simplify(0.5, preserve_topology=True)
    if not isinstance(p, Polygon) or p.area < 100.0:
        return None
    coords = list(p.exterior.coords)[:-1]
    if len(coords) < 3:
        return None
    return [(float(x), float(y)) for x, y in coords]


def _make_polyline(f: ifcopenshell.file, pts: Sequence[Tuple[float, float]]):
    cpts = [f.createIfcCartesianPoint((float(x), float(y))) for x, y in pts]
    cpts.append(cpts[0])
    return f.createIfcPolyline(cpts)


def _create_vertical_prism_rep(
    f: ifcopenshell.file,
    body_ctx,
    outer_pts: Sequence[Tuple[float, float]],
    z_bot: float,
    z_top: float,
    holes: Sequence[Sequence[Tuple[float, float]]] = (),
):
    """Create a closed vertical IfcExtrudedAreaSolid Body representation in mm."""
    depth = float(z_top - z_bot)
    if depth < 10.0:
        return None
    outer = _clean_ring(outer_pts)
    if outer is None:
        return None

    outer_curve = _make_polyline(f, outer)
    valid_holes = []
    for hring in holes:
        ch = _clean_ring(hring)
        if ch is not None:
            valid_holes.append(_make_polyline(f, ch))

    if valid_holes:
        profile = f.createIfcArbitraryProfileDefWithVoids("AREA", None, outer_curve, valid_holes)
    else:
        profile = f.createIfcArbitraryClosedProfileDef("AREA", None, outer_curve)

    pos = f.createIfcAxis2Placement3D(
        f.createIfcCartesianPoint((0.0, 0.0, float(z_bot))),
        f.createIfcDirection((0.0, 0.0, 1.0)),
        f.createIfcDirection((1.0, 0.0, 0.0)),
    )
    extrude_dir = f.createIfcDirection((0.0, 0.0, 1.0))
    solid = f.createIfcExtrudedAreaSolid(profile, pos, extrude_dir, depth)
    rep = f.createIfcShapeRepresentation(body_ctx, "Body", "SweptSolid", [solid])
    return f.createIfcProductDefinitionShape(None, None, [rep])


def _pitched_rep(f, ctx, item):
    """Extrude a planar polygon in world Z using a local orthonormal profile frame."""
    import numpy as np
    a, b, c = item["plane"]
    depth = float(item["depth_mm"])
    normal = np.array([-a, -b, 1.0])
    normal /= np.linalg.norm(normal)
    u = np.array([1., 0., a])
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    frame = np.array([u, v, normal])
    pts = [(frame @ [x, y, a*x+b*y])[:2] for x,y in item["points"]]
    ring = _clean_ring(pts)
    if not ring:
        return None
    profile = f.createIfcArbitraryClosedProfileDef("AREA", None, _make_polyline(f, ring))
    pos = f.createIfcAxis2Placement3D(f.createIfcCartesianPoint((0., 0., float(c-depth))),
                                     f.createIfcDirection(normal.tolist()), f.createIfcDirection(u.tolist()))
    solid = f.createIfcExtrudedAreaSolid(profile, pos, f.createIfcDirection(frame[:,2].tolist()), depth)
    rep = f.createIfcShapeRepresentation(ctx, "Body", "SweptSolid", [solid])
    return f.createIfcProductDefinitionShape(None, None, [rep])


def _create_horizontal_extrusion_rep(
    f: ifcopenshell.file,
    body_ctx,
    profile_xz: Sequence[Tuple[float, float]],
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    extrude_width: float,
    center_offset: float = 0.0,
):
    """Create a closed 3D solid extruded perpendicular to the (p0->p1, Z) vertical plane.

    Used for stepped stair flights and sloped/horizontal railing guardrail panels!
    Local 2D profile coordinates: X_local = distance along (p0->p1), Y_local = global Z.
    Extrusion direction = local +Z = right-hand perpendicular to (p0->p1) in horizontal XY.
    """
    dx = p1[0] - p0[0]
    dy = p1[1] - p0[1]
    L = math.hypot(dx, dy)
    if L < 20.0 or extrude_width < 10.0 or len(profile_xz) < 3:
        return None
    ux, uy = dx / L, dy / L
    # Left normal in XY (so X_local=(ux,uy,0), Y_local=(0,0,1), Z_local = X x Y = (uy, -ux, 0))
    zx, zy = uy, -ux

    clean = _clean_ring(profile_xz)
    if clean is None:
        return None
    curve = _make_polyline(f, clean)
    profile = f.createIfcArbitraryClosedProfileDef("AREA", None, curve)

    # Shift origin along Z_local so extrusion spans [-extrude_width/2, +extrude_width/2] + center_offset
    shift = -0.5 * extrude_width + center_offset
    ox = p0[0] + shift * zx
    oy = p0[1] + shift * zy

    pos = f.createIfcAxis2Placement3D(
        f.createIfcCartesianPoint((float(ox), float(oy), 0.0)),
        f.createIfcDirection((float(zx), float(zy), 0.0)),
        f.createIfcDirection((float(ux), float(uy), 0.0)),
    )
    extrude_dir = f.createIfcDirection((0.0, 0.0, 1.0))
    solid = f.createIfcExtrudedAreaSolid(profile, pos, extrude_dir, float(extrude_width))
    rep = f.createIfcShapeRepresentation(body_ctx, "Body", "SweptSolid", [solid])
    return f.createIfcProductDefinitionShape(None, None, [rep])


def _stair_flight_side_profile(run_len: float, z_bot: float, z_top: float, n_steps: int, waist_mm: float = 140.0) -> List[Tuple[float, float]]:
    """Build exact 2D side-elevation closed polygon of a stepped stair flight with clipped waist soffit.

    n_steps = number of risers R (for T = R - 1 horizontal treads spanning 0 .. run_len, with the
    R-th riser stepping from tread T at x = run_len directly onto the landing at z_top).
    """
    n_risers = max(4, min(30, int(n_steps)))
    n_treads = n_risers - 1
    rise = (z_top - z_bot) / n_risers
    tread = run_len / n_treads
    dz = z_top - z_bot
    hyp = max(1.0, math.hypot(run_len, dz))
    waist_vert = waist_mm * hyp / max(1.0, run_len)
    x_clip = min(run_len * 0.45, waist_vert * run_len / max(1.0, dz))

    pts: List[Tuple[float, float]] = [(0.0, z_bot)]
    for k in range(n_treads):
        x0 = k * tread
        x1 = (k + 1) * tread
        zt = z_bot + (k + 1) * rise
        pts.append((x0, zt))
        pts.append((x1, zt))
    # Final riser at x = run_len up to landing elevation z_top
    pts.append((run_len, z_top))
    pts.append((run_len, max(z_bot + 20.0, z_top - waist_vert)))
    if x_clip > 10.0:
        pts.append((x_clip, z_bot))
    return pts


def write_ifc_model(
    model_data: Dict[str, Any],
    output_path: str | Path,
    project_name: str = "CAD2BIM Reconstructed Building",
) -> Dict[str, int]:
    """Export all 8 categories from model_data to a valid IFC4 file with explicit mm SI unit."""
    f = project.create_file(version="IFC4")

    def new_ent(ifc_cls: str, name: str):
        return root.create_entity(f, ifc_class=ifc_cls, name=name)

    proj = new_ent("IfcProject", project_name)
    unit.assign_unit(f, units=[unit.add_si_unit(f, unit_type="LENGTHUNIT", prefix="MILLI")])
    ctx_model = context.add_context(f, context_type="Model")
    body_ctx = context.add_context(
        f,
        context_type="Model",
        context_identifier="Body",
        target_view="MODEL_VIEW",
        parent=ctx_model,
    )

    site = new_ent("IfcSite", "Site")
    aggregate.assign_object(f, products=[site], relating_object=proj)
    geometry.edit_object_placement(f, product=site)

    bldg = new_ent("IfcBuilding", "Building")
    aggregate.assign_object(f, products=[bldg], relating_object=site)
    geometry.edit_object_placement(f, product=bldg)

    # Create building storeys from storey_graph (+ FDN storey for foundations)
    storey_map: Dict[str, Any] = {}
    sg = model_data["storey_graph"]
    fdn_storey = new_ent("IfcBuildingStorey", "FDN")
    fdn_storey.Elevation = float(sg["foundation_z_mm"])
    aggregate.assign_object(f, products=[fdn_storey], relating_object=bldg)
    geometry.edit_object_placement(f, product=fdn_storey)
    storey_map["FDN"] = fdn_storey

    for st in sg["storeys"]:
        ent = new_ent("IfcBuildingStorey", st["key"])
        ent.Elevation = float(st["arch_z_mm"])
        aggregate.assign_object(f, products=[ent], relating_object=bldg)
        geometry.edit_object_placement(f, product=ent)
        storey_map[st["key"]] = ent

    default_storey = storey_map.get("F1", next(iter(storey_map.values())))

    def get_storey(key: Optional[str]):
        if key and key in storey_map:
            return storey_map[key]
        return default_storey

    def get_storey_by_z(z_val: float):
        best_s = default_storey
        best_d = 1e9
        for st in sg["storeys"]:
            d = abs(st["arch_z_mm"] - z_val)
            if d < best_d:
                best_d = d
                best_s = storey_map[st["key"]]
        return best_s

    counts: Dict[str, int] = {
        "beam": 0,
        "slab": 0,
        "column": 0,
        "wall": 0,
        "door": 0,
        "window": 0,
        "stair": 0,
        "railing": 0,
    }

    # 1. Columns
    for i, item in enumerate(model_data.get("columns", [])):
        rep = _create_vertical_prism_rep(f, body_ctx, item["points"], item["z_bot"], item["z_top"])
        if rep is None:
            continue
        ent = new_ent("IfcColumn", f"COL-{i:04d}")
        ent.Representation = rep
        geometry.edit_object_placement(f, product=ent)
        spatial.assign_container(f, products=[ent], relating_structure=get_storey(item.get("storey")))
        counts["column"] += 1

    # 2. Beams
    for i, item in enumerate(model_data.get("beams", [])):
        rep = (_pitched_rep(f, body_ctx, item) if "plane" in item else
               _create_vertical_prism_rep(f, body_ctx, item["points"], item["z_bot"], item["z_top"]))
        if rep is None:
            continue
        ent = new_ent("IfcBeam", f"BM-{i:04d}")
        ent.Representation = rep
        geometry.edit_object_placement(f, product=ent)
        spatial.assign_container(f, products=[ent], relating_structure=get_storey_by_z(item["z_top"]))
        counts["beam"] += 1

    # 3. Slabs, Roofs & Foundations
    for i, item in enumerate(model_data.get("slabs", [])):
        rep = (_pitched_rep(f, body_ctx, item) if "plane" in item else
               _create_vertical_prism_rep(f, body_ctx, item["points"], item["z_bot"], item["z_top"], item.get("holes", ())))
        if rep is None:
            continue
        stype = item.get("slab_type", "FLOOR")
        if stype == "FOOTING":
            ent = new_ent("IfcFooting", f"FTG-{i:04d}")
            ent.PredefinedType = "PAD_FOOTING"
        else:
            ent = new_ent("IfcSlab", f"SLB-{i:04d}")
            ent.PredefinedType = stype if stype in ("FLOOR", "ROOF", "BASESLAB") else "FLOOR"
        ent.Representation = rep
        geometry.edit_object_placement(f, product=ent)
        spatial.assign_container(f, products=[ent], relating_structure=get_storey(item.get("storey")))
        counts["slab"] += 1

    # 4. Walls
    for i, item in enumerate(model_data.get("walls", [])):
        rep = _create_vertical_prism_rep(f, body_ctx, item["points"], item["z_bot"], item["z_top"])
        if rep is None:
            continue
        ent = new_ent("IfcWall", f"WL-{i:04d}")
        ent.Representation = rep
        geometry.edit_object_placement(f, product=ent)
        spatial.assign_container(f, products=[ent], relating_structure=get_storey(item.get("storey")))
        counts["wall"] += 1

    # 5. Doors
    for i, item in enumerate(model_data.get("doors", [])):
        rep = _create_vertical_prism_rep(f, body_ctx, item["points"], item["z_bot"], item["z_top"])
        if rep is None:
            continue
        ent = new_ent("IfcDoor", f"DR-{i:04d}-{item.get('mark','')}")
        ent.OverallWidth = float(item.get("width_mm", 900.0))
        ent.OverallHeight = float(item["z_top"] - item["z_bot"])
        ent.Representation = rep
        geometry.edit_object_placement(f, product=ent)
        spatial.assign_container(f, products=[ent], relating_structure=get_storey(item.get("storey")))
        counts["door"] += 1

    # 6. Windows & Curtain Walls
    for i, item in enumerate(model_data.get("windows", [])):
        rep = _create_vertical_prism_rep(f, body_ctx, item["points"], item["z_bot"], item["z_top"])
        if rep is None:
            continue
        if item.get("is_curtainwall"):
            ent = new_ent("IfcCurtainWall", f"CW-{i:04d}-{item.get('mark','')}")
        else:
            ent = new_ent("IfcWindow", f"WN-{i:04d}-{item.get('mark','')}")
            ent.OverallWidth = float(item.get("width_mm", 1200.0))
            ent.OverallHeight = float(item["z_top"] - item["z_bot"])
        ent.Representation = rep
        geometry.edit_object_placement(f, product=ent)
        spatial.assign_container(f, products=[ent], relating_structure=get_storey(item.get("storey")))
        counts["window"] += 1

    # 7. Stairs (parent IfcStair aggregating stepped IfcStairFlight + IfcSlab[LANDING])
    for i, st_item in enumerate(model_data.get("stairs", [])):
        children = []
        for j, fl in enumerate(st_item.get("flights", [])):
            p0, p1 = fl["p0"], fl["p1"]
            run_len = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
            if run_len < 300.0 or fl["z_top"] - fl["z_bot"] < 300.0:
                continue
            prof = _stair_flight_side_profile(run_len, fl["z_bot"], fl["z_top"], fl.get("n_steps", 10), fl.get("waist_mm", 150.0))
            rep = _create_horizontal_extrusion_rep(f, body_ctx, prof, p0, p1, fl["width_mm"])
            if rep is None:
                continue
            fl_ent = new_ent("IfcStairFlight", f"STF-{i:03d}-{j}")
            fl_ent.Representation = rep
            geometry.edit_object_placement(f, product=fl_ent)
            children.append(fl_ent)

        for j, ld in enumerate(st_item.get("landings", [])):
            rep = _create_vertical_prism_rep(f, body_ctx, ld["points"], ld["z_bot"], ld["z_top"])
            if rep is None:
                continue
            ld_ent = new_ent("IfcSlab", f"STL-{i:03d}-{j}")
            ld_ent.PredefinedType = "LANDING"
            ld_ent.Representation = rep
            geometry.edit_object_placement(f, product=ld_ent)
            children.append(ld_ent)

        if children:
            stair_ent = new_ent("IfcStair", f"ST-{i:03d}")
            geometry.edit_object_placement(f, product=stair_ent)
            spatial.assign_container(f, products=[stair_ent], relating_structure=get_storey(st_item.get("storey")))
            aggregate.assign_object(f, products=children, relating_object=stair_ent)
            counts["stair"] += len(children)

    # 8. Railings (sloped stair guardrails + horizontal balcony/corridor guardrails)
    for i, r_item in enumerate(model_data.get("railings", [])):
        p0, p1 = r_item["p0"], r_item["p1"]
        run_len = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        min_run = 50.0 if enabled("P17") and r_item.get("via") == "stair_landing" else 150.0
        if run_len < min_run:
            continue
        z0, z1 = float(r_item["z0"]), float(r_item["z1"])
        h_rail = float(r_item.get("height_mm", 1050.0))
        thk = float(r_item.get("thickness_mm", 60.0))
        prof = [(0.0, z0), (run_len, z1), (run_len, z1 + h_rail), (0.0, z0 + h_rail)]
        rep = _create_horizontal_extrusion_rep(f, body_ctx, prof, p0, p1, thk)
        if rep is None:
            continue
        r_ent = new_ent("IfcRailing", f"RL-{i:04d}")
        r_ent.PredefinedType = "GUARDRAIL"
        r_ent.Representation = rep
        geometry.edit_object_placement(f, product=r_ent)
        spatial.assign_container(f, products=[r_ent], relating_structure=get_storey(r_item.get("storey")))
        counts["railing"] += 1

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    f.write(str(out))
    return counts
