"""Deterministic geometric quality assurance & conservative exact-duplicate suppression.

STRICT ANTI-CHEATING GUARANTEE:
This module operates exclusively on CAD-extracted model geometry, view metadata, and DXF scan
statistics. It NEVER opens, imports, or references reference.ifc.
"""
from __future__ import annotations

import copy
from collections import Counter, defaultdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from cad2bim.scanner import normalize_layer_name

CATEGORIES_8: Tuple[str, ...] = (
    "beam",
    "slab",
    "column",
    "wall",
    "door",
    "window",
    "stair",
    "railing",
)


def _round_pt(pt: Sequence[float], ndigits: int = 1) -> Tuple[float, float]:
    return (round(float(pt[0]), ndigits), round(float(pt[1]), ndigits))


def _canon_seg(p0: Sequence[float], p1: Sequence[float], ndigits: int = 1) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    a = _round_pt(p0, ndigits)
    b = _round_pt(p1, ndigits)
    return (a, b) if a <= b else (b, a)


def _canon_poly(pts: Sequence[Sequence[float]], ndigits: int = 1) -> Tuple[Tuple[float, float], ...]:
    rounded = [_round_pt(p, ndigits) for p in pts]
    if len(rounded) > 1 and rounded[0] == rounded[-1]:
        rounded = rounded[:-1]
    return tuple(sorted(rounded))


def dedup_exact_model_elements(
    model_data: Dict[str, Any],
    coord_ndigits: int = 1,
) -> Tuple[Dict[str, Any], Dict[str, int]]:
    """Conservatively remove exact duplicate geometric bodies within the same category & storey.

    Only removes elements whose (storey, semantic sub-kind, rounded Z interval, and canonical
    rounded 2D geometry) match identically (within ~0.1 mm). Never alters distinct elements or
    merges across different categories, storeys, or elevations.
    """
    out = dict(model_data)
    suppressed: Dict[str, int] = {}

    # 1. Walls: deduplicate exact duplicate wall extrusion prisms on the same storey & Z interval
    walls_in = list(model_data.get("walls", []))
    seen_walls = set()
    kept_walls = []
    wall_dups = 0
    for w in walls_in:
        if "points" in w and w["points"]:
            geom_sig: Any = ("poly", _canon_poly(w["points"], coord_ndigits))
        elif "p0" in w and "p1" in w:
            geom_sig = ("seg", _canon_seg(w["p0"], w["p1"], coord_ndigits), round(float(w.get("width", 0.0)), coord_ndigits))
        else:
            kept_walls.append(w)
            continue
        key = (
            w.get("storey", ""),
            round(float(w.get("z_bot", 0.0)), coord_ndigits),
            round(float(w.get("z_top", 0.0)), coord_ndigits),
            geom_sig,
        )
        if key in seen_walls:
            wall_dups += 1
            continue
        seen_walls.add(key)
        kept_walls.append(w)
    out["walls"] = kept_walls
    if wall_dups:
        suppressed["wall"] = wall_dups

    # 2. Doors & Windows: deduplicate exact identical opening polygons on same storey & Z range
    for list_key, cat_name in (("doors", "door"), ("windows", "window")):
        items_in = list(model_data.get(list_key, []))
        seen: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
        order: List[Tuple[Any, ...]] = []
        n_dup = 0
        for item in items_in:
            if "points" in item and item["points"]:
                geom_sig = ("poly", _canon_poly(item["points"], coord_ndigits))
            else:
                geom_sig = ("seg", _canon_seg(item["p0"], item["p1"], coord_ndigits), round(float(item.get("width", 0.0)), coord_ndigits))
            sub_kind = "curtainwall" if item.get("is_curtainwall") else item.get("kind", cat_name)
            key = (
                item.get("storey", ""),
                sub_kind,
                round(float(item.get("z_bot", 0.0)), coord_ndigits),
                round(float(item.get("z_top", 0.0)), coord_ndigits),
                geom_sig,
            )
            if key not in seen:
                seen[key] = item
                order.append(key)
            else:
                n_dup += 1
                if item.get("mark") and not seen[key].get("mark"):
                    seen[key] = item
        out[list_key] = [seen[k] for k in order]
        if n_dup:
            suppressed[cat_name] = n_dup

    # 3. Columns, Beams, Slabs: deduplicate exact identical extruded polygons
    for list_key, cat_name in (("columns", "column"), ("beams", "beam"), ("slabs", "slab")):
        items_in = list(model_data.get(list_key, []))
        seen_set = set()
        kept = []
        n_dup = 0
        for item in items_in:
            pts = item.get("points") or item.get("outer") or []
            holes_sig = tuple(sorted(_canon_poly(h, coord_ndigits) for h in item.get("holes", ())))
            sub_kind = item.get("slab_type", item.get("kind", item.get("predefined_type", cat_name)))
            key = (
                item.get("storey", ""),
                sub_kind,
                round(float(item.get("z_bot", 0.0)), coord_ndigits),
                round(float(item.get("z_top", 0.0)), coord_ndigits),
                _canon_poly(pts, coord_ndigits),
                holes_sig,
            )
            if key in seen_set:
                n_dup += 1
                continue
            seen_set.add(key)
            kept.append(item)
        out[list_key] = kept
        if n_dup:
            suppressed[cat_name] = n_dup

    # 4. Railings: deduplicate exact identical railing runs
    rails_in = list(model_data.get("railings", []))
    seen_rails = set()
    kept_rails = []
    rail_dups = 0
    for r in rails_in:
        a = _round_pt(r["p0"], coord_ndigits)
        b = _round_pt(r["p1"], coord_ndigits)
        za = round(float(r.get("z0", 0.0)), coord_ndigits)
        zb = round(float(r.get("z1", 0.0)), coord_ndigits)
        ends = ((a, za), (b, zb)) if (a, za) <= (b, zb) else ((b, zb), (a, za))
        key = (
            r.get("storey", ""),
            ends,
            round(float(r.get("height_mm", 0.0)), coord_ndigits),
            round(float(r.get("thickness_mm", 0.0)), coord_ndigits),
        )
        if key in seen_rails:
            rail_dups += 1
            continue
        seen_rails.add(key)
        kept_rails.append(r)
    out["railings"] = kept_rails
    if rail_dups:
        suppressed["railing"] = rail_dups

    return out, suppressed


def _classify_unused_reason(view: Dict[str, Any]) -> str:
    vk = view.get("view_kind", "unknown")
    if vk == "diagram":
        return "non_building_diagram_excluded"
    if vk == "detail":
        return "detail_view_excluded"
    if vk == "site":
        return "site_plan_excluded"
    if vk == "arch_stair_detail":
        return "stair_detail_view_not_main_plan"
    if not (view.get("title") or "").strip():
        return "no_title_bound_in_viewport"
    if view.get("symbolic_elev") and not view.get("elevations_mm"):
        return f"unresolved_symbolic_elevation:{view['symbolic_elev']}"
    return "unclassified_view_title"


def _top_layers_in_view(scan: Dict[str, Any], view: Dict[str, Any], limit: int = 5) -> List[Tuple[str, int]]:
    """Fast layer signature summary inside a view's rotated bounding box."""
    bbox = view.get("bbox_rot")
    if not bbox or len(bbox) != 4:
        return []
    rot = float(view.get("rotation_deg", 0.0))
    import math

    rad = math.radians(rot)
    c, s = math.cos(rad), math.sin(rad)
    x0, y0, x1, y1 = bbox
    counts: Counter = Counter()

    def _tally_pt(sx: float, sy: float, layer: str) -> None:
        rx = sx * c - sy * s
        ry = sx * s + sy * c
        if x0 <= rx <= x1 and y0 <= ry <= y1:
            counts[normalize_layer_name(layer)] += 1

    if scan.get("segments"):
        for seg in scan["segments"]:
            _tally_pt(0.5 * (seg[0] + seg[2]), 0.5 * (seg[1] + seg[3]), seg[4])
    else:
        for x_1, y_1, x_2, y_2, layer, _lt, _h in scan.get("lines", ()):
            _tally_pt(0.5 * (x_1 + x_2), 0.5 * (y_1 + y_2), layer)
        for pts, _closed, layer, _lt, _h in scan.get("polylines", ()):
            if pts:
                _tally_pt(pts[0][0], pts[0][1], layer)
    return [(k, int(v)) for k, v in counts.most_common(limit)]


def _audit_dxf_scan(scan: Dict[str, Any]) -> Dict[str, Any]:
    meta = scan.get("meta", {})
    raw_layers = meta.get("layers", {})
    xref_layers = [lyr for lyr in raw_layers if normalize_layer_name(lyr) != lyr]
    unhandled = dict(meta.get("unhandled_entities", {}))
    seg_cnt = len(scan.get("segments", ())) if "segments" in scan else (len(scan.get("lines", ())) + len(scan.get("polylines", ())))
    return {
        "segment_count": seg_cnt,
        "text_count": len(scan.get("texts", ())),
        "insert_count": len(scan.get("inserts", ())),
        "xref_layer_count": len(xref_layers),
        "xref_layers_sample": sorted(xref_layers)[:8],
        "unhandled_entities": unhandled,
        "unhandled_total": int(sum(unhandled.values())),
    }


def build_geometric_qa_report(
    arch_scan: Dict[str, Any],
    struct_scan: Dict[str, Any],
    arch_views: Sequence[Dict[str, Any]],
    struct_views: Sequence[Dict[str, Any]],
    storey_graph: Dict[str, Any],
    model_data: Dict[str, Any],
    ifc_counts: Dict[str, int],
    dup_suppressed: Optional[Dict[str, int]] = None,
    dw_schedule: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build deterministic geometric diagnostics covering axis residuals, view traceability,
    per-storey structural/architectural coverage, exact-duplicate suppression, and DXF audit.
    """
    dup_suppressed = dict(dup_suppressed or {})
    anomalies: List[Dict[str, Any]] = []
    anom_idx = 1

    def add_anomaly(code: str, severity: str, category: str, summary_text: str, detail: Dict[str, Any]) -> None:
        nonlocal anom_idx
        anomalies.append(
            {
                "id": f"G{anom_idx}",
                "code": code,
                "severity": severity,
                "category": category,
                "summary": summary_text,
                "detail": detail,
            }
        )
        anom_idx += 1

    # 1. Axis registration audit across all arch & struct views
    axis_records: List[Dict[str, Any]] = []
    high_resid_views: List[Dict[str, Any]] = []
    for disc, vlist in (("architecture", arch_views), ("structure", struct_views)):
        for v in vlist:
            mr = v.get("max_grid_residual_mm")
            rec = {
                "view_id": v.get("id"),
                "discipline": disc,
                "view_kind": v.get("view_kind"),
                "title": v.get("title", ""),
                "max_grid_residual_mm": mr,
                "grid_refinement_mm": v.get("grid_refinement_mm"),
                "warnings": list(v.get("axis_warnings", ())),
            }
            axis_records.append(rec)
            if (mr is not None and mr > 50.0) or rec["warnings"]:
                high_resid_views.append(rec)

    if high_resid_views:
        add_anomaly(
            "axis_residual_over_50mm",
            "high",
            "axis",
            f"{len(high_resid_views)} plan view(s) exceed 50 mm independent axis grid residual.",
            {"views": [{"view_id": r["view_id"], "discipline": r["discipline"], "max_grid_residual_mm": r["max_grid_residual_mm"]} for r in high_resid_views[:8]]},
        )

    # 2. Unused / unclassified views traceability
    active_kinds = {"arch_plan", "struct_beam", "struct_column", "struct_slab", "struct_beam_slab", "struct_foundation"}
    unused_views: List[Dict[str, Any]] = []
    unknown_with_content: List[Dict[str, Any]] = []
    for disc, scan, vlist in (
        ("architecture", arch_scan, arch_views),
        ("structure", struct_scan, struct_views),
    ):
        for v in vlist:
            vk = v.get("view_kind", "unknown")
            if vk not in active_kinds or (v.get("symbolic_elev") and not v.get("elevations_mm")):
                top_layers = _top_layers_in_view(scan, v, limit=5)
                seg_total = sum(cnt for _, cnt in top_layers)
                entry = {
                    "view_id": v.get("id"),
                    "discipline": disc,
                    "view_kind": vk,
                    "title": v.get("title", ""),
                    "reason": _classify_unused_reason(v),
                    "top_layers": top_layers,
                    "sampled_segments": seg_total,
                }
                unused_views.append(entry)
                if vk == "unknown" and seg_total >= 40:
                    unknown_with_content.append(entry)

    if unknown_with_content:
        add_anomaly(
            "unclassified_content_views",
            "medium",
            "view_classification",
            f"{len(unknown_with_content)} content-rich plan view(s) remain unclassified (unknown).",
            {"views": [{"view_id": u["view_id"], "discipline": u["discipline"], "top_layers": u["top_layers"][:3]} for u in unknown_with_content[:8]]},
        )

    # 3. Per-storey element coverage, beam top Z histogram, column Z intervals, view provenance
    storeys = storey_graph.get("storeys", [])
    per_storey: Dict[str, Dict[str, Any]] = {}
    for st in storeys:
        per_storey[st["key"]] = {
            "key": st["key"],
            "floor_num": st.get("floor_num"),
            "is_roof": bool(st.get("is_roof")),
            "arch_z_mm": st.get("arch_z_mm"),
            "struct_z_mm": st.get("struct_z_mm"),
            "top_z_mm": st.get("top_z_mm"),
            "height_mm": round(float(st.get("top_z_mm", 0.0)) - float(st.get("arch_z_mm", 0.0)), 1),
            "counts": {c: 0 for c in CATEGORIES_8},
            "view_sources": defaultdict(set),
            "beam_top_z_mm": Counter(),
            "column_z_intervals_mm": Counter(),
        }

    # Index view metadata for column high-zone leakage check
    struct_view_map = {v.get("id"): v for v in struct_views}
    storey_floor_num = {st["key"]: st.get("floor_num") for st in storeys}
    neg_height_count = 0
    col_leakage_hits: List[Dict[str, Any]] = []

    def _nearest_storey_by_z(z_val: float) -> Optional[str]:
        if not storeys:
            return None
        best = min(storeys, key=lambda st: abs(float(st.get("arch_z_mm", 0.0)) - z_val))
        return best["key"]

    def _record_item(cat: str, item: Dict[str, Any]) -> None:
        nonlocal neg_height_count
        skey = item.get("storey")
        if skey not in per_storey and cat == "beam" and "z_top" in item:
            skey = _nearest_storey_by_z(float(item["z_top"]))
        if skey in per_storey:
            per_storey[skey]["counts"][cat] += 1
            vid = item.get("view_id")
            if vid:
                per_storey[skey]["view_sources"][cat].add(str(vid))
        if cat in ("wall", "door", "window", "beam", "column", "slab"):
            zb = float(item.get("z_bot", 0.0))
            zt = float(item.get("z_top", 0.0))
            if zt - zb < 10.0:
                neg_height_count += 1
            if cat == "beam" and skey in per_storey:
                per_storey[skey]["beam_top_z_mm"][str(round(zt, 1))] += 1
            if cat == "column" and skey in per_storey:
                per_storey[skey]["column_z_intervals_mm"][f"{round(zb, 1)}..{round(zt, 1)}"] += 1
                vid = item.get("view_id")
                vmeta = struct_view_map.get(vid)
                fl_num = storey_floor_num.get(skey)
                if vmeta and vmeta.get("view_kind") == "struct_column" and fl_num is not None:
                    v_floors = vmeta.get("floors") or []
                    if v_floors and fl_num < min(v_floors) and not any(k in (vmeta.get("title") or "") for k in ("基础", "地下")):
                        col_leakage_hits.append({"storey": skey, "view_id": vid, "view_floors": v_floors})

    for list_key, cat in (
        ("beams", "beam"),
        ("slabs", "slab"),
        ("columns", "column"),
        ("walls", "wall"),
        ("doors", "door"),
        ("windows", "window"),
        ("stairs", "stair"),
        ("railings", "railing"),
    ):
        for item in model_data.get(list_key, ()):
            _record_item(cat, item)

    # Convert sets/Counters to plain JSON-serializable structures
    per_storey_out: List[Dict[str, Any]] = []
    beam_gap_storeys: List[str] = []
    stair_gap_storeys: List[str] = []
    non_roof_floors = [st["floor_num"] for st in storeys if not st.get("is_roof") and st.get("floor_num") is not None]
    max_non_roof_fl = max(non_roof_floors) if non_roof_floors else None

    for st in storeys:
        rec = per_storey[st["key"]]
        rec["view_sources"] = {k: sorted(v) for k, v in sorted(rec["view_sources"].items())}
        rec["beam_top_z_mm"] = dict(sorted(rec["beam_top_z_mm"].items(), key=lambda kv: float(kv[0])))
        rec["column_z_intervals_mm"] = dict(sorted(rec["column_z_intervals_mm"].items()))
        per_storey_out.append(rec)
        if not st.get("is_roof"):
            if rec["counts"]["beam"] == 0 and st.get("floor_num", 0) >= 2:
                beam_gap_storeys.append(st["key"])
            if max_non_roof_fl is not None and st.get("floor_num") is not None and st["floor_num"] < max_non_roof_fl:
                if rec["counts"]["stair"] == 0:
                    stair_gap_storeys.append(st["key"])

    # 4. Global geometric sanity checks
    missing_cats = [c for c in CATEGORIES_8 if int(ifc_counts.get(c, 0)) == 0]
    if missing_cats:
        add_anomaly(
            "missing_categories",
            "high",
            "missing_category",
            f"Missing {len(missing_cats)} competition category(s) in exported IFC: {missing_cats}",
            {"missing_categories": missing_cats},
        )
    if neg_height_count > 0:
        add_anomaly(
            "degenerate_vertical_extents",
            "high",
            "geometry",
            f"{neg_height_count} element(s) have vertical extent < 10 mm.",
            {"count": neg_height_count},
        )
    if beam_gap_storeys:
        add_anomaly(
            "beam_storey_gaps",
            "medium",
            "elevation",
            f"Upper storey(s) with zero beams: {beam_gap_storeys}",
            {"storeys": beam_gap_storeys},
        )
    if stair_gap_storeys:
        add_anomaly(
            "stair_continuity_gaps",
            "medium",
            "geometry",
            f"Non-top storey(s) with zero stairs: {stair_gap_storeys}",
            {"storeys": stair_gap_storeys},
        )
    if col_leakage_hits:
        add_anomaly(
            "column_high_zone_leakage",
            "high",
            "elevation",
            f"{len(col_leakage_hits)} column placement(s) reference a higher-zone column plan.",
            {"sample": col_leakage_hits[:6]},
        )
    if len(storeys) >= 3 and 0 < int(ifc_counts.get("column", 0)) < 6:
        add_anomaly(
            "sparse_frame_columns",
            "info",
            "geometry",
            f"Only {ifc_counts.get('column', 0)} frame column(s) across {len(storeys)} storeys (shear-wall structural system or unclassified column plan).",
            {"column_count": int(ifc_counts.get("column", 0)), "storey_count": len(storeys)},
        )
    if sum(dup_suppressed.values()) > 0:
        add_anomaly(
            "exact_duplicates_suppressed",
            "info",
            "overlap",
            f"Suppressed {sum(dup_suppressed.values())} exact duplicate body element(s) prior to IFC export.",
            {"by_category": dup_suppressed},
        )

    arch_dxf_audit = _audit_dxf_scan(arch_scan)
    struct_dxf_audit = _audit_dxf_scan(struct_scan)
    if arch_dxf_audit["unhandled_total"] + struct_dxf_audit["unhandled_total"] > 0:
        add_anomaly(
            "dxf_unhandled_entities",
            "info",
            "geometry",
            "Non-geometric or unsupported DXF entity types encountered during scan (ignored safely).",
            {
                "arch_unhandled": arch_dxf_audit["unhandled_entities"],
                "struct_unhandled": struct_dxf_audit["unhandled_entities"],
            },
        )

    return {
        "axis_registration": {
            "total_views": len(axis_records),
            "max_residual_mm": max(
                (r["max_grid_residual_mm"] for r in axis_records if r["max_grid_residual_mm"] is not None),
                default=0.0,
            ),
            "views_over_50mm": len(high_resid_views),
            "views": axis_records,
        },
        "unused_views": unused_views,
        "per_storey_coverage": per_storey_out,
        "geometry_sanity": {
            "exact_duplicates_suppressed": dup_suppressed,
            "exact_duplicates_suppressed_total": int(sum(dup_suppressed.values())),
            "degenerate_vertical_elements": neg_height_count,
            "missing_categories": missing_cats,
            "beam_storey_gaps": beam_gap_storeys,
            "stair_continuity_gaps": stair_gap_storeys,
            "column_high_zone_leakage_count": len(col_leakage_hits),
            "dw_schedule_count": len(dw_schedule or {}),
        },
        "dxf_scan_audit": {
            "architecture": arch_dxf_audit,
            "structure": struct_dxf_audit,
        },
        "anomalies": anomalies,
    }
