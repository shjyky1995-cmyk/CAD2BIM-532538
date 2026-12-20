"""Shared 2D/3D computational geometry helpers for CAD2BIM extraction."""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from shapely.geometry import LineString, MultiPolygon, Polygon, box
from shapely.ops import polygonize, unary_union

from cad2bim.views import rotate_xy


def clip_view_entities(scan: Dict[str, Any], view: Dict[str, Any], margin_mm: float = 1500.0) -> Dict[str, Any]:
    """Clip and transform all CAD entities inside a registered plan view into global XY (mm)."""
    rot = float(view["rotation_deg"])
    ox, oy = float(view["origin"][0]), float(view["origin"][1])
    x0, y0, x1, y1 = view["bbox_rot"]
    bx0, by0, bx1, by1 = x0 - margin_mm, y0 - margin_mm, x1 + margin_mm, y1 + margin_mm
    roi = box(bx0, by0, bx1, by1)

    def to_global(px: float, py: float) -> Tuple[float, float]:
        rx, ry = rotate_xy(px, py, rot)
        return (rx - ox, ry - oy)

    # Segments: (x1, y1, x2, y2, layer, linetype, handle) in global XY
    segments: List[Tuple[float, float, float, float, str, str, str]] = []
    # Closed polylines: (pts_global, layer, linetype, handle)
    closed_polys: List[Tuple[List[Tuple[float, float]], str, str, str]] = []
    # Open polylines: (pts_global, layer, linetype, handle)
    open_polys: List[Tuple[List[Tuple[float, float]], str, str, str]] = []

    def add_seg_rot(ax: float, ay: float, bx: float, by: float, layer: str, lt: str, h: str) -> None:
        if max(ax, bx) < bx0 or min(ax, bx) > bx1 or max(ay, by) < by0 or min(ay, by) > by1:
            return
        if not (bx0 <= ax <= bx1 and by0 <= ay <= by1 and bx0 <= bx <= bx1 and by0 <= by <= by1):
            clipped = roi.intersection(LineString([(ax, ay), (bx, by)]))
            if clipped.is_empty or clipped.geom_type != "LineString":
                return
            (ax, ay), (bx, by) = list(clipped.coords)[0], list(clipped.coords)[-1]
        if math.hypot(bx - ax, by - ay) < 2.0:
            return
        segments.append((round(ax - ox, 3), round(ay - oy, 3), round(bx - ox, 3), round(by - oy, 3), layer, lt, h))

    for x_1, y_1, x_2, y_2, layer, lt, h in scan["lines"]:
        a = rotate_xy(x_1, y_1, rot)
        b = rotate_xy(x_2, y_2, rot)
        add_seg_rot(a[0], a[1], b[0], b[1], layer, lt, h)

    for pts, closed, layer, lt, h in scan["polylines"]:
        if len(pts) < 2:
            continue
        rpts = [rotate_xy(px, py, rot) for px, py in pts]
        xs = [p[0] for p in rpts]
        ys = [p[1] for p in rpts]
        if max(xs) < bx0 or min(xs) > bx1 or max(ys) < by0 or min(ys) > by1:
            continue
        gpts = [(round(px - ox, 3), round(py - oy, 3)) for px, py in rpts]
        # Treat unclosed-flag polylines whose start & end coincide (common in PKPM/AutoCAD DXFs!) as closed polygons
        implicitly_closed = (
            not closed
            and len(gpts) >= 4
            and math.hypot(gpts[0][0] - gpts[-1][0], gpts[0][1] - gpts[-1][1]) <= 2.0
        )
        if implicitly_closed:
            gpts = gpts[:-1]
        if (closed or implicitly_closed) and len(gpts) >= 3:
            closed_polys.append((gpts, layer, lt, h))
        else:
            open_polys.append((gpts, layer, lt, h))
        ring = rpts + ([rpts[0]] if closed else [])
        for j, (pa, pb) in enumerate(zip(ring, ring[1:])):
            add_seg_rot(pa[0], pa[1], pb[0], pb[1], layer, lt, f"{h}:{j}")

    arcs: List[Dict[str, Any]] = []
    for cx, cy, rad, sa, ea, ps, pe, layer, lt, h in scan["arcs"]:
        rc = rotate_xy(cx, cy, rot)
        if not (bx0 - rad <= rc[0] <= bx1 + rad and by0 - rad <= rc[1] <= by1 + rad):
            continue
        rps = rotate_xy(ps[0], ps[1], rot)
        rpe = rotate_xy(pe[0], pe[1], rot)
        arcs.append(
            {
                "center": (round(rc[0] - ox, 3), round(rc[1] - oy, 3)),
                "radius": rad,
                "start_deg": (sa + rot) % 360.0,
                "end_deg": (ea + rot) % 360.0,
                "p_start": (round(rps[0] - ox, 3), round(rps[1] - oy, 3)),
                "p_end": (round(rpe[0] - ox, 3), round(rpe[1] - oy, 3)),
                "layer": layer,
                "handle": h,
            }
        )

    circles: List[Tuple[float, float, float, str, str]] = []
    for cx, cy, rad, layer, lt, h in scan["circles"]:
        rc = rotate_xy(cx, cy, rot)
        if bx0 <= rc[0] <= bx1 and by0 <= rc[1] <= by1:
            circles.append((round(rc[0] - ox, 3), round(rc[1] - oy, 3), rad, layer, h))

    texts: List[Tuple[str, float, float, float, float, str, str]] = []
    for s, tx, ty, th, trot, layer, h in scan["texts"]:
        rt = rotate_xy(tx, ty, rot)
        if bx0 <= rt[0] <= bx1 and by0 <= rt[1] <= by1:
            texts.append((s, round(rt[0] - ox, 3), round(rt[1] - oy, 3), th, (trot + rot) % 360.0, layer, h))

    hatches: List[Dict[str, Any]] = []
    for ht in scan["hatches"]:
        gloops = []
        flags = []
        for idx, lp in enumerate(ht["loops"]):
            rlp = [rotate_xy(px, py, rot) for px, py in lp]
            if not any(bx0 <= px <= bx1 and by0 <= py <= by1 for px, py in rlp):
                continue
            flags.append(ht["path_type_flags"][idx] if ht.get("path_type_flags") else None)
            gloops.append([(round(px - ox, 3), round(py - oy, 3)) for px, py in rlp])
        if gloops:
            hatches.append({"layer": ht["layer"], "pattern": ht["pattern"], "solid_fill": ht["solid_fill"], "loops": gloops, "path_type_flags": flags, "handle": ht["handle"]})

    solids: List[Tuple[List[Tuple[float, float]], str, str]] = []
    for pts, layer, h in scan["solids"]:
        rpts = [rotate_xy(px, py, rot) for px, py in pts]
        if any(bx0 <= px <= bx1 and by0 <= py <= by1 for px, py in rpts):
            solids.append(([(round(px - ox, 3), round(py - oy, 3)) for px, py in rpts], layer, h))

    leaders: List[Dict[str, Any]] = []
    for ld in scan["leaders"]:
        rpts = [rotate_xy(px, py, rot) for px, py in ld["points"]]
        if any(bx0 <= px <= bx1 and by0 <= py <= by1 for px, py in rpts):
            leaders.append(
                {
                    "points": [(round(px - ox, 3), round(py - oy, 3)) for px, py in rpts],
                    "layer": ld["layer"],
                    "text": ld.get("text", ""),
                    "handle": ld["handle"],
                }
            )

    inserts: List[Dict[str, Any]] = []
    for ins in scan["inserts"]:
        ri = rotate_xy(ins["insert"][0], ins["insert"][1], rot)
        if not (bx0 <= ri[0] <= bx1 and by0 <= ri[1] <= by1):
            continue
        bb = ins["bbox"]
        corners = [
            rotate_xy(bb[0], bb[1], rot),
            rotate_xy(bb[2], bb[1], rot),
            rotate_xy(bb[2], bb[3], rot),
            rotate_xy(bb[0], bb[3], rot),
        ]
        gxs = [c[0] - ox for c in corners]
        gys = [c[1] - oy for c in corners]
        inserts.append(
            {
                "name": ins["name"],
                "layer": ins["layer"],
                "insert": (round(ri[0] - ox, 3), round(ri[1] - oy, 3)),
                "bbox": [round(min(gxs), 2), round(min(gys), 2), round(max(gxs), 2), round(max(gys), 2)],
                "rotation": (ins["rotation"] + rot) % 360.0,
                "xscale": ins["xscale"],
                "yscale": ins["yscale"],
                "attribs": ins["attribs"],
                "handle": ins["handle"],
            }
        )

    result = {
        "segments": segments,
        "closed_polys": closed_polys,
        "open_polys": open_polys,
        "arcs": arcs,
        "circles": circles,
        "texts": texts,
        "hatches": hatches,
        "solids": solids,
        "leaders": leaders,
        "inserts": inserts,
        "grid_bbox_global": view["grid_bbox_global"],
    }
    excluded = tuple(b["handle"] + "/" for b in view.get("excluded_insets", []))
    if excluded:
        for key, entities in result.items():
            if key != "grid_bbox_global":
                result[key] = [row for row in entities if not
                               (row["handle"] if isinstance(row,dict) else row[-1]).startswith(excluded)]
    return result


def pair_parallel_segments(
    segments: Sequence[Tuple[float, float, float, float, str]],
    min_width: float = 60.0,
    max_width: float = 600.0,
    min_length: float = 80.0,
    prefer_multiple_of_5: bool = True,
    max_dominant: int = 6,
    angle_bin_deg: float = 0.5,
) -> Tuple[List[Dict[str, Any]], List[int]]:
    """Pair opposite parallel line segments into rectangular strips (walls, beams, windows).

    Input segments: sequence of (x1, y1, x2, y2, handle).
    Returns (list of strip dicts with centerline/width/angle/polygon/handles, dominant widths).
    """
    groups: Dict[float, List[Tuple[float, float, float, str]]] = defaultdict(list)
    for x1, y1, x2, y2, h in segments:
        L = math.hypot(x2 - x1, y2 - y1)
        if L < min_length:
            continue
        ang = math.degrees(math.atan2(y2 - y1, x2 - x1)) % 180.0
        # Snap near-180 to 0
        if ang > 180.0 - angle_bin_deg * 0.5:
            ang = 0.0
        q_ang = round(ang / angle_bin_deg) * angle_bin_deg
        rad = math.radians(q_ang)
        c, s = math.cos(rad), math.sin(rad)
        u1 = x1 * c + y1 * s
        u2 = x2 * c + y2 * s
        v = 0.5 * ((y1 + y2) * c - (x1 + x2) * s)
        u_lo, u_hi = (u1, u2) if u1 <= u2 else (u2, u1)
        groups[q_ang].append((v, u_lo, u_hi, h))

    # Merge collinear contiguous/overlapping segments on the SAME side first (fixes broken wall/beam lines!)
    merged_groups: Dict[float, List[Tuple[float, float, float, str]]] = {}
    for q_ang, rows in groups.items():
        rows.sort(key=lambda r: (r[0], r[1]))
        merged: List[Tuple[float, float, float, str]] = []
        for v, u0, u1, h in rows:
            if merged and abs(v - merged[-1][0]) <= 3.0 and u0 <= merged[-1][2] + 8.0:
                pv, pu0, pu1, ph = merged[-1]
                merged[-1] = (0.5 * (pv + v), min(pu0, u0), max(pu1, u1), ph)
            else:
                merged.append((v, u0, u1, h))
        merged_groups[q_ang] = merged

    weights: Counter = Counter()
    hyps = []
    for q_ang, rows in merged_groups.items():
        rad = math.radians(q_ang)
        c, s = math.cos(rad), math.sin(rad)
        n = len(rows)
        for i in range(n):
            va, xa0, xa1, ha = rows[i]
            for j in range(i + 1, n):
                vb, xb0, xb1, hb = rows[j]
                w = vb - va
                if w > max_width + 2.0:
                    break
                if w < min_width - 2.0:
                    continue
                lo = max(xa0, xb0)
                hi = min(xa1, xb1)
                length = hi - lo
                if length < min_length:
                    continue
                # Round width to nearest 5mm if close, else nearest 1mm
                w_round5 = round(w / 5.0) * 5
                if prefer_multiple_of_5 and abs(w - w_round5) <= 2.5:
                    wk = int(w_round5)
                elif abs(w - round(w)) <= 1.5:
                    wk = int(round(w))
                else:
                    continue
                weights[wk] += min(length, 6000.0)
                hyps.append((wk, w, q_ang, lo, hi, va, vb, ha, hb, c, s))

    if not weights:
        return [], []
    top_w = weights.most_common(1)[0][1]
    dominant = [
        k
        for k, v in weights.most_common(12)
        if v >= max(250.0, top_w * 0.015) and (not prefer_multiple_of_5 or k % 5 == 0)
    ][:max_dominant]
    if not dominant:
        dominant = [k for k, _ in weights.most_common(max_dominant)]
    dom_set = set(dominant)

    # Greedily accept pairs prioritizing (dominant width weight * overlap length) while preventing reuse of the same segment span
    used: Dict[Tuple[float, str], List[Tuple[float, float]]] = defaultdict(list)
    out: List[Dict[str, Any]] = []
    hyps.sort(key=lambda q: -(weights[q[0]] * (q[4] - q[3])))

    for wk, w_exact, q_ang, lo, hi, va, vb, ha, hb, c, s in hyps:
        if wk not in dom_set:
            continue
        # Allow a single edge to participate on only one side over a given [lo, hi] interval
        ka = (q_ang, f"{ha}:{round(va,1)}")
        kb = (q_ang, f"{hb}:{round(vb,1)}")
        if any(min(hi, e) - max(lo, st) > 15.0 for k in (ka, kb) for st, e in used[k]):
            continue
        used[ka].append((lo, hi))
        used[kb].append((lo, hi))
        vm = 0.5 * (va + vb)
        p0 = (lo * c - vm * s, lo * s + vm * c)
        p1 = (hi * c - vm * s, hi * s + vm * c)
        corners = [
            (round(lo * c - va * s, 2), round(lo * s + va * c, 2)),
            (round(hi * c - va * s, 2), round(hi * s + va * c, 2)),
            (round(hi * c - vb * s, 2), round(hi * s + vb * c, 2)),
            (round(lo * c - vb * s, 2), round(lo * s + vb * c, 2)),
        ]
        out.append(
            {
                "p0": (round(p0[0], 2), round(p0[1], 2)),
                "p1": (round(p1[0], 2), round(p1[1], 2)),
                "length": round(hi - lo, 2),
                "width": round(w_exact, 2),
                "width_nom": wk,
                "angle_deg": q_ang,
                "u_lo": round(lo, 2),
                "u_hi": round(hi, 2),
                "v_mid": round(vm, 2),
                "points": corners,
                "handles": [ha, hb],
            }
        )
    return out, dominant


def polygon_to_valid_ring(pts: Sequence[Tuple[float, float]]) -> Optional[Polygon]:
    """Validate and clean a 2D polygon ring, supporting arbitrary shapes (rect, L, T, circular)."""
    if len(pts) < 3:
        return None
    try:
        p = Polygon(pts)
        if not p.is_valid:
            p = p.buffer(0)
        if p.geom_type == "MultiPolygon":
            p = max(p.geoms, key=lambda g: g.area)
        if p.geom_type != "Polygon" or p.area < 100.0:
            return None
        return p
    except Exception:
        return None


def dedup_polygons_by_iou(
    items: List[Dict[str, Any]],
    iou_thresh: float = 0.65,
    containment_thresh: Optional[float] = None,
    prefer_larger: bool = False,
) -> List[Dict[str, Any]]:
    """Deduplicate items having a 'poly' (Shapely Polygon) key by true 2D IoU overlap.

    Uses true intersection-over-union (inter / union) by default so nested smaller
    contours (e.g. a column or stepped footing pedestal inside a larger pad/raft)
    cannot accidentally delete the larger enclosing polygon.
    Set `containment_thresh` explicitly (e.g. 0.80) only when absorbing redundant
    sub-segments (after sorting `prefer_larger=True` or by priority).
    """
    ordered = sorted(items, key=lambda it: -it["poly"].area) if prefer_larger else list(items)
    kept: List[Dict[str, Any]] = []
    for it in ordered:
        p: Polygon = it["poly"]
        dup = False
        for k in kept:
            kp: Polygon = k["poly"]
            if p.bounds[2] < kp.bounds[0] or p.bounds[0] > kp.bounds[2] or p.bounds[3] < kp.bounds[1] or p.bounds[1] > kp.bounds[3]:
                continue
            inter = p.intersection(kp).area
            if inter <= 0.0:
                continue
            union_area = p.area + kp.area - inter
            if union_area > 0.0 and inter / union_area >= iou_thresh:
                dup = True
                break
            if containment_thresh is not None:
                # Only allow an already-kept LARGER/equal polygon to absorb a smaller redundant sub-polygon
                if kp.area >= p.area * 0.95 and p.area > 0.0 and inter / p.area >= containment_thresh:
                    dup = True
                    break
        if not dup:
            kept.append(it)
    return kept
