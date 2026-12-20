"""Multi-storey architectural extractor: Walls (with real openings + sill/lintel infill),
Doors, Windows & Curtain Walls, Stairs (stepped flights + landings), and Railings.

Strictly CAD-driven (never reads reference.ifc).
"""
from __future__ import annotations

import math
import re
from cad2bim.guards import default_window_height, enabled
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from shapely.geometry import LineString, MultiPolygon, Point, Polygon
from shapely.ops import polygonize, unary_union

from cad2bim.elevations import classify_opening_mark, infer_opening_dims_from_mark
from cad2bim.geometry_utils import clip_view_entities, pair_parallel_segments, polygon_to_valid_ring

_RE_WALL_LAYER = re.compile(r"(?:WALL|墙)", re.I)
_RE_WALL_EXCLUDE = re.compile(
    r"(?:标注|文字|填充|图案|面层|立面|剖面|饰面|石材|幕墙|女儿墙标|DIM|REIN|HATCH|PATT|NOTE|TEXT|STONE|CURT|HOLE|FINISH|SURFACE|MOVE|涂实|轴标|DETAIL|FURN|洁具|家具)",
    re.I,
)
_RE_WIN_LAYER = re.compile(r"(?:WIND|WINDOW|D&W|DOOR|CURT|窗|门|幕墙|玻璃)", re.I)
_RE_WIN_EXCLUDE = re.compile(
    r"(?:TEXT|TXT|IDEN|SYMB|DIM|NOTE|ANNO|HATCH|FURN|LVTRY|LATRINE|编号|文字|标注|家具|洁具|厨卫)",
    re.I,
)
_RE_STAIR_LAYER = re.compile(r"(?:STAIR|STRS|楼梯|楼[、,，]?电?梯|梯段|踏步)", re.I)
_RE_STAIR_EXCLUDE = re.compile(r"(?:TEXT|TXT|DIM|NOTE|ANNO|HATCH|SYMB|文字|标注)", re.I)
_RE_RAIL_LAYER = re.compile(r"(?:RAIL|HDRL|栏杆|扶手|护栏|栏板)", re.I)
_RE_RAIL_EXCLUDE = re.compile(r"(?:TEXT|TXT|DIM|NOTE|ANNO|HATCH|锚固|无障碍|洁具|文字|标注)", re.I)
_RE_CURT_LAYER = re.compile(r"(?:CURT|幕墙)", re.I)
_RE_FURN_LAYER = re.compile(r"(?:FURN|LVTRY|LATRINE|EQPM|EQUIP|家具|洁具|厨卫|设备|绿化|树|无障碍)", re.I)

_RE_DOOR_BLOCK = re.compile(r"(?:DorLib|DOOR2D|DOOR|木门|防火门|推拉门|弹簧门|平开门|门)", re.I)
_RE_DOOR_BLOCK_EXCLUDE = re.compile(r"(?:APDOOR|电梯|隔断|厕|卫)", re.I)
_RE_WIN_BLOCK = re.compile(r"(?:WINLIB|WIN2D|WINDOW|飘窗|推拉窗|平开窗|百叶窗|窗)", re.I)

_RE_OPENING_MARK = re.compile(
    r"^(?:FM|GFM|JFM|BFM|TLM|ZCM|HM|SM|WM|QM|TM|XM|CM|ZM|GM|BM|KM|AM|YM|PM|DM|LM|JM|MM|MLC|MC|MQ|TLC|LC|GC|BC|BY|PC|AC|XC|TC|JC|FC|KC|C|M)"
    r"[甲乙丙丁]?[-_]?\d{1,4}(?:\.\d{2})?[a-zA-Z'′]?[甲乙丙丁]?反?(?:[-_][a-zA-Z0-9]+)?$",
    re.I,
)


def _parse_mark_with_sill(mark: str, dw_schedule: Dict[str, Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Decode opening marks including sill-suffixed codes like C1215.12 (W=1200, H=1500, sill=1200)."""
    clean = re.sub(r"\s+", "", mark).upper()
    if not clean:
        return None
    # Special Chinese CAD format: Cwwhh.ss (e.g. C3930.00 -> W=3900, H=3000, sill=0; C1215.12 -> sill=1200)
    m_sill = re.match(r"^([A-Z]+[甲乙丙丁]?)(\d{2})(\d{2})\.(\d{2})[A-Z'′]?$", clean)
    if m_sill:
        kind = classify_opening_mark(m_sill.group(1))
        w = int(m_sill.group(2)) * 100.0
        h = int(m_sill.group(3)) * 100.0
        sill = int(m_sill.group(4)) * 100.0
        if 400.0 <= w <= 9500.0 and 400.0 <= h <= 6000.0 and 0.0 <= sill <= 3000.0:
            return {"mark": mark, "kind": kind, "width_mm": w, "height_mm": h, "sill_mm": sill, "source": "mark_sill"}
    return infer_opening_dims_from_mark(clean, dw_schedule)


def _extract_raw_wall_strips(clipped: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[int]]:
    """Extract 2D wall strips from parallel line pairs and thin closed wall polylines."""
    wall_segs = [
        (x1, y1, x2, y2, h)
        for x1, y1, x2, y2, layer, lt, h in clipped["segments"]
        if _RE_WALL_LAYER.search(layer) and not _RE_WALL_EXCLUDE.search(layer)
    ]
    strips, dom_w = pair_parallel_segments(
        wall_segs,
        min_width=60.0,
        max_width=550.0,
        min_length=80.0,
        prefer_multiple_of_5=True,
        max_dominant=6,
    )

    # Also capture thin closed wall rectangles drawn as single closed polylines on wall layers (if missed by pairing)
    existing_polys = [polygon_to_valid_ring(s["points"]) for s in strips]
    existing_polys = [p for p in existing_polys if p is not None]
    for pts, layer, lt, h in clipped["closed_polys"]:
        if not (_RE_WALL_LAYER.search(layer) and not _RE_WALL_EXCLUDE.search(layer)):
            continue
        p = polygon_to_valid_ring(pts)
        if p is None or p.area < 8000.0:
            continue
        mrr = p.minimum_rotated_rectangle
        if not isinstance(mrr, Polygon) or p.area < 0.90 * mrr.area:
            continue
        coords = list(mrr.exterior.coords)
        e0 = (coords[1][0] - coords[0][0], coords[1][1] - coords[0][1])
        e1 = (coords[2][0] - coords[1][0], coords[2][1] - coords[1][1])
        l0, l1 = math.hypot(*e0), math.hypot(*e1)
        w, L = (l0, l1) if l0 <= l1 else (l1, l0)
        if not (60.0 <= w <= 500.0 and L >= 150.0):
            continue
        # Skip if already mostly covered by paired strips
        if any(p.intersection(ep).area > 0.65 * p.area for ep in existing_polys if p.intersects(ep)):
            continue
        if l0 >= l1:
            p0 = (0.5 * (coords[0][0] + coords[3][0]), 0.5 * (coords[0][1] + coords[3][1]))
            p1 = (0.5 * (coords[1][0] + coords[2][0]), 0.5 * (coords[1][1] + coords[2][1]))
            ang = math.degrees(math.atan2(e0[1], e0[0])) % 180.0
        else:
            p0 = (0.5 * (coords[0][0] + coords[1][0]), 0.5 * (coords[0][1] + coords[1][1]))
            p1 = (0.5 * (coords[3][0] + coords[2][0]), 0.5 * (coords[3][1] + coords[2][1]))
            ang = math.degrees(math.atan2(e1[1], e1[0])) % 180.0
        rad = math.radians(ang)
        c, s = math.cos(rad), math.sin(rad)
        u0, u1 = sorted((p0[0] * c + p0[1] * s, p1[0] * c + p1[1] * s))
        vm = 0.5 * ((p0[1] + p1[1]) * c - (p0[0] + p1[0]) * s)
        strips.append(
            {
                "p0": (round(p0[0], 2), round(p0[1], 2)),
                "p1": (round(p1[0], 2), round(p1[1], 2)),
                "length": round(L, 2),
                "width": round(w, 2),
                "width_nom": int(round(w / 5.0) * 5),
                "angle_deg": round(ang, 2),
                "u_lo": round(u0, 2),
                "u_hi": round(u1, 2),
                "v_mid": round(vm, 2),
                "points": [(round(x, 2), round(y, 2)) for x, y in list(mrr.exterior.coords)[:-1]],
                "handles": [h],
            }
        )
        existing_polys.append(p)

    return strips, dom_w


def _compute_arch_footprint(wall_strips: List[Dict[str, Any]], openings: List[Dict[str, Any]]) -> Optional[Polygon]:
    """Build closed building floor footprint polygon from walls + window/door spans."""
    lines: List[LineString] = []
    polys: List[Polygon] = []
    for item in wall_strips + openings:
        p0, p1 = item["p0"], item["p1"]
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        L = math.hypot(dx, dy)
        if L < 50.0:
            continue
        ux, uy = dx / L, dy / L
        # Extend slightly (400 mm) to bridge column corners and form closed building enclosure
        lines.append(LineString([(p0[0] - ux * 400.0, p0[1] - uy * 400.0), (p1[0] + ux * 400.0, p1[1] + uy * 400.0)]))
        if "points" in item:
            p = polygon_to_valid_ring(item["points"])
            if p is not None:
                polys.append(p)
    if len(lines) < 3:
        return None
    try:
        unioned = unary_union(lines)
        rooms = [p for p in polygonize(unioned) if p.area >= 0.4e6]
        if rooms:
            fp = unary_union(rooms + polys).buffer(120.0).buffer(-120.0)
            if not fp.is_empty:
                return fp
    except Exception:
        pass
    return None


def _extract_openings(
    clipped: Dict[str, Any],
    wall_strips: List[Dict[str, Any]],
    dw_schedule: Dict[str, Dict[str, Any]],
    storey_h_mm: float,
) -> List[Dict[str, Any]]:
    """Detect doors, windows, and curtain walls by fusing window line-pairs, door swing arcs,
    door/window INSERT blocks, opening mark texts, and wall-gap snapping.
    """
    # Compute typical wall thickness for default opening depth
    wall_thk_mode = 200.0
    if wall_strips:
        wall_thk_mode = float(Counter(s["width_nom"] for s in wall_strips).most_common(1)[0][0])

    # Helper: snap an opening candidate to nearby collinear wall strip (returns refined angle, thickness, v_mid)
    def nearest_wall_axis(cx: float, cy: float, max_dist: float = 450.0) -> Optional[Dict[str, Any]]:
        best = None
        best_d = max_dist
        pt = Point(cx, cy)
        for ws in wall_strips:
            # Distance to infinite line + extended segment
            p0, p1 = ws["p0"], ws["p1"]
            dx, dy = p1[0] - p0[0], p1[1] - p0[1]
            L = math.hypot(dx, dy)
            if L < 50.0:
                continue
            ux, uy = dx / L, dy / L
            # Extend by 4000mm to check collinearity across a door/window gap
            ext_line = LineString([(p0[0] - ux * 4000.0, p0[1] - uy * 4000.0), (p1[0] + ux * 4000.0, p1[1] + uy * 4000.0)])
            d = ext_line.distance(pt)
            if d < best_d:
                best_d = d
                best = ws
        return best

    raw_windows: List[Dict[str, Any]] = []
    raw_doors: List[Dict[str, Any]] = []

    # --- 1. Window INSERT blocks ($WINLIB2D$, $TCHSYS$WIN2D, etc.) ---
    for ins in clipped["inserts"]:
        if _RE_FURN_LAYER.search(ins["layer"]):
            continue
        if _RE_WIN_BLOCK.search(ins["name"]):
            bb = ins["bbox"]
            bw, bh = bb[2] - bb[0], bb[3] - bb[1]
            L, T = (bw, bh) if bw >= bh else (bh, bw)
            if 350.0 <= L <= 15000.0 and 20.0 <= T <= 600.0:
                cx, cy = 0.5 * (bb[0] + bb[2]), 0.5 * (bb[1] + bb[3])
                if bw >= bh:
                    p0, p1, ang = (bb[0], cy), (bb[2], cy), 0.0
                else:
                    p0, p1, ang = (cx, bb[1]), (cx, bb[3]), 90.0
                raw_windows.append(
                    {
                        "kind": "window",
                        "p0": p0,
                        "p1": p1,
                        "center": (cx, cy),
                        "width_mm": round(L, 1),
                        "thickness_mm": max(120.0, min(400.0, T if T >= 100.0 else wall_thk_mode)),
                        "angle_deg": ang,
                        "source": "win_block",
                        "handle": ins["handle"],
                    }
                )

    # --- 2. Parallel window / sliding-door line envelopes on WINDOW / A-Wind / 0A-B-D&W layers ---
    # Cluster ALL parallel lines (3-4 pane lines + outer frame lines) of each opening and take the FULL
    # transverse envelope [v_min, v_max] so 3-line sliding doors / windows center on exact wall mid-plane!
    win_segs = [
        (x1, y1, x2, y2, h)
        for x1, y1, x2, y2, layer, lt, h in clipped["segments"]
        if _RE_WIN_LAYER.search(layer)
        and not _RE_CURT_LAYER.search(layer)
        and not _RE_WIN_EXCLUDE.search(layer)
        and not _RE_FURN_LAYER.search(layer)
    ]
    if len(win_segs) >= 2:
        by_ang_w: Dict[float, List[Tuple[float, float, float, str]]] = defaultdict(list)
        for x1, y1, x2, y2, h in win_segs:
            L = math.hypot(x2 - x1, y2 - y1)
            if not (350.0 <= L <= 18000.0):
                continue
            ang = math.degrees(math.atan2(y2 - y1, x2 - x1)) % 180.0
            if ang > 179.5:
                ang = 0.0
            q_ang = round(ang * 2.0) / 2.0
            rad = math.radians(q_ang)
            c, s = math.cos(rad), math.sin(rad)
            u1, u2 = sorted((x1 * c + y1 * s, x2 * c + y2 * s))
            v = 0.5 * ((y1 + y2) * c - (x1 + x2) * s)
            by_ang_w[q_ang].append((v, u1, u2, h))

        env_cands: List[Dict[str, Any]] = []
        for q_ang, rows in by_ang_w.items():
            rad = math.radians(q_ang)
            c, s = math.cos(rad), math.sin(rad)
            # First merge strictly touching/overlapping collinear pieces on same v (within 3mm, gap <= 4mm so adjacent windows don't fuse!)
            rows.sort(key=lambda r: (r[0], r[1]))
            m_rows: List[Tuple[float, float, float, str]] = []
            for v, u0, u1, h in rows:
                if m_rows and abs(v - m_rows[-1][0]) <= 3.0 and u0 <= m_rows[-1][2] + 4.0:
                    pv, pu0, pu1, ph = m_rows[-1]
                    m_rows[-1] = (0.5 * (pv + v), min(pu0, u0), max(pu1, u1), ph)
                else:
                    m_rows.append((v, u0, u1, h))

            # Build connected components of parallel lines overlapping along u and within 300mm transversely
            n_r = len(m_rows)
            adj: List[List[int]] = [[] for _ in range(n_r)]
            for i in range(n_r):
                va, ua0, ua1, _ = m_rows[i]
                la = ua1 - ua0
                for j in range(i + 1, n_r):
                    vb, ub0, ub1, _ = m_rows[j]
                    dv = vb - va
                    if dv > 300.0:
                        break
                    if dv < 15.0:
                        continue
                    ov = min(ua1, ub1) - max(ua0, ub0)
                    lb = ub1 - ub0
                    if ov >= max(250.0, 0.45 * min(la, lb)) and ov >= 0.25 * max(la, lb):
                        adj[i].append(j)
                        adj[j].append(i)

            vis = [False] * n_r
            for i in range(n_r):
                if vis[i] or not adj[i]:
                    continue
                comp = []
                q = [i]
                vis[i] = True
                while q:
                    cur = q.pop()
                    comp.append(m_rows[cur])
                    for nb in adj[cur]:
                        if not vis[nb]:
                            vis[nb] = True
                            q.append(nb)
                # Guard against chaining across two different walls (> 450mm total thickness): keep tightest window band
                comp.sort(key=lambda r: r[0])
                v_min = comp[0][0]
                v_max = comp[-1][0]
                if v_max - v_min > 450.0:
                    # Split into sub-bands of <= 350mm thickness
                    sub_bands: List[List[tuple]] = [[comp[0]]]
                    for r in comp[1:]:
                        if r[0] - sub_bands[-1][0][0] <= 350.0:
                            sub_bands[-1].append(r)
                        else:
                            sub_bands.append([r])
                else:
                    sub_bands = [comp]

                for band in sub_bands:
                    if len(band) < 2:
                        continue
                    bv0 = band[0][0]
                    bv1 = band[-1][0]
                    thick = bv1 - bv0
                    if not (35.0 <= thick <= 450.0):
                        continue
                    # Longitudinal span from full-length outer frame lines (avoid inner short sash ticks shrinking span!)
                    max_l = max(r[2] - r[1] for r in band)
                    long_lines = [r for r in band if (r[2] - r[1]) >= 0.70 * max_l]
                    if len(long_lines) < 2:
                        long_lines = band
                    # Recompute envelope from long lines when available (gives exact wall-face center!)
                    ev0 = min(r[0] for r in long_lines)
                    ev1 = max(r[0] for r in long_lines)
                    if 35.0 <= ev1 - ev0 <= 450.0:
                        bv0, bv1, thick = ev0, ev1, ev1 - ev0
                    u_lo = float(np.median([r[1] for r in long_lines]))
                    u_hi = float(np.median([r[2] for r in long_lines]))
                    length = u_hi - u_lo
                    if not (350.0 <= length <= 18000.0):
                        continue
                    vm = 0.5 * (bv0 + bv1)
                    p0 = (round(u_lo * c - vm * s, 2), round(u_lo * s + vm * c, 2))
                    p1 = (round(u_hi * c - vm * s, 2), round(u_hi * s + vm * c, 2))
                    corners = [
                        (round(u_lo * c - bv0 * s, 2), round(u_lo * s + bv0 * c, 2)),
                        (round(u_hi * c - bv0 * s, 2), round(u_hi * s + bv0 * c, 2)),
                        (round(u_hi * c - bv1 * s, 2), round(u_hi * s + bv1 * c, 2)),
                        (round(u_lo * c - bv1 * s, 2), round(u_lo * s + bv1 * c, 2)),
                    ]
                    env_cands.append(
                        {
                            "p0": p0,
                            "p1": p1,
                            "length": round(length, 1),
                            "width": round(thick, 1),
                            "n_lines": len(band),
                            "angle_deg": q_ang,
                            "points": corners,
                            "handle": long_lines[0][3],
                        }
                    )

        # Build polygons of already-detected $WINLIB2D$ window blocks & wall strips for accurate overlap dedup!
        raw_win_polys = []
        for rw in raw_windows:
            ang_r = math.radians(rw["angle_deg"])
            nx_r, ny_r = -math.sin(ang_r), math.cos(ang_r)
            ht_r = 0.5 * max(120.0, rw["thickness_mm"])
            rp0, rp1 = rw["p0"], rw["p1"]
            rp = polygon_to_valid_ring(
                [
                    (rp0[0] - ht_r * nx_r, rp0[1] - ht_r * ny_r),
                    (rp1[0] - ht_r * nx_r, rp1[1] - ht_r * ny_r),
                    (rp1[0] + ht_r * nx_r, rp1[1] + ht_r * ny_r),
                    (rp0[0] + ht_r * nx_r, rp0[1] + ht_r * ny_r),
                ]
            )
            if rp is not None:
                raw_win_polys.append((rw["angle_deg"], rp))

        wall_polys_chk = [polygon_to_valid_ring(w["points"]) for w in wall_strips]
        wall_polys_chk = [wp for wp in wall_polys_chk if wp is not None]

        w_polys_used: List[Tuple[Dict[str, Any], Polygon]] = []
        env_cands.sort(key=lambda s: -s["length"])
        for ws in env_cands:
            p = polygon_to_valid_ring(ws["points"])
            if p is None:
                continue
            cx = 0.5 * (ws["p0"][0] + ws["p1"][0])
            cy = 0.5 * (ws["p0"][1] + ws["p1"][1])
            dup = False
            for prev, pp in w_polys_used:
                if abs((prev["angle_deg"] - ws["angle_deg"] + 90) % 180 - 90) > 10.0:
                    continue
                if p.buffer(120.0).intersects(pp):
                    if pp.buffer(120.0).intersection(p).area > 0.4 * min(p.area, pp.area):
                        dup = True
                        break
            if dup:
                continue
            # Reject if already covered by ANY $WINLIB2D$ block (handles multi-window spans & prevents double-counting!)
            if any(
                abs((rang - ws["angle_deg"] + 90) % 180 - 90) <= 10.0
                and p.buffer(150.0).intersects(rp)
                and p.buffer(150.0).intersection(rp).area > 0.30 * min(p.area, rp.area)
                for rang, rp in raw_win_polys
            ):
                continue
            # Reject plain 2-line wall-thickness bands on WINDOW layer that heavily overlap existing continuous walls!
            if ws["n_lines"] == 2 and ws["width"] >= 160.0:
                if any(p.intersects(wp) and p.intersection(wp).area > 0.55 * p.area for wp in wall_polys_chk):
                    continue
            near_w = nearest_wall_axis(cx, cy, max_dist=600.0)
            if near_w is None and ws["length"] < 1500.0:
                continue
            thk = near_w["width"] if near_w is not None else max(150.0, ws["width"])
            w_polys_used.append((ws, p))
            raw_windows.append(
                {
                    "kind": "window",
                    "p0": ws["p0"],
                    "p1": ws["p1"],
                    "center": (cx, cy),
                    "width_mm": ws["length"],
                    "thickness_mm": round(thk, 1),
                    "angle_deg": ws["angle_deg"],
                    "source": "win_lines",
                    "n_lines": ws["n_lines"],
                    "handle": ws["handle"],
                }
            )

    # --- 3. Door swing ARCs (90-degree arcs, radius 500..1500 mm) ---
    swing_arcs: List[Dict[str, Any]] = []
    for arc in clipped["arcs"]:
        if _RE_FURN_LAYER.search(arc["layer"]):
            continue
        r = arc["radius"]
        if not (480.0 <= r <= 1550.0):
            continue
        # Check sweep angle ~ 90 degrees (accept 65..115 degrees)
        sweep = (arc["end_deg"] - arc["start_deg"]) % 360.0
        if sweep > 180.0:
            sweep = 360.0 - sweep
        if not (65.0 <= sweep <= 118.0):
            continue
        # Must be on door/window/wall/0/D&W layer (not random curved furniture/pipes)
        if not (_RE_WIN_LAYER.search(arc["layer"]) or _RE_WALL_LAYER.search(arc["layer"]) or arc["layer"] == "0"):
            continue
        cx, cy = arc["center"]
        ps, pe = arc["p_start"], arc["p_end"]
        # Determine which arc endpoint lies along the wall opening (the other sticks out into the room as the open door leaf!)
        # Test midpoint of [C, ps] vs [C, pe] against wall alignment!
        ms = (0.5 * (cx + ps[0]), 0.5 * (cy + ps[1]))
        me = (0.5 * (cx + pe[0]), 0.5 * (cy + pe[1]))
        ws_s = nearest_wall_axis(ms[0], ms[1], max_dist=500.0)
        ws_e = nearest_wall_axis(me[0], me[1], max_dist=500.0)
        ang_s = math.degrees(math.atan2(ps[1] - cy, ps[0] - cx)) % 180.0
        ang_e = math.degrees(math.atan2(pe[1] - cy, pe[0] - cx)) % 180.0

        def score_end(ws_hit, ang_seg, mid_pt):
            if ws_hit is None:
                return 1e6
            da = abs((ws_hit["angle_deg"] - ang_seg + 90.0) % 180.0 - 90.0)
            # Check lateral distance to wall centerline
            p0w, p1w = ws_hit["p0"], ws_hit["p1"]
            L = max(1.0, math.hypot(p1w[0] - p0w[0], p1w[1] - p0w[1]))
            ux, uy = (p1w[0] - p0w[0]) / L, (p1w[1] - p0w[1]) / L
            lat = abs((mid_pt[0] - p0w[0]) * (-uy) + (mid_pt[1] - p0w[1]) * ux)
            return da * 20.0 + lat

        sc_s = score_end(ws_s, ang_s, ms)
        sc_e = score_end(ws_e, ang_e, me)
        if min(sc_s, sc_e) > 650.0:
            continue
        if sc_s <= sc_e:
            jamb, w_hit, ang = ps, ws_s, ang_s
        else:
            jamb, w_hit, ang = pe, ws_e, ang_e
        swing_arcs.append(
            {
                "hinge": (cx, cy),
                "jamb": jamb,
                "radius": r,
                "angle_deg": ang,
                "thickness_mm": w_hit["width"] if w_hit else wall_thk_mode,
                "handle": arc["handle"],
                "used": False,
            }
        )

    # Merge paired facing double-door swing arcs (jambs touch within 180 mm and collinear!)
    for i, a in enumerate(swing_arcs):
        if a["used"]:
            continue
        paired = False
        for j in range(i + 1, len(swing_arcs)):
            b = swing_arcs[j]
            if b["used"]:
                continue
            if abs((a["angle_deg"] - b["angle_deg"] + 90.0) % 180.0 - 90.0) > 12.0:
                continue
            if math.hypot(a["jamb"][0] - b["jamb"][0], a["jamb"][1] - b["jamb"][1]) <= 200.0:
                # Double door spanning hinge_a -> hinge_b!
                p0, p1 = a["hinge"], b["hinge"]
                w = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
                if 900.0 <= w <= 3600.0:
                    a["used"] = True
                    b["used"] = True
                    paired = True
                    raw_doors.append(
                        {
                            "kind": "door",
                            "p0": p0,
                            "p1": p1,
                            "center": (0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])),
                            "width_mm": round(w, 1),
                            "thickness_mm": round(a["thickness_mm"], 1),
                            "angle_deg": math.degrees(math.atan2(p1[1] - p0[1], p1[0] - p0[0])) % 180.0,
                            "source": "double_arc",
                            "handle": a["handle"],
                        }
                    )
                    break
        if not paired:
            a["used"] = True
            p0, p1 = a["hinge"], a["jamb"]
            raw_doors.append(
                {
                    "kind": "door",
                    "p0": p0,
                    "p1": p1,
                    "center": (0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])),
                    "width_mm": round(a["radius"], 1),
                    "thickness_mm": round(a["thickness_mm"], 1),
                    "angle_deg": a["angle_deg"],
                    "source": "single_arc",
                    "handle": a["handle"],
                }
            )

    # --- 4. Door INSERT blocks not already covered by swing arcs (e.g. sliding doors, pocket doors, $TCHSYS$DOOR2D) ---
    for ins in clipped["inserts"]:
        if _RE_FURN_LAYER.search(ins["layer"]):
            continue
        if not _RE_DOOR_BLOCK.search(ins["name"]) or _RE_DOOR_BLOCK_EXCLUDE.search(ins["name"]):
            continue
        bb = ins["bbox"]
        bw, bh = bb[2] - bb[0], bb[3] - bb[1]
        max_d = max(bw, bh)
        if not (550.0 <= max_d <= 4500.0):
            continue
        cx, cy = 0.5 * (bb[0] + bb[2]), 0.5 * (bb[1] + bb[3])
        if any(math.hypot(cx - d["center"][0], cy - d["center"][1]) < max(500.0, max_d * 0.65) for d in raw_doors):
            continue
        # Snap to nearest wall axis
        near_w = nearest_wall_axis(cx, cy, max_dist=max_d * 0.8 + 300.0)
        if near_w is None:
            continue
        ang = near_w["angle_deg"]
        rad = math.radians(ang)
        ux, uy = math.cos(rad), math.sin(rad)
        # Project center onto wall centerline
        p0w = near_w["p0"]
        t_proj = (cx - p0w[0]) * ux + (cy - p0w[1]) * uy
        proj_c = (p0w[0] + t_proj * ux, p0w[1] + t_proj * uy)
        if any(math.hypot(proj_c[0] - d["center"][0], proj_c[1] - d["center"][1]) < 400.0 for d in raw_doors):
            continue
        w_est = max_d if min(bw, bh) < 500.0 else max_d  # sliding door thin bbox vs swing door square bbox
        raw_doors.append(
            {
                "kind": "door",
                "p0": (proj_c[0] - 0.5 * w_est * ux, proj_c[1] - 0.5 * w_est * uy),
                "p1": (proj_c[0] + 0.5 * w_est * ux, proj_c[1] + 0.5 * w_est * uy),
                "center": proj_c,
                "width_mm": round(w_est, 1),
                "thickness_mm": round(near_w["width"], 1),
                "angle_deg": ang,
                "source": "door_block",
                "handle": ins["handle"],
            }
        )

    # Deduplicate doors/windows detected by BOTH win_lines and door_arcs (do NOT suppress a wide MLC curtain wall because of a narrow door inside it!)
    filtered_wins: List[Dict[str, Any]] = []
    for w in raw_windows:
        if any(
            math.hypot(w["center"][0] - d["center"][0], w["center"][1] - d["center"][1]) < 450.0
            and w["width_mm"] <= d["width_mm"] + 450.0
            for d in raw_doors
        ):
            continue
        filtered_wins.append(w)

    # Deduplicate doors internally (also reject phantom perpendicular open-door-leaf candidates sharing a hinge!)
    dedup_doors: List[Dict[str, Any]] = []
    raw_doors.sort(key=lambda d: (0 if "arc" in d["source"] else 1, -d["width_mm"]))
    for d in raw_doors:
        if any(math.hypot(d["center"][0] - k["center"][0], d["center"][1] - k["center"][1]) < 400.0 for k in dedup_doors):
            continue
        # Reject perpendicular phantom leaf sharing an endpoint/hinge with an already accepted door
        is_phantom_leaf = False
        for k in dedup_doors:
            da = abs((d["angle_deg"] - k["angle_deg"] + 90.0) % 180.0 - 90.0)
            if da >= 70.0 and abs(d["width_mm"] - k["width_mm"]) <= 250.0:
                min_end_d = min(
                    math.hypot(ep1[0] - ep2[0], ep1[1] - ep2[1])
                    for ep1 in (d["p0"], d["p1"])
                    for ep2 in (k["p0"], k["p1"])
                )
                if min_end_d <= 320.0:
                    is_phantom_leaf = True
                    break
        if is_phantom_leaf:
            continue
        dedup_doors.append(d)

    all_openings = dedup_doors + filtered_wins

    # CRITICAL GEOMETRIC SNAP: snap every door/window opening transversely onto its host wall centerline!
    # Eliminates 80..100mm shifts from $WINLIB2D$ exterior sill projections and flush-mounted window frames.
    for op in all_openings:
        cx, cy = op["center"]
        ang = op["angle_deg"]
        rad = math.radians(ang)
        c, s = math.cos(rad), math.sin(rad)
        best_w = None
        best_lat = 420.0
        ou0 = op["p0"][0] * c + op["p0"][1] * s
        ou1 = op["p1"][0] * c + op["p1"][1] * s
        if ou0 > ou1:
            ou0, ou1 = ou1, ou0
        ov = cy * c - cx * s
        for ws in wall_strips:
            if abs((ws["angle_deg"] - ang + 90.0) % 180.0 - 90.0) > 8.0:
                continue
            # Check longitudinal proximity (adjacent jamb or overlapping wall within 3500mm)
            w_rad = math.radians(ws["angle_deg"])
            wc, ws_s = math.cos(w_rad), math.sin(w_rad)
            proj_u0 = op["p0"][0] * wc + op["p0"][1] * ws_s
            proj_u1 = op["p1"][0] * wc + op["p1"][1] * ws_s
            if proj_u0 > proj_u1:
                proj_u0, proj_u1 = proj_u1, proj_u0
            long_gap = max(ws["u_lo"] - proj_u1, proj_u0 - ws["u_hi"], 0.0)
            if long_gap > 3500.0:
                continue
            proj_v = cy * wc - cx * ws_s
            lat = abs(proj_v - ws["v_mid"])
            if lat < best_lat:
                best_lat = lat
                best_w = ws
        if best_w is not None:
            w_rad = math.radians(best_w["angle_deg"])
            wc, ws_s = math.cos(w_rad), math.sin(w_rad)
            u0 = op["p0"][0] * wc + op["p0"][1] * ws_s
            u1 = op["p1"][0] * wc + op["p1"][1] * ws_s
            vm = best_w["v_mid"]
            op["p0"] = (round(u0 * wc - vm * ws_s, 2), round(u0 * ws_s + vm * wc, 2))
            op["p1"] = (round(u1 * wc - vm * ws_s, 2), round(u1 * ws_s + vm * wc, 2))
            op["center"] = (0.5 * (op["p0"][0] + op["p1"][0]), 0.5 * (op["p0"][1] + op["p1"][1]))
            op["angle_deg"] = best_w["angle_deg"]
            op["thickness_mm"] = best_w["width"]

    # --- 5. Associate Opening Mark Texts (M0921, FM乙1521, C1818, C1215.12, MQ1, C1, M1...) ---
    marks: List[Dict[str, Any]] = []
    for txt, tx, ty, th, trot, layer, h in clipped["texts"]:
        clean = txt.strip()
        if len(clean) > 16 or not _RE_OPENING_MARK.fullmatch(clean):
            continue
        parsed = _parse_mark_with_sill(clean, dw_schedule)
        if parsed is None:
            continue
        marks.append(dict(parsed, x=tx, y=ty, layer=layer, handle=h, used=False))

    # Global 1-to-1 greedy matching of geometric openings to opening marks (prevents 1 door mark flipping 5 windows!)
    match_cands: List[Tuple[float, int, int]] = []
    for oi, op in enumerate(all_openings):
        cx, cy = op["center"]
        for mi, mk in enumerate(marks):
            d = math.hypot(mk["x"] - cx, mk["y"] - cy)
            if d > 2200.0:
                continue
            mk_cat = "door" if mk["kind"] == "door" else "window"
            if op["kind"] == "window" and mk_cat == "door":
                if op["source"] == "win_block" or abs(mk["width_mm"] - op["width_mm"]) > 220.0:
                    continue
                if any(math.hypot(mk["x"] - d_op["center"][0], mk["y"] - d_op["center"][1]) < d + 200.0 for d_op in dedup_doors):
                    continue
            kind_pen = 0.0 if mk_cat == op["kind"] else 1000.0
            w_pen = abs(mk["width_mm"] - op["width_mm"]) * 0.5
            sc = d + kind_pen + w_pen
            if sc < 2600.0:
                match_cands.append((sc, oi, mi))

    match_cands.sort(key=lambda z: z[0])
    matched_op = set()
    for sc, oi, mi in match_cands:
        if oi in matched_op or marks[mi]["used"]:
            continue
        matched_op.add(oi)
        best_m = marks[mi]
        best_m["used"] = True
        op = all_openings[oi]
        cx, cy = op["center"]
        op["mark"] = best_m["mark"]
        op["kind"] = best_m["kind"]
        op["height_mm"] = best_m["height_mm"]
        op["sill_mm"] = best_m["sill_mm"]
        op["sill_source"] = best_m.get("source", "")
        if abs(best_m["width_mm"] - op["width_mm"]) <= 350.0:
            rad = math.radians(op["angle_deg"])
            ux, uy = math.cos(rad), math.sin(rad)
            hw = 0.5 * best_m["width_mm"]
            op["width_mm"] = best_m["width_mm"]
            op["p0"] = (cx - hw * ux, cy - hw * uy)
            op["p1"] = (cx + hw * ux, cy + hw * uy)
        elif best_m["kind"] == "curtainwall" and best_m["width_mm"] > op["width_mm"] + 350.0:
            # Wide curtain-wall assembly (e.g. MLC6330 split by an entrance door inside it):
            # expand along host wall line up to enclosing collinear wall jambs if gap matches mark width!
            rad = math.radians(op["angle_deg"])
            ux, uy = math.cos(rad), math.sin(rad)
            oc_u = cx * ux + cy * uy
            ov = cy * ux - cx * uy
            left_jamb = None
            right_jamb = None
            for ws in wall_strips:
                if abs((ws["angle_deg"] - op["angle_deg"] + 90.0) % 180.0 - 90.0) > 8.0:
                    continue
                if abs(ws["v_mid"] - ov) > ws["width"] + 250.0:
                    continue
                w_rad = math.radians(ws["angle_deg"])
                w_u0 = ws["p0"][0] * ux + ws["p0"][1] * uy
                w_u1 = ws["p1"][0] * ux + ws["p1"][1] * uy
                if w_u0 > w_u1:
                    w_u0, w_u1 = w_u1, w_u0
                if w_u1 <= oc_u + 200.0 and (left_jamb is None or w_u1 > left_jamb):
                    left_jamb = w_u1
                if w_u0 >= oc_u - 200.0 and (right_jamb is None or w_u0 < right_jamb):
                    right_jamb = w_u0
            if left_jamb is not None and right_jamb is not None:
                gap_w = right_jamb - left_jamb
                if abs(gap_w - best_m["width_mm"]) <= 400.0:
                    op["p0"] = (round(left_jamb * ux - ov * uy, 2), round(left_jamb * uy + ov * ux, 2))
                    op["p1"] = (round(right_jamb * ux - ov * uy, 2), round(right_jamb * uy + ov * ux, 2))
                    op["center"] = (0.5 * (op["p0"][0] + op["p1"][0]), 0.5 * (op["p0"][1] + op["p1"][1]))
                    op["width_mm"] = round(gap_w, 1)

    default_h = default_window_height(dw_schedule) if enabled("P15") else 1800.0
    for oi, op in enumerate(all_openings):
        if oi in matched_op:
            continue
        op["mark"] = ""
        op["sill_source"] = "default"
        if op["kind"] == "door":
            op["height_mm"] = min(2200.0, storey_h_mm - 300.0)
            op["sill_mm"] = 0.0
        elif op["width_mm"] >= 5000.0:
            # Unmarked bay-spanning glazing (>= 5 m) is a full-height curtain wall, not a 1.8 m punched window
            op["kind"] = "curtainwall"
            op["height_mm"] = round(storey_h_mm, 1)
            op["sill_mm"] = 0.0
        else:
            op["height_mm"] = min(default_h, storey_h_mm - 1100.0)
            op["sill_mm"] = 900.0

    # Prune unlabelled narrow interior partition/toilet stall doors (< 680mm wide without a door mark)
    # and unlabelled plain 2-line window-layer artifacts (real unmarked CAD windows have >= 3 glass/frame lines or a block!)
    all_openings = [
        op for op in all_openings
        if not (op["kind"] == "door" and not op.get("mark") and op["width_mm"] < 680.0)
        and not (
            op["kind"] == "window"
            and not op.get("mark")
            and op.get("source") == "win_lines"
            and op.get("n_lines", 3) <= 2
        )
    ]

    # --- 6. Wall-Gap Recovery for unmatched Opening Marks (catches sliding/glass/curtain walls with no blocks!) ---
    # Find collinear gaps between wall strips
    wall_gaps: List[Dict[str, Any]] = []
    by_ang: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for ws in wall_strips:
        by_ang[round(ws["angle_deg"]) % 180].append(ws)
    for ang, wlist in by_ang.items():
        wlist.sort(key=lambda w: (w["v_mid"], w["u_lo"]))
        rad = math.radians(ang)
        c, s = math.cos(rad), math.sin(rad)
        for i in range(len(wlist)):
            wa = wlist[i]
            for j in range(i + 1, len(wlist)):
                wb = wlist[j]
                if wb["v_mid"] - wa["v_mid"] > 60.0:
                    break
                gap = wb["u_lo"] - wa["u_hi"]
                if 550.0 <= gap <= 8000.0:
                    vm = 0.5 * (wa["v_mid"] + wb["v_mid"])
                    u0, u1 = wa["u_hi"], wb["u_lo"]
                    p0 = (u0 * c - vm * s, u0 * s + vm * c)
                    p1 = (u1 * c - vm * s, u1 * s + vm * c)
                    wall_gaps.append(
                        {
                            "p0": p0,
                            "p1": p1,
                            "center": (0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])),
                            "width_mm": round(gap, 1),
                            "thickness_mm": round(0.5 * (wa["width"] + wb["width"]), 1),
                            "angle_deg": float(ang),
                        }
                    )
                    break

    for mk in marks:
        if mk["used"]:
            continue
        # Check if already covered by an existing opening
        if any(math.hypot(mk["x"] - op["center"][0], mk["y"] - op["center"][1]) < 600.0 for op in all_openings):
            continue
        best_g = None
        best_d = 1800.0
        for g in wall_gaps:
            if abs(g["width_mm"] - mk["width_mm"]) > max(350.0, mk["width_mm"] * 0.25):
                continue
            d = math.hypot(g["center"][0] - mk["x"], g["center"][1] - mk["y"])
            if d < best_d:
                best_d = d
                best_g = g
        if best_g is not None:
            mk["used"] = True
            all_openings.append(
                {
                    "kind": mk["kind"],
                    "mark": mk["mark"],
                    "p0": best_g["p0"],
                    "p1": best_g["p1"],
                    "center": best_g["center"],
                    "width_mm": best_g["width_mm"],
                    "thickness_mm": best_g["thickness_mm"],
                    "angle_deg": best_g["angle_deg"],
                    "height_mm": mk["height_mm"],
                    "sill_mm": mk["sill_mm"],
                    "source": "mark_wall_gap",
                    "handle": mk["handle"],
                }
            )

    # Smart clerestory/high-window sill alignment when sill wasn't explicitly read from schedule/details
    tall_heads = [
        op["sill_mm"] + op["height_mm"]
        for op in all_openings
        if op["kind"] != "door" and op.get("sill_source") in ("mark_sill", "detail_sill") and op["height_mm"] >= 1500.0
    ]
    if not tall_heads:
        tall_heads = [op["height_mm"] for op in all_openings if op["kind"] == "door" and 2400.0 <= op["height_mm"] <= 3200.0]
    head_mode = float(Counter(round(h / 100.0) * 100.0 for h in tall_heads).most_common(1)[0][0]) if tall_heads else 2800.0

    # Clamp opening heights within storey height and build 4-corner rectangles
    final_openings: List[Dict[str, Any]] = []
    for op in all_openings:
        h = float(op["height_mm"])
        op["raw_height_mm"] = round(h, 1)
        sill = float(op["sill_mm"])
        if op["kind"] == "window" and op.get("sill_source") not in ("mark_sill", "detail_sill", "schedule_sill") and h <= 1450.0:
            sill = max(900.0, min(2000.0, head_mode - h))
        if sill + h > storey_h_mm:
            h = max(400.0, storey_h_mm - sill)
        rad = math.radians(op["angle_deg"])
        nx, ny = -math.sin(rad), math.cos(rad)
        ht = 0.5 * max(80.0, min(400.0, op["thickness_mm"]))
        p0, p1 = op["p0"], op["p1"]
        corners = [
            (round(p0[0] - ht * nx, 2), round(p0[1] - ht * ny, 2)),
            (round(p1[0] - ht * nx, 2), round(p1[1] - ht * ny, 2)),
            (round(p1[0] + ht * nx, 2), round(p1[1] + ht * ny, 2)),
            (round(p0[0] + ht * nx, 2), round(p0[1] + ht * ny, 2)),
        ]
        op["height_mm"] = round(h, 1)
        op["sill_mm"] = round(sill, 1)
        op["points"] = corners
        final_openings.append(op)

    return final_openings


def _align_openings_to_overhead_beams(
    openings: List[Dict[str, Any]],
    struct_beams: Optional[Sequence[Dict[str, Any]]],
    z_bot: float,
    z_top: float,
) -> List[Dict[str, Any]]:
    """Cross-discipline Architecture-Structure clash avoidance (窗顶平梁底).

    When a window/curtain-wall sill is NOT explicitly specified in CAD schedule/details/marks and an
    actual structural ceiling beam sits directly overhead, lowers the window head flush to the beam
    soffit so openings never collide with concrete perimeter beams.
    """
    if not struct_beams or not openings:
        return openings
    storey_h = z_top - z_bot
    if storey_h < 2200.0:
        return openings

    ceil_beams: List[Tuple[LineString, float, float, float, float, float]] = []
    for b in struct_beams:
        bz_top = float(b.get("z_top", -1e9))
        if abs(bz_top - z_top) > 250.0:
            continue
        soffit_rel = float(b.get("z_bot", bz_top)) - z_bot
        if not (1800.0 <= soffit_rel <= storey_h - 250.0):
            continue
        bp0, bp1 = b["p0"], b["p1"]
        dx, dy = bp1[0] - bp0[0], bp1[1] - bp0[1]
        blen = math.hypot(dx, dy)
        if blen < 300.0:
            continue
        bang = math.degrees(math.atan2(dy, dx)) % 180.0
        rad = math.radians(bang)
        bc, bs = math.cos(rad), math.sin(rad)
        bu0, bu1 = sorted((bp0[0] * bc + bp0[1] * bs, bp1[0] * bc + bp1[1] * bs))
        bv = 0.5 * ((bp0[1] + bp1[1]) * bc - (bp0[0] + bp1[0]) * bs)
        ceil_beams.append((LineString([bp0, bp1]), bang, soffit_rel, blen, bu0, bu1, bv, bc, bs))

    if not ceil_beams:
        return openings

    out = [dict(op) for op in openings]
    aligned_sills: List[float] = []
    pending_tall_beam_ops: List[Tuple[int, float]] = []  # (idx, soffit_rel)
    pending_multistorey_ops: List[int] = []

    for idx, op in enumerate(out):
        if op["kind"] not in ("window", "curtainwall"):
            continue
        if op.get("sill_source") in ("mark_sill", "detail_sill", "schedule_sill"):
            continue
        raw_h = float(op.get("raw_height_mm", op["height_mm"]))
        sill = float(op["sill_mm"])
        h = float(op["height_mm"])
        op_w = float(op.get("width_mm", 0.0))
        op_ang = float(op.get("angle_deg", 0.0)) % 180.0
        p0, p1 = op["p0"], op["p1"]

        best_soffit: Optional[float] = None
        for _bline, bang, soffit_rel, blen, bu0, bu1, bv, bc, bs in ceil_beams:
            if abs((op_ang - bang + 90.0) % 180.0 - 90.0) > 12.0:
                continue
            ou0, ou1 = sorted((p0[0] * bc + p0[1] * bs, p1[0] * bc + p1[1] * bs))
            ov = 0.5 * ((p0[1] + p1[1]) * bc - (p0[0] + p1[0]) * bs)
            if abs(ov - bv) > 350.0:
                continue
            ov_u = min(ou1, bu1) - max(ou0, bu0)
            if ov_u < max(250.0, 0.35 * min(max(1.0, op_w), blen)):
                continue
            if best_soffit is None or soffit_rel < best_soffit:
                best_soffit = soffit_rel

        if best_soffit is None:
            if op["kind"] == "window" and raw_h > storey_h + 400.0:
                pending_multistorey_ops.append(idx)
            continue

        if op["kind"] == "curtainwall":
            if sill + h > best_soffit + 40.0:
                op["height_mm"] = round(max(400.0, best_soffit - sill), 1)
                op["sill_source"] = "beam_soffit"
        else:
            if sill + raw_h > best_soffit + 40.0:
                if enabled("P15") and not op.get("mark") and op.get("sill_source") == "default":
                    # A guessed height cannot justify lowering a sill or adding a guard.
                    op["height_mm"] = round(max(400.0, best_soffit - sill), 1)
                    op["height_source"] = "default_clipped"
                elif raw_h <= best_soffit + 20.0:
                    new_sill = max(0.0, round(best_soffit - raw_h, 1))
                    op["sill_mm"] = new_sill
                    op["height_mm"] = round(min(raw_h, best_soffit - new_sill), 1)
                    op["sill_source"] = "beam_soffit"
                    aligned_sills.append(new_sill)
                elif raw_h <= storey_h + 200.0:
                    pending_tall_beam_ops.append((idx, best_soffit))

    modal_sill: Optional[float] = None
    if aligned_sills:
        modal_sill = float(Counter(round(s / 50.0) * 50.0 for s in aligned_sills).most_common(1)[0][0])

    for idx, soffit_rel in pending_tall_beam_ops:
        op = out[idx]
        new_sill = modal_sill if (modal_sill is not None and 200.0 <= modal_sill <= 900.0) else 0.0
        op["sill_mm"] = round(new_sill, 1)
        op["height_mm"] = round(max(400.0, soffit_rel - new_sill), 1)
        op["sill_source"] = "beam_soffit"

    if modal_sill is not None and 200.0 <= modal_sill <= 900.0:
        for idx in pending_multistorey_ops:
            op = out[idx]
            if modal_sill < float(op["sill_mm"]):
                op["sill_mm"] = round(modal_sill, 1)
                op["height_mm"] = round(max(400.0, storey_h - modal_sill), 1)
                op["sill_source"] = "beam_soffit"

    return out


def _build_walls_with_openings(
    wall_strips: List[Dict[str, Any]],
    openings: List[Dict[str, Any]],
    z_bot: float,
    z_top: float,
    storey_key: str,
    view_id: str,
) -> List[Dict[str, Any]]:
    """Build 3D walls: punch overlapping openings into left/right/sill/lintel segments AND fill
    sill & lintel walls across window/door gaps where CAD floor plans break wall lines.
    """
    walls_out: List[Dict[str, Any]] = []
    z_h = z_top - z_bot
    if z_h < 200.0:
        return walls_out

    def make_rect_pts(u0: float, u1: float, vm: float, half_t: float, c: float, s: float) -> List[Tuple[float, float]]:
        va, vb = vm - half_t, vm + half_t
        return [
            (round(u0 * c - va * s, 2), round(u0 * s + va * c, 2)),
            (round(u1 * c - va * s, 2), round(u1 * s + va * c, 2)),
            (round(u1 * c - vb * s, 2), round(u1 * s + vb * c, 2)),
            (round(u0 * c - vb * s, 2), round(u0 * s + vb * c, 2)),
        ]

    # Track which openings overlapped an existing continuous wall (so we don't double-emit sill/lintel!)
    punched_openings = set()

    for ws in wall_strips:
        ang = ws["angle_deg"]
        rad = math.radians(ang)
        c, s = math.cos(rad), math.sin(rad)
        u_lo, u_hi = ws["u_lo"], ws["u_hi"]
        vm = ws["v_mid"]
        ht = 0.5 * ws["width"]

        # Find openings aligned with and overlapping this wall strip
        cuts: List[Tuple[float, float, float, float, int]] = []  # (cut_u0, cut_u1, op_z0, op_z1, op_idx)
        for oidx, op in enumerate(openings):
            if abs((op["angle_deg"] - ang + 90.0) % 180.0 - 90.0) > 10.0:
                continue
            ocx, ocy = op["center"]
            ov = ocy * c - ocx * s
            if abs(ov - vm) > ht + 180.0:
                continue
            ou0 = op["p0"][0] * c + op["p0"][1] * s
            ou1 = op["p1"][0] * c + op["p1"][1] * s
            if ou0 > ou1:
                ou0, ou1 = ou1, ou0
            ov_lo = max(u_lo, ou0)
            ov_hi = min(u_hi, ou1)
            if ov_hi - ov_lo >= 150.0:
                cuts.append((ov_lo, ov_hi, z_bot + op["sill_mm"], z_bot + op["sill_mm"] + op["height_mm"], oidx))
                punched_openings.add(oidx)

        if not cuts:
            walls_out.append(
                {
                    "category": "wall",
                    "storey": storey_key,
                    "points": ws["points"],
                    "z_bot": round(z_bot, 1),
                    "z_top": round(z_top, 1),
                    "width_mm": ws["width"],
                    "view_id": view_id,
                    "handle": ws["handles"][0],
                }
            )
            continue

        # Sort cuts along wall axis and split into full-height solids + sill + lintel walls
        cuts.sort(key=lambda x: x[0])
        cur_u = u_lo
        for cu0, cu1, oz0, oz1, oidx in cuts:
            if cu0 > cur_u + 40.0:
                walls_out.append(
                    {
                        "category": "wall",
                        "storey": storey_key,
                        "points": make_rect_pts(cur_u, cu0, vm, ht, c, s),
                        "z_bot": round(z_bot, 1),
                        "z_top": round(z_top, 1),
                        "width_mm": ws["width"],
                        "view_id": view_id,
                        "handle": ws["handles"][0],
                    }
                )
            # Sill wall below opening
            if oz0 - z_bot >= 100.0 and cu1 - cu0 >= 100.0:
                walls_out.append(
                    {
                        "category": "wall",
                        "storey": storey_key,
                        "points": make_rect_pts(cu0, cu1, vm, ht, c, s),
                        "z_bot": round(z_bot, 1),
                        "z_top": round(oz0, 1),
                        "width_mm": ws["width"],
                        "view_id": view_id,
                        "handle": ws["handles"][0] + ":sill",
                    }
                )
            # Lintel/spandrel wall above opening
            if z_top - oz1 >= 100.0 and cu1 - cu0 >= 100.0:
                walls_out.append(
                    {
                        "category": "wall",
                        "storey": storey_key,
                        "points": make_rect_pts(cu0, cu1, vm, ht, c, s),
                        "z_bot": round(oz1, 1),
                        "z_top": round(z_top, 1),
                        "width_mm": ws["width"],
                        "view_id": view_id,
                        "handle": ws["handles"][0] + ":lintel",
                    }
                )
            cur_u = max(cur_u, cu1)
        if u_hi > cur_u + 40.0:
            walls_out.append(
                {
                    "category": "wall",
                    "storey": storey_key,
                    "points": make_rect_pts(cur_u, u_hi, vm, ht, c, s),
                    "z_bot": round(z_bot, 1),
                    "z_top": round(z_top, 1),
                    "width_mm": ws["width"],
                    "view_id": view_id,
                    "handle": ws["handles"][0],
                }
            )

    # For openings situated in a wall GAP (typical Chinese CAD where walls break at windows/doors!),
    # emit the real under-window sill wall & over-door/window lintel wall!
    for oidx, op in enumerate(openings):
        if oidx in punched_openings or op["kind"] == "curtainwall":
            continue
        oz0 = z_bot + op["sill_mm"]
        oz1 = oz0 + op["height_mm"]
        if oz0 - z_bot >= 120.0:
            walls_out.append(
                {
                    "category": "wall",
                    "storey": storey_key,
                    "points": op["points"],
                    "z_bot": round(z_bot, 1),
                    "z_top": round(oz0, 1),
                    "width_mm": op["thickness_mm"],
                    "view_id": view_id,
                    "handle": op["handle"] + ":gap_sill",
                }
            )
        if z_top - oz1 >= 120.0:
            walls_out.append(
                {
                    "category": "wall",
                    "storey": storey_key,
                    "points": op["points"],
                    "z_bot": round(oz1, 1),
                    "z_top": round(z_top, 1),
                    "width_mm": op["thickness_mm"],
                    "view_id": view_id,
                    "handle": op["handle"] + ":gap_lintel",
                }
            )

    return walls_out


def _extract_stairs_and_stair_railings(
    clipped: Dict[str, Any],
    z_bot: float,
    z_top: float,
    storey_key: str,
    view_id: str,
    is_top_floor: bool = False,
    has_penthouse: bool = False,
    wall_strips: Optional[List[Dict[str, Any]]] = None,
    stair_rail_h_mm: float = 950.0,
    floor_num: int = 1,
    has_wall_mounted_handrail: bool = False,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Polygon], List[Dict[str, Any]]]:
    """Detect stair flights (equidistant parallel tread combs), mid-landings, stair railings,
    stairwell void polygons, and reusable 2-flight stairwell templates from an architectural plan view.
    """
    storey_h = z_top - z_bot
    if storey_h < 1800.0:
        return [], [], [], []

    # Locate '上' / '下' directional markers in the view FIRST (also guides non-stair-layer comb recovery!)
    up_pts = [(tx, ty) for txt, tx, ty, th, tr, l, h in clipped["texts"] if txt.strip() in ("上", "UP")]
    dn_pts = [(tx, ty) for txt, tx, ty, th, tr, l, h in clipped["texts"] if txt.strip() in ("下", "DN", "DOWN")]
    updn_pts = up_pts + dn_pts

    def _detect_flight_combs_from_segments(seg_iterable) -> Tuple[List[Dict[str, Any]], Dict[float, List[Tuple[float, float, float]]]]:
        raw_stair_by_ang: Dict[float, List[Tuple[float, float, float, str]]] = defaultdict(list)
        for x1, y1, x2, y2, layer, lt, h in seg_iterable:
            L = math.hypot(x2 - x1, y2 - y1)
            if not (80.0 <= L <= 5500.0):
                continue
            ang = math.degrees(math.atan2(y2 - y1, x2 - x1)) % 180.0
            if ang > 179.0:
                ang = 0.0
            q_ang = round(ang * 2.0) / 2.0
            rad = math.radians(q_ang)
            c, s = math.cos(rad), math.sin(rad)
            u1, u2 = sorted((x1 * c + y1 * s, x2 * c + y2 * s))
            v = 0.5 * ((y1 + y2) * c - (x1 + x2) * s)
            raw_stair_by_ang[q_ang].append((v, u1, u2, h))

        tread_segs: Dict[float, List[Tuple[float, float, float, float, float, str]]] = defaultdict(list)
        risers_map: Dict[float, List[Tuple[float, float, float]]] = defaultdict(list)
        for q_ang, segs_in in raw_stair_by_ang.items():
            v_groups: List[List[Tuple[float, float, float, str]]] = []
            for seg in sorted(segs_in, key=lambda r: r[0]):
                if not v_groups or seg[0] - v_groups[-1][-1][0] > 8.0:
                    v_groups.append([seg])
                else:
                    v_groups[-1].append(seg)
            for vg in v_groups:
                vg.sort(key=lambda r: r[1])
                merged_v: List[Tuple[float, float, float, str]] = []
                for v, u1, u2, h in vg:
                    if merged_v and u1 <= merged_v[-1][2] + 380.0 and (max(merged_v[-1][2], u2) - merged_v[-1][1]) <= 2600.0:
                        prev_len = merged_v[-1][2] - merged_v[-1][1]
                        cur_len = u2 - u1
                        if prev_len >= 850.0 and cur_len >= 850.0 and u1 > merged_v[-1][2] + 20.0:
                            merged_v.append((v, u1, u2, h))
                        else:
                            pv, pu1, pu2, ph = merged_v[-1]
                            merged_v[-1] = (0.5 * (pv + v), min(pu1, u1), max(pu2, u2), ph)
                    else:
                        merged_v.append((v, u1, u2, h))
                for v, u1, u2, h in merged_v:
                    L = u2 - u1
                    risers_map[q_ang].append((v, u1, u2))
                    if 800.0 <= L <= 2600.0:
                        tread_segs[q_ang].append((0.5 * (u1 + u2), L, v, u1, u2, h))

        found_flights: List[Dict[str, Any]] = []
        for q_ang, segs in tread_segs.items():
            if len(segs) < 4:
                continue
            rad = math.radians(q_ang)
            c, s = math.cos(rad), math.sin(rad)
            segs.sort(key=lambda r: (r[0], r[1]))
            lanes: List[List[tuple]] = []
            for sg in segs:
                placed = False
                for lane in lanes:
                    ref = lane[0]
                    if abs(sg[0] - ref[0]) <= 150.0 and abs(sg[1] - ref[1]) <= 220.0:
                        lane.append(sg)
                        placed = True
                        break
                if not placed:
                    lanes.append([sg])
            for lane in lanes:
                if len(lane) < 4:
                    continue
                lane.sort(key=lambda r: r[2])
                uniq = [lane[0]]
                for sg in lane[1:]:
                    if sg[2] - uniq[-1][2] >= 60.0:
                        uniq.append(sg)
                if len(uniq) < 4:
                    continue
                runs: List[List[tuple]] = [[uniq[0]]]
                for sg in uniq[1:]:
                    dv = sg[2] - runs[-1][-1][2]
                    if 210.0 <= dv <= 350.0:
                        runs[-1].append(sg)
                    else:
                        runs.append([sg])
                for run in runs:
                    if len(run) < 4:
                        continue
                    dvs = [run[k + 1][2] - run[k][2] for k in range(len(run) - 1)]
                    med_dv = float(np.median(dvs))
                    if not (220.0 <= med_dv <= 340.0) or float(np.std(dvs)) > 25.0:
                        continue
                    u_lo = float(np.median([r[3] for r in run]))
                    u_hi = float(np.median([r[4] for r in run]))
                    v_lo = run[0][2]
                    v_hi = run[-1][2]
                    width = u_hi - u_lo
                    run_len = v_hi - v_lo
                    if run_len < 900.0 or run_len > 7000.0:
                        continue
                    p_start = (0.5 * (u_lo + u_hi) * c - v_lo * s, 0.5 * (u_lo + u_hi) * s + v_lo * c)
                    p_end = (0.5 * (u_lo + u_hi) * c - v_hi * s, 0.5 * (u_lo + u_hi) * s + v_hi * c)
                    corners = [
                        (round(u_lo * c - v_lo * s, 2), round(u_lo * s + v_lo * c, 2)),
                        (round(u_hi * c - v_lo * s, 2), round(u_hi * s + v_lo * c, 2)),
                        (round(u_hi * c - v_hi * s, 2), round(u_hi * s + v_hi * c, 2)),
                        (round(u_lo * c - v_hi * s, 2), round(u_lo * s + v_hi * c, 2)),
                    ]
                    found_flights.append(
                        {
                            "tread_angle": q_ang,
                            "c": c,
                            "s": s,
                            "u_lo": u_lo,
                            "u_hi": u_hi,
                            "v_lo": v_lo,
                            "v_hi": v_hi,
                            "width_mm": round(width, 1),
                            "run_len_mm": round(run_len, 1),
                            "tread_mm": round(med_dv, 1),
                            "n_treads": len(run) - 1,
                            "p_start": p_start,
                            "p_end": p_end,
                            "center": (0.5 * (p_start[0] + p_end[0]), 0.5 * (p_start[1] + p_end[1])),
                            "poly": Polygon(corners),
                            "corners": corners,
                            "used": False,
                        }
                    )
        return found_flights, risers_map

    # Primary pass: segments on stair layers
    stair_layer_segs = [
        seg for seg in clipped["segments"]
        if _RE_STAIR_LAYER.search(seg[4]) and not _RE_STAIR_EXCLUDE.search(seg[4])
    ]
    raw_flights, all_riser_lines = _detect_flight_combs_from_segments(stair_layer_segs)

    # Secondary pass (general non-STAIR-layer recovery!): around any '上'/'下' marker not covered by a stair-layer flight,
    # run the same strict equidistant tread-comb detector on all non-wall/non-furniture/non-dim layers (catches stairs drawn
    # on layers like DOOR_FIRE or 0 in real CAD files!).
    if updn_pts:
        uncovered_markers = [
            mp for mp in updn_pts
            if not any(math.hypot(mp[0] - f["center"][0], mp[1] - f["center"][1]) < 4500.0 for f in raw_flights)
        ]
        if uncovered_markers:
            non_stair_skip = re.compile(r"WALL|墙|FURN|LVTRY|LATRINE|EQPM|AXIS|GRID|DOTE|DIM|TEXT|TXT|NOTE|HATCH|SYMB|家具|洁具|轴|标注|文字", re.I)
            local_segs = [
                seg for seg in clipped["segments"]
                if not non_stair_skip.search(seg[4])
                and any(
                    abs(0.5 * (seg[0] + seg[2]) - mp[0]) <= 7500.0 and abs(0.5 * (seg[1] + seg[3]) - mp[1]) <= 7500.0
                    for mp in uncovered_markers
                )
            ]
            extra_flights, extra_risers = _detect_flight_combs_from_segments(local_segs)
            for ef in extra_flights:
                # Confirm comb lies genuinely near an uncovered 上/下 marker (<= 5500 mm)
                if any(math.hypot(ef["center"][0] - mp[0], ef["center"][1] - mp[1]) <= 5500.0 for mp in uncovered_markers):
                    raw_flights.append(ef)
            for q_ang, rlist in extra_risers.items():
                all_riser_lines[q_ang].extend(rlist)

    if not raw_flights:
        return [], [], [], []

    # Deduplicate overlapping flights
    raw_flights.sort(key=lambda f: -f["n_treads"])
    flights: List[Dict[str, Any]] = []
    for f in raw_flights:
        if any(f["poly"].intersection(k["poly"]).area > 0.5 * min(f["poly"].area, k["poly"].area) for k in flights):
            continue
        flights.append(f)

    stairs_out: List[Dict[str, Any]] = []
    templates_out: List[Dict[str, Any]] = []
    railings_out: List[Dict[str, Any]] = []
    stair_voids: List[Polygon] = []

    def emit_stair_railing_for_flight(
        p0: Tuple[float, float],
        p1: Tuple[float, float],
        z0: float,
        z1: float,
        u_edge_offset: float,
        c: float,
        s: float,
        n_steps: int = 10,
        is_wall_handrail: bool = False,
    ) -> None:
        # Place sloped stair guardrail aligned with tread nosing line (z0 + 0.85*rise -> z1, CAD-parsed height);
        # when CAD explicitly specifies 楼梯靠墙扶手 (wall-mounted stair handrail), emit slim 110mm handrail bar at top!
        rise = (z1 - z0) / max(4, int(n_steps))
        rp0 = (round(p0[0] + u_edge_offset * c, 2), round(p0[1] + u_edge_offset * s, 2))
        rp1 = (round(p1[0] + u_edge_offset * c, 2), round(p1[1] + u_edge_offset * s, 2))
        if is_wall_handrail:
            bar_h = 110.0
            z_off = max(0.0, stair_rail_h_mm - bar_h)
            railings_out.append(
                {
                    "category": "railing",
                    "storey": storey_key,
                    "p0": rp0,
                    "p1": rp1,
                    "z0": round(z0 + 0.85 * rise + z_off, 1),
                    "z1": round(z1 + z_off, 1),
                    "height_mm": bar_h,
                    "thickness_mm": 50.0,
                    "via": "stair_flight",
                    "view_id": view_id,
                }
            )
        else:
            railings_out.append(
                {
                    "category": "railing",
                    "storey": storey_key,
                    "p0": rp0,
                    "p1": rp1,
                    "z0": round(z0 + 0.85 * rise, 1),
                    "z1": round(z1, 1),
                    "height_mm": round(stair_rail_h_mm, 1),
                    "thickness_mm": 55.0,
                    "via": "stair_flight",
                    "view_id": view_id,
                }
            )

    # Pair adjacent switchback flights (same tread angle, overlapping v-range, lateral gap up to 1600 mm for wide wells!)
    for i, fa in enumerate(flights):
        if fa["used"]:
            continue
        partner = None
        best_gap = 1650.0
        for j in range(i + 1, len(flights)):
            fb = flights[j]
            if fb["used"]:
                continue
            if abs((fa["tread_angle"] - fb["tread_angle"] + 90.0) % 180.0 - 90.0) > 6.0:
                continue
            ov_v = min(fa["v_hi"], fb["v_hi"]) - max(fa["v_lo"], fb["v_lo"])
            if ov_v < 0.35 * min(fa["run_len_mm"], fb["run_len_mm"]):
                continue
            gap_u = max(fb["u_lo"] - fa["u_hi"], fa["u_lo"] - fb["u_hi"])
            if -100.0 <= gap_u < best_gap:
                best_gap = gap_u
                partner = fb

        c, s = fa["c"], fa["s"]
        if partner is not None:
            fa["used"] = True
            partner["used"] = True
            f_left, f_right = (fa, partner) if fa["u_lo"] <= partner["u_lo"] else (partner, fa)
            med_dv = 0.5 * (f_left["tread_mm"] + f_right["tread_mm"])
            v_lo = min(f_left["v_lo"], f_right["v_lo"])
            v_hi = max(f_left["v_hi"], f_right["v_hi"])
            u_min = f_left["u_lo"]
            u_max = f_right["u_hi"]

            # On storey-height transitions (e.g. tall 5.1 m ground floor -> 3.9 m upper floor), a floor plan draws
            # both the longer incoming flight from below and the shorter outgoing flight upward.
            # If the two flights differ by >= 2 treads and the shorter flight matches this storey's expected half-run
            # significantly better, align the floor-entry end to the shorter outgoing flight!
            trimmed_to_shorter = False
            len_l = f_left["v_hi"] - f_left["v_lo"]
            len_r = f_right["v_hi"] - f_right["v_lo"]
            if abs(len_l - len_r) >= 2.0 * med_dv and min(len_l, len_r) >= 1800.0:
                exp_run = max(1600.0, (0.5 * storey_h / 160.0 - 1.0) * med_dv)
                shorter = f_left if len_l < len_r else f_right
                longer = f_right if len_l < len_r else f_left
                s_len = shorter["v_hi"] - shorter["v_lo"]
                l_len = longer["v_hi"] - longer["v_lo"]
                if abs(s_len - exp_run) + 400.0 < abs(l_len - exp_run):
                    v_lo = shorter["v_lo"]
                    v_hi = shorter["v_hi"]
                    trimmed_to_shorter = True

            # Probe for missing start/end riser lines (often drawn full-width u_min..u_max > 2600mm,
            # or on beam/slab landing edge 1 tread past the interior comb!)
            probe_lines = list(all_riser_lines.get(fa["tread_angle"], ()))
            for x1, y1, x2, y2, layer, lt, h in clipped["segments"]:
                if _RE_STAIR_EXCLUDE.search(layer):
                    continue
                L = math.hypot(x2 - x1, y2 - y1)
                if not (800.0 <= L <= 6000.0):
                    continue
                ang = math.degrees(math.atan2(y2 - y1, x2 - x1)) % 180.0
                if abs((ang - fa["tread_angle"] + 90.0) % 180.0 - 90.0) > 4.0:
                    continue
                u1, u2 = sorted((x1 * c + y1 * s, x2 * c + y2 * s))
                v_seg = 0.5 * ((y1 + y2) * c - (x1 + x2) * s)
                if min(u2, u_max) - max(u1, u_min) >= 0.70 * min(f_left["width_mm"], f_right["width_mm"]):
                    probe_lines.append((v_seg, u1, u2))

            def has_riser_at(v_target: float) -> bool:
                for vp, pu1, pu2 in probe_lines:
                    if abs(vp - v_target) <= 35.0:
                        ov_l = min(pu2, f_left["u_hi"]) - max(pu1, f_left["u_lo"])
                        ov_r = min(pu2, f_right["u_hi"]) - max(pu1, f_right["u_lo"])
                        if ov_l >= 0.40 * f_left["width_mm"] or ov_r >= 0.40 * f_right["width_mm"]:
                            return True
                return False

            # Extend up to 4 treads at either end if a real riser line sits at the exact tread pitch
            # (skip when unequal flights were intentionally trimmed to the shorter outgoing flight!)
            if not trimmed_to_shorter:
                for _ in range(4):
                    if has_riser_at(v_lo - med_dv):
                        v_lo -= med_dv
                    else:
                        break
                for _ in range(4):
                    if has_riser_at(v_hi + med_dv):
                        v_hi += med_dv
                    else:
                        break

            # Snap flight outer edges outward to enclosing stairwell wall inner faces (when within 5..110 mm)!
            # CAD stair tread lines often stop 30..60 mm short of the stairwell wall because of stringer/plaster lines.
            if wall_strips:
                run_ang = (fa["tread_angle"] + 90.0) % 180.0
                best_left_snap = None
                best_right_snap = None
                for ws in wall_strips:
                    if abs((ws["angle_deg"] - run_ang + 90.0) % 180.0 - 90.0) > 8.0:
                        continue
                    # Project wall endpoints along run axis (-s, c) and lateral axis (c, s)
                    wv0 = -ws["p0"][0] * s + ws["p0"][1] * c
                    wv1 = -ws["p1"][0] * s + ws["p1"][1] * c
                    if wv0 > wv1:
                        wv0, wv1 = wv1, wv0
                    if min(wv1, v_hi) - max(wv0, v_lo) < 0.35 * max(1.0, v_hi - v_lo):
                        continue
                    wu = 0.5 * ((ws["p0"][0] + ws["p1"][0]) * c + (ws["p0"][1] + ws["p1"][1]) * s)
                    w_inner_right = wu + 0.5 * ws["width"]
                    w_inner_left = wu - 0.5 * ws["width"]
                    gap_l = u_min - w_inner_right
                    if 5.0 <= gap_l <= 115.0:
                        if best_left_snap is None or gap_l < (u_min - best_left_snap):
                            best_left_snap = w_inner_right
                    gap_r = w_inner_left - u_max
                    if 5.0 <= gap_r <= 115.0:
                        if best_right_snap is None or gap_r < (best_right_snap - u_max):
                            best_right_snap = w_inner_left
                if best_left_snap is not None:
                    f_left["u_lo"] = best_left_snap
                    f_left["width_mm"] = round(f_left["u_hi"] - f_left["u_lo"], 1)
                    u_min = best_left_snap
                if best_right_snap is not None:
                    f_right["u_hi"] = best_right_snap
                    f_right["width_mm"] = round(f_right["u_hi"] - f_right["u_lo"], 1)
                    u_max = best_right_snap

            # Architectural terminating-stair check (before riser-height normalization):
            # A terminated stairwell ('下' without '上' on floor >= 2) displays the incoming flight from the floor BELOW,
            # so its raw CAD tread geometry must be preserved intact for template propagation to the lower floor!
            raw_cx = 0.5 * (u_min + u_max) * c - 0.5 * (v_lo + v_hi) * s
            raw_cy = 0.5 * (u_min + u_max) * s + 0.5 * (v_lo + v_hi) * c
            raw_has_up = any(math.hypot(ux - raw_cx, uy - raw_cy) < 3500.0 for ux, uy in up_pts)
            raw_has_dn = any(math.hypot(dx - raw_cx, dy - raw_cy) < 3500.0 for dx, dy in dn_pts)
            is_terminated_stair = raw_has_dn and not raw_has_up and (floor_num >= 2) and not (is_top_floor and has_penthouse)

            # GB 50352 §6.8.3 physical riser-height guard: on a storey-height transition (e.g. tall 5.1 m ground floor
            # -> shorter 3.9 m upper floor), an active upper-floor plan often draws the taller incoming flight from below
            # across both lanes, yielding an impossible riser height < 128 mm for the shorter upper storey.
            # Keep the mid-landing edge fixed and trim excess treads at the floor-entry end to standard ~150 mm risers!
            n_obs_treads = max(4, int(round((v_hi - v_lo) / max(180.0, med_dv))))
            obs_rise = (0.5 * storey_h) / (n_obs_treads + 1)
            if (not is_terminated_stair) and obs_rise < 128.0 and storey_h >= 2800.0 and floor_num >= 2:
                target_risers = max(6, int(round((0.5 * storey_h) / 150.0)))
                target_run = max(1800.0, (target_risers - 1) * med_dv)
                p_lo_m = (0.5 * (u_min + u_max) * c - v_lo * s, 0.5 * (u_min + u_max) * s + v_lo * c)
                p_hi_m = (0.5 * (u_min + u_max) * c - v_hi * s, 0.5 * (u_min + u_max) * s + v_hi * c)
                d_lo = min((math.hypot(px - p_lo_m[0], py - p_lo_m[1]) for px, py in updn_pts), default=1e9)
                d_hi = min((math.hypot(px - p_hi_m[0], py - p_hi_m[1]) for px, py in updn_pts), default=1e9)
                if d_lo <= d_hi:
                    v_lo = v_hi - target_run
                else:
                    v_hi = v_lo + target_run

            # Synchronize BOTH paired switchback flights to the full stairwell run [v_lo, v_hi]!
            # Fixes break-line-truncated single flights (e.g. 005/002) BEFORE binding '上'/'下'!
            n_treads_sync = max(5, int(round((v_hi - v_lo) / max(150.0, med_dv))))
            for ff in (f_left, f_right):
                u_mid_f = 0.5 * (ff["u_lo"] + ff["u_hi"])
                ff["v_lo"] = v_lo
                ff["v_hi"] = v_hi
                ff["run_len_mm"] = round(v_hi - v_lo, 1)
                ff["n_treads"] = n_treads_sync
                ff["p_start"] = (u_mid_f * c - v_lo * s, u_mid_f * s + v_lo * c)
                ff["p_end"] = (u_mid_f * c - v_hi * s, u_mid_f * s + v_hi * c)

            z_mid = round(z_bot + 0.5 * storey_h, 1)

            # Determine which flight goes UP (z_bot -> z_mid) using BOTH '上' (bottom of F1) AND '下' (top of F2)!
            f1, f2 = f_left, f_right
            start_at_vlo = True
            best_vote = None
            best_d = 2600.0
            for ux, uy in up_pts:
                for cand_f, end_is_vlo, end_pt in [
                    (f_left, True, f_left["p_start"]),
                    (f_left, False, f_left["p_end"]),
                    (f_right, True, f_right["p_start"]),
                    (f_right, False, f_right["p_end"]),
                ]:
                    d = math.hypot(ux - end_pt[0], uy - end_pt[1])
                    if d < best_d:
                        best_d = d
                        best_vote = (cand_f, end_is_vlo)
            if best_vote is None:
                # Use '下' marker: sits at the floor-landing end of Flight 2 (the OPPOSITE flight from F1, SAME floor end!)
                for dx, dy in dn_pts:
                    for cand_f, end_is_vlo, end_pt in [
                        (f_left, True, f_left["p_start"]),
                        (f_left, False, f_left["p_end"]),
                        (f_right, True, f_right["p_start"]),
                        (f_right, False, f_right["p_end"]),
                    ]:
                        d = math.hypot(dx - end_pt[0], dy - end_pt[1])
                        if d < best_d:
                            best_d = d
                            other_f = f_right if cand_f is f_left else f_left
                            best_vote = (other_f, end_is_vlo)
            if best_vote is not None:
                f1 = best_vote[0]
                f2 = f_right if f1 is f_left else f_left
                start_at_vlo = best_vote[1]

            def flight_endpoints(f: Dict[str, Any], from_vlo: bool) -> Tuple[Tuple[float, float], Tuple[float, float]]:
                return (f["p_start"], f["p_end"]) if from_vlo else (f["p_end"], f["p_start"])

            f1_p0, f1_p1 = flight_endpoints(f1, start_at_vlo)
            f2_p0, f2_p1 = flight_endpoints(f2, not start_at_vlo)

            # Mid-landing slab sits beyond the upper end of f1 (snap to enclosing stairwell wall if within 1100..2200 mm!)
            land_depth = round(min(max(f1["width_mm"], 1250.0), 1850.0), 1)
            if wall_strips:
                u_mid = 0.5 * (u_min + u_max)
                best_wd = None
                for ws in wall_strips:
                    # Wall parallel to stair treads (closing the back of the landing!)
                    if abs((ws["angle_deg"] - fa["tread_angle"] + 90.0) % 180.0 - 90.0) > 10.0:
                        continue
                    w_pts_u = [ws["p0"][0] * c + ws["p0"][1] * s, ws["p1"][0] * c + ws["p1"][1] * s]
                    if max(w_pts_u) < u_min + 200.0 or min(w_pts_u) > u_max - 200.0:
                        continue
                    w_v = 0.5 * ((ws["p0"][1] + ws["p1"][1]) * c - (ws["p0"][0] + ws["p1"][0]) * s)
                    dist_v = (w_v - v_hi) if start_at_vlo else (v_lo - w_v)
                    clear_d = dist_v - 0.5 * ws["width"]
                    if 1050.0 <= clear_d <= 2200.0:
                        if best_wd is None or clear_d < best_wd:
                            best_wd = clear_d
                if best_wd is not None:
                    land_depth = round(best_wd, 1)
            if start_at_vlo:
                lv0, lv1 = v_hi, v_hi + land_depth
            else:
                lv0, lv1 = v_lo - land_depth, v_lo
            land_pts = [
                (round(u_min * c - lv0 * s, 2), round(u_min * s + lv0 * c, 2)),
                (round(u_max * c - lv0 * s, 2), round(u_max * s + lv0 * c, 2)),
                (round(u_max * c - lv1 * s, 2), round(u_max * s + lv1 * c, 2)),
                (round(u_min * c - lv1 * s, 2), round(u_min * s + lv1 * c, 2)),
            ]

            # Railing specs: inner stairwell guardrails + outer wall-side handrails!
            # Check for a 3-flight U-shaped stair (三跑楼梯): perpendicular treads spanning the well gap in [lv0, lv1]!
            well_gap = f_right["u_lo"] - f_left["u_hi"]
            mid_flight_info = None
            if well_gap >= 450.0:
                # Look for perpendicular tread lines (parallel to run direction (-s, c)) inside the landing zone!
                perp_ang = (fa["tread_angle"] + 90.0) % 180.0
                mid_us: List[float] = []
                lv_min, lv_max = min(lv0, lv1), max(lv0, lv1)
                for x1, y1, x2, y2, layer, lt, h in clipped["segments"]:
                    if _RE_STAIR_EXCLUDE.search(layer) or _RE_WALL_LAYER.search(layer):
                        continue
                    L_seg = math.hypot(x2 - x1, y2 - y1)
                    if not (0.55 * land_depth <= L_seg <= max(land_depth + 400.0, 2200.0)):
                        continue
                    sang = math.degrees(math.atan2(y2 - y1, x2 - x1)) % 180.0
                    if abs((sang - perp_ang + 90.0) % 180.0 - 90.0) > 6.0:
                        continue
                    sv0 = -x1 * s + y1 * c
                    sv1 = -x2 * s + y2 * c
                    if sv0 > sv1:
                        sv0, sv1 = sv1, sv0
                    if min(sv1, lv_max + 80.0) - max(sv0, lv_min - 80.0) < 0.55 * land_depth:
                        continue
                    su = 0.5 * ((x1 + x2) * c + (y1 + y2) * s)
                    if f_left["u_hi"] - 90.0 <= su <= f_right["u_lo"] + 90.0:
                        mid_us.append(su)
                if len(mid_us) >= 3:
                    mid_us.sort()
                    uniq_mu = [mid_us[0]]
                    for mu in mid_us[1:]:
                        if mu - uniq_mu[-1] >= 60.0:
                            uniq_mu.append(mu)
                    if len(uniq_mu) >= 3:
                        mdvs = [uniq_mu[k + 1] - uniq_mu[k] for k in range(len(uniq_mu) - 1)]
                        if 210.0 <= float(np.median(mdvs)) <= 350.0 and float(np.std(mdvs)) <= 30.0:
                            mid_flight_info = {
                                "u_lo": uniq_mu[0],
                                "u_hi": uniq_mu[-1],
                                "n_treads": len(uniq_mu) - 1,
                                "v_mid": 0.5 * (lv_min + lv_max),
                                "width_mm": round(lv_max - lv_min, 1),
                            }

            def _box_pts(ua: float, ub: float, va: float, vb: float) -> List[Tuple[float, float]]:
                return [
                    (round(ua * c - va * s, 2), round(ua * s + va * c, 2)),
                    (round(ub * c - va * s, 2), round(ub * s + va * c, 2)),
                    (round(ub * c - vb * s, 2), round(ub * s + vb * c, 2)),
                    (round(ua * c - vb * s, 2), round(ua * s + vb * c, 2)),
                ]

            landing_thick = 150.0  # Standard monolithic cast-in-place stair landing slab thickness
            # When stairwell gap is 150..350 mm, balustrade curb/posts mount ~35 mm into the well gap from tread comb edge
            inner_in = 35.0 if 150.0 <= well_gap <= 350.0 else 5.0
            f1_inner = (0.5 * f1["width_mm"] + inner_in) if f1 is f_left else (-0.5 * f1["width_mm"] - inner_in)
            f2_inner = (0.5 * f2["width_mm"] + inner_in) if f2 is f_left else (-0.5 * f2["width_mm"] - inner_in)
            f1_outer = (-0.5 * f1["width_mm"] + 15.0) if f1 is f_left else (0.5 * f1["width_mm"] - 15.0)
            f2_outer = (-0.5 * f2["width_mm"] + 15.0) if f2 is f_left else (0.5 * f2["width_mm"] - 15.0)

            if mid_flight_info is not None:
                # 3-flight U-stair (Flight 1 -> Corner Landing 1 -> Middle Flight -> Corner Landing 2 -> Flight 3)
                n1_r = max(6, f1["n_treads"] + 1)
                nm_r = max(3, mid_flight_info["n_treads"] + 1)
                n2_r = max(6, f2["n_treads"] + 1)
                tot_r = n1_r + nm_r + n2_r
                z_l1 = round(z_bot + storey_h * (n1_r / tot_r), 1)
                z_l2 = round(z_bot + storey_h * ((n1_r + nm_r) / tot_r), 1)
                vm_l = mid_flight_info["v_mid"]
                mu0, mu1 = mid_flight_info["u_lo"], mid_flight_info["u_hi"]
                # Middle flight goes from f1's side toward f2's side
                mf_from_left = f1 is f_left
                mf_p0 = (mu0 * c - vm_l * s, mu0 * s + vm_l * c) if mf_from_left else (mu1 * c - vm_l * s, mu1 * s + vm_l * c)
                mf_p1 = (mu1 * c - vm_l * s, mu1 * s + vm_l * c) if mf_from_left else (mu0 * c - vm_l * s, mu0 * s + vm_l * c)
                flights_list = [
                    {
                        "p0": (round(f1_p0[0], 2), round(f1_p0[1], 2)),
                        "p1": (round(f1_p1[0], 2), round(f1_p1[1], 2)),
                        "width_mm": f1["width_mm"],
                        "n_steps": n1_r,
                        "z_bot": round(z_bot, 1),
                        "z_top": z_l1,
                        "waist_mm": 150.0,
                    },
                    {
                        "p0": (round(mf_p0[0], 2), round(mf_p0[1], 2)),
                        "p1": (round(mf_p1[0], 2), round(mf_p1[1], 2)),
                        "width_mm": mid_flight_info["width_mm"],
                        "n_steps": nm_r,
                        "z_bot": z_l1,
                        "z_top": z_l2,
                        "waist_mm": 150.0,
                    },
                    {
                        "p0": (round(f2_p0[0], 2), round(f2_p0[1], 2)),
                        "p1": (round(f2_p1[0], 2), round(f2_p1[1], 2)),
                        "width_mm": f2["width_mm"],
                        "n_steps": n2_r,
                        "z_bot": z_l2,
                        "z_top": round(z_top, 1),
                        "waist_mm": 150.0,
                    },
                ]
                landings_list = [
                    {"points": _box_pts(f1["u_lo"], f1["u_hi"], lv0, lv1), "z_bot": round(z_l1 - landing_thick, 1), "z_top": z_l1},
                    {"points": _box_pts(f2["u_lo"], f2["u_hi"], lv0, lv1), "z_bot": round(z_l2 - landing_thick, 1), "z_top": z_l2},
                ]
                # Inner open-well railings along all 3 flights + floor-edge well guardrail
                v_inner_m = v_hi if start_at_vlo else v_lo
                mp_r0 = (mu0 * c - v_inner_m * s, mu0 * s + v_inner_m * c) if mf_from_left else (mu1 * c - v_inner_m * s, mu1 * s + v_inner_m * c)
                mp_r1 = (mu1 * c - v_inner_m * s, mu1 * s + v_inner_m * c) if mf_from_left else (mu0 * c - v_inner_m * s, mu0 * s + v_inner_m * c)
                r_specs = [
                    (f1_p0, f1_p1, f1_inner, c, s, 0, False),
                    (mp_r0, mp_r1, 0.0, c, s, 1, False),
                    (f2_p0, f2_p1, f2_inner, c, s, 2, False),
                ]
                v_floor_edge = v_lo if start_at_vlo else v_hi
                landing_rail_spec = (
                    (round((f_left["u_hi"] + 10.0) * c - v_floor_edge * s, 2), round((f_left["u_hi"] + 10.0) * s + v_floor_edge * c, 2)),
                    (round((f_right["u_lo"] - 10.0) * c - v_floor_edge * s, 2), round((f_right["u_lo"] - 10.0) * s + v_floor_edge * c, 2)),
                ) if well_gap >= 300.0 else None
            else:
                # Standard 2-flight switchback stair
                flights_list = [
                    {
                        "p0": (round(f1_p0[0], 2), round(f1_p0[1], 2)),
                        "p1": (round(f1_p1[0], 2), round(f1_p1[1], 2)),
                        "width_mm": f1["width_mm"],
                        "n_steps": max(6, f1["n_treads"] + 1),
                        "z_bot": round(z_bot, 1),
                        "z_top": z_mid,
                        "waist_mm": 150.0,
                    },
                    {
                        "p0": (round(f2_p0[0], 2), round(f2_p0[1], 2)),
                        "p1": (round(f2_p1[0], 2), round(f2_p1[1], 2)),
                        "width_mm": f2["width_mm"],
                        "n_steps": max(6, f2["n_treads"] + 1),
                        "z_bot": z_mid,
                        "z_top": round(z_top, 1),
                        "waist_mm": 150.0,
                    },
                ]
                landings_list = [
                    {
                        "points": land_pts,
                        "z_bot": round(z_mid - landing_thick, 1),
                        "z_top": z_mid,
                    }
                ]
                # Standard 16G101-2 integral cast-in-place stair landing beam (平台梁 TL, 250x300 mm) along flight-bearing edge
                beam_w = min(250.0, max(150.0, 0.25 * land_depth))
                bv0, bv1 = (lv0, lv0 + beam_w) if start_at_vlo else (lv1 - beam_w, lv1)
                landings_list.append(
                    {
                        "points": _box_pts(u_min, u_max, bv0, bv1),
                        "z_bot": round(z_mid - 300.0, 1),
                        "z_top": round(z_mid - landing_thick, 1),
                        "is_landing_beam": True,
                    }
                )
                r_specs = [
                    (f1_p0, f1_p1, f1_outer, c, s, 0, has_wall_mounted_handrail),
                    (f2_p0, f2_p1, f2_outer, c, s, 1, has_wall_mounted_handrail),
                ]
                if well_gap >= 80.0:
                    r_specs.append((f1_p0, f1_p1, f1_inner, c, s, 0, False))
                    r_specs.append((f2_p0, f2_p1, f2_inner, c, s, 1, False))
                else:
                    r_specs.append((f1_p0, f1_p1, f1_inner, c, s, 0, False))
                joint = inner_in if enabled("P17") and well_gap - 20 < 150 else 10.0
                landing_rail_spec = (
                    (round((f_left["u_hi"] + joint) * c - (v_hi if start_at_vlo else v_lo) * s, 2), round((f_left["u_hi"] + joint) * s + (v_hi if start_at_vlo else v_lo) * c, 2)),
                    (round((f_right["u_lo"] - joint) * c - (v_hi if start_at_vlo else v_lo) * s, 2), round((f_right["u_lo"] - joint) * s + (v_hi if start_at_vlo else v_lo) * c, 2)),
                ) if well_gap >= 80.0 else None

            stair_obj = {
                "category": "stair",
                "storey": storey_key,
                "view_id": view_id,
                "flights": flights_list,
                "landings": landings_list,
                "railing_specs": r_specs,
                "landing_rail_spec": landing_rail_spec,
            }
            templates_out.append(stair_obj)

            # Architectural terminating-stair rule: on ANY upper floor (floor_num >= 2, e.g. podium top floor OR
            # building top floor below roof), if a stairwell has '下' (coming up from below) and NO '上'
            # (and is not a top-floor stair entering a penthouse), the stair TERMINATES here — do NOT build a phantom
            # stair going upward! (Still saved in templates_out so the floor below inherits its full geometry!)
            st_cx = 0.5 * (f1_p0[0] + f2_p0[0])
            st_cy = 0.5 * (f1_p0[1] + f2_p0[1])
            has_local_up = any(math.hypot(ux - st_cx, uy - st_cy) < 3500.0 for ux, uy in up_pts)
            has_local_dn = any(math.hypot(dx - st_cx, dy - st_cy) < 3500.0 for dx, dy in dn_pts)
            if has_local_dn and not has_local_up and (floor_num >= 2) and not (is_top_floor and has_penthouse):
                stair_obj["terminated_floor_num"] = floor_num
                stair_obj["terminated_center"] = (st_cx, st_cy)
                continue

            stairs_out.append(stair_obj)

            # Emit stair railings from r_specs using exact flight z_bot/z_top/n_steps
            for spec_r in r_specs:
                rp0_c, rp1_c, u_off, cc, ss, fl_idx = spec_r[:6]
                is_wm = bool(spec_r[6]) if len(spec_r) >= 7 else False
                fl_ref = flights_list[min(fl_idx, len(flights_list) - 1)]
                emit_stair_railing_for_flight(
                    rp0_c, rp1_c, fl_ref["z_bot"], fl_ref["z_top"], u_off, cc, ss, n_steps=fl_ref["n_steps"], is_wall_handrail=is_wm
                )
            if stair_obj["landing_rail_spec"] is not None:
                lp0, lp1 = stair_obj["landing_rail_spec"]
                lz_rail = round(z_top, 1) if mid_flight_info is not None else z_mid
                railings_out.append(
                    {
                        "category": "railing",
                        "storey": storey_key,
                        "p0": lp0,
                        "p1": lp1,
                        "z0": lz_rail,
                        "z1": lz_rail,
                        "height_mm": round(max(stair_rail_h_mm, 900.0 if mid_flight_info is not None else 1050.0), 1),
                        "thickness_mm": 60.0,
                        "via": "stair_landing",
                        "view_id": view_id,
                    }
                )

            # Stairwell void box covering flights + mid-landing (subtracted from floor slab above!)
            sv_v0 = min(v_lo, lv0)
            sv_v1 = max(v_hi, lv1)
            void_poly = Polygon(
                [
                    (u_min * c - sv_v0 * s, u_min * s + sv_v0 * c),
                    (u_max * c - sv_v0 * s, u_max * s + sv_v0 * c),
                    (u_max * c - sv_v1 * s, u_max * s + sv_v1 * c),
                    (u_min * c - sv_v1 * s, u_min * s + sv_v1 * c),
                ]
            )
            if void_poly.is_valid and void_poly.area > 1e6:
                stair_voids.append(void_poly)
        else:
            fa["used"] = True
            has_local_up = any(math.hypot(ux - fa["center"][0], uy - fa["center"][1]) < 3500.0 for ux, uy in up_pts)
            has_local_dn = any(math.hypot(dx - fa["center"][0], dy - fa["center"][1]) < 3500.0 for dx, dy in dn_pts)
            if has_local_dn and not has_local_up and (floor_num >= 2) and not (is_top_floor and has_penthouse):
                templates_out.append({"flights": [], "landings": [], "terminated_floor_num": floor_num, "terminated_center": fa["center"]})
                continue
            z_end = round(z_bot + 0.5 * storey_h, 1) if fa["n_treads"] <= 12 else round(z_top, 1)
            stairs_out.append(
                {
                    "category": "stair",
                    "storey": storey_key,
                    "view_id": view_id,
                    "flights": [
                        {
                            "p0": (round(fa["p_start"][0], 2), round(fa["p_start"][1], 2)),
                            "p1": (round(fa["p_end"][0], 2), round(fa["p_end"][1], 2)),
                            "width_mm": fa["width_mm"],
                            "n_steps": max(5, fa["n_treads"] + 1),
                            "z_bot": round(z_bot, 1),
                            "z_top": z_end,
                            "waist_mm": 150.0,
                        }
                    ],
                    "landings": [],
                }
            )
            emit_stair_railing_for_flight(fa["p_start"], fa["p_end"], z_bot, z_end, 0.5 * fa["width_mm"] - 40.0, c, s)
            stair_voids.append(fa["poly"])

    return stairs_out, railings_out, stair_voids, templates_out


def _parse_railing_heights_from_dxf(arch_scan: Dict[str, Any]) -> Dict[str, Any]:
    """Parse explicit guardrail heights and low-sill guardrail requirements from architectural DXF notes."""
    stair_votes: Counter = Counter()
    plan_votes: Counter = Counter()
    win_votes: Counter = Counter()
    has_low_sill_note = False
    has_wall_mounted_handrail = False

    def _to_mm(s: str) -> Optional[float]:
        try:
            v = float(s.replace("．", ".").replace("O", "0").replace("o", "0"))
        except Exception:
            return None
        if 0.8 <= v <= 1.5:
            return round(v * 1000.0, 1)
        if 800.0 <= v <= 1500.0:
            return round(v, 1)
        return None

    stair_min_votes: Counter = Counter()
    for txt, *_ in arch_scan.get("texts", []):
        if not txt or "栏" not in txt and "扶手" not in txt and "梯段" not in txt:
            continue
        if re.search(r"护窗栏杆|低窗台.{0,16}栏|窗台.{0,14}(?:护栏|栏杆)|窗台不足\s*900", txt):
            has_low_sill_note = True
        if "楼梯靠墙扶手" in txt:
            has_wall_mounted_handrail = True
        for m in re.finditer(r"(?:楼梯栏杆|梯段)[^，,。；;\d]{0,22}(\d{3,4}|\d[．.]\d{1,2}|\d(?![0-9]))", txt):
            val = _to_mm(m.group(1))
            if val is not None and 850.0 <= val <= 1150.0:
                if re.search(r"[≥>=]|不小于|不得小于|不应低于", m.group(0)):
                    stair_min_votes[val] += 1
                else:
                    stair_votes[val] += 1
        for m in re.finditer(r"(?:护窗栏杆|窗台[^。；;]{0,10}(?:护栏|栏杆))[^。；;\d]{0,16}(?:高|高度|h=|H=)?[^。；;\d]{0,4}(\d{3,4}|\d[．.]\d{1,2}|\d(?![0-9]))", txt):
            val = _to_mm(m.group(1))
            if val is not None and 850.0 <= val <= 1250.0:
                win_votes[val] += 1
                plan_votes[val] += 1
        for m in re.finditer(r"(?:防护栏杆|栏杆)[^。；;\d]{0,10}(?:高|高度|不低于)[^。；;\d]{0,4}(\d{3,4}|\d[．.]\d{1,2}|\d(?![0-9]))", txt):
            val = _to_mm(m.group(1))
            if val is not None and 900.0 <= val <= 1250.0:
                plan_votes[val] += 1

    # Prefer explicit stair construction height over generic code-minimum quotes; if absent, default 1000 mm (or 1100 mm if plan notes specify 1100 mm)
    if stair_votes:
        stair_h = float(stair_votes.most_common(1)[0][0])
    elif plan_votes and plan_votes.most_common(1)[0][0] == 1100.0 and stair_min_votes:
        stair_h = 1100.0
    elif stair_min_votes:
        stair_h = float(stair_min_votes.most_common(1)[0][0])
    else:
        stair_h = 1000.0
    win_h = float(win_votes.most_common(1)[0][0]) if win_votes else 900.0
    plan_h = float(plan_votes.most_common(1)[0][0]) if plan_votes else 1050.0
    return {
        "stair_h_mm": stair_h,
        "window_rail_h_mm": win_h,
        "plan_rail_h_mm": plan_h,
        "has_low_sill_note": has_low_sill_note,
        "has_wall_mounted_handrail": has_wall_mounted_handrail,
    }


def _extract_standalone_curtain_walls(
    clipped: Dict[str, Any],
    existing_openings: List[Dict[str, Any]],
    dw_schedule: Dict[str, Dict[str, Any]],
    storey_h: float,
) -> List[Dict[str, Any]]:
    """Extract standalone curtain walls drawn on explicit CURTWALL / 幕墙 layers via outer-envelope band clustering.

    Multi-line curtain wall bands (e.g. 4 parallel lines spaced 67 mm across a 200 mm frame) are grouped
    into a SINGLE outer-envelope strip rather than split into adjacent thin sub-pairs.
    """
    cw_by_ang: Dict[float, List[Tuple[float, float, float, str]]] = defaultdict(list)
    for x1, y1, x2, y2, layer, lt, h in clipped["segments"]:
        if not (_RE_CURT_LAYER.search(layer) and not _RE_WIN_EXCLUDE.search(layer)):
            continue
        L = math.hypot(x2 - x1, y2 - y1)
        if L < 550.0:
            continue
        ang = math.degrees(math.atan2(y2 - y1, x2 - x1)) % 180.0
        if ang > 179.5:
            ang = 0.0
        q_ang = round(ang / 1.0) * 1.0
        rad = math.radians(q_ang)
        c, s = math.cos(rad), math.sin(rad)
        u1, u2 = sorted((x1 * c + y1 * s, x2 * c + y2 * s))
        v = 0.5 * ((y1 + y2) * c - (x1 + x2) * s)
        cw_by_ang[q_ang].append((v, u1, u2, h))

    if not cw_by_ang:
        return []

    # Cluster collinear / parallel lines within 260 mm laterally into single curtain-wall outer envelopes!
    strips: List[Dict[str, Any]] = []
    for q_ang, segs in cw_by_ang.items():
        rad = math.radians(q_ang)
        c, s = math.cos(rad), math.sin(rad)
        segs.sort(key=lambda r: (r[0], r[1]))
        # Merge collinear segments on same v first
        merged: List[Tuple[float, float, float, str]] = []
        for v, u0, u1, h in segs:
            if merged and abs(v - merged[-1][0]) <= 5.0 and u0 <= merged[-1][2] + 30.0:
                pv, pu0, pu1, ph = merged[-1]
                merged[-1] = (0.5 * (pv + v), min(pu0, u0), max(pu1, u1), ph)
            else:
                merged.append((v, u0, u1, h))
        # Group overlapping parallel lines within 260 mm lateral band
        used = [False] * len(merged)
        for i in range(len(merged)):
            if used[i]:
                continue
            va, ua0, ua1, ha = merged[i]
            cluster = [(va, ua0, ua1, ha)]
            used[i] = True
            v_lo_c, v_hi_c = va, va
            u_lo_c, u_hi_c = ua0, ua1
            for j in range(i + 1, len(merged)):
                if used[j]:
                    continue
                vb, ub0, ub1, hb = merged[j]
                if vb - v_lo_c > 280.0:
                    break
                ov = min(u_hi_c, ub1) - max(u_lo_c, ub0)
                if ov >= 0.65 * min(u_hi_c - u_lo_c, ub1 - ub0):
                    cluster.append((vb, ub0, ub1, hb))
                    used[j] = True
                    v_hi_c = max(v_hi_c, vb)
                    u_lo_c = min(u_lo_c, ub0)
                    u_hi_c = max(u_hi_c, ub1)
            w_band = v_hi_c - v_lo_c
            L_band = u_hi_c - u_lo_c
            if len(cluster) >= 2 and 60.0 <= w_band <= 320.0 and L_band >= 600.0:
                vm = 0.5 * (v_lo_c + v_hi_c)
                p0 = (round(u_lo_c * c - vm * s, 2), round(u_lo_c * s + vm * c, 2))
                p1 = (round(u_hi_c * c - vm * s, 2), round(u_hi_c * s + vm * c, 2))
                corners = [
                    (round(u_lo_c * c - v_lo_c * s, 2), round(u_lo_c * s + v_lo_c * c, 2)),
                    (round(u_hi_c * c - v_lo_c * s, 2), round(u_hi_c * s + v_lo_c * c, 2)),
                    (round(u_hi_c * c - v_hi_c * s, 2), round(u_hi_c * s + v_hi_c * c, 2)),
                    (round(u_lo_c * c - v_hi_c * s, 2), round(u_lo_c * s + v_hi_c * c, 2)),
                ]
                strips.append(
                    {
                        "p0": p0,
                        "p1": p1,
                        "points": corners,
                        "width": round(w_band, 1),
                        "length": round(L_band, 1),
                        "angle_deg": q_ang,
                        "handles": [ha],
                    }
                )
    if not strips:
        return []

    # Collect nearby curtain-wall marks (MQ1, MQ5, MLC6330, etc.)
    cw_marks = [
        (txt.strip(), tx, ty)
        for txt, tx, ty, th, tr, l, h in clipped["texts"]
        if re.match(r"^(?:MQ|MLC|BLMQ|GMQ|MQC)\d*[A-Z]?$", txt.strip(), re.I)
    ]
    sched_cw_heights = sorted(
        [
            float(v["height_mm"])
            for v in dw_schedule.values()
            if v.get("kind") == "curtainwall" and 2000.0 <= float(v.get("height_mm", 0.0)) <= storey_h + 100.0
        ],
        reverse=True,
    )

    existing_polys = [polygon_to_valid_ring(op["points"]) for op in existing_openings]
    existing_polys = [p for p in existing_polys if p is not None]

    added: List[Dict[str, Any]] = []
    for st in strips:
        sp = polygon_to_valid_ring(st["points"])
        if sp is None:
            continue
        if any(sp.intersects(ep) and sp.intersection(ep).area > 0.40 * min(sp.area, ep.area) for ep in existing_polys):
            continue
        line = LineString([st["p0"], st["p1"]])
        best_mark = ""
        best_md = 3600.0
        for mt, mtx, mty in cw_marks:
            d = line.distance(Point(mtx, mty))
            if d < best_md:
                best_md = d
                best_mark = mt.upper()
        sill_mm = 0.0
        height_mm = round(max(2400.0, storey_h - 600.0), 1)
        if best_mark and best_mark in dw_schedule:
            sch = dw_schedule[best_mark]
            height_mm = min(storey_h, float(sch["height_mm"]))
            sch_sill = float(sch.get("sill_mm", 0.0))
            sill_mm = 0.0 if (sch_sill + height_mm > storey_h or height_mm >= 2800.0) else sch_sill
        elif sched_cw_heights:
            best_sh = min(sched_cw_heights, key=lambda hh: abs((storey_h - 700.0) - hh))
            if abs((storey_h - 700.0) - best_sh) <= 900.0:
                height_mm = min(storey_h, best_sh)
        cx = 0.5 * (st["p0"][0] + st["p1"][0])
        cy = 0.5 * (st["p0"][1] + st["p1"][1])
        added.append(
            {
                "kind": "curtainwall",
                "mark": best_mark or "CW",
                "points": st["points"],
                "p0": st["p0"],
                "p1": st["p1"],
                "center": (round(cx, 2), round(cy, 2)),
                "angle_deg": st["angle_deg"],
                "width_mm": st["length"],
                "thickness_mm": max(100.0, min(260.0, st["width"])),
                "sill_mm": round(sill_mm, 1),
                "height_mm": round(height_mm, 1),
                "handle": st["handles"][0] + ":curtwall",
            }
        )
        existing_polys.append(sp)
    return added


def _extract_projecting_facade_guardrails(
    clipped: Dict[str, Any],
    footprint: Optional[Polygon],
    existing_railings: List[Dict[str, Any]],
    z_bot: float,
    storey_key: str,
    view_id: str,
    rail_h_mm: float = 900.0,
) -> List[Dict[str, Any]]:
    """Detect projecting triple-line U-shaped facade/window guardrails drawn on generic layers (e.g. layer '0')
    extending 350..1050 mm outside exterior walls and returning to the wall face at both ends.
    """
    if footprint is None or footprint.is_empty:
        return []
    # Collect orthogonal/parallel thin segments lying near the exterior perimeter (outside footprint by 50..1100 mm)
    fp_outer = footprint.buffer(1150.0)
    fp_inner = footprint.buffer(-120.0)
    cand_by_ang: Dict[float, List[Tuple[float, float, float, str]]] = defaultdict(list)
    for x1, y1, x2, y2, layer, lt, h in clipped["segments"]:
        if _RE_WALL_LAYER.search(layer) or _RE_WIN_LAYER.search(layer) or _RE_STAIR_LAYER.search(layer):
            continue
        if _RE_RAIL_EXCLUDE.search(layer) or _RE_FURN_LAYER.search(layer):
            continue
        L = math.hypot(x2 - x1, y2 - y1)
        if not (350.0 <= L <= 14000.0):
            continue
        mx, my = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        pt = Point(mx, my)
        if not fp_outer.contains(pt) or (not fp_inner.is_empty and fp_inner.contains(pt)):
            continue
        ang = math.degrees(math.atan2(y2 - y1, x2 - x1)) % 180.0
        if ang > 179.0:
            ang = 0.0
        q_ang = round(ang / 1.0) * 1.0
        rad = math.radians(q_ang)
        c, s = math.cos(rad), math.sin(rad)
        u1, u2 = sorted((x1 * c + y1 * s, x2 * c + y2 * s))
        v = 0.5 * ((y1 + y2) * c - (x1 + x2) * s)
        cand_by_ang[q_ang].append((v, u1, u2, h))

    # Find triple-parallel bands (3 parallel lines within 40..140 mm total width, spacings 15..80 mm)
    triple_bars: List[Dict[str, Any]] = []
    for q_ang, segs in cand_by_ang.items():
        if len(segs) < 3:
            continue
        segs.sort(key=lambda r: (r[0], r[1]))
        rad = math.radians(q_ang)
        c, s = math.cos(rad), math.sin(rad)
        used_idx = set()
        for i in range(len(segs)):
            if i in used_idx:
                continue
            va, ua0, ua1, _ = segs[i]
            if ua1 - ua0 < 380.0:
                continue
            cluster = [(i, va, ua0, ua1)]
            for j in range(i + 1, len(segs)):
                if j in used_idx:
                    continue
                vb, ub0, ub1, _ = segs[j]
                if vb - va > 140.0:
                    break
                ov = min(ua1, ub1) - max(ua0, ub0)
                if ov >= 0.75 * min(ua1 - ua0, ub1 - ub0):
                    cluster.append((j, vb, ub0, ub1))
            if len(cluster) >= 3:
                # Verify distinct parallel offsets (at least 3 lines separated by >= 15 mm)
                vs_uniq = [cluster[0][1]]
                for item in cluster[1:]:
                    if item[1] - vs_uniq[-1] >= 15.0:
                        vs_uniq.append(item[1])
                if len(vs_uniq) >= 3 and 45.0 <= (vs_uniq[-1] - vs_uniq[0]) <= 140.0:
                    for item in cluster:
                        used_idx.add(item[0])
                    # Centerline of the handrail profile (middle line of the 3 parallel lines)
                    vm = vs_uniq[1] if len(vs_uniq) == 3 else 0.5 * (vs_uniq[0] + vs_uniq[-1])
                    u0 = float(np.median([it[2] for it in cluster]))
                    u1 = float(np.median([it[3] for it in cluster]))
                    p0 = (round(u0 * c - vm * s, 2), round(u0 * s + vm * c, 2))
                    p1 = (round(u1 * c - vm * s, 2), round(u1 * s + vm * c, 2))
                    triple_bars.append(
                        {
                            "ang": q_ang,
                            "p0": p0,
                            "p1": p1,
                            "len": u1 - u0,
                            "line": LineString([p0, p1]),
                            "dist_fp": footprint.distance(LineString([p0, p1])),
                        }
                    )

    if len(triple_bars) < 3:
        return []

    out: List[Dict[str, Any]] = []
    # Match each front triple-bar (length >= 1600 mm, outside footprint by 350..1050 mm) with perpendicular triple-bar return legs at BOTH ends!
    for idx, bar in enumerate(triple_bars):
        if bar["len"] < 1600.0 or not (320.0 <= bar["dist_fp"] <= 1050.0):
            continue
        perp_ang = (bar["ang"] + 90.0) % 180.0
        leg0 = None
        leg1 = None
        for jdx, cand in enumerate(triple_bars):
            if jdx == idx or not (320.0 <= cand["len"] <= 1150.0):
                continue
            if abs((cand["ang"] - perp_ang + 90.0) % 180.0 - 90.0) > 6.0:
                continue
            # Return leg must touch or nearly touch one endpoint of the front bar AND reach near footprint (<= 160 mm)!
            if cand["dist_fp"] > 180.0:
                continue
            d0 = min(math.hypot(cand["p0"][0] - bar["p0"][0], cand["p0"][1] - bar["p0"][1]),
                     math.hypot(cand["p1"][0] - bar["p0"][0], cand["p1"][1] - bar["p0"][1]))
            d1 = min(math.hypot(cand["p0"][0] - bar["p1"][0], cand["p0"][1] - bar["p1"][1]),
                     math.hypot(cand["p1"][0] - bar["p1"][0], cand["p1"][1] - bar["p1"][1]))
            if d0 <= 120.0 and leg0 is None:
                leg0 = cand
            elif d1 <= 120.0 and leg1 is None:
                leg1 = cand
        if leg0 is not None and leg1 is not None:
            for seg_b in (bar, leg0, leg1):
                mx = 0.5 * (seg_b["p0"][0] + seg_b["p1"][0])
                my = 0.5 * (seg_b["p0"][1] + seg_b["p1"][1])
                if any(
                    r["storey"] == storey_key and LineString([r["p0"], r["p1"]]).distance(Point(mx, my)) < 150.0
                    for r in existing_railings + out
                ):
                    continue
                out.append(
                    {
                        "category": "railing",
                        "storey": storey_key,
                        "p0": seg_b["p0"],
                        "p1": seg_b["p1"],
                        "z0": round(z_bot, 1),
                        "z1": round(z_bot, 1),
                        "height_mm": round(rail_h_mm, 1),
                        "thickness_mm": 55.0,
                        "via": "projecting_facade_rail",
                        "view_id": view_id,
                    }
                )
    return out


def _extract_low_sill_window_guardrails(
    openings: List[Dict[str, Any]],
    footprint: Optional[Polygon],
    existing_railings: List[Dict[str, Any]],
    z_bot: float,
    storey_key: str,
    view_id: str,
    rail_h_mm: float = 900.0,
) -> List[Dict[str, Any]]:
    """Per GB 50352 §6.7.7 and explicit CAD 护窗栏杆 notes: emit interior window guardrails for low-sill windows
    (explicit sill <= 600 mm) that do not already have an explicit plan/projecting guardrail nearby.
    """
    if footprint is None or footprint.is_empty:
        return []
    out: List[Dict[str, Any]] = []
    for op in openings:
        if op["kind"] != "window":
            continue
        if op.get("sill_source") == "beam_soffit":
            continue
        if float(op.get("sill_mm", 900.0)) > 600.0:
            continue
        if float(op.get("width_mm", 0.0)) < 600.0:
            continue
        cx, cy = op["center"]
        # Skip if an explicit plan or projecting railing already covers this window
        if any(
            r["storey"] == storey_key and LineString([r["p0"], r["p1"]]).distance(Point(cx, cy)) < 900.0
            for r in existing_railings + out
        ):
            continue
        rad = math.radians(op["angle_deg"])
        nx, ny = -math.sin(rad), math.cos(rad)
        p_plus = Point(cx + 350.0 * nx, cy + 350.0 * ny)
        p_minus = Point(cx - 350.0 * nx, cy - 350.0 * ny)
        in_plus = footprint.contains(p_plus)
        in_minus = footprint.contains(p_minus)
        if in_plus == in_minus:
            # Try a slightly larger probe for exterior corners
            in_plus = footprint.contains(Point(cx + 700.0 * nx, cy + 700.0 * ny))
            in_minus = footprint.contains(Point(cx - 700.0 * nx, cy - 700.0 * ny))
        if in_plus != in_minus:
            sign = 1.0 if in_plus else -1.0
        else:
            # Fallback for recessed walls/courtyards: orient toward the building footprint centroid!
            fpc = footprint.centroid
            dot_c = (fpc.x - cx) * nx + (fpc.y - cy) * ny
            sign = 1.0 if dot_c >= 0.0 else -1.0
        # Place flush on the interior face of the host wall (0.5 * wall thickness inward)
        off = sign * (0.5 * float(op.get("thickness_mm", 200.0)))
        p0 = (round(op["p0"][0] + off * nx, 2), round(op["p0"][1] + off * ny, 2))
        p1 = (round(op["p1"][0] + off * nx, 2), round(op["p1"][1] + off * ny, 2))
        out.append(
            {
                "category": "railing",
                "storey": storey_key,
                "p0": p0,
                "p1": p1,
                "z0": round(z_bot, 1),
                "z1": round(z_bot, 1),
                "height_mm": round(rail_h_mm, 1),
                "thickness_mm": 50.0,
                "via": "low_sill_window_rail",
                "view_id": view_id,
            }
        )
    return out


def _extract_plan_railings(
    clipped: Dict[str, Any],
    z_bot: float,
    storey_key: str,
    view_id: str,
    footprint: Optional[Polygon] = None,
    plan_rail_h_mm: float = 1050.0,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Extract explicit guardrail / handrail runs from railing layers (RAIL, A-Hdrl, 栏杆, etc.).

    Returns (railings, solid_balustrade_walls):
    - Thin double-lines (20..160 mm) and single lines -> IfcRailing
    - Thick masonry/concrete solid balustrades (180..360 mm) on 栏杆/栏板 layers -> low IfcWall (1100 mm)
    """
    rail_segs = [
        (x1, y1, x2, y2, h)
        for x1, y1, x2, y2, layer, lt, h in clipped["segments"]
        if _RE_RAIL_LAYER.search(layer) and not _RE_RAIL_EXCLUDE.search(layer) and not _RE_FURN_LAYER.search(layer)
    ]
    if not rail_segs:
        return [], []

    def is_exterior_non_railing(p0: Tuple[float, float], p1: Tuple[float, float], is_single_line: bool = False) -> bool:
        """Reject site drainage aprons/plaza borders on F1 and floating exterior eaves/cornices on upper floors."""
        if footprint is None:
            return False
        seg = LineString([p0, p1])
        dist = footprint.distance(seg)
        if z_bot <= 100.0:
            # Ground floor: reject site borders/curved plaza steps/entry wing walls outside building footprint
            if dist > 1100.0:
                return True
            if seg.length > 4500.0 and dist > 450.0:
                return True
            if is_single_line:
                mid_dist = footprint.distance(seg.interpolate(0.5, normalized=True))
                end_dist = max(footprint.distance(Point(p0)), footprint.distance(Point(p1)))
                if mid_dist > 450.0 or end_dist > 1100.0:
                    return True
            return False
        # Upper floors: reject floating eaves/cornice lines > 500mm outside building/balcony footprint
        return dist > 500.0

    out: List[Dict[str, Any]] = []
    balustrade_walls: List[Dict[str, Any]] = []
    # Pair double-lines up to 360 mm so thick solid masonry balustrades (180..360 mm) are cleanly separated from thin guardrails!
    pairs, _ = pair_parallel_segments(
        rail_segs,
        min_width=20.0,
        max_width=360.0,
        min_length=400.0,
        prefer_multiple_of_5=False,
        max_dominant=8,
    )
    used_handles = set()
    for pr in pairs:
        used_handles.update(pr["handles"])
        if is_exterior_non_railing(pr["p0"], pr["p1"]):
            continue
        if pr["width"] >= 175.0:
            # Solid masonry/concrete corridor balustrade -> low wall (height 1100 mm)
            balustrade_walls.append(
                {
                    "category": "wall",
                    "storey": storey_key,
                    "points": pr["points"],
                    "z_bot": round(z_bot, 1),
                    "z_top": round(z_bot + 1100.0, 1),
                    "width_mm": pr["width"],
                    "view_id": view_id,
                    "handle": pr["handles"][0] + ":balustrade",
                }
            )
            continue
        out.append(
            {
                "category": "railing",
                "storey": storey_key,
                "p0": pr["p0"],
                "p1": pr["p1"],
                "z0": round(z_bot, 1),
                "z1": round(z_bot, 1),
                "height_mm": round(plan_rail_h_mm, 1),
                "thickness_mm": max(50.0, min(120.0, pr["width"])),
                "via": "plan_rail_pair",
                "view_id": view_id,
            }
        )

    # Also capture single-line railings (length >= 600 mm) not already paired as thin railings or thick balustrades
    bal_polys = [polygon_to_valid_ring(bw["points"]) for bw in balustrade_walls]
    bal_polys = [bp for bp in bal_polys if bp is not None]
    for x1, y1, x2, y2, h in rail_segs:
        if h in used_handles:
            continue
        L = math.hypot(x2 - x1, y2 - y1)
        if not (600.0 <= L <= 30000.0):
            continue
        p0, p1 = (round(x1, 2), round(y1, 2)), (round(x2, 2), round(y2, 2))
        if is_exterior_non_railing(p0, p1, is_single_line=True):
            continue
        mx, my = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        if any(LineString([r["p0"], r["p1"]]).distance(Point(mx, my)) < 150.0 for r in out):
            continue
        if any(bp.buffer(80.0).contains(Point(mx, my)) for bp in bal_polys):
            continue
        out.append(
            {
                "category": "railing",
                "storey": storey_key,
                "p0": p0,
                "p1": p1,
                "z0": round(z_bot, 1),
                "z1": round(z_bot, 1),
                "height_mm": round(plan_rail_h_mm, 1),
                "thickness_mm": 60.0,
                "via": "plan_rail_line",
                "view_id": view_id,
            }
        )
    return out, balustrade_walls


def extract_architecture_all_storeys(
    arch_scan: Dict[str, Any],
    arch_views: List[Dict[str, Any]],
    storey_graph: Dict[str, Any],
    dw_schedule: Dict[str, Dict[str, Any]],
    struct_beams: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Run full multi-storey architectural extraction across every storey in storey_graph."""
    by_id = {v["id"]: v for v in arch_views}
    rail_spec = _parse_railing_heights_from_dxf(arch_scan)
    stair_rail_h = rail_spec["stair_h_mm"]
    plan_rail_h = rail_spec["plan_rail_h_mm"]
    win_rail_h = rail_spec["window_rail_h_mm"]
    has_low_sill_note = rail_spec["has_low_sill_note"]
    adjustments = []
    rules = storey_graph.get("project_policy",{}).get("low_sill_rules",[])
    has_wall_mounted_handrail = rail_spec["has_wall_mounted_handrail"]
    # Cache clipped/parsed view contents once (huge speedup when typical floor view expands to 3+ storeys!)
    view_cache: Dict[str, Dict[str, Any]] = {}

    def get_view_parsed(vid: str, storey_h: float) -> Dict[str, Any]:
        key = f"{vid}_{int(round(storey_h))}"
        if key in view_cache:
            return view_cache[key]
        v = by_id[vid]
        clipped = clip_view_entities(arch_scan, v)
        wall_strips, dom_w = _extract_raw_wall_strips(clipped)
        openings = _extract_openings(clipped, wall_strips, dw_schedule, storey_h)
        standalone_cws = _extract_standalone_curtain_walls(clipped, openings, dw_schedule, storey_h)
        if standalone_cws:
            openings = openings + standalone_cws
        footprint = _compute_arch_footprint(wall_strips, openings)
        if enabled("P12") and v.get("classification") == "drainage_and_roof_level":
            from cad2bim.view_evidence import drainage_outline
            outline = drainage_outline(clipped)
            if outline is not None:
                footprint = outline if footprint is None else footprint.union(outline)
        res = {"clipped": clipped, "wall_strips": wall_strips, "openings": openings, "footprint": footprint}
        view_cache[key] = res
        return res

    walls_all: List[Dict[str, Any]] = []
    doors_all: List[Dict[str, Any]] = []
    windows_all: List[Dict[str, Any]] = []
    stairs_all: List[Dict[str, Any]] = []
    stair_templates_all: List[Dict[str, Any]] = []
    terminated_stairs: List[Tuple[int, float, float]] = []  # (floor_num, cx, cy)
    railings_all: List[Dict[str, Any]] = []
    footprints_by_storey: Dict[str, Polygon] = {}
    wall_strips_by_storey: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    stair_voids_by_storey: Dict[str, List[Polygon]] = defaultdict(list)

    non_roof_fls = [s["floor_num"] for s in storey_graph["storeys"] if not s.get("is_roof")]
    max_non_roof_fl = max(non_roof_fls) if non_roof_fls else 1
    has_penthouse_view = any(
        any(n in by_id[vid]["named_levels"] for n in ("机房", "出屋面"))
        for st in storey_graph["storeys"]
        if st.get("is_roof")
        for vid in st.get("arch_view_ids", [])
        if vid in by_id
    )

    for st in storey_graph["storeys"]:
        skey = st["key"]
        z_bot = float(st["arch_z_mm"])
        z_top = float(st["top_z_mm"])
        storey_h = z_top - z_bot
        vids = st.get("arch_view_ids", [])
        if not vids:
            continue
        is_roof = bool(st.get("is_roof"))

        # Use primary view (or union multiple views if e.g. penthouse + roof plan exist)
        storey_fps: List[Polygon] = []
        for vid in vids[:2]:
            if vid not in by_id:
                continue
            vobj = by_id[vid]
            # For pure roof plan (not penthouse room plan), walls are parapets (~1100 mm)
            eff_top = z_bot + min(1200.0, storey_h) if (is_roof and vobj["view_kind"] == "arch_roof") else z_top
            parsed = get_view_parsed(vid, eff_top - z_bot)
            if parsed["footprint"] is not None:
                storey_fps.append(parsed["footprint"])
            wall_strips_by_storey[skey].extend(parsed["wall_strips"])

            # Cross-discipline beam-soffit clash avoidance for openings on non-roof storeys
            openings_use = (
                _align_openings_to_overhead_beams(parsed["openings"], struct_beams, z_bot, eff_top)
                if (not is_roof and struct_beams)
                else parsed["openings"]
            )

            for old,new in zip(parsed["openings"],openings_use):
                if old["kind"]=="window" and (old["sill_mm"],old["height_mm"])!=(new["sill_mm"],new["height_mm"]):
                    adjustments.append(dict(storey=skey,view=vid,mark=old.get("mark"),handle=old.get("handle"),
                        source=old.get("sill_source"),before=[old["sill_mm"],old["height_mm"]],
                        after=[new["sill_mm"],new["height_mm"]]))
            # Walls (with openings punched & sill/lintel walls filled)
            w_list = _build_walls_with_openings(parsed["wall_strips"], openings_use, z_bot, eff_top, skey, vid)
            walls_all.extend(w_list)

            # Doors & Windows / Curtain Walls (skip pure roof parapet plans where no habitable openings exist)
            is_pure_roof = is_roof and vobj["view_kind"] == "arch_roof"
            if not is_pure_roof:
                for op in openings_use:
                    oz0 = round(z_bot + op["sill_mm"], 1)
                    oz1 = round(oz0 + op["height_mm"], 1)
                    item = {
                        "category": "door" if op["kind"] == "door" else "window",
                        "is_curtainwall": op["kind"] == "curtainwall",
                        "storey": skey,
                        "mark": op.get("mark", ""),
                        "points": op["points"],
                        "p0": op["p0"],
                        "p1": op["p1"],
                        "width_mm": op["width_mm"],
                        "thickness_mm": op["thickness_mm"],
                        "z_bot": oz0,
                        "z_top": oz1,
                        "view_id": vid,
                        "handle": op["handle"],
                    }
                    if item["category"] == "door":
                        doors_all.append(item)
                    else:
                        windows_all.append(item)

            # Stairs & Stair Railings (on non-roof storeys!)
            if not is_roof:
                is_top = st["floor_num"] == max_non_roof_fl
                sts, s_rails, s_voids, s_tpls = _extract_stairs_and_stair_railings(
                    parsed["clipped"],
                    z_bot,
                    z_top,
                    skey,
                    vid,
                    is_top_floor=is_top,
                    has_penthouse=has_penthouse_view,
                    wall_strips=parsed["wall_strips"],
                    stair_rail_h_mm=stair_rail_h,
                    floor_num=st["floor_num"],
                    has_wall_mounted_handrail=has_wall_mounted_handrail,
                )
                stairs_all.extend(sts)
                stair_templates_all.extend(s_tpls)
                for tpl_item in s_tpls:
                    if "terminated_floor_num" in tpl_item and "terminated_center" in tpl_item:
                        tcx, tcy = tpl_item["terminated_center"]
                        terminated_stairs.append((int(tpl_item["terminated_floor_num"]), tcx, tcy))
                railings_all.extend(s_rails)
                stair_voids_by_storey[skey].extend(s_voids)

            # Explicit Plan Railings (+ thick solid balustrades -> low walls!)
            p_rails, bal_walls = _extract_plan_railings(
                parsed["clipped"], z_bot, skey, vid, parsed["footprint"], plan_rail_h_mm=plan_rail_h
            )
            railings_all.extend(p_rails)
            walls_all.extend(bal_walls)

            # Projecting triple-line facade guardrails & low-sill window guardrails (on habitable storeys!)
            if not is_roof:
                proj_rails = _extract_projecting_facade_guardrails(
                    parsed["clipped"], parsed["footprint"], railings_all, z_bot, skey, vid, rail_h_mm=win_rail_h
                )
                railings_all.extend(proj_rails)
                if has_low_sill_note and not (enabled("P16") and skey=="F1" and any(r["exclude_f1"] for r in rules)):
                    ls_rails = _extract_low_sill_window_guardrails(
                        openings_use if enabled("P15") else parsed["openings"],
                        parsed["footprint"], railings_all, z_bot, skey, vid, rail_h_mm=win_rail_h
                    )
                    railings_all.extend(ls_rails)

        if storey_fps:
            try:
                footprints_by_storey[skey] = unary_union(storey_fps)
            except Exception:
                footprints_by_storey[skey] = storey_fps[0]

    # Cross-storey stairwell template propagation:
    # On 1F (or cut plans), CAD draws a diagonal cut halfway up Flight 1 and hides Flight 2 & mid-landing!
    # Replace incomplete 1-flight stairs with the aligned complete 2-flight switchback stair template (even from top floor!).
    complete_templates = [st for st in stair_templates_all if len(st["flights"]) >= 2 and st["landings"]]
    if complete_templates:
        storey_lookup = {s["key"]: s for s in storey_graph["storeys"]}

        def stair_center(st_obj: Dict[str, Any]) -> Tuple[float, float]:
            pts = [p for fl in st_obj["flights"] for p in (fl["p0"], fl["p1"])]
            return (float(np.mean([p[0] for p in pts])), float(np.mean([p[1] for p in pts])))

        def _adapt_stair_template_to_storey(
            tpl: Dict[str, Any],
            zb: float,
            zt: float,
            skey: str,
            vid_out: str,
            local_flight: Optional[Dict[str, Any]] = None,
        ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
            """Adapt a complete multi-flight stair template to target storey [zb, zt].

            When propagating a 2-flight template onto a storey that already drew a valid full-length
            1-flight cut plan (`local_flight`), preserves the target storey's own CAD floor-entry
            run instead of blindly stretching another storey's flight. Otherwise enforces GB 50352
            §6.8.3 riser-height bounds [128, 175] mm while keeping the mid-landing edge anchored.
            """
            t_flights = tpl["flights"]
            n_fl = len(t_flights)
            storey_h_t = max(1000.0, zt - zb)
            tot_steps = sum(max(3, fl.get("n_steps", 10)) for fl in t_flights)

            # Check if target storey's own cut-plan flight provides a direct, physically valid CAD run length
            local_run_override: Optional[Tuple[float, int]] = None
            if n_fl == 2 and local_flight is not None and storey_h_t >= 2800.0:
                lp0, lp1 = local_flight["p0"], local_flight["p1"]
                ldx, ldy = lp1[0] - lp0[0], lp1[1] - lp0[1]
                l_len = math.hypot(ldx, ldy)
                t0_p0, t0_p1 = t_flights[0]["p0"], t_flights[0]["p1"]
                tdx, tdy = t0_p1[0] - t0_p0[0], t0_p1[1] - t0_p0[1]
                t_len = math.hypot(tdx, tdy)
                if l_len >= 1800.0 and t_len >= 1200.0:
                    ux0, uy0 = tdx / t_len, tdy / t_len
                    # Verify parallel flight axis (|cos(theta)| >= cos(8 deg) ~= 0.99)
                    if abs((ldx / l_len) * ux0 + (ldy / l_len) * uy0) >= 0.99:
                        # Anchor to template mid-landing edge t0_p1; take the farthest CAD tread as floor-entry end
                        proj0 = (t0_p1[0] - lp0[0]) * ux0 + (t0_p1[1] - lp0[1]) * uy0
                        proj1 = (t0_p1[0] - lp1[0]) * ux0 + (t0_p1[1] - lp1[1]) * uy0
                        cand_run = max(proj0, proj1)
                        ns0 = max(4, int(t_flights[0].get("n_steps", 10)))
                        tread_d0 = t_len / max(4, ns0 - 1)
                        if 200.0 <= tread_d0 <= 350.0 and 1800.0 <= cand_run <= 6000.0:
                            cand_r = max(6, int(round(cand_run / tread_d0)) + 1)
                            cand_rise = (0.5 * storey_h_t) / cand_r
                            if 125.0 <= cand_rise <= 185.0:
                                local_run_override = (cand_run, cand_r)

            cur_z = zb
            new_flights: List[Dict[str, Any]] = []
            landing_zs: List[float] = []
            for k_fl, tfl in enumerate(t_flights):
                ns = max(3, int(tfl.get("n_steps", 10)))
                nxt_z = zt if k_fl == n_fl - 1 else round(cur_z + storey_h_t * (ns / max(1, tot_steps)), 1)
                fl_copy = dict(tfl, z_bot=round(cur_z, 1), z_top=round(nxt_z, 1))
                if n_fl == 2 and storey_h_t >= 2800.0:
                    p0x, p0y = fl_copy["p0"]
                    p1x, p1y = fl_copy["p1"]
                    run_len = math.hypot(p1x - p0x, p1y - p0y)
                    n_tr = max(4, ns - 1)
                    tread_d = run_len / n_tr
                    ux, uy = (p1x - p0x) / max(1.0, run_len), (p1y - p0y) / max(1.0, run_len)
                    if local_run_override is not None:
                        tgt_run, tgt_r = local_run_override
                        if k_fl == 0:
                            fl_copy["p0"] = (round(p1x - ux * tgt_run, 2), round(p1y - uy * tgt_run, 2))
                        else:
                            fl_copy["p1"] = (round(p0x + ux * tgt_run, 2), round(p0y + uy * tgt_run, 2))
                        fl_copy["n_steps"] = tgt_r
                    else:
                        obs_r = (0.5 * storey_h_t) / max(1, ns)
                        if 200.0 <= tread_d <= 350.0 and (obs_r > 175.0 or obs_r < 128.0):
                            tgt_r = max(6, int(round((0.5 * storey_h_t) / 150.0)))
                            tgt_tr = max(5, tgt_r - 1)
                            tgt_run = tgt_tr * tread_d
                            if k_fl == 0:
                                # Flight 0 goes floor-entry (p0) -> mid-landing (p1): keep p1 fixed!
                                fl_copy["p0"] = (round(p1x - ux * tgt_run, 2), round(p1y - uy * tgt_run, 2))
                            else:
                                # Flight 1 goes mid-landing (p0) -> upper-floor-entry (p1): keep p0 fixed!
                                fl_copy["p1"] = (round(p0x + ux * tgt_run, 2), round(p0y + uy * tgt_run, 2))
                            fl_copy["n_steps"] = tgt_r
                new_flights.append(fl_copy)
                if k_fl < n_fl - 1:
                    landing_zs.append(nxt_z)
                cur_z = nxt_z
            new_landings: List[Dict[str, Any]] = []
            for k_ld, tld in enumerate(tpl["landings"]):
                if tld.get("is_landing_beam"):
                    lz = landing_zs[0] if landing_zs else round(0.5 * (zb + zt), 1)
                    new_landings.append(dict(tld, z_bot=round(lz - 300.0, 1), z_top=round(lz - 150.0, 1)))
                else:
                    lz = landing_zs[min(k_ld, len(landing_zs) - 1)] if landing_zs else round(0.5 * (zb + zt), 1)
                    l_thk = max(150.0, round(tld["z_top"] - tld["z_bot"], 1))
                    new_landings.append(dict(tld, z_bot=round(lz - l_thk, 1), z_top=round(lz, 1)))
            stair_built = {
                "category": "stair",
                "storey": skey,
                "view_id": vid_out,
                "flights": new_flights,
                "landings": new_landings,
            }
            rails_built: List[Dict[str, Any]] = []
            for spec_r in tpl.get("railing_specs", []):
                rp0_c, rp1_c, u_off, cc, ss, fl_idx = spec_r[:6]
                is_wm = bool(spec_r[6]) if len(spec_r) >= 7 else False
                fl_ref = new_flights[min(fl_idx, len(new_flights) - 1)]
                # Use adapted flight centerline endpoints for 2-flight stairs so handrails stay flush after run scaling
                if n_fl == 2:
                    rp0_use, rp1_use = fl_ref["p0"], fl_ref["p1"]
                else:
                    rp0_use, rp1_use = rp0_c, rp1_c
                rise = (fl_ref["z_top"] - fl_ref["z_bot"]) / max(4, int(fl_ref.get("n_steps", 10)))
                if is_wm:
                    bar_h = 110.0
                    z_off = max(0.0, stair_rail_h - bar_h)
                    r_z0, r_z1, r_h, r_t = round(fl_ref["z_bot"] + 0.85 * rise + z_off, 1), round(fl_ref["z_top"] + z_off, 1), bar_h, 50.0
                else:
                    r_z0, r_z1, r_h, r_t = round(fl_ref["z_bot"] + 0.85 * rise, 1), round(fl_ref["z_top"], 1), round(stair_rail_h, 1), 55.0
                rails_built.append(
                    {
                        "category": "railing",
                        "storey": skey,
                        "p0": (round(rp0_use[0] + u_off * cc, 2), round(rp0_use[1] + u_off * ss, 2)),
                        "p1": (round(rp1_use[0] + u_off * cc, 2), round(rp1_use[1] + u_off * ss, 2)),
                        "z0": r_z0,
                        "z1": r_z1,
                        "height_mm": r_h,
                        "thickness_mm": r_t,
                        "via": "stair_flight",
                        "view_id": vid_out,
                    }
                )
            if tpl.get("landing_rail_spec") is not None and landing_zs:
                lp0, lp1 = tpl["landing_rail_spec"]
                lz_rail = round(zt, 1) if n_fl >= 3 else landing_zs[0]
                rails_built.append(
                    {
                        "category": "railing",
                        "storey": skey,
                        "p0": lp0,
                        "p1": lp1,
                        "z0": lz_rail,
                        "z1": lz_rail,
                        "height_mm": round(max(stair_rail_h, 900.0 if n_fl >= 3 else 1050.0), 1),
                        "thickness_mm": 60.0,
                        "via": "stair_landing",
                        "view_id": vid_out,
                    }
                )
            return stair_built, rails_built

        for idx, st in enumerate(stairs_all):
            if len(st["flights"]) >= 2 and st["landings"]:
                continue
            s_info = storey_lookup.get(st["storey"])
            if not s_info or s_info.get("is_roof"):
                continue
            cx, cy = stair_center(st)
            best_tpl = None
            best_d = 3500.0
            for tpl in complete_templates:
                tcx, tcy = stair_center(tpl)
                d = math.hypot(cx - tcx, cy - tcy)
                if d < best_d:
                    best_d = d
                    best_tpl = tpl
            if best_tpl is not None:
                zb = float(s_info["arch_z_mm"])
                zt = float(s_info["top_z_mm"])
                old_f0 = st["flights"][0] if st.get("flights") else None
                stair_built, rails_built = _adapt_stair_template_to_storey(
                    best_tpl, zb, zt, st["storey"], st["view_id"] + "+prop", local_flight=old_f0
                )
                stairs_all[idx] = stair_built
                # Replace old partial stair railing on this storey using adapted template railings!
                if old_f0 is not None:
                    railings_all = [
                        r
                        for r in railings_all
                        if not (
                            r["storey"] == st["storey"]
                            and r.get("via") in ("stair_flight", "stair_landing")
                            and math.hypot(r["p0"][0] - old_f0["p0"][0], r["p0"][1] - old_f0["p0"][1]) < 3500.0
                        )
                    ]
                railings_all.extend(rails_built)

        # ALSO fill completely missing stairwell storeys (especially 1F where cut-plan shows < 4 full treads!)
        shaft_templates: List[Dict[str, Any]] = []
        for tpl in complete_templates:
            tcx, tcy = stair_center(tpl)
            if not any(math.hypot(tcx - stair_center(k)[0], tcy - stair_center(k)[1]) < 3000.0 for k in shaft_templates):
                shaft_templates.append(tpl)

        for s_info in storey_graph["storeys"]:
            if s_info.get("is_roof"):
                continue
            if s_info["floor_num"] == max_non_roof_fl and not has_penthouse_view:
                continue
            skey = s_info["key"]
            fp = footprints_by_storey.get(skey)
            zb = float(s_info["arch_z_mm"])
            zt = float(s_info["top_z_mm"])
            for tpl in shaft_templates:
                tcx, tcy = stair_center(tpl)
                if any(st["storey"] == skey and math.hypot(stair_center(st)[0] - tcx, stair_center(st)[1] - tcy) < 3500.0 for st in stairs_all):
                    continue
                # Never fill a stairwell on or above a floor where that shaft explicitly terminated ('下' without '上')!
                if any(
                    term_fl <= s_info["floor_num"] and math.hypot(term_x - tcx, term_y - tcy) < 3500.0
                    for term_fl, term_x, term_y in terminated_stairs
                ):
                    continue
                # Verify stairwell shaft genuinely lies inside this storey (either inside floor footprint within 600mm,
                # OR enclosed by >= 2 actual walls on this storey within 2600mm — recovers F1 open-lobby stairwells
                # while still rejecting podium stairwells above the podium roof where zero walls exist!)
                in_fp = fp is None or fp.buffer(600.0).contains(Point(tcx, tcy))
                if not in_fp:
                    pt_c = Point(tcx, tcy)
                    near_walls = sum(
                        1
                        for ws in wall_strips_by_storey.get(skey, [])
                        if LineString([ws["p0"], ws["p1"]]).distance(pt_c) <= 2600.0
                    )
                    if near_walls < 2:
                        continue
                stair_built, rails_built = _adapt_stair_template_to_storey(
                    tpl, zb, zt, skey, tpl["view_id"] + "+fill"
                )
                stairs_all.append(stair_built)
                railings_all.extend(rails_built)

    # Stairwell mid-landing window guardrail elevation correction:
    # A horizontal plan railing drawn directly on the outer back wall of a stairwell mid-landing sits at
    # the mid-landing elevation (z_mid) flush on the interior face of the stairwell wall — NOT at floor level z_bot!
    landings_by_storey: Dict[str, List[Tuple[Polygon, float, Tuple[float, float]]]] = defaultdict(list)
    all_landing_polys: List[Polygon] = []
    for st in stairs_all:
        for ld in st.get("landings", []):
            lp = polygon_to_valid_ring(ld["points"])
            if lp is not None and lp.area > 0.5e6:
                c_pt = lp.centroid
                landings_by_storey[st["storey"]].append((lp, float(ld["z_top"]), (c_pt.x, c_pt.y)))
                all_landing_polys.append(lp)

    if landings_by_storey:
        roof_keys = {s["key"] for s in storey_graph["storeys"] if s.get("is_roof")}
        adjusted_railings: List[Dict[str, Any]] = []
        for r in railings_all:
            if r.get("via") in ("plan_rail_pair", "plan_rail_line") and abs(r["z0"] - r["z1"]) < 10.0:
                rseg = LineString([r["p0"], r["p1"]])
                rmid = rseg.interpolate(0.5, normalized=True)
                # On roof plan, skip projected stairwell mid-landing window railings from below!
                if r["storey"] in roof_keys:
                    if rseg.length <= 3500.0 and any(lp.distance(rmid) <= 260.0 for lp in all_landing_polys):
                        continue
                else:
                    matched_ld = None
                    for lp, lz_top, lc in landings_by_storey.get(r["storey"], []):
                        if rseg.length <= 3500.0 and lp.distance(rmid) <= 260.0 and abs(lz_top - r["z0"]) >= 800.0:
                            matched_ld = (lp, lz_top, lc)
                            break
                    if matched_ld is not None:
                        _, lz_top, lc = matched_ld
                        dx, dy = r["p1"][0] - r["p0"][0], r["p1"][1] - r["p0"][1]
                        L_r = max(1.0, math.hypot(dx, dy))
                        nx, ny = -dy / L_r, dx / L_r
                        sign = 1.0 if ((lc[0] - rmid.x) * nx + (lc[1] - rmid.y) * ny) >= 0.0 else -1.0
                        # Shift 100 mm inward toward the landing interior face
                        r = dict(
                            r,
                            p0=(round(r["p0"][0] + sign * 100.0 * nx, 2), round(r["p0"][1] + sign * 100.0 * ny, 2)),
                            p1=(round(r["p1"][0] + sign * 100.0 * nx, 2), round(r["p1"][1] + sign * 100.0 * ny, 2)),
                            z0=round(lz_top, 1),
                            z1=round(lz_top, 1),
                            via="stair_landing_window_rail",
                        )
            adjusted_railings.append(r)
        railings_all = adjusted_railings

    return {
        "window_adjustments": adjustments,
        "walls": walls_all,
        "doors": doors_all,
        "windows": windows_all,
        "stairs": stairs_all,
        "railings": railings_all,
        "footprints_by_storey": footprints_by_storey,
        "stair_voids_by_storey": dict(stair_voids_by_storey),
    }
