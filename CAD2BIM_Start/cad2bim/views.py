"""Generalized multi-view CAD segmentation, rotation-invariant axis registration,
title binding, and schedule/elevation-view discovery.

Works on arbitrary axis naming (composite, swapped, descending), arbitrary plan rotations,
multi-zone structural plans, and merged typical floors. Never reads reference.ifc.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial import cKDTree

from cad2bim.instruction_parser import AxisSpec

# Accept standard and composite axis labels: 1, A, 1/A, 1/01, 1/0A, D-1, 2-A, 1', A'
_RE_AXIS_LABEL = re.compile(r"^[0-9A-Za-z][0-9A-Za-z/\-']{0,6}$")
_RE_NOT_AXIS_MARK = re.compile(
    r"^(?:FM|GFM|JFM|BFM|MLC|MQ|MC|TLC|LC|GC|BC|BY|PC|AC|XC|TC|JC|FC|KC|C|M)[-_]?\d{3,4}[A-Z'′]?$",
    re.I,
)
_RE_NON_AXIS_LAYER = re.compile(r"(?:WIND|DOOR|FURN|LVTRY|EQPM|门|窗|家具|洁具)", re.I)
_RE_AXIS_LAYER = re.compile(r"AXIS|GRID|DOTE|轴", re.I)
_RE_AXIS_BLOCK = re.compile(r"AXIS|GRID|AXNO|AXISO|轴", re.I)
_RE_TITLEBLOCK_LAYER = re.compile(r"图框|TK|FR-LINE|TAB|目录|TBLK|TLBK", re.I)
_RE_DETAIL_EXCLUDE = re.compile(r"节点大样|节点详图|构造详图|局部放大|剖面详图|工艺详图|生化池|总平面|放大图|集水坑|锚栓|预埋件")
_RE_DIAGRAM_EXCLUDE = re.compile(r"防火分区|防护平面|人防分区|疏散示意")
_RE_STAIR_TITLE = re.compile(r"楼梯|楼电梯|楼电[一二三四五六七八九十\d]|(?<![A-Za-z])LT\d+", re.I)
_RE_NOTE_SENTENCE = re.compile(r"详见|参见|参照|做法见|详参|按图|见图|说明|规范|。|；|注[:：]|注意|应按|不得|严禁|《|》|图集|表示方法|G101|施工时|配合")
_RE_STD_SCALE = re.compile(r"1[:：](?:1000|500|300|250|200|150|125|120|100|80|75|60|50|40|30|25|20|15|10|5)")


def normalize_axis_label(s: str) -> str:
    """Normalize full-width characters and whitespace in axis labels."""
    if not s:
        return ""
    out = []
    for ch in s.strip():
        code = ord(ch)
        if 0xFF01 <= code <= 0xFF5E:
            out.append(chr(code - 0xFEE0))
        elif ch in ("　", " ", "\t", "\n", "\r"):
            continue
        elif ch in ("－", "—", "–"):
            out.append("-")
        elif ch in ("／",):
            out.append("/")
        else:
            out.append(ch)
    return "".join(out).upper()


def rotate_xy(x: float, y: float, deg: float) -> Tuple[float, float]:
    """Rotate (x, y) counter-clockwise by deg degrees."""
    if deg % 360.0 == 0.0:
        return (x, y)
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return (x * c - y * s, x * s + y * c)


def extract_axis_bubbles(scan: Dict[str, Any]) -> List[Tuple[str, float, float, str]]:
    """Extract all axis bubble (label, x, y, handle) from circles, axis INSERTs, and axis layers."""
    circles = [(x, y, r, h) for x, y, r, l, lt, h in scan["circles"] if 70.0 <= r <= 1400.0]
    tree = cKDTree([(x, y) for x, y, _, _ in circles]) if circles else None

    raw: List[Tuple[str, float, float, str, int]] = []  # (label, x, y, handle, priority)

    # 1. Axis bubble INSERT blocks with attributes (highest precision)
    for ins in scan["inserts"]:
        if not ins["attrib_items"]:
            continue
        if not (_RE_AXIS_BLOCK.search(ins["name"]) or _RE_AXIS_LAYER.search(ins["layer"])):
            # Still allow if the insert bbox is bubble-sized and attribute looks like an axis label
            bb = ins["bbox"]
            bw, bh = bb[2] - bb[0], bb[3] - bb[1]
            if not (120.0 <= max(bw, bh) <= 2500.0):
                continue
        for tag, val, (ax, ay) in ins["attrib_items"]:
            lbl = normalize_axis_label(val)
            if not lbl or not _RE_AXIS_LABEL.fullmatch(lbl) or _RE_NOT_AXIS_MARK.fullmatch(lbl) or re.fullmatch(r"\d{3,}", lbl):
                continue
            px, py = ax, ay
            if tree is not None:
                dist, idx = tree.query((px, py))
                if dist <= circles[idx][2] * 1.35:
                    px, py = circles[idx][0], circles[idx][1]
            raw.append((lbl, px, py, ins["handle"], 2))

    # 2. Texts inside axis circles or on axis layers
    for txt, tx, ty, th, trot, layer, h in scan["texts"]:
        if len(txt) > 10 or _RE_NON_AXIS_LAYER.search(layer):
            continue
        lbl = normalize_axis_label(txt)
        if not lbl or not _RE_AXIS_LABEL.fullmatch(lbl) or _RE_NOT_AXIS_MARK.fullmatch(lbl):
            continue
        # Reject dimension-sized pure numbers (>= 100)
        if re.fullmatch(r"\d{3,}", lbl):
            continue
        if tree is not None:
            dist, idx = tree.query((tx, ty))
            if dist <= circles[idx][2] * 1.25:
                cx, cy = circles[idx][0], circles[idx][1]
                raw.append((lbl, cx, cy, h, 1))
                continue
        if _RE_AXIS_LAYER.search(layer):
            raw.append((lbl, tx, ty, h, 0))

    # Deduplicate nearby identical labels (keep highest priority)
    raw.sort(key=lambda r: -r[4])
    seen: Dict[Tuple[str, int, int], Tuple[str, float, float, str]] = {}
    out: List[Tuple[str, float, float, str]] = []
    for lbl, x, y, h, _ in raw:
        key = (lbl, round(x / 80.0), round(y / 80.0))
        if key in seen:
            continue
        # Also check immediate neighbor cells to avoid bin boundary splits
        dup = False
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if (lbl, key[1] + dx, key[2] + dy) in seen:
                    _, sx, sy, _ = seen[(lbl, key[1] + dx, key[2] + dy)]
                    if math.hypot(x - sx, y - sy) < 120.0:
                        dup = True
                        break
            if dup:
                break
        if not dup:
            item = (lbl, round(x, 3), round(y, 3), h)
            seen[key] = item
            out.append(item)
    return out


def _extract_long_grid_lines(scan: Dict[str, Any], rot_deg: float) -> Tuple[List[Tuple[float, float, float, str]], List[Tuple[float, float, float, str]]]:
    """Extract long axis/grid lines in rotated coordinates: vertical (x, y0, y1, h) and horizontal (y, x0, x1, h)."""
    v_lines: List[Tuple[float, float, float, str]] = []
    h_lines: List[Tuple[float, float, float, str]] = []

    def add_seg(x1: float, y1: float, x2: float, y2: float, h: str) -> None:
        a = rotate_xy(x1, y1, rot_deg)
        b = rotate_xy(x2, y2, rot_deg)
        if abs(a[0] - b[0]) < 2.0 and abs(a[1] - b[1]) > 4000.0:
            v_lines.append((0.5 * (a[0] + b[0]), min(a[1], b[1]), max(a[1], b[1]), h))
        elif abs(a[1] - b[1]) < 2.0 and abs(a[0] - b[0]) > 4000.0:
            h_lines.append((0.5 * (a[1] + b[1]), min(a[0], b[0]), max(a[0], b[0]), h))

    for x1, y1, x2, y2, layer, lt, h in scan["lines"]:
        if _RE_AXIS_LAYER.search(layer) or "CENTER" in lt or "DASHDOT" in lt:
            add_seg(x1, y1, x2, y2, h)
    for pts, closed, layer, lt, h in scan["polylines"]:
        if not (_RE_AXIS_LAYER.search(layer) or "CENTER" in lt or "DASHDOT" in lt):
            continue
        for p1, p2 in zip(pts, pts[1:]):
            add_seg(p1[0], p1[1], p2[0], p2[1], h)
    return v_lines, h_lines


def _dominant_grid_angles(scan: Dict[str, Any]) -> List[float]:
    """Find candidate rotation angles (deg) to align grid lines with XY axes."""
    angles = [0.0, 90.0, 270.0, 180.0]
    hist: Counter = Counter()
    for x1, y1, x2, y2, layer, lt, h in scan["lines"]:
        if not _RE_AXIS_LAYER.search(layer):
            continue
        L = math.hypot(x2 - x1, y2 - y1)
        if L < 4000.0:
            continue
        ang = math.degrees(math.atan2(y2 - y1, x2 - x1)) % 90.0
        if ang > 1.0 and ang < 89.0:
            hist[round(ang, 1)] += int(L)
    for ang, _ in hist.most_common(3):
        for q in (0.0, 90.0, 180.0, 270.0):
            cand = round((q - ang) % 360.0, 2)
            if all(abs(cand - a) > 0.5 for a in angles):
                angles.append(cand)
    return angles


def merge_baseline_texts(texts: List[Tuple[str, float, float, float, float, str, str]], rot_deg: float = 0.0) -> List[Dict[str, Any]]:
    """Merge horizontally adjacent text fragments on the same baseline (e.g. '-0.050m' + '结构平面图')."""
    rot_texts = []
    for s, x, y, th, trot, layer, h in texts:
        s_clean = s.strip()
        if not s_clean or len(s_clean) > 60:
            continue
        rx, ry = rotate_xy(x, y, rot_deg)
        rot_texts.append({"text": s_clean, "x": rx, "y": ry, "h": max(th, 150.0), "layer": layer, "handle": h})

    # Group by approximate y-row
    rot_texts.sort(key=lambda t: (round(t["y"] / 200.0), t["x"]))
    merged: List[Dict[str, Any]] = []
    used = [False] * len(rot_texts)
    for i, t in enumerate(rot_texts):
        if used[i]:
            continue
        used[i] = True
        group = [t]
        cur_x = t["x"] + len(t["text"]) * t["h"] * 0.75
        cur_y = t["y"]
        # Look ahead for adjacent fragments on same baseline
        for j in range(i + 1, min(len(rot_texts), i + 25)):
            if used[j]:
                continue
            cand = rot_texts[j]
            if abs(cand["y"] - cur_y) > max(t["h"], cand["h"]) * 0.65:
                continue
            gap = cand["x"] - cur_x
            if -t["h"] * 1.5 <= gap <= max(t["h"], cand["h"]) * 6.0 and cand["x"] - t["x"] < 15000.0:
                # Only merge if layers match or one is an explicit elevation prefix (with 'm'/'~' or preceding structural titles)
                is_elev_prefix = bool(re.match(r"^[+-]?\d+\.\d+(?:[~～至-]-?\d+\.\d+)?m?$", t["text"]))
                if cand["layer"] == t["layer"] or (is_elev_prefix and (t["text"].endswith("m") or re.search(r"梁|板|柱|结构", cand["text"]))):
                    # Avoid merging bare floating numbers (like elevation markers '3.540', '11.700') onto arch floor plan titles
                    if re.fullmatch(r"[+-]?\d+\.\d{2,3}", t["text"]) and re.search(r"层.*平面", cand["text"]) and not re.search(r"梁|板|柱|结构", cand["text"]):
                        continue
                    if re.fullmatch(r"[+-]?\d+\.\d{2,3}", cand["text"]) and re.search(r"1[:：]\d+", t["text"]):
                        continue
                    used[j] = True
                    group.append(cand)
                    cur_x = max(cur_x, cand["x"] + len(cand["text"]) * cand["h"] * 0.75)
        if len(group) == 1:
            merged.append(t)
        else:
            joined = "".join(g["text"] for g in group)
            merged.append(
                {
                    "text": joined,
                    "x": group[0]["x"],
                    "y": float(np.mean([g["y"] for g in group])),
                    "h": max(g["h"] for g in group),
                    "layer": group[-1]["layer"],
                    "handle": "+".join(g["handle"] for g in group),
                }
            )
    return merged


def _match_reference_at_angle(
    bubbles: List[Tuple[str, float, float, str]],
    grid_lines: Tuple[list, list],
    merged_texts: List[Dict[str, Any]],
    x_pair: Tuple[str, str],
    y_pair: Tuple[str, str],
    x_span: float,
    y_span: float,
    origin_floor: str,
    explicit_cad_origin: Optional[Tuple[float, float]],
    rot_deg: float,
) -> List[Dict[str, Any]]:
    """Find candidate reference views matching the target axis pairs and spans at angle rot_deg."""
    ux, vx = normalize_axis_label(x_pair[0]), normalize_axis_label(x_pair[1])
    uy, vy = normalize_axis_label(y_pair[0]), normalize_axis_label(y_pair[1])
    labels = [(ux, vx), (uy, vy)]
    spans = [x_span, y_span]

    rot_bubbles: Dict[str, List[Tuple[Tuple[float, float], str]]] = defaultdict(list)
    all_rot: List[Tuple[str, float, float, str]] = []
    for lbl, x, y, h in bubbles:
        rx, ry = rotate_xy(x, y, rot_deg)
        all_rot.append((lbl, rx, ry, h))
        if lbl in (ux, vx, uy, vy):
            rot_bubbles[lbl].append(((rx, ry), h))

    known_rot = rotate_xy(explicit_cad_origin[0], explicit_cad_origin[1], rot_deg) if explicit_cad_origin else None

    # Floor title candidates for ranking (exclude stair details, local enlarged plans, and basement when looking for 1F!)
    if origin_floor == "地下室":
        title_pat = re.compile(r"(地下室|负一层|B1)(?:建筑)?平面(?:布置)?图")
    else:
        title_pat = re.compile(r"(?<![负地下B])(?:首|一|1|底)层(?:建筑)?平面(?:布置)?图")
    titles = [
        t
        for t in merged_texts
        if title_pat.search(re.sub(r"\s+", "", t["text"]))
        and len(t["text"]) <= 30
        and not _RE_NOTE_SENTENCE.search(t["text"])
        and not _RE_DETAIL_EXCLUDE.search(t["text"])
        and not _RE_STAIR_TITLE.search(t["text"])
        and not re.match(r"^[Jj]\d+[首一]", re.sub(r"\s+", "", t["text"]))
        and "防火分区" not in t["text"]
    ]

    # Pair bubbles along X (dim=0) and Y (dim=1)
    def build_pairs(allow_relaxed: bool) -> List[List[tuple]]:
        out_pairs = []
        for dim, (u, v) in enumerate(labels):
            pts = []
            for q, h in rot_bubbles[u]:
                for w, g in rot_bubbles[v]:
                    gap = w[dim] - q[dim]
                    if abs(gap - spans[dim]) <= 5.0 and abs(w[1 - dim] - q[1 - dim]) <= 1200.0:
                        pts.append((q, h, g, gap))
            # Fallback 1: snap offset bubbles to actual nearby long grid lines (e.g. prelim 008, prelim 005)
            if not pts or allow_relaxed:
                gl = grid_lines[dim]
                seen_pq = {(round(p[0][0], 0), round(p[0][1], 0)) for p in pts}
                for q, h in rot_bubbles[u]:
                    near_u = [(c, gh) for c, lo, hi, gh in gl if abs(c - q[dim]) < 900.0 and lo - 9000.0 < q[1 - dim] < hi + 9000.0]
                    if not near_u:
                        continue
                    for w, g in rot_bubbles[v]:
                        if abs(w[1 - dim] - q[1 - dim]) > 1200.0:
                            continue
                        near_v = [(c, gh) for c, lo, hi, gh in gl if abs(c - w[dim]) < 900.0 and lo - 9000.0 < w[1 - dim] < hi + 9000.0]
                        matches = {(a, b): (ha, hb) for a, ha in near_u for b, hb in near_v if abs((b - a) - spans[dim]) <= 5.0}
                        if len(matches) == 1:
                            (a, b), (ha, hb) = next(iter(matches.items()))
                            adj = list(q)
                            adj[dim] = a
                            key_p = (round(adj[0], 0), round(adj[1], 0))
                            if key_p not in seen_pq:
                                seen_pq.add(key_p)
                                pts.append((tuple(adj), f"{h}@{ha}", f"{g}@{hb}", b - a))
            # Fallback 2: slightly staggered bubbles (<= 65 mm) when strict match failed
            if not pts or allow_relaxed:
                gl = grid_lines[dim]
                seen_pq = {(round(p[0][0], 0), round(p[0][1], 0)) for p in pts}
                for q, h in rot_bubbles[u]:
                    for w, g in rot_bubbles[v]:
                        gap = w[dim] - q[dim]
                        if abs(gap - spans[dim]) <= 65.0 and abs(w[1 - dim] - q[1 - dim]) <= 1200.0:
                            adj = list(q)
                            near_u = [c for c, lo, hi, _ in gl if abs(c - q[dim]) < 120.0 and lo - 9000.0 < q[1 - dim] < hi + 9000.0]
                            if near_u:
                                adj[dim] = min(near_u, key=lambda c: abs(c - q[dim]))
                            key_p = (round(adj[0], 0), round(adj[1], 0))
                            if key_p not in seen_pq:
                                seen_pq.add(key_p)
                                pts.append((tuple(adj), h, g, gap))
            out_pairs.append(pts)
        return out_pairs

    v_lines_all, h_lines_all = grid_lines

    def solve_options(pairs: List[List[tuple]]) -> Dict[Tuple[int, int], Dict[str, Any]]:
        options: Dict[Tuple[int, int], Dict[str, Any]] = {}
        for xp, xh, xg, dx in pairs[0]:
            for yp, yh, yg, dy in pairs[1]:
                ox, oy = xp[0], yp[1]
                if known_rot is not None and math.hypot(ox - known_rot[0], oy - known_rot[1]) > 10.0:
                    continue
                if abs(xp[1] - oy) > 160000.0 or abs(yp[0] - ox) > 160000.0:
                    continue

                # Reject cross-sheet pairings where another bubble of the SAME anchor label lies strictly between xp and yp!
                x_lo_pair, x_hi_pair = (ox, yp[0]) if ox <= yp[0] else (yp[0], ox)
                if x_hi_pair - x_lo_pair > 3500.0:
                    if any(
                        x_lo_pair + 1500.0 < bp[0] < x_hi_pair - 1500.0 and abs(bp[1] - xp[1]) <= 2500.0
                        for bp, _ in rot_bubbles[ux]
                    ):
                        continue
                    if any(
                        x_lo_pair + 1500.0 < bp[0] < x_hi_pair - 1500.0 and abs(bp[1] - oy) <= 5000.0
                        for bp, _ in rot_bubbles[uy]
                    ):
                        continue
                y_lo_pair, y_hi_pair = (oy, xp[1]) if oy <= xp[1] else (xp[1], oy)
                if y_hi_pair - y_lo_pair > 3500.0:
                    if any(
                        y_lo_pair + 1500.0 < bp[1] < y_hi_pair - 1500.0 and abs(bp[0] - ox) <= 5000.0
                        for bp, _ in rot_bubbles[ux]
                    ):
                        continue
                    if any(
                        y_lo_pair + 1500.0 < bp[1] < y_hi_pair - 1500.0 and abs(bp[0] - yp[0]) <= 2500.0
                        for bp, _ in rot_bubbles[uy]
                    ):
                        continue

                def find_bounds(dim_idx: int, axis_val: float, perp_val: float) -> Tuple[Optional[float], Optional[float]]:
                    vals = [p[0][1 - dim_idx] for p in pairs[dim_idx] if abs(p[0][dim_idx] - axis_val) <= 25.0 and abs(p[0][1 - dim_idx] - perp_val) < 160000.0]
                    vals.extend(p[1 - dim_idx] for p, _ in rot_bubbles[labels[dim_idx][0]] if abs(p[dim_idx] - axis_val) <= 65.0 and abs(p[1 - dim_idx] - perp_val) < 160000.0)
                    lo = max((z for z in vals if z < perp_val - 300.0), default=None)
                    hi = min((z for z in vals if z > perp_val + spans[1 - dim_idx] - 300.0), default=None)
                    if lo is None and hi is not None:
                        lo = perp_val - 5000.0
                    if hi is None and lo is not None:
                        hi = perp_val + spans[1 - dim_idx] + 15000.0
                    return lo, hi

                x0, x1 = find_bounds(1, oy, ox)
                y0, y1 = find_bounds(0, ox, oy)
                if None in (x0, y0, x1, y1):
                    continue
                w, h_box = x1 - x0, y1 - y0
                if min(w, h_box) < 4000.0 or w > 250000.0 or h_box > 250000.0:
                    continue
                if min(abs(xp[1] - y0), abs(xp[1] - y1)) > 2500.0 or min(abs(yp[0] - x0), abs(yp[0] - x1)) > 2500.0:
                    continue
                if not (x0 - 2000.0 <= ox <= x1 + 2000.0 and y0 - 2000.0 <= oy <= y1 + 2000.0):
                    continue

                # Verify whether long grid lines actually intersect at (ox, oy) within this same plan view
                has_v_at_o = any(
                    abs(cx - ox) <= 250.0 and vy0 - 3500.0 <= oy <= vy1 + 3500.0 and (min(vy1, y1 + 2000.0) - max(vy0, y0 - 2000.0)) >= 2000.0
                    for cx, vy0, vy1, _ in v_lines_all
                )
                has_h_at_o = any(
                    abs(cy - oy) <= 250.0
                    and hx0 - 3500.0 <= ox <= hx1 + 3500.0
                    and hx0 - 4500.0 <= yp[0] <= hx1 + 4500.0
                    and (min(hx1, x1 + 2000.0) - max(hx0, x0 - 2000.0)) >= 2000.0
                    for cy, hx0, hx1, _ in h_lines_all
                )
                grid_connected = 1 if (has_v_at_o and has_h_at_o) else 0

                best_score = 10.0
                best_title = ""
                best_th = ""
                for t in titles:
                    tx, ty = t["x"], t["y"]
                    if not (x0 - 15000.0 < tx < x1 + max(45000.0, w * 0.45) and y0 - 25000.0 < ty < y0 + max(15000.0, h_box * 0.35)):
                        continue
                    sc = abs(tx - 0.5 * (x0 + x1)) / max(w, 1.0) + abs(ty - y0) / max(h_box, 1.0)
                    if _RE_TITLEBLOCK_LAYER.search(t["layer"]):
                        sc += 0.35
                    if re.search(r"1[:：]50\b", t["text"]):
                        sc += 0.55
                    if sc < best_score:
                        best_score = sc
                        best_title = t["text"]
                        best_th = t["handle"]

                if not best_title and known_rot is None:
                    continue
                key = (round(ox / 50.0), round(oy / 50.0))
                prev = options.get(key)
                if prev is None or (grid_connected, -best_score) > (prev["grid_connected"], -prev["rank"]):
                    options[key] = {
                        "origin": [round(ox, 4), round(oy, 4)],
                        "bbox": [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)],
                        "rotation_deg": rot_deg,
                        "cad_origin": [round(v, 4) for v in rotate_xy(ox, oy, -rot_deg)],
                        "spans": [round(dx, 3), round(dy, 3)],
                        "span_error": [round(dx - x_span, 3), round(dy - y_span, 3)],
                        "title": best_title,
                        "title_handle": best_th,
                        "axis_handles": [xh, xg, yh, yg],
                        "grid_connected": grid_connected,
                        "rank": round(best_score, 4),
                    }
        return options

    options = solve_options(build_pairs(allow_relaxed=False))
    if not options:
        options = solve_options(build_pairs(allow_relaxed=True))
    return sorted(options.values(), key=lambda o: (-o.get("grid_connected", 0), o["rank"]))


def _extract_master_axes_from_view(
    bubbles: List[Tuple[str, float, float, str]],
    view: Dict[str, Any],
    spec_x_pair: Tuple[str, str],
    spec_y_pair: Tuple[str, str],
    spec_x_span: float,
    spec_y_span: float,
    global_offset: Tuple[float, float] = (0.0, 0.0),
    grid_lines: Optional[Tuple[list, list]] = None,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Extract all X and Y axis coordinates in global mm from a located reference plan view.

    When long grid lines are available in the view, snaps each bubble-labeled axis to its
    actual long grid line (removing systematic CAD text-origin or joggled-bubble offsets).
    """
    rot = view["rotation_deg"]
    ox, oy = view["origin"]
    x0, y0, x1, y1 = view["bbox"]
    gx_off, gy_off = global_offset

    x_vals: Dict[str, List[float]] = defaultdict(list)
    y_vals: Dict[str, List[float]] = defaultdict(list)

    for lbl, bx, by, _ in bubbles:
        rx, ry = rotate_xy(bx, by, rot)
        # X-axis bubbles sit along bottom (y0) or top (y1) edges within [x0 - 3000, x1 + 3000]
        on_horiz_edge = (min(abs(ry - y0), abs(ry - y1)) < 1600.0) and (x0 - 3000.0 <= rx <= x1 + 3000.0)
        # Y-axis bubbles sit along left (x0) or right (x1) edges within [y0 - 3000, y1 + 3000]
        on_vert_edge = (min(abs(rx - x0), abs(rx - x1)) < 1600.0) and (y0 - 3000.0 <= ry <= y1 + 3000.0)
        if on_horiz_edge and not on_vert_edge:
            x_vals[lbl].append(rx - ox + gx_off)
        elif on_vert_edge and not on_horiz_edge:
            y_vals[lbl].append(ry - oy + gy_off)

    master_x = {lbl: round(float(np.median(vs)), 3) for lbl, vs in x_vals.items()}
    master_y = {lbl: round(float(np.median(vs)), 3) for lbl, vs in y_vals.items()}

    ux, vx = normalize_axis_label(spec_x_pair[0]), normalize_axis_label(spec_x_pair[1])
    uy, vy = normalize_axis_label(spec_y_pair[0]), normalize_axis_label(spec_y_pair[1])

    # Snap bubble coordinates to true long grid lines inside this view when present
    if grid_lines is not None:
        v_lines, h_lines = grid_lines
        min_v_ov = max(2000.0, min(12000.0, 0.25 * (y1 - y0)))
        min_h_ov = max(2000.0, min(12000.0, 0.25 * (x1 - x0)))
        v_obs = _cluster_1d(
            [
                cx - ox + gx_off
                for cx, vy0, vy1, _ in v_lines
                if x0 - 3000.0 <= cx <= x1 + 3000.0 and (min(vy1, y1 + 2000.0) - max(vy0, y0 - 2000.0)) >= min_v_ov
            ],
            tol=5.0,
        )
        h_obs = _cluster_1d(
            [
                cy - oy + gy_off
                for cy, hx0, hx1, _ in h_lines
                if y0 - 3000.0 <= cy <= y1 + 3000.0 and (min(hx1, x1 + 2000.0) - max(hx0, x0 - 2000.0)) >= min_h_ov
            ],
            tol=5.0,
        )

        def snap_map(raw_map: Dict[str, float], obs_lines: List[float], anchor_a: str, val_a: float, anchor_b: str, val_b: float) -> Dict[str, float]:
            if len(obs_lines) < 2:
                return raw_map

            def count_hits(b_shift: float) -> int:
                return sum(
                    1
                    for bval in raw_map.values()
                    if any(abs((bval - b_shift) - g) <= 25.0 for g in obs_lines)
                )

            # Estimate uniform systematic bubble-to-grid bias ONLY when backed by multi-axis consensus!
            # Never average two disagreeing anchors (e.g. un-joggled 0mm + joggled -400mm -> bogus -200mm bias!).
            hits_zero = count_hits(0.0)
            bias = 0.0
            cand_biases: List[float] = []
            if anchor_a in raw_map and anchor_b in raw_map:
                da = raw_map[anchor_a] - val_a
                db = raw_map[anchor_b] - val_b
                if abs(da - db) <= 20.0 and abs(0.5 * (da + db)) <= 600.0:
                    cand_biases.append(0.5 * (da + db))
            # Also check mode of (bval - g) across all axes for uniform text-origin shift
            diff_bins: Dict[int, List[float]] = defaultdict(list)
            for bval in raw_map.values():
                for g in obs_lines:
                    d = bval - g
                    if 10.0 < abs(d) <= 500.0:
                        diff_bins[int(round(d / 8.0))].append(d)
            for bk, vals_b in sorted(diff_bins.items(), key=lambda kv: -len(kv[1]))[:4]:
                comb_b = vals_b + diff_bins.get(bk - 1, []) + diff_bins.get(bk + 1, [])
                if comb_b:
                    cand_biases.append(float(np.median(comb_b)))

            best_hits = hits_zero
            for cb in cand_biases:
                ch = count_hits(cb)
                if ch > best_hits and ch >= max(2, int(math.ceil(0.55 * len(raw_map)))):
                    best_hits = ch
                    bias = cb

            snapped: Dict[str, float] = {}
            claimed_grids: set = set()
            # Pre-claim exact anchor grid lines if present
            for a_lbl, a_val in ((anchor_a, val_a), (anchor_b, val_b)):
                near_a = [g for g in obs_lines if abs(g - a_val) <= 15.0]
                if near_a:
                    claimed_grids.add(min(near_a, key=lambda g: abs(g - a_val)))

            # Pass 1: Snap un-joggled axes tightly to their long grid line
            remaining: List[Tuple[str, float, float]] = []
            for lbl, bval in raw_map.items():
                if lbl == anchor_a:
                    snapped[lbl] = round(val_a, 3)
                    continue
                if lbl == anchor_b:
                    snapped[lbl] = round(val_b, 3)
                    continue
                est = bval - bias
                dists = sorted((abs(g - est), g) for g in obs_lines)
                best_d, best_g = dists[0]
                second_d = dists[1][0] if len(dists) > 1 else 1e9
                if best_d <= 60.0 or (best_d <= 150.0 and best_d < 0.55 * second_d):
                    snapped[lbl] = round(best_g, 3)
                    claimed_grids.add(best_g)
                else:
                    remaining.append((lbl, bval, est))

            # Pass 2: Snap joggled bubbles (e.g. +/-400..550mm CAD bubble offsets on crowded expansion-joint grids)
            # to nearest unclaimed long grid line within 650 mm; reject non-axis detail bubbles (>650mm from all grids!)
            unclaimed = [g for g in obs_lines if g not in claimed_grids]
            for lbl, bval, est in remaining:
                if unclaimed:
                    u_dists = sorted((abs(g - est), g) for g in unclaimed)
                    u_best_d, u_best_g = u_dists[0]
                    if u_best_d <= 650.0:
                        snapped[lbl] = round(u_best_g, 3)
                        claimed_grids.add(u_best_g)
                        unclaimed.remove(u_best_g)
                        continue
                all_d = min(abs(g - est) for g in obs_lines)
                if all_d <= 450.0:
                    best_g = min(obs_lines, key=lambda g: abs(g - est))
                    snapped[lbl] = round(best_g, 3)
                elif len(obs_lines) < 3:
                    snapped[lbl] = round(est, 3) if abs(bias) >= 2.0 else bval
                # Else (> 650 mm from EVERY long grid line on a real gridded plan): drop non-axis detail callout bubble!
            return snapped

        master_x = snap_map(master_x, v_obs, ux, gx_off, vx, gx_off + spec_x_span)
        master_y = snap_map(master_y, h_obs, uy, gy_off, vy, gy_off + spec_y_span)

    # Guarantee instruction-defined anchor axes are exact
    master_x[ux] = round(gx_off, 3)
    master_x[vx] = round(gx_off + spec_x_span, 3)
    master_y[uy] = round(gy_off, 3)
    master_y[vy] = round(gy_off + spec_y_span, 3)
    return master_x, master_y


def locate_master_frame(arch_scan: Dict[str, Any], spec: AxisSpec) -> Dict[str, Any]:
    """Locate the reference architectural plan and build the Master Global Axis Dictionary."""
    bubbles = extract_axis_bubbles(arch_scan)
    cand_angles = _dominant_grid_angles(arch_scan)

    best_view = None
    best_rot = 0.0
    best_key: Optional[Tuple[int, int, int, float]] = None
    best_axes: Tuple[Dict[str, float], Dict[str, float]] = ({}, {})

    for rot in cand_angles:
        gl = _extract_long_grid_lines(arch_scan, rot)
        mtexts = merge_baseline_texts(arch_scan["texts"], rot)
        opts = _match_reference_at_angle(
            bubbles,
            gl,
            mtexts,
            spec.x_pair,
            spec.y_pair,
            spec.x_span_mm,
            spec.y_span_mm,
            spec.origin_floor,
            spec.explicit_cad_origin_mm,
            rot,
        )
        for opt in opts[:5]:
            mx, my = _extract_master_axes_from_view(
                bubbles, opt, spec.x_pair, spec.y_pair, spec.x_span_mm, spec.y_span_mm, grid_lines=gl
            )
            is_not_1_50 = 0 if re.search(r"1[:：]50\b", opt.get("title", "")) else 1
            grid_conn = int(opt.get("grid_connected", 0))
            has_full_grid = 1 if (len(mx) >= 3 and len(my) >= 3) else 0
            cand_key = (is_not_1_50, grid_conn, has_full_grid, len(mx) + len(my), -opt["rank"])
            if best_key is None or cand_key > best_key:
                best_key = cand_key
                best_view = opt
                best_rot = rot
                best_axes = (mx, my)

    if best_view is None:
        raise ValueError(f"Could not locate reference plan for axes {spec.x_pair}, {spec.y_pair}")

    master_x, master_y = best_axes

    # If basement origin has an alternate ground-floor axis mapping (e.g. prelim 005), merge its axes too!
    alt_view = None
    if spec.ground_alt_origin_axes and spec.ground_alt_origin_global_mm and spec.ground_alt_x_pair:
        ay_pair = spec.ground_alt_y_pair or (spec.ground_alt_origin_axes[1], "B")
        ax_span = spec.ground_alt_x_span_mm or spec.x_span_mm
        ay_span = spec.ground_alt_y_span_mm or spec.y_span_mm
        gl = _extract_long_grid_lines(arch_scan, best_rot)
        mtexts = merge_baseline_texts(arch_scan["texts"], best_rot)
        alt_opts = _match_reference_at_angle(
            bubbles, gl, mtexts, spec.ground_alt_x_pair, ay_pair, ax_span, ay_span, "首层", None, best_rot
        )
        if alt_opts:
            alt_view = alt_opts[0]
            ax2, ay2 = _extract_master_axes_from_view(
                bubbles,
                alt_view,
                spec.ground_alt_x_pair,
                ay_pair,
                ax_span,
                ay_span,
                global_offset=spec.ground_alt_origin_global_mm,
                grid_lines=gl,
            )
            for k, v in ax2.items():
                master_x.setdefault(k, v)
            for k, v in ay2.items():
                master_y.setdefault(k, v)

    return {
        "rotation_deg": best_rot,
        "reference_view": best_view,
        "alt_ground_view": alt_view,
        "master_axes_x": master_x,
        "master_axes_y": master_y,
    }


def _find_axis_rows(
    rot_bubbles: List[Tuple[str, float, float, str]],
    master_map: Dict[str, float],
    dim: int,
    scale: float = 1.0,
) -> List[Dict[str, Any]]:
    """Group collinear axis bubbles along dim (0=X horizontal row, 1=Y vertical row) agreeing on translation offset."""
    # Filter to bubbles present in master_map
    pts = []
    for lbl, x, y, h in rot_bubbles:
        if lbl not in master_map:
            continue
        a, b = (x, y) if dim == 0 else (y, x)
        pts.append((lbl, a, b, h, a - scale * master_map[lbl]))

    # Cluster by transverse coordinate b (collinear within 120 mm)
    pts.sort(key=lambda p: p[2])
    b_clusters: List[List[tuple]] = []
    for p in pts:
        if not b_clusters or p[2] - b_clusters[-1][-1][2] > 120.0:
            b_clusters.append([p])
        else:
            b_clusters[-1].append(p)

    rows: List[Dict[str, Any]] = []
    for cluster in b_clusters:
        if len(cluster) < 2:
            continue
        # Within a collinear row, there may be multiple side-by-side drawings at different offsets!
        # Group by offset consensus (within 8 mm)
        cluster_by_off = sorted(cluster, key=lambda p: p[4])
        off_groups: List[List[tuple]] = []
        for p in cluster_by_off:
            if not off_groups or p[4] - off_groups[-1][-1][4] > 8.0:
                off_groups.append([p])
            else:
                off_groups[-1].append(p)

        for grp in off_groups:
            distinct_labels = {p[0] for p in grp}
            if len(distinct_labels) < 2:
                continue
            origin_val = float(np.median([p[4] for p in grp]))
            transverse_val = float(np.median([p[2] for p in grp]))

            # Include nearby displaced edge axes (within 700 mm) as extent bounds, flagging residual
            ext = list(grp)
            present = set(distinct_labels)
            for cand in cluster:
                if cand[0] in present:
                    continue
                if abs(cand[4] - origin_val) < 700.0:
                    ext.append(cand)
                    present.add(cand[0])

            # Keep one best bubble per label
            by_lbl: Dict[str, tuple] = {}
            for p in ext:
                if p[0] not in by_lbl or abs(p[4] - origin_val) < abs(by_lbl[p[0]][4] - origin_val):
                    by_lbl[p[0]] = p
            members = sorted(by_lbl.values(), key=lambda p: p[1])
            lo = members[0][1]
            hi = members[-1][1]
            if hi - lo < 1000.0:
                continue
            residuals = {p[0]: round(p[4] - origin_val, 3) for p in members}
            rows.append(
                {
                    "dim": dim,
                    "origin": round(origin_val, 4),
                    "transverse": round(transverse_val, 2),
                    "lo": round(lo, 2),
                    "hi": round(hi, 2),
                    "axes": [p[0] for p in members],
                    "handles": [p[3] for p in members],
                    "residuals": residuals,
                    "inliers": len(distinct_labels),
                    "scale": scale,
                }
            )
    return rows


def _parse_chinese_num(token: str) -> Optional[int]:
    """Convert Chinese/Arabic floor numeral to integer (e.g. '首'->1, '负一'->-1, '十二'->12)."""
    t = token.strip()
    if not t:
        return None
    if t in ("首", "底", "一", "1"):
        return 1
    if re.fullmatch(r"-?\d+", t):
        return int(t)
    neg = False
    if t.startswith(("负", "地下", "B", "b", "-")):
        neg = True
        t = re.sub(r"^(?:负|地下|[Bb-])", "", t)
        if not t:
            return -1
    if re.fullmatch(r"\d+", t):
        v = int(t)
        return -v if neg else v
    cmap = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
    if t == "十":
        v = 10
    elif "十" in t:
        parts = t.split("十")
        tens = cmap.get(parts[0], 1) if parts[0] else 1
        ones = cmap.get(parts[1], 0) if len(parts) > 1 and parts[1] else 0
        v = tens * 10 + ones
    elif t in cmap:
        v = cmap[t]
    else:
        return None
    return -v if neg else v


def parse_view_title(title: str, discipline: str) -> Dict[str, Any]:
    """Classify a drawing title into view_kind, floor list, elevation mentions, and floor range."""
    s_raw = re.sub(r"\s+", "", title)
    # Strip standard drawing scales cleanly without eating adjacent elevation digits (e.g. '1:1003.600' -> ' 3.600')
    s_spaced = _RE_STD_SCALE.sub(" ", s_raw)
    s_spaced = re.sub(r"^\d+%+", "", s_spaced)
    s = re.sub(r"\s+", "", s_spaced)
    info: Dict[str, Any] = {
        "title": title,
        "view_kind": "unknown",
        "floors": [],
        "named_levels": [],
        "elevations_mm": [],
        "elev_range_mm": None,
        "symbolic_elev": "",
        "is_detail": False,
        "is_site": False,
        "zone": "",
    }
    if not s:
        return info
    # Reject general construction note clauses / sentences (e.g. "3.2 梁板混凝土强度等级为C30，详见总说明。")
    if "。" in s or "；" in s or re.search(r"(?:强度等级|详见总说明|施工说明|按图集|构造措施|本图采用)", s):
        return info
    if "总平面" in s:
        info["is_site"] = True
        info["view_kind"] = "site"
        return info
    if _RE_DIAGRAM_EXCLUDE.search(s):
        info["is_detail"] = True
        info["view_kind"] = "diagram"
        return info
    if _RE_DETAIL_EXCLUDE.search(s) and "楼梯" not in s:
        info["is_detail"] = True
        info["view_kind"] = "detail"
        return info

    # Zone labels (e.g. 主楼, 裙房, A区, B区)
    for z in ("主楼", "裙房", "东区", "西区", "南区", "北区", "A区", "B区", "C区"):
        if z in s:
            info["zone"] = z
            break

    # Extract explicit elevations in title (e.g. -0.060, 4.200, 7.800、11.400, 5.05~13.55m, 1:100 3.600(891.9002F))
    m_er = re.search(r"(-?\d{1,2}\.\d{1,3})\s*m?\s*[~～至-]\s*(?:标高)?\s*(-?\d{1,2}\.\d{1,3})", s_spaced)
    if m_er:
        z0, z1 = round(float(m_er.group(1)) * 1000.0, 1), round(float(m_er.group(2)) * 1000.0, 1)
        if -25000.0 <= min(z0, z1) and max(z0, z1) <= 120000.0:
            info["elev_range_mm"] = [min(z0, z1), max(z0, z1)]
            info["elevations_mm"] = [z0, z1]
    else:
        elevs = []
        for x in re.findall(r"(?<![.\d])(-?\d{1,2}\.\d{2,3})(?=m|米|处|、|,|，|结|梁|板|柱|墙|平|标|至|~|～|楼|屋|\(|（|\)|）|\s|$)", s_spaced):
            val = round(float(x) * 1000.0, 1)
            if -25000.0 <= val <= 120000.0:
                elevs.append(val)
        if elevs:
            info["elevations_mm"] = elevs
        elif re.search(r"标高\s*H[a-zA-Z]?\s*m?(?:梁|板|结|平)", s):
            info["symbolic_elev"] = "H"

    # Determine view_kind
    if discipline == "architecture":
        if _RE_STAIR_TITLE.search(s):
            info["view_kind"] = "arch_stair_detail"
        elif "立面" in s:
            info["view_kind"] = "arch_elevation"
        elif "剖面" in s:
            info["view_kind"] = "arch_section"
        elif any(k in s for k in ("屋顶", "屋面")):
            info["view_kind"] = "arch_roof"
        elif "平面" in s:
            info["view_kind"] = "arch_plan"
    else:
        if "楼梯" in s or "楼体" in s:
            info["view_kind"] = "struct_stair"
        elif any(k in s for k in ("地梁", "基础梁")) and "柱" not in s:
            info["view_kind"] = "struct_beam"
            info["is_ground_beam"] = True
        elif any(k in s for k in ("基础", "承台", "桩位", "筏板", "独立基础")) and "柱" not in s:
            info["view_kind"] = "struct_foundation"
        elif any(k in s for k in ("柱", "墙柱", "竖向构件")):
            info["view_kind"] = "struct_column"
        elif "梁" in s and "板" not in s:
            info["view_kind"] = "struct_beam"
        elif "板" in s and "梁" not in s:
            info["view_kind"] = "struct_slab"
        elif "结构平面" in s or ("梁" in s and "板" in s):
            info["view_kind"] = "struct_beam_slab"

    # Strip decimal elevation expressions before matching floor ranges so '5.05~13.55' never parses as floors!
    s_no_elev = re.sub(r"-?\d+\.\d+\s*m?", "", s)
    # Detect explicit '地下室顶板' before parsing '地下室' as basement floor -1
    if "地下室顶板" in s_no_elev:
        info["named_levels"].append("地下室顶板")
    s_for_floors = s_no_elev.replace("地下室顶板", "")

    # Extract floor numbers & ranges from title
    m_fr = re.search(
        r"(负[一二三\d]+|地下[一二三\d]+|地下室|基顶|基础顶?|首|底|[一二三四五六七八九十]+|(?<!\d)\d{1,2})层?(?:板面)?\s*[~～至-]\s*(负[一二三\d]+|地下[一二三\d]+|[一二三四五六七八九十]+|(?<!\d)\d{1,2}|屋顶|屋面|闷顶|顶)(?:层|板面)",
        s_for_floors,
    )
    if m_fr:
        a_tok, b_tok = m_fr.group(1), m_fr.group(2)
        info["named_levels"].append(f"{a_tok}~{b_tok}")
        na = _parse_chinese_num(a_tok)
        nb = _parse_chinese_num(b_tok)
        if na is not None and nb is not None and nb >= na and nb - na <= 25:
            info["floors"] = [f for f in range(na, nb + 1) if f != 0]
        elif a_tok in ("基顶", "基础", "基础顶") and nb is not None:
            info["floors"] = list(range(1, max(2, nb)))
    else:
        for m in re.finditer(r"(负[一二三\d]+|地下[一二三\d]+|地下室|首|底|[一二三四五六七八九十]+|(?<!\d)\d{1,2})(?:[、,，]([一二三四五六七八九十]+|\d{1,2}))*层", s_for_floors):
            full = m.group(0)[:-1]
            for part in re.split(r"[、,，]", full):
                n = _parse_chinese_num(part)
                if n is not None and n not in info["floors"]:
                    info["floors"].append(n)
        if "地下室" in s_for_floors and -1 not in info["floors"]:
            info["floors"].append(-1)

    for nm in ("小屋面", "出屋面", "闷顶", "屋顶", "屋面", "机房", "顶层", "裙房顶", "女儿墙", "阁楼", "夹层", "标准层", "基础顶", "基顶", "柱顶"):
        if nm in s_no_elev and nm not in info["named_levels"]:
            info["named_levels"].append(nm)

    return info


def _cluster_1d(vals: List[float], tol: float = 15.0) -> List[float]:
    if not vals:
        return []
    sv = sorted(vals)
    groups: List[List[float]] = [[sv[0]]]
    for v in sv[1:]:
        if v - groups[-1][-1] <= tol:
            groups[-1].append(v)
        else:
            groups.append([v])
    return [float(np.median(g)) for g in groups]


def _match_1d_spacing(obs: List[float], ref: List[float], tol: float = 20.0) -> Optional[Tuple[float, int, float, float]]:
    """Find translation offset `off` maximizing inliers where (o - off) matches a value in ref within tol."""
    if len(obs) < 2 or len(ref) < 2:
        return None
    votes: Counter = Counter()
    raw_offs: Dict[int, List[float]] = defaultdict(list)
    for o in obs:
        for r in ref:
            off = o - r
            k = int(round(off / 10.0))
            votes[k] += 1
            raw_offs[k].append(off)
    if not votes:
        return None
    best_off = None
    best_inliers = 0
    best_lo, best_hi = 0.0, 0.0
    for k, _ in votes.most_common(12):
        cand_offs = raw_offs[k] + raw_offs.get(k - 1, []) + raw_offs.get(k + 1, [])
        off = float(np.median(cand_offs))
        matched = [o for o in obs if any(abs((o - off) - r) <= tol for r in ref)]
        if len(matched) > best_inliers:
            best_inliers = len(matched)
            best_off = off
            best_lo, best_hi = min(matched), max(matched)
    if best_off is None:
        return None
    return best_off, best_inliers, best_lo, best_hi


def _discover_views_by_grid_spacing(
    scan: Dict[str, Any],
    master_x: Dict[str, float],
    master_y: Dict[str, float],
    rot_candidates: List[float],
) -> Tuple[float, List[Dict[str, Any]]]:
    """Fallback view registration for unlabeled structural plans via orthogonal AXIS/DOTE grid-line spacing."""
    ref_xs = sorted(master_x.values())
    ref_ys = sorted(master_y.values())
    if len(ref_xs) < 2 or len(ref_ys) < 2:
        return rot_candidates[0], []

    min_x_hits = max(2, min(4, int(math.ceil(0.5 * len(ref_xs)))))
    min_y_hits = max(2, min(4, int(math.ceil(0.5 * len(ref_ys)))))

    for rot in rot_candidates:
        v_lines, h_lines = _extract_long_grid_lines(scan, rot)
        if len(v_lines) < min_x_hits or len(h_lines) < min_y_hits:
            continue
        # Connected components of intersecting vertical & horizontal grid lines (pad by 1500 mm)
        nv, nh = len(v_lines), len(h_lines)
        adj_v: List[List[int]] = [[] for _ in range(nv)]
        adj_h: List[List[int]] = [[] for _ in range(nh)]
        pad = 1500.0
        for vi, (vx, vy0, vy1, _) in enumerate(v_lines):
            for hi, (hy, hx0, hx1, _) in enumerate(h_lines):
                if hx0 - pad <= vx <= hx1 + pad and vy0 - pad <= hy <= vy1 + pad:
                    adj_v[vi].append(hi)
                    adj_h[hi].append(vi)

        seen_v = [False] * nv
        seen_h = [False] * nh
        comps = []
        for vi in range(nv):
            if seen_v[vi] or not adj_v[vi]:
                continue
            cv, ch = [], []
            qv = [vi]
            seen_v[vi] = True
            while qv:
                cur_v = qv.pop()
                cv.append(cur_v)
                for hi in adj_v[cur_v]:
                    if not seen_h[hi]:
                        seen_h[hi] = True
                        ch.append(hi)
                        for nvi in adj_h[hi]:
                            if not seen_v[nvi]:
                                seen_v[nvi] = True
                                qv.append(nvi)
            if len(cv) >= min_x_hits and len(ch) >= min_y_hits:
                comps.append((cv, ch))

        found: List[Dict[str, Any]] = []
        for cv, ch in comps:
            obs_x = _cluster_1d([v_lines[i][0] for i in cv], tol=15.0)
            obs_y = _cluster_1d([h_lines[i][0] for i in ch], tol=15.0)
            mx = _match_1d_spacing(obs_x, ref_xs, tol=25.0)
            my = _match_1d_spacing(obs_y, ref_ys, tol=25.0)
            if mx is None or my is None:
                continue
            ox, nx_hit, gx_lo, gx_hi = mx
            oy, ny_hit, gy_lo, gy_hi = my
            ok_x = nx_hit >= min_x_hits or (ny_hit >= 6 and nx_hit >= 2)
            ok_y = ny_hit >= min_y_hits or (nx_hit >= 6 and ny_hit >= 2)
            if not (ok_x and ok_y):
                continue
            x0 = min(min(h_lines[i][1] for i in ch), gx_lo)
            x1 = max(max(h_lines[i][2] for i in ch), gx_hi)
            y0 = min(min(v_lines[i][1] for i in cv), gy_lo)
            y1 = max(max(v_lines[i][2] for i in cv), gy_hi)
            xr_stub = {
                "origin": round(ox, 4),
                "transverse": round(gy_lo - 2000.0, 2),
                "lo": round(gx_lo, 2),
                "hi": round(gx_hi, 2),
                "residuals": {k: 0.0 for k in master_x if any(abs((o - ox) - master_x[k]) <= 25.0 for o in obs_x)},
                "inliers": nx_hit,
            }
            yr_stub = {
                "origin": round(oy, 4),
                "transverse": round(gx_lo - 2000.0, 2),
                "lo": round(gy_lo, 2),
                "hi": round(gy_hi, 2),
                "residuals": {k: 0.0 for k in master_y if any(abs((o - oy) - master_y[k]) <= 25.0 for o in obs_y)},
                "inliers": ny_hit,
            }
            found.append(
                {
                    "ox": ox,
                    "oy": oy,
                    "x0": x0,
                    "x1": x1,
                    "y0": y0,
                    "y1": y1,
                    "x_rows": [xr_stub],
                    "y_rows": [yr_stub],
                }
            )
        if found:
            return rot, found
    return rot_candidates[0], []


def discover_plan_views(
    scan: Dict[str, Any],
    master: Dict[str, Any],
    discipline: str,
) -> List[Dict[str, Any]]:
    """Discover and globally register ALL plan views in an architectural or structural DXF."""
    bubbles = extract_axis_bubbles(scan)
    master_x = master["master_axes_x"]
    master_y = master["master_axes_y"]
    if not master_x or not master_y:
        return []

    mx_span = max(master_x.values()) - min(master_x.values())
    my_span = max(master_y.values()) - min(master_y.values())
    max_extent_x = max(mx_span + 22000.0, 45000.0)
    max_extent_y = max(my_span + 22000.0, 45000.0)

    # Try reference rotation first, then other quarter-turns if nothing found
    ref_rot = master["rotation_deg"]
    rot_candidates = [ref_rot] + [((ref_rot + q) % 360.0) for q in (90.0, 270.0, 180.0)]

    chosen_rot = ref_rot
    x_rows: List[Dict[str, Any]] = []
    y_rows: List[Dict[str, Any]] = []
    for rot in rot_candidates:
        rb = [(lbl, *rotate_xy(x, y, rot), h) for lbl, x, y, h in bubbles]
        xr = _find_axis_rows(rb, master_x, dim=0, scale=1.0)
        yr = _find_axis_rows(rb, master_y, dim=1, scale=1.0)
        if xr and yr:
            chosen_rot = rot
            x_rows, y_rows = xr, yr
            break

    merged_views: List[Dict[str, Any]] = []
    if x_rows and y_rows:
        # Pair X-rows and Y-rows into distinct plan views.
        # Guard against absorbing an adjacent stacked floor plan's bubble row: corner gap <= 12 m
        # AND no intervening same-origin bubble row sits strictly between them!
        candidates: List[Dict[str, Any]] = []
        for xr in x_rows:
            ox = xr["origin"]
            y_row_pos = xr["transverse"]
            for yr in y_rows:
                oy = yr["origin"]
                x_row_pos = yr["transverse"]
                if not (xr["lo"] - 12500.0 <= x_row_pos <= xr["hi"] + 12500.0):
                    continue
                if not (yr["lo"] - 12500.0 <= y_row_pos <= yr["hi"] + 12500.0):
                    continue
                if xr["lo"] + 1500.0 < x_row_pos < xr["hi"] - 1500.0:
                    continue
                if yr["lo"] + 1500.0 < y_row_pos < yr["hi"] - 1500.0:
                    continue
                dx_c = min(abs(x_row_pos - xr["lo"]), abs(x_row_pos - xr["hi"]))
                dy_c = min(abs(y_row_pos - yr["lo"]), abs(y_row_pos - yr["hi"]))
                if dx_c > 12500.0 or dy_c > 12500.0:
                    continue
                # Reject if another X-row (same ox) lies strictly between y_row_pos and yr's nearest end!
                if y_row_pos < yr["lo"]:
                    if any(
                        other is not xr
                        and abs(other["origin"] - ox) <= 50.0
                        and y_row_pos + 500.0 < other["transverse"] <= yr["lo"] + 500.0
                        for other in x_rows
                    ):
                        continue
                elif y_row_pos > yr["hi"]:
                    if any(
                        other is not xr
                        and abs(other["origin"] - ox) <= 50.0
                        and yr["hi"] - 500.0 <= other["transverse"] < y_row_pos - 500.0
                        for other in x_rows
                    ):
                        continue
                if x_row_pos < xr["lo"]:
                    if any(
                        other is not yr
                        and abs(other["origin"] - oy) <= 50.0
                        and x_row_pos + 500.0 < other["transverse"] <= xr["lo"] + 500.0
                        for other in y_rows
                    ):
                        continue
                elif x_row_pos > xr["hi"]:
                    if any(
                        other is not yr
                        and abs(other["origin"] - oy) <= 50.0
                        and xr["hi"] - 500.0 <= other["transverse"] < x_row_pos - 500.0
                        for other in y_rows
                    ):
                        continue
                candidates.append(
                    {
                        "ox": ox,
                        "oy": oy,
                        "xr": xr,
                        "yr": yr,
                        "x_bounds": [min(xr["lo"], x_row_pos), max(xr["hi"], x_row_pos)],
                        "y_bounds": [min(yr["lo"], y_row_pos), max(yr["hi"], y_row_pos)],
                    }
                )

        # Merge paired (xr, yr) belonging to the SAME drawing (same origin within 30 mm AND within max_extent)
        for c in candidates:
            placed = False
            for mv in merged_views:
                if abs(mv["ox"] - c["ox"]) > 30.0 or abs(mv["oy"] - c["oy"]) > 30.0:
                    continue
                nx0 = min(mv["x0"], c["x_bounds"][0])
                nx1 = max(mv["x1"], c["x_bounds"][1])
                ny0 = min(mv["y0"], c["y_bounds"][0])
                ny1 = max(mv["y1"], c["y_bounds"][1])
                if (nx1 - nx0) <= max_extent_x and (ny1 - ny0) <= max_extent_y:
                    mv["x_rows"].append(c["xr"])
                    mv["y_rows"].append(c["yr"])
                    mv["x0"], mv["x1"] = nx0, nx1
                    mv["y0"], mv["y1"] = ny0, ny1
                    placed = True
                    break
            if not placed:
                merged_views.append(
                    {
                        "ox": c["ox"],
                        "oy": c["oy"],
                        "x0": c["x_bounds"][0],
                        "x1": c["x_bounds"][1],
                        "y0": c["y_bounds"][0],
                        "y1": c["y_bounds"][1],
                        "x_rows": [c["xr"]],
                        "y_rows": [c["yr"]],
                    }
                )

    # Fallback for unlabeled structural drawings (e.g. DOTE/AXIS grid lines with stripped bubble texts!)
    if not merged_views and discipline == "structure":
        chosen_rot, merged_views = _discover_views_by_grid_spacing(scan, master_x, master_y, rot_candidates)

    if not merged_views:
        return []

    # Deduplicate merged views whose bboxes heavily overlap (e.g. slight origin split > 30mm on noisy drawings)
    merged_views.sort(key=lambda mv: -(sum(r["inliers"] for r in mv["x_rows"]) + sum(r["inliers"] for r in mv["y_rows"])))
    deduped: List[Dict[str, Any]] = []
    for mv in merged_views:
        cx, cy = 0.5 * (mv["x0"] + mv["x1"]), 0.5 * (mv["y0"] + mv["y1"])
        dup = False
        for kept in deduped:
            ix = min(mv["x1"], kept["x1"]) - max(mv["x0"], kept["x0"])
            iy = min(mv["y1"], kept["y1"]) - max(mv["y0"], kept["y0"])
            if ix > 0 and iy > 0:
                area_i = ix * iy
                area_m = max(1.0, (mv["x1"] - mv["x0"]) * (mv["y1"] - mv["y0"]))
                area_k = max(1.0, (kept["x1"] - kept["x0"]) * (kept["y1"] - kept["y0"]))
                if area_i / min(area_m, area_k) > 0.65:
                    dup = True
                    break
        if not dup:
            deduped.append(mv)

    # Merge baseline texts once for title binding
    mtexts = merge_baseline_texts(scan["texts"], chosen_rot)
    title_cands = []
    for t in mtexts:
        s = re.sub(r"\s+", "", t["text"])
        if len(s) < 4 or len(s) > 36:
            continue
        if _RE_NOTE_SENTENCE.search(s):
            continue
        # Reject numbered specification notes ('1.本图', '2、图中'), detail callouts ('详...'), table headers;
        # explicitly preserve positive decimal-elevation titles like '3.550梁平面布置图' or '13.55m梁结构平面图'!
        if re.match(r"^(?:\d+[、．]|\d+\.(?!\d{1,3}(?:m|米|~|～|至|-|\(|（|层|梁|板|柱|墙|结|平|屋))|详|见|注|楼层层高|图例|附注)", s):
            continue
        if not re.search(r"(平面图|布置图|配筋图|施工图|结构图|大样图|平面$|布置图\d+$|平面图\d+$)", _RE_STD_SCALE.sub("", s)):
            continue
        title_cands.append(t)

    # Extract long grid lines once for independent origin refinement & residual verification
    view_v_lines, view_h_lines = _extract_long_grid_lines(scan, chosen_rot)

    def _refine_origin_1d(
        obs_lines: List[float],
        matched_labels: Sequence[str],
        master_map: Dict[str, float],
        o_init: float,
    ) -> Tuple[float, float, Dict[str, float]]:
        """Refine 1D view origin against independent long grid lines (removes systematic text-bubble shift)."""
        valid_lbls = [lbl for lbl in matched_labels if lbl in master_map]
        if len(obs_lines) < 2 or len(valid_lbls) < 2:
            return o_init, 0.0, {}
        # Count exact matches at delta = 0 first
        zero_hits = sum(1 for lbl in valid_lbls if any(abs((g - o_init) - master_map[lbl]) <= 5.0 for g in obs_lines))
        votes: Counter = Counter()
        deltas_by_bin: Dict[int, List[float]] = defaultdict(list)
        for lbl in valid_lbls:
            m_val = master_map[lbl]
            for g in obs_lines:
                d = (g - m_val) - o_init
                if abs(d) <= 2500.0:
                    b = int(round(d / 4.0))
                    votes[b] += 1
                    deltas_by_bin[b].append(d)
        best_delta = 0.0
        best_hits = zero_hits
        min_req = max(2, min(3, int(math.ceil(0.5 * len(valid_lbls)))))
        min_req_large = max(3, int(math.ceil(0.75 * len(valid_lbls))))
        for b, _ in votes.most_common(16):
            cands = deltas_by_bin[b] + deltas_by_bin.get(b - 1, []) + deltas_by_bin.get(b + 1, [])
            cand_d = float(np.median(cands))
            o_try = o_init + cand_d
            hits = sum(1 for lbl in valid_lbls if any(abs((g - o_try) - master_map[lbl]) <= 5.0 for g in obs_lines))
            # Large shifts (> 500 mm) require zero initial matches and strong consensus across >= 75% of axes!
            if abs(cand_d) > 500.0 and not (zero_hits == 0 and hits >= min_req_large):
                continue
            if hits > best_hits or (hits == best_hits and abs(cand_d) < abs(best_delta)):
                best_hits = hits
                best_delta = cand_d
        # Only shift origin when strong grid-line consensus beats zero-shift (or tiny < 3mm snap with >= min_req)
        if best_hits >= min_req and (best_hits > zero_hits or abs(best_delta) <= 3.0):
            o_final = o_init + best_delta
        else:
            o_final = o_init
            best_delta = 0.0
        # Compute independent per-axis grid-line residual for QA verification (never hide rigid view shifts!)
        locked_axes = sum(
            1 for lbl in valid_lbls if any(abs((g - o_final) - master_map[lbl]) <= 15.0 for g in obs_lines)
        )
        view_locked = locked_axes >= max(2, int(math.ceil(0.5 * len(valid_lbls))))
        grid_res: Dict[str, float] = {}
        for lbl in valid_lbls:
            m_val = master_map[lbl]
            nearest = min(obs_lines, key=lambda g: abs((g - o_final) - m_val))
            err = (nearest - o_final) - m_val
            if abs(err) > 50.0 and view_locked:
                # If the view origin itself is locked to >=50% of its grid lines and `nearest` already
                # belongs to a different master axis within 15 mm, `lbl` simply has no long line in this sub-view.
                if any(ol != lbl and abs((nearest - o_final) - oval) <= 15.0 for ol, oval in master_map.items()):
                    continue
            if abs(err) <= 3000.0:
                grid_res[lbl] = round(err, 3)
        return round(o_final, 4), round(best_delta, 3), grid_res

    # Recompute rotated bubbles at chosen_rot once for full-span renumbered-grid verification
    chosen_rb = [(lbl, *rotate_xy(x, y, chosen_rot), h) for lbl, x, y, h in bubbles]

    # Finalize views with tight non-overlapping bboxes and unique, non-crossing title binding
    mx_lo, mx_hi = min(master_x.values()), max(master_x.values())
    my_lo, my_hi = min(master_y.values()), max(master_y.values())

    pre_views: List[Dict[str, Any]] = []
    for idx, mv in enumerate(deduped):
        all_ox = [r["origin"] for r in mv["x_rows"]]
        all_oy = [r["origin"] for r in mv["y_rows"]]
        ox = float(np.median(all_ox))
        oy = float(np.median(all_oy))

        ax_x: Dict[str, float] = {}
        for r in mv["x_rows"]:
            for k, res in r["residuals"].items():
                if k not in ax_x or abs(res) < abs(ax_x[k]):
                    ax_x[k] = res
        ax_y: Dict[str, float] = {}
        for r in mv["y_rows"]:
            for k, res in r["residuals"].items():
                if k not in ax_y or abs(res) < abs(ax_y[k]):
                    ax_y[k] = res

        gx_lo = min(r["lo"] for r in mv["x_rows"])
        gx_hi = max(r["hi"] for r in mv["x_rows"])
        gy_lo = min(r["lo"] for r in mv["y_rows"])
        gy_hi = max(r["hi"] for r in mv["y_rows"])

        # Detect full-span renumbered grids (e.g. structural drawings omitting intermediate stairwell axes so
        # axes 1..7 span the exact full building width as master axes 1..9, causing label-RANSAC to shift by 1 bay!).
        # Uses actual axis bubbles sitting on the view's own bubble rows (immune to S_AXISDIM dimension lines!).
        def _align_full_span_renumbered_1d(
            rows_list: List[Dict[str, Any]],
            dim: int,
            g_lo: float,
            g_hi: float,
            o_cur: float,
            master_map: Dict[str, float],
            m_lo: float,
            m_hi: float,
            ax_dict: Dict[str, float],
        ) -> Tuple[float, float, float, Dict[str, float], bool]:
            m_span = m_hi - m_lo
            if m_span < 5000.0 or len(master_map) < 4 or not rows_list:
                return o_cur, g_lo, g_hi, ax_dict, False
            row_ts = [r["transverse"] for r in rows_list]
            # Gather all axis bubbles lying on the SAME transverse bubble row(s) as this view
            row_coords: List[float] = []
            for _lbl, bx, by, _bh in chosen_rb:
                t_val = by if dim == 0 else bx
                p_val = bx if dim == 0 else by
                if any(abs(t_val - rt) <= 300.0 for rt in row_ts):
                    row_coords.append(p_val)
            cand_coords = _cluster_1d(row_coords, tol=30.0)
            if len(cand_coords) < 3:
                return o_cur, g_lo, g_hi, ax_dict, False
            seed = [c_pos for c_pos in cand_coords if g_lo - 500.0 <= c_pos <= g_hi + 500.0]
            if not seed:
                return o_cur, g_lo, g_hi, ax_dict, False
            max_gap = max(12500.0, 0.35 * m_span)
            comp = list(seed)
            changed = True
            while changed:
                changed = False
                c_min, c_max = min(comp), max(comp)
                for c_pos in cand_coords:
                    if c_pos in comp:
                        continue
                    if (c_min - max_gap <= c_pos < c_min) or (c_max < c_pos <= c_max + max_gap):
                        if max(c_max, c_pos) - min(c_min, c_pos) <= m_span + 1000.0:
                            comp.append(c_pos)
                            changed = True
            c_min, c_max = min(comp), max(comp)
            if abs((c_max - c_min) - m_span) > 250.0:
                return o_cur, g_lo, g_hi, ax_dict, False
            o_span = c_min - m_lo
            if abs(o_span - o_cur) < 1000.0:
                return o_cur, g_lo, g_hi, ax_dict, False
            oob_cur = sum(1 for c_pos in comp if (c_pos - o_cur) < m_lo - 1000.0 or (c_pos - o_cur) > m_hi + 1000.0)
            oob_new = sum(1 for c_pos in comp if (c_pos - o_span) < m_lo - 250.0 or (c_pos - o_span) > m_hi + 250.0)
            if oob_cur == 0 or oob_new > 0:
                return o_cur, g_lo, g_hi, ax_dict, False
            m_vals = list(master_map.items())
            hits_cur = sum(1 for _, mv_coord in m_vals if any(abs((c_pos - o_cur) - mv_coord) <= 40.0 for c_pos in comp))
            hits_new = sum(1 for _, mv_coord in m_vals if any(abs((c_pos - o_span) - mv_coord) <= 40.0 for c_pos in comp))
            if hits_new >= hits_cur and hits_new >= max(4, int(0.60 * len(m_vals))):
                new_ax: Dict[str, float] = {}
                for lbl, mv_coord in m_vals:
                    nearest = min(comp, key=lambda c_pos: abs((c_pos - o_span) - mv_coord))
                    err = (nearest - o_span) - mv_coord
                    if abs(err) <= 40.0:
                        new_ax[lbl] = round(err, 2)
                return round(o_span, 4), c_min, c_max, new_ax, True
            return o_cur, g_lo, g_hi, ax_dict, False

        ox, gx_lo, gx_hi, ax_x, span_aligned_x = _align_full_span_renumbered_1d(
            mv["x_rows"], 0, gx_lo, gx_hi, ox, master_x, mx_lo, mx_hi, ax_x
        )
        oy, gy_lo, gy_hi, ax_y, span_aligned_y = _align_full_span_renumbered_1d(
            mv["y_rows"], 1, gy_lo, gy_hi, oy, master_y, my_lo, my_hi, ax_y
        )

        if span_aligned_x:
            mv["x0"] = min(mv["x0"], gx_lo - 2500.0)
            mv["x1"] = max(mv["x1"], gx_hi + 2500.0)
        if span_aligned_y:
            mv["y0"] = min(mv["y0"], gy_lo - 2500.0)
            mv["y1"] = max(mv["y1"], gy_hi + 2500.0)

        # Refine (ox, oy) independently using actual long grid lines spanning this view
        min_v_ov = max(2000.0, min(12000.0, 0.25 * max(1.0, gy_hi - gy_lo)))
        min_h_ov = max(2000.0, min(12000.0, 0.25 * max(1.0, gx_hi - gx_lo)))
        local_v = _cluster_1d(
            [
                cx
                for cx, vy0, vy1, _ in view_v_lines
                if gx_lo - 1500.0 <= cx <= gx_hi + 1500.0 and (min(vy1, gy_hi + 2500.0) - max(vy0, gy_lo - 2500.0)) >= min_v_ov
            ],
            tol=5.0,
        )
        local_h = _cluster_1d(
            [
                cy
                for cy, hx0, hx1, _ in view_h_lines
                if gy_lo - 1500.0 <= cy <= gy_hi + 1500.0 and (min(hx1, gx_hi + 2500.0) - max(hx0, gx_lo - 2500.0)) >= min_h_ov
            ],
            tol=5.0,
        )
        ox, dx_ref, gres_x = _refine_origin_1d(local_v, list(ax_x.keys()), master_x, ox)
        oy, dy_ref, gres_y = _refine_origin_1d(local_h, list(ax_y.keys()), master_y, oy)
        if abs(dx_ref) > 0.0:
            gx_lo += dx_ref
            gx_hi += dx_ref
            if abs(dx_ref) > 50.0:
                mv["x0"] += dx_ref
                mv["x1"] += dx_ref
        if abs(dy_ref) > 0.0:
            gy_lo += dy_ref
            gy_hi += dy_ref
            if abs(dy_ref) > 50.0:
                mv["y0"] += dy_ref
                mv["y1"] += dy_ref

        # Bound view bbox closely to actual grid extents (bubble rows up to 6.5m outside grid, never 16m spillover!)
        x0 = max(gx_lo - 6500.0, min(mv["x0"], gx_lo - 2500.0))
        x1 = min(gx_hi + 6500.0, max(mv["x1"], gx_hi + 2500.0))
        y0 = max(gy_lo - 6500.0, min(mv["y0"], gy_lo - 2500.0))
        y1 = min(gy_hi + 6500.0, max(mv["y1"], gy_hi + 2500.0))

        # If edge axis bubbles were displaced/omitted on a single-zone plan (e.g. missing end axes within 12 m),
        # expand bbox modestly toward master grid extents (capped at 12 m so multi-zone sheets never spill into neighbors!)
        if len(ax_x) >= 4 and (gx_hi - gx_lo) >= 0.55 * mx_span:
            x0 = min(x0, max(gx_lo - 12000.0, ox + mx_lo - 3000.0))
            x1 = max(x1, min(gx_hi + 12000.0, ox + mx_hi + 3000.0))
        if len(ax_y) >= 3 and (gy_hi - gy_lo) >= 0.55 * my_span:
            y0 = min(y0, max(gy_lo - 12000.0, oy + my_lo - 3000.0))
            y1 = max(y1, min(gy_hi + 12000.0, oy + my_hi + 3000.0))

        # Clip bbox midway if another view is adjacent
        for other in deduped:
            if other is mv:
                continue
            oy_overlap = min(y1, other["y1"]) - max(y0, other["y0"])
            ox_overlap = min(x1, other["x1"]) - max(x0, other["x0"])
            if oy_overlap > 2000.0:
                if other["x0"] > mv["x1"] - 500.0 and other["x0"] < x1:
                    x1 = min(x1, 0.5 * (mv["x1"] + other["x0"]))
                if other["x1"] < mv["x0"] + 500.0 and other["x1"] > x0:
                    x0 = max(x0, 0.5 * (mv["x0"] + other["x1"]))
            if ox_overlap > 2000.0:
                if other["y0"] > mv["y1"] - 500.0 and other["y0"] < y1:
                    y1 = min(y1, 0.5 * (mv["y1"] + other["y0"]))
                if other["y1"] < mv["y0"] + 500.0 and other["y1"] > y0:
                    y0 = max(y0, 0.5 * (mv["y0"] + other["y1"]))

        bot_ref_y = min([r["transverse"] for r in mv["x_rows"]] + [gy_lo])
        pre_views.append(
            {
                "idx": idx,
                "mv": mv,
                "ox": ox,
                "oy": oy,
                "ax_x": ax_x,
                "ax_y": ax_y,
                "gx_lo": gx_lo,
                "gx_hi": gx_hi,
                "gy_lo": gy_lo,
                "gy_hi": gy_hi,
                "x0": x0,
                "y0": y0,
                "x1": x1,
                "y1": y1,
                "bot_ref_y": bot_ref_y,
                "grid_refinement_mm": [dx_ref, dy_ref],
                "grid_residuals_x": gres_x,
                "grid_residuals_y": gres_y,
            }
        )

    # Global 1-to-1 title binding (preventing a title on an adjacent sheet from being stolen by 4 neighboring views!)
    # For each view, compute non-crossing search bounds relative to all other views
    pair_scores: List[Tuple[float, int, int]] = []  # (score, view_i, title_j)
    for vi, pv in enumerate(pre_views):
        x0, y0, x1, y1 = pv["x0"], pv["y0"], pv["x1"], pv["y1"]
        gx_lo, gx_hi, gy_lo, gy_hi = pv["gx_lo"], pv["gx_hi"], pv["gy_lo"], pv["gy_hi"]
        bot_ref_y = pv["bot_ref_y"]
        w = max(1.0, x1 - x0)
        h_box = max(1.0, y1 - y0)
        cx_view = 0.5 * (gx_lo + gx_hi)

        # Compute non-crossing neighbor limits (do not search past another view's interior!)
        lim_left = x0 - 15000.0
        lim_right = x1 + 78000.0
        lim_bot = min(y0, bot_ref_y) - 26000.0
        for oi, ov in enumerate(pre_views):
            if oi == vi:
                continue
            # Neighbor to the right on same horizontal strip
            if min(y1, ov["y1"]) - max(y0, ov["y0"]) > 2000.0:
                if ov["gx_lo"] > gx_hi:
                    lim_right = min(lim_right, ov["gx_lo"] - 500.0)
                if ov["gx_hi"] < gx_lo:
                    lim_left = max(lim_left, ov["gx_hi"] + 500.0)
            # Neighbor below on same vertical strip
            if min(x1, ov["x1"]) - max(x0, ov["x0"]) > 2000.0:
                if ov["gy_hi"] < gy_lo:
                    lim_bot = max(lim_bot, ov["gy_hi"] + 500.0)

        for tj, t in enumerate(title_cands):
            tx, ty = t["x"], t["y"]
            if not (lim_left <= tx <= lim_right and lim_bot <= ty <= y1 + 8000.0):
                continue
            in_below = (x0 - 15000.0 <= tx <= min(lim_right, x1 + 38000.0)) and (lim_bot <= ty <= gy_lo + max(8000.0, h_box * 0.22))
            in_titleblock = (x1 - 5000.0 <= tx <= lim_right) and (lim_bot <= ty <= y1 + 8000.0) and _RE_TITLEBLOCK_LAYER.search(t["layer"])
            if not (in_below or in_titleblock):
                continue
            parsed_cand = parse_view_title(t["text"], discipline)
            if parsed_cand["view_kind"] == "unknown" and not parsed_cand["is_site"]:
                continue
            dx = abs(tx - cx_view) / max(w, 10000.0)
            dy = abs(ty - (bot_ref_y - 2500.0)) / max(h_box, 10000.0)
            sc = dx + dy * 1.5
            if _RE_TITLEBLOCK_LAYER.search(t["layer"]):
                sc += 1.4
            if t["h"] >= 350.0:
                sc -= 0.25
            if "图" in t["text"]:
                sc -= 0.35
            if discipline == "structure" and (parsed_cand["elevations_mm"] or parsed_cand["floors"] or parsed_cand["named_levels"]):
                sc -= 0.40
            pair_scores.append((sc, vi, tj))

    pair_scores.sort(key=lambda z: z[0])
    assigned_title: Dict[int, int] = {}
    used_titles = set()
    for sc, vi, tj in pair_scores:
        if vi in assigned_title or tj in used_titles:
            continue
        assigned_title[vi] = tj
        used_titles.add(tj)

    views: List[Dict[str, Any]] = []
    for vi, pv in enumerate(pre_views):
        idx = pv["idx"]
        ox, oy = pv["ox"], pv["oy"]
        x0, y0, x1, y1 = pv["x0"], pv["y0"], pv["x1"], pv["y1"]
        gx_lo, gx_hi, gy_lo, gy_hi = pv["gx_lo"], pv["gx_hi"], pv["gy_lo"], pv["gy_hi"]
        ax_x, ax_y = pv["ax_x"], pv["ax_y"]

        if vi in assigned_title:
            t_best = title_cands[assigned_title[vi]]
            best_title = t_best["text"]
            best_th = t_best["handle"]
        else:
            best_title = ""
            best_th = ""

        tinfo = parse_view_title(best_title, discipline)
        # Resolve symbolic variable elevations like '标高Hm梁配筋图' from same-sheet-band 'H=6.000 / 9.000 / ...' notes
        if tinfo.get("symbolic_elev") == "H" and not tinfo["elevations_mm"]:
            sym_vals: List[float] = []
            band_y_mid = 0.5 * (y0 + y1)
            band_half = max(35000.0, (y1 - y0) * 1.4)
            # Search rotated scan texts on the same horizontal sheet row for 'H = N.NNN'
            rot_all_txts = []
            for raw_s, tx_r, ty_r, th_r, tr_r, lyr_r, h_r in scan["texts"]:
                rtx, rty = rotate_xy(tx_r, ty_r, chosen_rot)
                if abs(rty - band_y_mid) <= band_half:
                    rot_all_txts.append((raw_s.strip(), rtx, rty))
            for ts, rtx, rty in rot_all_txts:
                m_hv = re.search(r"(?<![A-Za-z])H\s*[=＝]\s*(-?\d{1,2}\.\d{2,3}(?:\s*[,，、;；]\s*-?\d{1,2}\.\d{2,3})*)", ts)
                if not m_hv:
                    continue
                first_vals = [round(float(v) * 1000.0, 1) for v in re.findall(r"-?\d{1,2}\.\d{2,3}", m_hv.group(1))]
                # Also collect vertically stacked bare elevation numbers directly below this 'H=...' cell!
                stacked = list(first_vals)
                col_cands = []
                for ts2, rx2, ry2 in rot_all_txts:
                    if rtx - 1500.0 <= rx2 <= rtx + 5000.0 and rty - 6000.0 <= ry2 <= rty - 120.0:
                        if re.fullmatch(r"[+-]?\d{1,2}\.\d{2,3}", ts2):
                            val2 = round(float(ts2) * 1000.0, 1)
                            if -15000.0 <= val2 <= 100000.0:
                                col_cands.append((ry2, val2))
                col_cands.sort(key=lambda p: -p[0])  # top to bottom
                last_y = rty
                for ry2, val2 in col_cands:
                    if last_y - ry2 <= 1200.0:
                        stacked.append(val2)
                        last_y = ry2
                    else:
                        break
                if len(stacked) > len(sym_vals):
                    sym_vals = sorted(set(stacked))
            if sym_vals:
                tinfo["elevations_mm"] = sym_vals

        if not tinfo["elevations_mm"] and not tinfo["floors"] and not tinfo["named_levels"]:
            # First check bare elevation text immediately left of the matched title (e.g. '10.770' + '梁平法施工图')
            if vi in assigned_title:
                tb = title_cands[assigned_title[vi]]
                left_elevs = []
                for t in mtexts:
                    dx_l = tb["x"] - t["x"]
                    dy_l = abs(t["y"] - tb["y"])
                    if 50.0 <= dx_l <= 5500.0 and dy_l <= 450.0:
                        nums = [round(float(x) * 1000.0, 1) for x in re.findall(r"(?<![.\d])(-?\d{1,2}\.\d{2,3})(?![.\d])", t["text"])]
                        if nums:
                            left_elevs.extend((dx_l, n) for n in nums)
                if left_elevs:
                    left_elevs.sort(key=lambda p: p[0])
                    vals = sorted({v for _, v in left_elevs})
                    tinfo["elevations_mm"] = vals
                    if len(vals) == 2 and tinfo["view_kind"] == "struct_column" and vals[1] > vals[0] + 300.0:
                        tinfo["elev_range_mm"] = [vals[0], vals[1]]
            if not tinfo["elevations_mm"]:
                for t in mtexts:
                    tx, ty = t["x"], t["y"]
                    if not (x0 - 5000.0 <= tx <= x1 + 15000.0 and y0 - 16000.0 <= ty <= y1 + 5000.0):
                        continue
                    m_er = re.search(r"标高范围?[:：]?\s*(-?\d+\.\d+)\s*[~～至]\s*(-?\d+\.\d+)", t["text"])
                    if m_er:
                        z0, z1 = round(float(m_er.group(1)) * 1000.0, 1), round(float(m_er.group(2)) * 1000.0, 1)
                        tinfo["elev_range_mm"] = [min(z0, z1), max(z0, z1)]
                        tinfo["elevations_mm"] = [z0, z1]
                        break
                    m_h = re.search(r"(?:结构基准楼面标高|楼面标高|板面标高|梁顶标高|板顶标高)[^-\d]{0,8}(-?\d+\.\d{2,3})", t["text"])
                    if m_h:
                        tinfo["elevations_mm"] = [round(float(m_h.group(1)) * 1000.0, 1)]
                        break

        gres_x = pv["grid_residuals_x"]
        gres_y = pv["grid_residuals_y"]
        all_gres = [abs(v) for v in list(gres_x.values()) + list(gres_y.values())]
        max_gres = round(max(all_gres), 3) if all_gres else None
        axis_warnings = [
            f"{axis_dir}:{lbl}={err:+.1f}mm"
            for axis_dir, gmap in (("X", gres_x), ("Y", gres_y))
            for lbl, err in gmap.items()
            if abs(err) > 50.0
        ]

        views.append(
            {
                "id": f"{discipline[0].upper()}{idx + 1:02d}",
                "discipline": discipline,
                "rotation_deg": chosen_rot,
                "origin": [round(ox, 4), round(oy, 4)],
                "bbox_rot": [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)],
                "grid_bbox_rot": [round(gx_lo, 2), round(gy_lo, 2), round(gx_hi, 2), round(gy_hi, 2)],
                "grid_bbox_global": [
                    round(gx_lo - ox, 1),
                    round(gy_lo - oy, 1),
                    round(gx_hi - ox, 1),
                    round(gy_hi - oy, 1),
                ],
                "axes_x": ax_x,
                "axes_y": ax_y,
                "grid_refinement_mm": pv["grid_refinement_mm"],
                "grid_residuals_x": gres_x,
                "grid_residuals_y": gres_y,
                "max_grid_residual_mm": max_gres,
                "axis_warnings": axis_warnings,
                "title": best_title,
                "title_handle": best_th,
                **{k: v for k, v in tinfo.items() if k != "title"},
            }
        )

    # Sort nicely by discipline + view_kind + floor/elevation
    views.sort(key=lambda v: (v["view_kind"], v["floors"][0] if v["floors"] else 999, v["elevations_mm"][0] if v["elevations_mm"] else 999999.0))
    return views


def discover_non_plan_views(scan: Dict[str, Any], rot_deg: float = 0.0) -> Dict[str, List[Dict[str, Any]]]:
    """Locate Elevations (立面图), Sections (剖面图), Stair Details, Door/Window Schedules (门窗表), and Level Tables (层高表)."""
    mtexts = merge_baseline_texts(scan["texts"], rot_deg)
    found: Dict[str, List[Dict[str, Any]]] = {
        "elevations": [],
        "sections": [],
        "door_window_tables": [],
        "level_tables": [],
        "column_tables": [],
        "stair_details": [],
    }
    for t in mtexts:
        s = re.sub(r"\s+", "", t["text"])
        if len(s) > 40 or _RE_NOTE_SENTENCE.search(s):
            continue
        if _RE_TITLEBLOCK_LAYER.search(t["layer"]) and not re.search(r"门窗表|层高表", s):
            continue
        entry = {"title": t["text"], "x": round(t["x"], 1), "y": round(t["y"], 1), "layer": t["layer"], "handle": t["handle"]}
        if re.search(r"门窗表", s) and not re.search(r"说明|备注|选料", s):
            found["door_window_tables"].append(entry)
        elif re.search(r"层高表|楼面标高.*表|标高Hs", s):
            found["level_tables"].append(entry)
        elif re.search(r"柱表", s) and len(s) <= 15:
            found["column_tables"].append(entry)
        elif re.search(r"立面图", s):
            found["elevations"].append(entry)
        elif re.search(r"剖面图", s) and "详" not in s:
            found["sections"].append(entry)
        elif re.search(r"楼梯.*(?:大样|详图|剖面)", s):
            found["stair_details"].append(entry)
    return found
