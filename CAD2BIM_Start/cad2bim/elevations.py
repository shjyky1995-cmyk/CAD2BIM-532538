"""Multi-storey elevation graph builder & door/window/level schedule parser.

Fuses evidence across architectural plans, elevations/sections, structural level tables
(层高表), structural plan titles, and instruction.md without ever reading reference.ifc.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from cad2bim.instruction_parser import AxisSpec
from cad2bim.views import rotate_xy

# Standard Chinese architectural door/window mark patterns
_RE_DW_MARK = re.compile(
    r"^(?:FM|GFM|JFM|BFM|TLM|ZCM|HM|SM|WM|QM|TM|XM|CM|ZM|GM|BM|KM|AM|YM|PM|DM|LM|JM|MM|MLC|MC|MQ|TLC|LC|GC|BC|BY|PC|AC|XC|TC|JC|FC|KC|C|M)"
    r"[甲乙丙丁]?[-_]?\d{1,4}[a-zA-Z'′]?[甲乙丙丁]?反?(?:[-_][a-zA-Z0-9]+)?$",
    re.I,
)
_RE_NON_DW_SCHEDULE_ROW = re.compile(r"配电箱|弱电|强电|消防箱|消火栓|设备箱|智能箱|电表箱|箱体|预留洞|留洞位置")
_RE_ELEV_NUM = re.compile(r"^[±+-]?(\d{1,2}\.\d{2,3})$")


def _parse_elev_text_mm(s: str) -> Optional[float]:
    t = s.strip().replace(" ", "")
    if not t:
        return None
    if t in ("±0.000", "±0.00", "+0.000", "0.000", "-0.000"):
        return 0.0
    m = re.fullmatch(r"([±+-]?)(\d{1,2}\.\d{2,3})", t)
    if not m:
        return None
    val = float(m.group(2)) * 1000.0
    if m.group(1) == "-":
        val = -val
    if val < -25000.0 or val > 120000.0:
        return None
    return round(val, 1)


def _extract_view_elevation_markers(
    scan: Dict[str, Any],
    view: Dict[str, Any],
) -> List[float]:
    """Extract plausible floor elevation markers (mm) located inside an architectural plan view."""
    rot = view["rotation_deg"]
    x0, y0, x1, y1 = view["bbox_rot"]
    vals: List[float] = []
    for s, x, y, th, trot, layer, h in scan["texts"]:
        if len(s) > 12:
            continue
        rx, ry = rotate_xy(x, y, rot)
        if not (x0 <= rx <= x1 and y0 <= ry <= y1):
            continue
        ev = _parse_elev_text_mm(s)
        if ev is None:
            continue
        # Prioritize markers on elevation/symbol layers or with ± / 3 decimals
        is_elev_layer = bool(re.search(r"ELEV|LEVL|SYMB|DIM|标高|BG|TEXT|NOTE", layer, re.I))
        if is_elev_layer or "±" in s or re.search(r"\.\d{3}$", s.strip()):
            vals.append(ev)
    return vals


def parse_structural_level_tables(struct_scan: Dict[str, Any]) -> Dict[str, float]:
    """Parse structural 层高表 / 标高Hs tables into {floor_key: Hs_mm}.

    Searches BOTH below AND above column headers because PKPM level tables stack rows bottom-to-top.
    """
    texts = struct_scan["texts"]
    headers = [
        (x, y, s)
        for s, x, y, th, trot, layer, h in texts
        if re.search(r"标高\s*Hs|板面标高|楼面标高|标高[（(]m[)）]", s, re.I) and len(s) <= 22
    ]
    votes: Dict[str, List[float]] = defaultdict(list)

    for hx, hy, _ in headers:
        col_nums = []
        row_labels = []
        for s, x, y, th, trot, layer, h in texts:
            # Search BOTH above (+18m) and below (-18m) header for bottom-to-top & top-to-bottom tables!
            if not (hy - 18000.0 <= y <= hy + 18000.0 and hx - 12000.0 <= x <= hx + 4000.0):
                continue
            if abs(y - hy) < 150.0:
                continue
            s_clean = re.sub(r"\s+", "", s)
            if abs(x - hx) < 1600.0:
                ev = _parse_elev_text_mm(s_clean)
                if ev is not None:
                    col_nums.append((ev, x, y))
            if x < hx - 300.0 and len(s_clean) <= 10:
                row_labels.append((s_clean, x, y))

        for lbl, lx, ly in row_labels:
            hits = [ev for ev, nx, ny in col_nums if abs(ny - ly) < 350.0]
            if len(hits) != 1:
                continue
            ev = hits[0]
            key = _normalize_level_key(lbl)
            if key is not None:
                # Physical sanity guards on table rows (reject mis-aligned header/footer numbers!)
                if key == "base" and not (-20000.0 <= ev <= -200.0):
                    continue
                if key == "-1" and not (-12000.0 <= ev <= -1500.0):
                    continue
                if key == "1" and not (-500.0 <= ev <= 500.0):
                    continue
                if key.isdigit():
                    fn = int(key)
                    if fn < 1 or fn > 30:
                        continue
                    # Must be cumulative elevation, NOT single-storey height (e.g. 3.600 on F3/F4/F5!)
                    if fn >= 2 and ev < max(1500.0, (fn - 1) * 1800.0):
                        continue
                votes[key].append(ev)

    out: Dict[str, float] = {}
    for k, vs in votes.items():
        c = Counter(vs).most_common(1)[0][0]
        out[k] = c
    return out


def _normalize_level_key(lbl: str) -> Optional[str]:
    s = re.sub(r"\s+", "", lbl)
    if s in ("基顶", "基础顶", "基础", "承台顶", "基础顶面"):
        return "base"
    if re.fullmatch(r"地下室|负一层|-1|B1|地下1层", s, re.I):
        return "-1"
    if re.fullmatch(r"(?:首|一|1|F1|1F)层?", s, re.I):
        return "1"
    m = re.fullmatch(r"(?:F)?(\d{1,2})(?:F|层)?", s, re.I)
    if m:
        return str(int(m.group(1)))
    cmap = {"二": "2", "三": "3", "四": "4", "五": "5", "六": "6", "七": "7", "八": "8", "九": "9", "十": "10"}
    m2 = re.fullmatch(r"([二三四五六七八九十])层?", s)
    if m2:
        return cmap[m2.group(1)]
    if "闷顶" in s:
        return "mezzanine"
    if "机房" in s or "出屋面" in s:
        return "penthouse"
    if "屋面" in s or "屋顶" in s or s in ("RF", "顶层"):
        return "roof"
    return None


def _extract_elevation_section_levels(arch_scan: Dict[str, Any], non_plan: Dict[str, list], rot_deg: float = 0.0) -> List[float]:
    """Extract floor-level elevations from vertical marker columns in 立面图 and 剖面图."""
    elev_views = non_plan.get("elevations", []) + non_plan.get("sections", [])
    votes: Counter = Counter()

    # Strategy 1: Markers in the region of 立面图/剖面图 views
    for ev_view in elev_views:
        vx, vy = ev_view["x"], ev_view["y"]
        pts = []
        for s, x, y, th, trot, layer, h in arch_scan["texts"]:
            if len(s) > 10:
                continue
            rx, ry = rotate_xy(x, y, rot_deg)
            if not (vx - 45000.0 <= rx <= vx + 45000.0 and vy - 10000.0 <= ry <= vy + 55000.0):
                continue
            val = _parse_elev_text_mm(s)
            if val is not None:
                pts.append((val, rx, ry))
        # Find vertically aligned columns of elevation markers (same X within 600 mm, >= 3 distinct levels including 0.0)
        pts.sort(key=lambda p: p[1])
        cols: List[List[tuple]] = []
        for p in pts:
            if not cols or p[1] - cols[-1][-1][1] > 600.0:
                cols.append([p])
            else:
                cols[-1].append(p)
        for col in cols:
            vals = sorted({p[0] for p in col})
            if len(vals) >= 3 and any(abs(v) < 10.0 for v in vals):
                # Check monotonicity: higher Y in elevation view must correspond to higher elevation value!
                # Check if |dy - dz| or linear correlation between ry and val is strong
                ys = np.array([p[2] for p in col], dtype=np.float64)
                zs = np.array([p[0] for p in col], dtype=np.float64)
                if np.std(ys) > 100.0 and np.std(zs) > 100.0:
                    corr = float(np.corrcoef(ys, zs)[0, 1])
                    if corr > 0.98:
                        for v in vals:
                            votes[v] += 2

    # Strategy 2: Global vertically-aligned columns of 3-decimal elevation texts across the entire DXF
    # (catches elevations/sections whose title wasn't directly below the marker column, e.g. Sample 004!)
    all_elev_pts = []
    for s, x, y, th, trot, layer, h in arch_scan["texts"]:
        st = s.strip()
        if not re.fullmatch(r"[±+-]?\d{1,2}\.\d{3}", st):
            continue
        val = _parse_elev_text_mm(st)
        if val is not None:
            rx, ry = rotate_xy(x, y, rot_deg)
            all_elev_pts.append((val, rx, ry))
    all_elev_pts.sort(key=lambda p: p[1])
    gcols: List[List[tuple]] = []
    for p in all_elev_pts:
        if not gcols or p[1] - gcols[-1][-1][1] > 400.0:
            gcols.append([p])
        else:
            gcols[-1].append(p)
    for col in gcols:
        # Sub-cluster by Y span (< 60 m) so two stacked views don't merge
        col.sort(key=lambda p: p[2])
        sub: List[List[tuple]] = []
        for p in col:
            if not sub or p[2] - sub[-1][-1][2] > 15000.0:
                sub.append([p])
            else:
                sub[-1].append(p)
        for grp in sub:
            vals = sorted({p[0] for p in grp})
            if len(vals) >= 4 and any(abs(v) < 10.0 for v in vals):
                ys = np.array([p[2] for p in grp], dtype=np.float64)
                zs = np.array([p[0] for p in grp], dtype=np.float64)
                if np.std(ys) > 500.0 and np.std(zs) > 500.0:
                    corr = float(np.corrcoef(ys, zs)[0, 1])
                    if corr > 0.99:
                        for v in vals:
                            votes[v] += 1

    # Filter out ground-level exterior step markers (-150, -300, -450) from primary storey stack
    # (keep basement levels <= -1500 and main floor levels >= 0)
    return sorted([v for v, cnt in votes.items() if cnt >= 2 and (v >= 0.0 or v <= -1500.0)])


def build_storey_graph(
    arch_scan: Dict[str, Any],
    struct_scan: Dict[str, Any],
    arch_views: List[Dict[str, Any]],
    struct_views: List[Dict[str, Any]],
    arch_non_plan: Dict[str, list],
    spec: AxisSpec,
    rot_deg: float = 0.0,
) -> Dict[str, Any]:
    """Construct the complete multi-storey architectural & structural elevation graph."""
    # 1. Structural level table (层高表)
    struct_table = parse_structural_level_tables(struct_scan)

    # 2. Architectural elevation/section marker stack
    elev_stack = _extract_elevation_section_levels(arch_scan, arch_non_plan, rot_deg)

    # 3. Structural beam/slab explicit elevations from structural view titles AND slab notes (e.g. "结构基准楼面标高H=3.800")
    struct_plan_elevs: List[float] = []
    for sv in struct_views:
        if sv["view_kind"] in ("struct_beam", "struct_slab", "struct_beam_slab"):
            for e in sv["elevations_mm"]:
                if -15000.0 <= e <= 100000.0:
                    struct_plan_elevs.append(e)
    for txt, x, y, th, trot, layer, h in struct_scan["texts"]:
        m_sn = re.search(r"(?:结构基准楼面标高|楼面标高为|板面标高均[^-\d]{0,12})[Hh]?[=＝]?\s*(-?\d{1,2}\.\d{2,3})", txt)
        if m_sn:
            val = round(float(m_sn.group(1)) * 1000.0, 1)
            if -15000.0 <= val <= 100000.0:
                struct_plan_elevs.append(val)
    for k, ev in struct_table.items():
        if k != "base" and -15000.0 <= ev <= 100000.0:
            struct_plan_elevs.append(ev)
    struct_plan_elevs = sorted(set(struct_plan_elevs))

    # 4. Determine all numbered floors present in architectural plans (deduplicating overlapping detail plans)
    arch_floor_views: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    roof_views: List[Dict[str, Any]] = []
    penthouse_views: List[Dict[str, Any]] = []
    for av in arch_views:
        if av["view_kind"] in ("arch_stair_detail", "arch_interior", "site", "detail", "diagram", "unknown"):
            continue
        if av["view_kind"] == "arch_roof" or any(n in av["named_levels"] for n in ("屋顶", "屋面")):
            roof_views.append(av)
            continue
        if any(n in av["named_levels"] for n in ("机房", "出屋面")):
            penthouse_views.append(av)
            continue
        if av["floors"]:
            for fl in av["floors"]:
                arch_floor_views[fl].append(av)
        elif "顶层" in av["named_levels"]:
            roof_views.append(av)

    def _dedup_overlapping_arch_views(vlist: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Drop smaller overlapping views (e.g. 1:50 local room plans) covered by a full 1:100 plan on the same floor."""
        if len(vlist) <= 1:
            return vlist
        def _area(v: Dict[str, Any]) -> float:
            gb = v.get("grid_bbox_global")
            if not gb or len(gb) != 4:
                return 0.0
            return max(0.0, (gb[2] - gb[0]) * (gb[3] - gb[1]))
        ranked = sorted(
            vlist,
            key=lambda v: (
                1 if re.search(r"1[:：](?:50|30|25|20)\b", v.get("title", "")) else 0,
                -_area(v),
            ),
        )
        kept: List[Dict[str, Any]] = []
        for v in ranked:
            gb = v.get("grid_bbox_global")
            va = _area(v)
            covered = False
            if gb and va > 0.0:
                for kv in kept:
                    kgb = kv.get("grid_bbox_global")
                    if not kgb:
                        continue
                    ix = min(gb[2], kgb[2]) - max(gb[0], kgb[0])
                    iy = min(gb[3], kgb[3]) - max(gb[1], kgb[1])
                    if ix > 0.0 and iy > 0.0 and (ix * iy) / va >= 0.70:
                        covered = True
                        break
            if not covered:
                kept.append(v)
        return kept

    for fl in list(arch_floor_views.keys()):
        arch_floor_views[fl] = _dedup_overlapping_arch_views(arch_floor_views[fl])
    roof_views = _dedup_overlapping_arch_views(roof_views)
    penthouse_views = _dedup_overlapping_arch_views(penthouse_views)

    # Floor 1 is ALWAYS anchored at arch_z = 0.0 mm
    floor_arch_z: Dict[int, float] = {1: 0.0}

    # Seed from instruction.md explicit elevations if provided
    md_name_to_floor = {"首层": 1, "一层": 1, "二层": 2, "三层": 3, "四层": 4, "五层": 5, "六层": 6, "七层": 7, "八层": 8, "负一层": -1, "地下室": -1}
    for k, v in spec.explicit_elevations_mm.items():
        if k in md_name_to_floor:
            floor_arch_z[md_name_to_floor[k]] = v

    # Extract per-view elevation marker modes from single-floor arch plans
    view_elev_modes: Dict[int, Counter] = defaultdict(Counter)
    for fl, vs in arch_floor_views.items():
        for av in vs:
            # Only trust interior plan elevation markers strongly if single-floor view
            if len(av["floors"]) == 1:
                for ev in _extract_view_elevation_markers(arch_scan, av):
                    view_elev_modes[fl][ev] += 1

    # Infer architectural finish delta (arch_z - struct_z) from floor 1/2 structural elevations
    finish_delta = 50.0  # standard default 50 mm
    near_zero_struct = [e for e in struct_plan_elevs if -150.0 <= e <= 0.0]
    if near_zero_struct:
        finish_delta = round(-max(near_zero_struct), 1)
    elif "1" in struct_table and -150.0 <= struct_table["1"] <= 0.0:
        finish_delta = round(-struct_table["1"], 1)

    # Filter elev_stack to primary storey-like levels (spacing >= 2000 mm from 0.0, or basement <= -2000 mm)
    # Remove intermediate stair half-landings (e.g., 1.950 between 0.000 and 3.900) when full storey intervals exist
    primary_above: List[float] = [0.0]
    # Also combine with (struct_plan_elev + finish_delta) rounded to nearest 50 mm as candidate storey levels!
    cand_levels = set(elev_stack)
    for se in struct_plan_elevs:
        if se > 1500.0:
            # Check if an arch elev_stack value is within 150 mm above se
            near_arch = [a for a in elev_stack if 0.0 <= a - se <= 150.0]
            if near_arch:
                cand_levels.add(near_arch[0])
            else:
                cand_levels.add(round((se + finish_delta) / 10.0) * 10.0)
    for k, se in struct_table.items():
        if k.lstrip("-").isdigit() and int(k) >= 2:
            near_arch = [a for a in elev_stack if 0.0 <= a - se <= 150.0]
            cand_levels.add(near_arch[0] if near_arch else round((se + finish_delta) / 10.0) * 10.0)
    for v in spec.explicit_elevations_mm.values():
        cand_levels.add(v)

    sorted_floors = sorted(set(arch_floor_views.keys()) | set(floor_arch_z.keys()))
    if not sorted_floors:
        sorted_floors = [1]

    # Resolve each numbered floor's exact architectural elevation
    # Check basement (-1): snap to elev_stack datum if within 100mm (avoids sunken sump/drain markers)
    if -1 in sorted_floors and -1 not in floor_arch_z:
        neg_stack = [e for e in elev_stack if -8000.0 <= e <= -2000.0]
        neg_cands = [e for e in view_elev_modes.get(-1, Counter()) if -8000.0 <= e <= -2000.0]
        if neg_stack:
            floor_arch_z[-1] = max(neg_stack)
        elif neg_cands:
            floor_arch_z[-1] = Counter({e: view_elev_modes[-1][e] for e in neg_cands}).most_common(1)[0][0]
        elif "-1" in struct_table:
            floor_arch_z[-1] = struct_table["-1"] + finish_delta
        else:
            floor_arch_z[-1] = -4200.0

    # Above-ground floors 2..N sequentially
    max_fl = max(sorted_floors)
    for fl in range(2, max_fl + 1):
        if fl in floor_arch_z:
            continue
        prev_z = floor_arch_z.get(fl - 1, (fl - 2) * 3600.0)
        # Check 0: Explicit elevation in single-floor arch plan view title (e.g. '二层平面图1:100 3.600')
        chosen = None
        title_elevs = [
            ev
            for av in arch_floor_views.get(fl, [])
            if len(av.get("floors", [])) == 1
            for ev in av.get("elevations_mm", [])
            if 2200.0 <= ev - prev_z <= 7500.0
        ]
        if title_elevs:
            corr_t = [ev for ev in title_elevs if any(abs(ev - c) <= 150.0 for c in cand_levels)]
            chosen = corr_t[0] if corr_t else title_elevs[0]

        # Check 1: Single-floor arch plan view's own interior elevation markers in plausible storey height [2400, 7000]
        # Prefer corroborated markers (matching elev_stack or struct_plan_elevs) so isolated local markers (e.g. 2.900)
        # cannot override a corroborated storey datum (e.g. 3.600)!
        if chosen is None and fl in view_elev_modes:
            plaus = [(cnt, ev) for ev, cnt in view_elev_modes[fl].items() if 2400.0 <= ev - prev_z <= 7000.0]
            if plaus:
                plaus.sort(
                    key=lambda p: (
                        any(abs(p[1] - c) <= 5.0 for c in elev_stack),
                        any(abs(p[1] - c) <= 120.0 for c in cand_levels),
                        p[0],
                    ),
                    reverse=True,
                )
                top_ev = plaus[0][1]
                is_corroborated = any(abs(top_ev - c) <= 120.0 for c in cand_levels)
                has_other_corroborated = any(
                    2400.0 <= e - prev_z <= 7000.0
                    and any(abs(e - se) <= 150.0 for se in struct_plan_elevs)
                    for e in elev_stack
                )
                if is_corroborated or not has_other_corroborated:
                    chosen = top_ev
                    # If an elev_stack datum sits 10..100mm above a sunken floor marker, snap to the true storey datum
                    up_snap = [e for e in elev_stack if 10.0 <= e - chosen <= 100.0]
                    if up_snap:
                        chosen = up_snap[0]
        # Check 2: Structural level table for floor fl
        if chosen is None and str(fl) in struct_table:
            se = struct_table[str(fl)]
            if 2200.0 <= (se + finish_delta) - prev_z <= 7000.0:
                near_arch = [a for a in elev_stack if 0.0 <= a - se <= 150.0]
                chosen = near_arch[0] if near_arch else se + finish_delta
        # Check 3: Next corroborated elevation in elev_stack / struct_plan_elevs at realistic storey height [2600, 6200]
        if chosen is None:
            # Prefer exact elev_stack levels corroborated by structural elevations or repeated storey spacing
            step_cands = [e for e in sorted(cand_levels) if 2600.0 <= e - prev_z <= 6200.0]
            if step_cands:
                # Check if a candidate matches the previous storey height (typical floor!)
                prev_step = (prev_z - floor_arch_z[fl - 2]) if (fl - 2) in floor_arch_z else None
                if prev_step is not None:
                    same_step = [e for e in step_cands if abs((e - prev_z) - prev_step) <= 100.0]
                    if same_step:
                        chosen = same_step[0]
                if chosen is None:
                    # Prefer candidates backed by structural beam/slab elevations
                    struct_backed = [e for e in step_cands if any(abs(e - se) <= 150.0 for se in struct_plan_elevs)]
                    if struct_backed:
                        # Pick closest to typical storey height (~3900 mm)
                        chosen = min(struct_backed, key=lambda e: abs((e - prev_z) - 3900.0))
                    else:
                        chosen = min(step_cands, key=lambda e: abs((e - prev_z) - 3900.0))
        if chosen is None:
            prev_step = (prev_z - floor_arch_z[fl - 2]) if (fl - 2) in floor_arch_z else 3600.0
            chosen = prev_z + prev_step
        floor_arch_z[fl] = round(chosen, 1)

    # Determine Roof elevation (top of highest numbered floor)
    max_fl = max(max_fl, max(floor_arch_z.keys()))
    top_fl_z = floor_arch_z[max_fl]
    typical_h = (top_fl_z - floor_arch_z[max_fl - 1]) if (max_fl - 1) in floor_arch_z else 3600.0
    if not (2200.0 <= typical_h <= 6500.0):
        typical_h = 3600.0
    roof_z = None
    # Check instruction.md ('闷顶层' or '屋面')
    for nm in ("闷顶层", "屋面", "屋顶层", "屋顶"):
        if nm in spec.explicit_elevations_mm and spec.explicit_elevations_mm[nm] > top_fl_z + 2000.0:
            roof_z = spec.explicit_elevations_mm[nm]
            break
    # Check structural roof view elevation or level table (distinguish main roof from smaller higher penthouse roof!)
    if roof_z is None:
        roof_struct_cands: List[Tuple[float, float]] = []  # (struct_elev_mm, view_area_mm2)
        for sv in struct_views:
            nlevels = sv.get("named_levels", [])
            if not any(n in nlevels for n in ("屋面", "屋顶", "闷顶")):
                continue
            if any(n in nlevels for n in ("小屋面", "出屋面", "机房")):
                continue
            gb = sv.get("grid_bbox_global") or [0.0, 0.0, 0.0, 0.0]
            area = max(0.0, (gb[2] - gb[0]) * (gb[3] - gb[1])) if len(gb) == 4 else 0.0
            for e in sv["elevations_mm"]:
                if top_fl_z + 2200.0 <= e + 150.0 <= top_fl_z + 7500.0:
                    roof_struct_cands.append((e, area))
        if roof_struct_cands:
            # Prefer a main roof matching typical storey height; otherwise pick largest-footprint / lowest main roof
            # (so an upper machine-room roof plan like 31.95 m never overwrites the 28.45 m main building roof!).
            expected_roof_s = top_fl_z + typical_h - finish_delta
            near_typical = [c for c in roof_struct_cands if abs(c[0] - expected_roof_s) <= 800.0]
            pool = near_typical if near_typical else roof_struct_cands
            pool.sort(key=lambda c: (-round(c[1] / 1e7), c[0]))
            se = pool[0][0]
            near_arch = [a for a in elev_stack if 0.0 <= a - se <= 150.0]
            roof_z = near_arch[0] if near_arch else se + finish_delta
    # Check elev_stack above top_fl_z FIRST (elevations/sections show true main roof datum, whereas roof plans often label parapet top)
    if roof_z is None:
        above_top = [e for e in sorted(elev_stack) if top_fl_z + 2400.0 <= e <= top_fl_z + 7500.0]
        if above_top:
            same_h = [e for e in above_top if abs((e - top_fl_z) - typical_h) <= 150.0]
            roof_z = same_h[0] if same_h else above_top[0]
    # Check roof_views interior elevation markers
    if roof_z is None and roof_views:
        r_modes: Counter = Counter()
        for rv in roof_views:
            for ev in _extract_view_elevation_markers(arch_scan, rv):
                if top_fl_z + 2200.0 <= ev <= top_fl_z + 7500.0:
                    r_modes[ev] += 1
        if r_modes:
            roof_z = r_modes.most_common(1)[0][0]
    # Fallback to cand_levels
    if roof_z is None:
        above_top = [e for e in sorted(cand_levels) if top_fl_z + 2400.0 <= e <= top_fl_z + 7500.0]
        if above_top:
            same_h = [e for e in above_top if abs((e - top_fl_z) - typical_h) <= 150.0]
            roof_z = same_h[0] if same_h else above_top[0]
    if roof_z is None or roof_z < top_fl_z + 2000.0:
        roof_z = top_fl_z + typical_h
    roof_z = round(roof_z, 1)

    # Check if there is a higher penthouse / stair-tower roof (机房层 / 出屋面 / 小屋面 / 最高屋脊)
    penthouse_top_z = None
    has_small_roof_sv = any(
        any(n in sv.get("named_levels", []) for n in ("小屋面", "出屋面", "机房"))
        for sv in struct_views
    )
    if "最高屋脊" in spec.explicit_elevations_mm and spec.explicit_elevations_mm["最高屋脊"] > roof_z + 300.0:
        penthouse_top_z = spec.explicit_elevations_mm["最高屋脊"]
    elif "penthouse" in struct_table and roof_z + 1500.0 <= struct_table["penthouse"] <= roof_z + 6500.0:
        penthouse_top_z = struct_table["penthouse"]
    elif "roof" in struct_table and roof_z + 2000.0 <= struct_table["roof"] <= roof_z + 6500.0:
        penthouse_top_z = struct_table["roof"]
    else:
        # Require a true penthouse/stair-tower storey height (>= 2400 mm above main roof, avoiding 1.2..2.0m parapet tops!)
        # unless an explicit penthouse or 小屋面 view exists.
        min_pent_h = 1800.0 if (penthouse_views or has_small_roof_sv) else 2400.0
        higher_elev = [e for e in sorted(elev_stack) if roof_z + min_pent_h <= e <= roof_z + 5500.0]
        higher_cand = [e for e in sorted(cand_levels) if roof_z + min_pent_h <= e <= roof_z + 5500.0]
        if higher_elev:
            penthouse_top_z = higher_elev[0]
        elif higher_cand and (penthouse_views or has_small_roof_sv or any(e >= roof_z + 2400.0 for e in higher_cand)):
            penthouse_top_z = higher_cand[0]

    # Infer foundation / base elevation AND whether it represents top (基顶) or bottom (基底) of footing!
    min_floor_z = min(floor_arch_z.values())
    foundation_z = None
    foundation_elev_role = "top"
    if "base" in struct_table and struct_table["base"] <= min_floor_z - 200.0:
        foundation_z = struct_table["base"]
        foundation_elev_role = "top"
    else:
        # Look for foundation elevations in structural foundation plans
        for sv in struct_views:
            if sv["view_kind"] != "struct_foundation":
                continue
            rot = sv["rotation_deg"]
            x0, y0, x1, y1 = sv["bbox_rot"]
            top_explicit: List[float] = []
            bot_explicit: List[float] = []
            has_top_cue = False
            has_bot_cue = False
            f_neg: List[float] = []
            for s, x, y, th, trot, layer, h in struct_scan["texts"]:
                rx, ry = rotate_xy(x, y, rot)
                if not (x0 - 8000.0 <= rx <= x1 + 8000.0 and y0 - 8000.0 <= ry <= y1 + 8000.0):
                    continue
                if re.search(r"基顶|基础顶|承台顶|筏板顶|顶标高|板面标高", s):
                    has_top_cue = True
                    for m_e in re.finditer(r"(?:基顶|基础顶|承台顶|筏板顶|顶标高|板面标高)[^-\d]{0,14}(-?\d{1,2}\.\d{2,3})", s):
                        v = round(float(m_e.group(1)) * 1000.0, 1)
                        if -15000.0 <= v <= min_floor_z - 200.0:
                            top_explicit.append(v)
                if re.search(r"基底|基础底|承台底|筏板底|垫层顶|板底|底标高", s):
                    has_bot_cue = True
                    for m_e in re.finditer(r"(?:基底|基础底|承台底|筏板底|垫层顶|板底|底标高)[^-\d]{0,14}(-?\d{1,2}\.\d{2,3})", s):
                        v = round(float(m_e.group(1)) * 1000.0, 1)
                        if -15000.0 <= v <= min_floor_z - 200.0:
                            bot_explicit.append(v)
                if x0 <= rx <= x1 and y0 <= ry <= y1:
                    ev = _parse_elev_text_mm(s)
                    if ev is not None and -12000.0 <= ev <= min_floor_z - 300.0:
                        f_neg.append(ev)
            if top_explicit:
                foundation_z = Counter(top_explicit).most_common(1)[0][0]
                foundation_elev_role = "top"
                break
            if bot_explicit:
                foundation_z = Counter(bot_explicit).most_common(1)[0][0]
                foundation_elev_role = "bottom"
                break
            neg_ev = [e for e in sv["elevations_mm"] if -15000.0 <= e <= min_floor_z - 200.0]
            if neg_ev:
                foundation_z = min(neg_ev)
                foundation_elev_role = "bottom" if (has_bot_cue and not has_top_cue) else "top"
                break
            if f_neg:
                foundation_z = Counter(f_neg).most_common(1)[0][0]
                foundation_elev_role = "bottom" if (has_bot_cue and not has_top_cue) else "top"
                break
    if foundation_z is None or foundation_z > min_floor_z - 200.0:
        foundation_z = (min_floor_z - 500.0) if min_floor_z < -100.0 else -1200.0
        foundation_elev_role = "top"

    # Refine finish_delta using paired (arch_z, struct_plan_elev) across all floors
    deltas = []
    for fl, az in floor_arch_z.items():
        if fl < 1:
            continue
        near = [az - se for se in struct_plan_elevs if 0.0 <= az - se <= 150.0]
        if near:
            deltas.append(min(near))
    if deltas:
        finish_delta = round(float(np.median(deltas)), 1)
    # Also check structural level table for direct (arch_z - struct_table[fl]) difference (e.g. 3900 - 3800 = 100mm)
    tbl_deltas = [
        round(floor_arch_z[int(k)] - ev, 1)
        for k, ev in struct_table.items()
        if k.isdigit() and int(k) in floor_arch_z and 0.0 <= floor_arch_z[int(k)] - ev <= 150.0
    ]
    if tbl_deltas:
        finish_delta = round(float(np.median(tbl_deltas)), 1)

    # Assemble ordered storey list
    storeys: List[Dict[str, Any]] = []
    ordered_fls = sorted(floor_arch_z.keys())
    for idx, fl in enumerate(ordered_fls):
        az = floor_arch_z[fl]
        top_z = floor_arch_z[ordered_fls[idx + 1]] if idx + 1 < len(ordered_fls) else roof_z
        # Match exact structural slab top if available
        sz = az - finish_delta
        near_se = [se for se in struct_plan_elevs if 0.0 <= az - se <= 150.0]
        if near_se:
            sz = near_se[0]
        elif str(fl) in struct_table and abs((az - struct_table[str(fl)]) - finish_delta) <= 150.0:
            sz = struct_table[str(fl)]
        storeys.append(
            {
                "key": f"B{-fl}" if fl < 0 else f"F{fl}",
                "floor_num": fl,
                "arch_z_mm": round(az, 1),
                "struct_z_mm": round(sz, 1),
                "top_z_mm": round(top_z, 1),
                "height_mm": round(top_z - az, 1),
                "arch_view_ids": [av["id"] for av in arch_floor_views.get(fl, [])],
            }
        )

    # Add Roof / Penthouse level entry (for roof walls/parapets/penthouse rooms/roof slabs)
    roof_struct_z = roof_z - finish_delta
    near_rse = [se for se in struct_plan_elevs if 0.0 <= roof_z - se <= 150.0]
    if near_rse:
        roof_struct_z = near_rse[0]
    storeys.append(
        {
            "key": "RF",
            "floor_num": max_fl + 1,
            "is_roof": True,
            "arch_z_mm": round(roof_z, 1),
            "struct_z_mm": round(roof_struct_z, 1),
            "top_z_mm": round(penthouse_top_z if penthouse_top_z else roof_z + 1200.0, 1),
            "height_mm": round((penthouse_top_z - roof_z) if penthouse_top_z else 1200.0, 1),
            "arch_view_ids": [av["id"] for av in (penthouse_views + roof_views)],
        }
    )

    return {
        "storeys": storeys,
        "finish_delta_mm": finish_delta,
        "use_struct_slab_elev": spec.use_struct_slab_elev,
        "foundation_z_mm": round(foundation_z, 1),
        "foundation_elev_role": foundation_elev_role,
        "roof_z_mm": round(roof_z, 1),
        "penthouse_top_z_mm": round(penthouse_top_z, 1) if penthouse_top_z else None,
        "struct_table": struct_table,
        "elev_stack": elev_stack,
        "struct_plan_elevs": struct_plan_elevs,
    }


def parse_door_window_schedule(arch_scan: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Parse 门窗表 schedule tables into {mark: {kind, width_mm, height_mm, sill_mm}}."""
    texts = arch_scan["texts"]
    schedule: Dict[str, Dict[str, Any]] = {}

    # Locate schedule header anchors ("洞口尺寸", "门窗编号", "门窗代号", "门窗表")
    anchors = [
        (x, y, s)
        for s, x, y, th, trot, layer, h in texts
        if re.search(r"洞口尺寸|门窗编号|门窗代号|门窗型号", s) and len(s) <= 22
    ]
    # Deduplicate nearby anchors (tables often repeat "洞口尺寸" across columns)
    used_regions: List[Tuple[float, float]] = []
    for ax, ay, _ in anchors:
        if any(abs(ax - ux) < 15000.0 and abs(ay - uy) < 15000.0 for ux, uy in used_regions):
            continue
        used_regions.append((ax, ay))

        # Collect texts in the table neighborhood (spanning left/right 25 m and downward 45 m)
        cells = [
            (s.strip(), x, y)
            for s, x, y, th, trot, layer, h in texts
            if ax - 20000.0 <= x <= ax + 35000.0 and ay - 45000.0 <= y <= ay + 3000.0 and len(s.strip()) <= 30
        ]
        # Cluster cells into horizontal rows (within 220 mm Y)
        cells.sort(key=lambda c: -c[2])
        rows: List[List[Tuple[str, float, float]]] = []
        for cell in cells:
            if not rows or abs(cell[2] - rows[-1][0][2]) > 220.0:
                rows.append([cell])
            else:
                rows[-1].append(cell)

        # Detect column X positions for Width, Height, Sill from header rows near ay
        w_col_x: Optional[float] = None
        h_col_x: Optional[float] = None
        sill_col_x: Optional[float] = None
        for row in rows:
            if abs(row[0][2] - ay) > 2500.0:
                continue
            for txt, cx, cy in row:
                if re.fullmatch(r"宽[度]?|洞宽|W", txt, re.I):
                    w_col_x = cx
                elif re.fullmatch(r"高[度]?|洞高|H", txt, re.I):
                    h_col_x = cx
                elif re.search(r"窗台|离地", txt):
                    sill_col_x = cx

        # Parse each row for a door/window mark and its dimensions (skip electrical/MEP box schedules!)
        table_joined = " ".join(c[0] for c in cells[:60])
        if _RE_NON_DW_SCHEDULE_ROW.search(table_joined) and not re.search(r"门窗表|门窗编号|门窗代号", table_joined):
            continue
        for row in rows:
            row.sort(key=lambda c: c[1])
            row_text = " ".join(c[0] for c in row)
            if _RE_NON_DW_SCHEDULE_ROW.search(row_text):
                continue
            marks_in_row = [(txt, cx) for txt, cx, _ in row if _RE_DW_MARK.fullmatch(txt)]
            if not marks_in_row:
                continue
            # Handle multi-column schedules where two marks sit side by side; process nearest cells right of each mark
            for m_idx, (mark, mx) in enumerate(marks_in_row):
                right_limit = marks_in_row[m_idx + 1][1] - 200.0 if m_idx + 1 < len(marks_in_row) else mx + 18000.0
                row_slice = [(txt, cx) for txt, cx, _ in row if mx < cx < right_limit]
                w_mm = None
                h_mm = None
                sill_mm = None
                # Case 1: Combined WxH cell like "1500x2100" or "1500×1800"
                for txt, cx in row_slice:
                    m_wh = re.fullmatch(r"(\d{3,5})\s*[xX×*]\s*(\d{3,5})", txt)
                    if m_wh:
                        w_mm, h_mm = float(m_wh.group(1)), float(m_wh.group(2))
                        break
                # Case 2: Separate numeric cells (width, height, optional sill)
                if w_mm is None:
                    nums = [(float(txt), cx) for txt, cx in row_slice if re.fullmatch(r"\d{3,5}", txt) and 300 <= int(txt) <= 20000]
                    if w_col_x is not None and h_col_x is not None and len(marks_in_row) == 1:
                        w_hits = [v for v, cx in nums if abs(cx - w_col_x) < 1200.0]
                        h_hits = [v for v, cx in nums if abs(cx - h_col_x) < 1200.0]
                        if w_hits and h_hits:
                            w_mm, h_mm = w_hits[0], h_hits[0]
                        if sill_col_x is not None:
                            s_hits = [v for v, cx in nums if abs(cx - sill_col_x) < 1200.0]
                            if s_hits:
                                sill_mm = s_hits[0]
                    elif len(nums) >= 2:
                        w_mm, h_mm = nums[0][0], nums[1][0]
                        if len(nums) >= 3 and 0 <= nums[2][0] <= 2400:
                            sill_mm = nums[2][0]

                if w_mm is not None and h_mm is not None and 400 <= w_mm <= 18000 and 400 <= h_mm <= 10000:
                    kind = classify_opening_mark(mark)
                    has_explicit_sill = sill_mm is not None
                    if sill_mm is None:
                        sill_mm = 0.0 if kind in ("door", "curtainwall") else 900.0
                    schedule[mark.upper()] = {
                        "mark": mark,
                        "kind": kind,
                        "width_mm": w_mm,
                        "height_mm": h_mm,
                        "sill_mm": sill_mm,
                        "source": "schedule_sill" if has_explicit_sill else "schedule",
                    }
    return enrich_schedule_from_dw_details(arch_scan, schedule)


def classify_opening_mark(mark: str) -> str:
    """Classify a CAD opening mark as 'door', 'window', or 'curtainwall'."""
    u = mark.upper().strip()
    if u.startswith(("MQ", "BLMQ", "CW", "MLC")):
        return "curtainwall"
    if u.startswith(("MC",)):
        return "door"
    if re.match(r"^(?:FM|GFM|JFM|BFM|TLM|ZCM|HM|SM|WM|QM|TM|XM|CM|ZM|GM|BM|KM|AM|YM|PM|DM|LM|JM|MM|M)", u):
        return "door"
    return "window"


def enrich_schedule_from_dw_details(
    arch_scan: Dict[str, Any],
    schedule: Dict[str, Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    """Extract exact window sill heights & dimensions from 门窗大样 (door/window elevation detail strips).

    In Chinese CAD 门窗大样, each mark (e.g. C3813, C3020) sits below a 1:50 elevation drawing
    showing vertical dimension chains on its left/right: bottom number = sill height (e.g. 1700, 1000),
    upper number(s) = window height (e.g. 1300, 2000).
    """
    texts = arch_scan["texts"]
    # Identify 门窗大样 markers: marks that sit right next to a '编号' or '洞口尺寸' or '1:50' label
    detail_marks: List[Tuple[str, float, float]] = []
    # Quick spatial index of '洞口尺寸' / '编号' / '1:50' labels
    detail_anchors = [
        (x, y)
        for s, x, y, th, tr, l, h in texts
        if re.fullmatch(r"编号|洞口尺寸|1:50|1：50", s.strip())
    ]
    if not detail_anchors:
        return schedule

    for s, x, y, th, tr, l, h in texts:
        st = s.strip()
        if len(st) > 16 or not _RE_DW_MARK.fullmatch(st):
            continue
        if any(abs(x - ax) < 2500.0 and abs(y - ay) < 800.0 for ax, ay in detail_anchors):
            detail_marks.append((st, x, y))

    for mark, mx, my in detail_marks:
        key = mark.upper()
        info = schedule.get(key) or infer_opening_dims_from_mark(key, None)
        # Check for explicit WxH directly below mark (e.g. '3800X1300' at dy = -440)
        w_mm = info["width_mm"] if info else None
        h_mm = info["height_mm"] if info else None
        kind = classify_opening_mark(key)

        near = [
            (s.strip(), x - mx, y - my)
            for s, x, y, th, tr, l, h in texts
            if mx - 2500.0 <= x <= mx + 2500.0 and my - 1000.0 <= y <= my + 6200.0 and len(s.strip()) <= 16
        ]
        for txt, dx, dy in near:
            if -800.0 <= dy <= 200.0 and abs(dx) < 800.0:
                m_wh = re.fullmatch(r"(\d{3,5})\s*[xX×*]\s*(\d{3,5})", txt)
                if m_wh:
                    w_mm, h_mm = float(m_wh.group(1)), float(m_wh.group(2))
                    break

        if w_mm is None or h_mm is None:
            continue

        # For windows, find vertical dimension chain above the mark (dy in [500, 4200]) on left side (dx < 200)
        sill_found = None
        if kind != "door":
            dim_pts = [
                (int(txt), dx, dy)
                for txt, dx, dy in near
                if re.fullmatch(r"\d{3,4}", txt) and 200 <= int(txt) <= 3500 and 500.0 <= dy <= 4200.0 and dx < 300.0
            ]
            # Group vertically aligned dimension texts (same dx within 150 mm)
            dim_pts.sort(key=lambda p: p[1])
            cols: List[List[Tuple[int, float, float]]] = []
            for p in dim_pts:
                if not cols or p[1] - cols[-1][-1][1] > 150.0:
                    cols.append([p])
                else:
                    cols[-1].append(p)
            for col in cols:
                if len(col) < 2:
                    continue
                col.sort(key=lambda p: p[2])  # bottom to top!
                bot_val = col[0][0]
                upper_vals = [p[0] for p in col[1:]]
                # Check if upper numbers equal window height H (either single value or sum of panes!)
                if (
                    abs(sum(upper_vals) - h_mm) <= 50.0
                    or any(abs(v - h_mm) <= 50.0 for v in upper_vals)
                ) and 200 <= bot_val <= 2400:
                    sill_found = float(bot_val)
                    break

        entry = dict(schedule.get(key, {}))
        entry.update(
            {
                "mark": mark,
                "kind": kind,
                "width_mm": w_mm,
                "height_mm": h_mm,
                "sill_mm": sill_found if sill_found is not None else entry.get("sill_mm", 0.0 if kind in ("door", "curtainwall") else 900.0),
                "source": "detail_sill" if sill_found is not None else entry.get("source", "detail"),
            }
        )
        schedule[key] = entry

    return schedule


def infer_opening_dims_from_mark(
    mark: str,
    schedule: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Optional[Dict[str, Any]]:
    """Resolve opening (kind, width_mm, height_mm, sill_mm) from schedule or standard Chinese CAD mark."""
    clean = re.sub(r"\s+", "", mark).upper()
    if not clean:
        return None
    if schedule and clean in schedule:
        return schedule[clean]

    kind = classify_opening_mark(clean)
    # Standard 4-digit Chinese CAD mark: e.g. M1021, FM乙1521, FM0618丙, C1818反, C15'18', C1815a, LC1524
    # Strip trailing mirror/fire-grade annotations before matching digits
    clean_core = re.sub(r"[甲乙丙丁反型]+$", "", clean)
    m4 = re.search(r"(\d{2})(['′])?(\d{2})(['′])?(?:[A-Za-z]|$)", clean_core)
    if m4:
        w = int(m4.group(1)) * 100.0 + (50.0 if m4.group(2) else 0.0)
        h = int(m4.group(3)) * 100.0 + (50.0 if m4.group(4) else 0.0)
        if 500.0 <= w <= 9500.0 and 500.0 <= h <= 6000.0:
            sill = 0.0 if kind in ("door", "curtainwall") else (900.0 if h <= 2100.0 else max(0.0, 2700.0 - h))
            return {
                "mark": mark,
                "kind": kind,
                "width_mm": w,
                "height_mm": h,
                "sill_mm": sill,
                "source": "mark_code",
            }
    # 6-digit mark like C150180 -> 1500 x 1800
    m6 = re.search(r"(\d{3})(\d{3})", clean)
    if m6:
        w = float(m6.group(1)) * 10.0
        h = float(m6.group(2)) * 10.0
        if 500.0 <= w <= 9500.0 and 500.0 <= h <= 6000.0:
            sill = 0.0 if kind in ("door", "curtainwall") else 900.0
            return {
                "mark": mark,
                "kind": kind,
                "width_mm": w,
                "height_mm": h,
                "sill_mm": sill,
                "source": "mark_code6",
            }
    return None
