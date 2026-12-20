"""Multi-storey structural extractor: Columns (any polygon/circle), Beams (flat-method
annotations + parallel edges), Floor/Roof Slabs (with voids), and Foundations/Footings.

Strictly CAD-driven (never reads reference.ifc) with graceful fallbacks.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment
from shapely.geometry import LineString, MultiPolygon, Point, Polygon
from shapely.ops import polygonize, unary_union

from cad2bim.geometry_utils import (
    clip_view_entities,
    dedup_polygons_by_iou,
    pair_parallel_segments,
    polygon_to_valid_ring,
)
from cad2bim.guards import axis_symbol, column_consensus, enabled, foundation_beam
from cad2bim.views import _parse_chinese_num

# Broad, non-anchored structural layer matchers (fixes v03 overfitting & prelim Chinese layers!)
_RE_COL_LAYER = re.compile(
    r"(?:COLU|COLS|COLUMN|柱|(?:^|[-_$])(?:CL|KZ|GZ|AZ|BZ|YZ)(?:$|[-_$])|S_CL|S-CL)",
    re.I,
)
_RE_COL_EXCLUDE = re.compile(
    r"(?:BAR|HOOP|REIN|DIM|TEXT|TXT|NOTE|FOCUS|LEAD|ANNO|LABEL|NUM|AXIS|GRID|TABLE|标注|引线|文字|配筋|箍筋|纵筋|钢筋|编号|轴|表|详图)",
    re.I,
)
_RE_BEAM_LAYER = re.compile(
    r"(?:BEAM|梁|(?:^|[-_$])(?:KL|LL|JL|DL|WKL)(?:$|[-_$]))",
    re.I,
)
_RE_BEAM_EXCLUDE = re.compile(
    r"(?:BAR|HOOP|HANGER|REIN|DIM|TEXT|TXT|NOTE|FOCUS|LEAD|ANNO|LABEL|NUM|MASS|HOR|VER|JZ|YW|附加|箍|吊筋|标注|引线|文字|配筋|编号|钢筋|原位|集中|楼梯|板|详)",
    re.I,
)
_RE_HOLE_LAYER = re.compile(r"(?:HOLE|板洞|留洞|洞口|开洞)", re.I)
_RE_FDN_LAYER = re.compile(r"(?:基础|筏板|承台|独基|独立基础|FOOT|BASE|RAFT|PILE|CAP|JC|CT|P-1)", re.I)
_RE_FDN_EXCLUDE = re.compile(r"(?:REIN|BAR|DIM|TEXT|TXT|NOTE|LEAD|标注|文字|钢筋|引线|尺寸|编号)", re.I)

# Flat-method beam annotation regex: KL1(3) 250x600 (-0.050) or L2 200X500
_RE_BEAM_LABEL = re.compile(
    r"(?<![A-Za-z])((?:W?K?Z?J?D?X?A?B?Q?L)[A-Z]?\d+[\w-]*)(?:\s*[（(]([0-9]+[AB]?)[)）])?\s*(\d{3,4})\s*[xX×*]\s*(\d{3,4})(?:\s*[（(]([+-]?\d+\.\d+)[)）])?",
    re.I,
)
# Shorthand 16G101 repeated beam mark without repeating bxh (e.g. 'WKL2(1)', 'KL3(2)', 'L1(3)')
_RE_BEAM_SHORTHAND = re.compile(
    r"^((?:W?KL|KZL|JZL|KLZ|L|LL|JL|DL|AL|XL|TL)\d+[A-Za-z]?)(?:\s*[（(]([0-9]+[AB]?)[)）])?$",
    re.I,
)
_RE_B_X_H = re.compile(r"(?<!\d)(\d{3,4})\s*[xX×*]\s*(\d{3,4})(?!\d)")
_RE_SLAB_THICK = re.compile(r"(?:[hH]\s*=\s*|板厚(?:均为|为|：|:)?\s*|厚(?:度为|为)?\s*)(\d{2,3})\s*(?:mm)?")
_RE_HOLLOW_SLAB_THICK = re.compile(r"空心板厚(?:度)?(?:为|均为)?\s*(\d{3})\s*(?:mm)?")


def _extract_column_polygons(clipped: Dict[str, Any], allow_generic_layers: bool = False) -> List[Dict[str, Any]]:
    """Extract column polygons (rectangles, L, T, arbitrary polygons, and circles) from a clipped view."""
    cands: List[Dict[str, Any]] = []

    def is_col_layer(layer: str) -> bool:
        if _RE_COL_EXCLUDE.search(layer):
            return False
        if _RE_COL_LAYER.search(layer):
            return True
        return allow_generic_layers

    def accept_poly(poly: Polygon, layer: str, handle: str, via: str) -> None:
        x0, y0, x1, y1 = poly.bounds
        w, h = x1 - x0, y1 - y0
        min_d, max_d = min(w, h), max(w, h)
        # Filter plausible column section dimensions (120 mm .. 2600 mm)
        if min_d < 120.0 or max_d > 2600.0:
            return
        if poly.area < 15000.0 or poly.area > 5000000.0:
            return
        # Check minimum rotated rectangle aspect ratio (excludes long thin walls/slabs/frames)
        mrr = poly.minimum_rotated_rectangle
        if not isinstance(mrr, Polygon) or mrr.area < 1.0:
            return
        coords = list(mrr.exterior.coords)
        e1 = math.hypot(coords[1][0] - coords[0][0], coords[1][1] - coords[0][1])
        e2 = math.hypot(coords[2][0] - coords[1][0], coords[2][1] - coords[1][1])
        a, b = sorted((e1, e2))
        if a < 120.0 or b > 2600.0 or b / max(a, 1.0) > 6.5:
            return
        # Solidity check (L/T shapes have solidity ~0.4..0.85, rectangles ~1.0; reject hollow frames < 0.30)
        if poly.area / mrr.area < 0.30:
            return
        pts = [(round(px, 2), round(py, 2)) for px, py in list(poly.exterior.coords)[:-1]]
        cands.append({"poly": poly, "points": pts, "layer": layer, "handle": handle, "via": via, "min_d": a, "max_d": b})

    # 1. Closed polylines on column layers
    for pts, layer, lt, h in clipped["closed_polys"]:
        if not is_col_layer(layer):
            continue
        p = polygon_to_valid_ring(pts)
        if p is not None:
            accept_poly(p, layer, h, "poly")

    # 2. Circular columns on column layers
    for cx, cy, rad, layer, h in clipped["circles"]:
        if not is_col_layer(layer):
            continue
        if 90.0 <= rad <= 1000.0:
            ring = [(cx + rad * math.cos(2 * math.pi * k / 16), cy + rad * math.sin(2 * math.pi * k / 16)) for k in range(16)]
            p = polygon_to_valid_ring(ring)
            if p is not None:
                accept_poly(p, layer, h, "circle")

    # 3. Solid hatches & SOLID entities on column layers (handles filled/hatched columns like 柱涂实, S-BZ, S-AZ!)
    for ht in clipped["hatches"]:
        if not is_col_layer(ht["layer"]):
            continue
        rings = [polygon_to_valid_ring(lp) for lp in ht["loops"]]
        flags = ht.get("path_type_flags") or [None] * len(rings)
        for p, flag in zip(rings, flags):
            if p is None:
                continue
            if enabled("P05"):
                # Flags alone cannot distinguish a hole from an unflagged standalone ring.
                if flag is not None and not flag & 1 and sum(
                    other is not None and other.area > p.area and other.contains(p)
                    for other in rings
                ) % 2:
                    continue
                if axis_symbol(p, clipped):
                    continue
            accept_poly(p, ht["layer"], ht["handle"], "hatch")
    for s_pts, layer, h in clipped.get("solids", ()):
        if not is_col_layer(layer):
            continue
        p = polygon_to_valid_ring(s_pts)
        if p is not None:
            accept_poly(p, layer, h, "solid")

    # 4. Polygonize loose lines on column layers (handles exploded column blocks!)
    col_segs_by_layer: Dict[str, List[LineString]] = defaultdict(list)
    for x1, y1, x2, y2, layer, lt, h in clipped["segments"]:
        if is_col_layer(layer) and math.hypot(x2 - x1, y2 - y1) <= 2800.0:
            col_segs_by_layer[layer].append(LineString([(round(x1, 1), round(y1, 1)), (round(x2, 1), round(y2, 1))]))
    for layer, segs in col_segs_by_layer.items():
        if len(segs) < 4 or len(segs) > 6000:
            continue
        try:
            for p in polygonize(segs):
                accept_poly(p, layer, "polygonized", "lines")
        except Exception:
            pass

    # If multiple column layers present, keep layers that aren't noisy outliers, dedup by true IoU
    return dedup_polygons_by_iou(cands, iou_thresh=0.60, prefer_larger=True)


def _match_column_sets(a: List[Dict[str, Any]], b: List[Dict[str, Any]], max_dist: float = 800.0) -> List[Tuple[int, int, float]]:
    if not a or not b:
        return []
    ca = np.array([[p["poly"].centroid.x, p["poly"].centroid.y] for p in a])
    cb = np.array([[p["poly"].centroid.x, p["poly"].centroid.y] for p in b])
    dmat = np.linalg.norm(ca[:, None, :] - cb[None, :, :], axis=2)
    ri, ci = linear_sum_assignment(np.minimum(dmat, max_dist + 1.0))
    return [(int(i), int(j), float(dmat[i, j])) for i, j in zip(ri, ci) if dmat[i, j] <= max_dist]


def _resolve_storey_z_for_view(view: Dict[str, Any], storey_graph: Dict[str, Any]) -> List[float]:
    """Map a structural beam/slab view to its target structural top elevation(s) in mm."""
    storeys = storey_graph["storeys"]
    by_fl = {s["floor_num"]: s for s in storeys if not s.get("is_roof")}
    roof_s = next((s for s in storeys if s.get("is_roof")), storeys[-1])
    named = view["named_levels"]
    pent = storey_graph.get("penthouse_top_z_mm")

    # 0. "标准层" typical floor plan (even if a single reference elevation was merged into title, cover all typical floors!)
    if "标准层" in named and len(view["elevations_mm"]) <= 1 and not view["floors"]:
        fls = sorted(k for k in by_fl if k >= 2)
        zs = [by_fl[k]["struct_z_mm"] for k in (fls[1:-1] if len(fls) >= 3 else fls)]
        if view["elevations_mm"]:
            zs.extend(view["elevations_mm"])
        if zs:
            return sorted(set(zs))

    # 1. Explicit elevation(s) in title (e.g. 5.05m, 7.800、11.400, -0.060, resolved Hm=[6000,9000,12000,15000])
    if view["elevations_mm"]:
        return sorted(set(view["elevations_mm"]))

    # A local roof frame must never feed back into inference of the main roof.
    if view.get("frame_z_mm") is not None:
        return [view["frame_z_mm"]]

    # Ground tie beams (地梁 / 基础梁) without explicit elevation sit near base of F1 (or foundation top)
    if view.get("is_ground_beam"):
        f1_s = by_fl.get(1)
        z_ref = (f1_s["struct_z_mm"] - 400.0) if f1_s else -500.0
        return [round(max(storey_graph["foundation_z_mm"], min(-50.0, z_ref)), 1)]

    # 2. Named penthouse / roof / mezzanine / parapet levels
    if "女儿墙" in named:
        return [round(storey_graph["roof_z_mm"] + 1100.0, 1)]
    if any(n in named for n in ("小屋面", "出屋面", "机房")):
        if pent and pent > roof_s["arch_z_mm"] + 500.0:
            return [round(pent - storey_graph["finish_delta_mm"], 1)]
        return [roof_s["struct_z_mm"]]
    if "闷顶" in named:
        return [roof_s["struct_z_mm"]]
    if any(n in named for n in ("屋面", "屋顶", "顶层")):
        # If there is BOTH a mezzanine/lower roof (闷顶) and an upper roof ridge/penthouse roof, place 屋面 at upper roof!
        if pent and any("闷顶" in k for k in storey_graph.get("struct_table", {})):
            return [round(pent - storey_graph["finish_delta_mm"], 1)]
        return [roof_s["struct_z_mm"]]

    # 3. Floor numbers (e.g. 二层 -> F2.struct_z, 二~五层 -> [F2..F5].struct_z)
    if view["floors"]:
        zs = []
        for fl in view["floors"]:
            if fl in by_fl:
                zs.append(by_fl[fl]["struct_z_mm"])
        if zs:
            return sorted(set(zs))

    # 4. "标准层" fallback
    if "标准层" in named:
        fls = sorted(k for k in by_fl if k >= 2)
        if len(fls) >= 3:
            return [by_fl[k]["struct_z_mm"] for k in fls[1:-1]]
        return [by_fl[k]["struct_z_mm"] for k in fls]

    return []


def _resolve_column_z_range(view: Dict[str, Any], storey_graph: Dict[str, Any]) -> Optional[Tuple[float, float]]:
    """Map a structural column view to its vertical span [z_bot, z_top] in mm.

    Distinguishes slab-to-slab elevation intervals ('二层板面~三层板面柱', '5.05~12.85m柱')
    from storey-inclusive column plans ('地下一层柱平面布置图', '五~八层柱平面布置图').
    Never silently falls back unknown bounds to [fdn_z, roof_z].
    """
    fdn_z = storey_graph["foundation_z_mm"]
    roof_s = next((s for s in storey_graph["storeys"] if s.get("is_roof")), storey_graph["storeys"][-1])
    non_roof = sorted((s for s in storey_graph["storeys"] if not s.get("is_roof")), key=lambda s: s["floor_num"])
    by_fl = {s["floor_num"]: s for s in non_roof}
    ordered_fls = [s["floor_num"] for s in non_roof]
    min_fl = ordered_fls[0] if ordered_fls else 1
    pent_z = storey_graph.get("penthouse_top_z_mm")
    title = view.get("title", "")
    named = view.get("named_levels", [])
    is_slab_to_slab = "板面" in title

    def floor_bot_z(fl: int) -> Optional[float]:
        if fl not in by_fl:
            return None
        return fdn_z if fl == min_fl else by_fl[fl]["struct_z_mm"]

    def floor_top_z(fl: int) -> Optional[float]:
        if fl not in by_fl:
            return None
        idx = ordered_fls.index(fl)
        if idx + 1 < len(ordered_fls):
            return by_fl[ordered_fls[idx + 1]]["struct_z_mm"]
        return roof_s["struct_z_mm"]

    # 1. Explicit elevation range in title (e.g. 5.05~12.85m, 7.150~17.950m, 5.950~20.500m)
    if view.get("elev_range_mm"):
        z0, z1 = view["elev_range_mm"]
        if z1 > z0 + 300.0:
            return (z0, z1)

    # 2. Parapet columns
    if "女儿墙" in named:
        return (roof_s["struct_z_mm"], round(storey_graph["roof_z_mm"] + 1200.0, 1))

    # 3. Penthouse / out-of-roof columns ('出屋面柱平面布置图', '21.550m~柱顶柱平面布置图')
    if any(n in named for n in ("出屋面", "小屋面", "机房", "柱顶")):
        z0 = view["elevations_mm"][0] if view["elevations_mm"] else roof_s["struct_z_mm"]
        z1 = pent_z if (pent_z and pent_z > z0 + 300.0) else round(z0 + 3600.0, 1)
        if z1 > z0 + 300.0:
            return (z0, z1)

    # 4. Basement roof slab boundary ('基础顶~地下室顶板柱', '地下室顶板~7.150m柱')
    if "地下室顶板" in named:
        f1_s = by_fl.get(1)
        z_btop = f1_s["struct_z_mm"] if f1_s else 0.0
        if any("基础" in n or "基顶" in n for n in named):
            if z_btop > fdn_z + 300.0:
                return (fdn_z, z_btop)
        if view["elevations_mm"]:
            z_hi = max(view["elevations_mm"])
            if z_hi > z_btop + 300.0:
                return (z_btop, z_hi)

    # 5. "基础顶~5.05m" / "基础~标高4.200" / "基础顶~屋面" / "基顶~二层板面"
    if any("基础" in n or "基顶" in n for n in named):
        if view["elevations_mm"]:
            return (fdn_z, max(view["elevations_mm"]))
        if any("屋面" in n or "屋顶" in n for n in named):
            return (fdn_z, roof_s["struct_z_mm"])
        if view["floors"]:
            top_fl = max(view["floors"])
            if is_slab_to_slab:
                target_fl = top_fl if top_fl >= 2 else 2
                top_z = by_fl[target_fl]["struct_z_mm"] if target_fl in by_fl else roof_s["struct_z_mm"]
            else:
                top_z = floor_top_z(top_fl) or roof_s["struct_z_mm"]
            return (fdn_z, top_z)
        if "基础" in title and "-0.05" in title:
            return (fdn_z, -50.0)

    # 6. Generalized named floor range like "三~屋面", "二~三", "五~八", "地下一~二"
    def resolve_endpoint(tok: str, is_upper: bool) -> Optional[float]:
        if tok in ("基顶", "基础", "基础顶"):
            return fdn_z
        if tok in ("屋面", "屋顶", "顶", "闷顶"):
            return roof_s["struct_z_mm"]
        if tok in ("出屋面", "小屋面", "柱顶"):
            return pent_z if pent_z else roof_s["struct_z_mm"]
        fn = _parse_chinese_num(tok)
        if fn is None or fn not in by_fl:
            return None
        if not is_upper:
            return by_fl[fn]["struct_z_mm"] if is_slab_to_slab else floor_bot_z(fn)
        return by_fl[fn]["struct_z_mm"] if is_slab_to_slab else floor_top_z(fn)

    for n in named:
        if "~" in n:
            a, b = n.split("~", 1)
            z0 = resolve_endpoint(a, is_upper=False)
            z1 = resolve_endpoint(b, is_upper=True)
            if z0 is not None and z1 is not None and z1 > z0 + 300.0:
                return (z0, z1)

    # 7. Single-floor or multi-floor column plans ('地下一层柱', '一层柱', '二层柱', '三、四层柱', '五~八层柱')
    if view["floors"]:
        valid_fls = [fl for fl in view["floors"] if fl in by_fl]
        if valid_fls:
            a, b = min(valid_fls), max(valid_fls)
            z0 = by_fl[a]["struct_z_mm"] if is_slab_to_slab else floor_bot_z(a)
            z1 = by_fl[b]["struct_z_mm"] if (is_slab_to_slab and b > a) else floor_top_z(b)
            if z0 is not None and z1 is not None and z1 > z0 + 300.0:
                return (z0, z1)

    # 8. Single elevation inside title (e.g. "16.450~大屋面板面" or "-1.130柱平法施工图")
    if len(view["elevations_mm"]) == 1:
        z0 = view["elevations_mm"][0]
        if z0 < roof_s["struct_z_mm"] - 300.0:
            if re.search(r"[~～至]", title) or z0 < 0.0:
                return (z0, roof_s["struct_z_mm"])

    return None


def extract_columns(
    struct_scan: Dict[str, Any],
    arch_scan: Dict[str, Any],
    struct_views: List[Dict[str, Any]],
    arch_views: List[Dict[str, Any]],
    storey_graph: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Extract multi-storey structural columns (with scale-conflict check & graceful arch fallback)."""
    storeys = storey_graph["storeys"]
    non_roof = [s for s in storeys if not s.get("is_roof")]
    roof_s = next((s for s in storeys if s.get("is_roof")), storeys[-1])
    fdn_z = storey_graph["foundation_z_mm"]

    # Build canonical storey Z intervals for column placement
    # Note: lowest floor starts from foundation_z_mm!
    storey_intervals: List[Tuple[str, float, float]] = []
    for idx, s in enumerate(non_roof):
        zb = fdn_z if idx == 0 else s["struct_z_mm"]
        zt = non_roof[idx + 1]["struct_z_mm"] if idx + 1 < len(non_roof) else roof_s["struct_z_mm"]
        if zt > zb + 300.0:
            storey_intervals.append((s["key"], zb, zt))
    if storey_graph.get("penthouse_top_z_mm") and storey_graph["penthouse_top_z_mm"] > roof_s["struct_z_mm"] + 1200.0:
        storey_intervals.append(("RF", roof_s["struct_z_mm"], storey_graph["penthouse_top_z_mm"]))

    # Extract 1:1 reference columns from beam/slab plans (used both for scale-conflict check & missing column-plan levels!)
    beam_plan_cols: List[Tuple[List[float], List[Dict[str, Any]], str]] = []
    for sv in struct_views:
        if sv["view_kind"] not in ("struct_beam", "struct_beam_slab", "struct_slab"):
            continue
        zs = _resolve_storey_z_for_view(sv, storey_graph)
        if not zs:
            continue
        clipped = clip_view_entities(struct_scan, sv)
        polys = _extract_column_polygons(clipped)
        if len(polys) >= 1:
            beam_plan_cols.append((zs, polys, sv["id"]))

    extra_sources = None
    # Extract columns from dedicated struct_column views
    raw_spans: List[Tuple[float, float, List[Dict[str, Any]], str, int]] = []  # (z0, z1, polys, vid, priority)
    notes: List[Dict[str, Any]] = []

    for sv in struct_views:
        if sv["view_kind"] != "struct_column":
            continue
        z_rng = _resolve_column_z_range(sv, storey_graph)
        if z_rng is None:
            continue
        clipped = clip_view_entities(struct_scan, sv)
        polys = _extract_column_polygons(clipped)
        if len(polys) < 2:
            continue

        # Detect 2x graphic enlargement conflict against beam/slab 1:1 column footprints!
        enlarged = False
        for bzs, bpolys, bvid in beam_plan_cols:
            if not any(z_rng[0] - 500.0 <= bz <= z_rng[1] + 500.0 for bz in bzs):
                continue
            pairs = _match_column_sets(polys, bpolys, max_dist=600.0)
            if len(pairs) >= max(4, int(0.5 * min(len(polys), len(bpolys)))):
                ratios = [
                    math.sqrt(polys[i]["poly"].area / max(1.0, bpolys[j]["poly"].area))
                    for i, j, _ in pairs
                ]
                doubled = sum(1 for r in ratios if 1.75 <= r <= 2.25)
                if doubled >= max(4, int(0.45 * len(pairs))):
                    enlarged = True
                    notes.append(
                        {
                            "code": "column_scale_conflict_resolved",
                            "column_view": sv["id"],
                            "beam_view": bvid,
                            "doubled": doubled,
                            "matched": len(pairs),
                        }
                    )
                    break
        if not enlarged and enabled("P04") and sv.get("max_grid_residual_mm") is not None and sv["max_grid_residual_mm"] <= 50:
            large = [i for i,p in enumerate(polys) if p["min_d"] >= 1000]
            if large and extra_sources is None:
                extra_sources = []
                for scan, views, kind, family in (
                    (struct_scan, struct_views, "struct_foundation", "base"),
                    (arch_scan, arch_views, "arch_plan", "arch"),
                ):
                    for v in views:
                        if v["view_kind"] == kind and v.get("max_grid_residual_mm") is not None and v["max_grid_residual_mm"] <= 50:
                            extra_sources.append((family, v["id"], _extract_column_polygons(clip_view_entities(scan, v))))
            if large:
                allowed_arch = {vid for s in non_roof if z_rng[0]-500 <= s["struct_z_mm"] < z_rng[1]
                                for vid in s.get("arch_view_ids", [])}
                sources = [("frame", vid, pp) for zs,pp,vid in beam_plan_cols
                           if any(z_rng[0]-500 <= z <= z_rng[1]+500 for z in zs)
                           and any(v["id"] == vid and v.get("max_grid_residual_mm") is not None and v["max_grid_residual_mm"] <= 50 for v in struct_views)]
                sources += [r for r in extra_sources if (r[0]=="base" and z_rng[0] <= 0) or r[1] in allowed_arch]
                for idx in large:
                    old = polys[idx]
                    vote = column_consensus(old, sources)
                    notes.append(dict(code="column_section_corrected" if vote else "column_section_review",
                                      column_view=sv["id"], handle=old["handle"], bounds=old["poly"].bounds,
                                      sources=vote[1] if vote else [], selected=vote[0]["poly"].bounds if vote else None))
                    if vote:
                        polys[idx] = dict(vote[0], handle=old["handle"])
        if not enlarged:
            raw_spans.append((z_rng[0], z_rng[1], polys, sv["id"], 10))

    # Also add beam/slab plan columns as secondary evidence (covers each storey directly below z_top!)
    for bzs, bpolys, bvid in beam_plan_cols:
        for bz in bzs:
            matched_iv = False
            # Find the storey interval whose top is near bz (within 300 mm)
            for key, zb, zt in storey_intervals:
                if abs(zt - bz) <= 300.0:
                    raw_spans.append((zb, zt, bpolys, bvid, 5))
                    matched_iv = True
                    break
                # Also ground-level tie beam plan at ~-50 mm confirms ground columns!
                if abs(bz) <= 200.0 and key == "F1":
                    raw_spans.append((zb, zt, bpolys, bvid, 4))
                    matched_iv = True
            # Raised-roof / penthouse beam plans above main roof (e.g. 20.4 m beams under 21.9 m ridge) must not float!
            if not matched_iv and bz > roof_s["struct_z_mm"] + 500.0:
                for key, zb, zt in storey_intervals:
                    if key == "RF" and zb <= bz <= zt + 500.0:
                        raw_spans.append((zb, zt, bpolys, bvid, 5))
                        break

    # Assign columns to each storey interval, preferring highest-priority structural evidence and unioning disjoint zones!
    columns_out: List[Dict[str, Any]] = []
    arch_by_id = {v["id"]: v for v in arch_views}

    for key, zb, zt in storey_intervals:
        z_mid = 0.5 * (zb + zt)
        matching = [
            (prio, vid, polys)
            for r0, r1, polys, vid, prio in raw_spans
            if r0 <= z_mid <= r1 or (min(r1, zt) - max(r0, zb)) >= 0.5 * (zt - zb)
        ]
        # Sort highest priority first (dedicated struct_column plans before beam-plan columns).
        # When dedicated struct_column plans (prio >= 10) cover a storey, only allow secondary beam-plan
        # columns (prio < 10) in XY regions NOT already covered by any dedicated column plan (prevents
        # duplicate/spurious columns from beam plans polluting dedicated column plans while keeping multi-zone support!).
        matching.sort(key=lambda x: (-x[0], -len(x[2])))
        primary_boxes: List[Tuple[float, float, float, float]] = []
        storey_polys: List[Dict[str, Any]] = []
        for prio, vid, polys in matching:
            if prio >= 10 and polys:
                xs = [p["poly"].centroid.x for p in polys]
                ys = [p["poly"].centroid.y for p in polys]
                primary_boxes.append((min(xs) - 1200.0, min(ys) - 1200.0, max(xs) + 1200.0, max(ys) + 1200.0))
                for p in polys:
                    storey_polys.append(dict(p, view_id=vid, via="structure"))
            else:
                for p in polys:
                    cx, cy = p["poly"].centroid.x, p["poly"].centroid.y
                    if primary_boxes and any(bx0 <= cx <= bx1 and by0 <= cy <= by1 for bx0, by0, bx1, by1 in primary_boxes):
                        continue
                    storey_polys.append(dict(p, view_id=vid, via="structure"))
        storey_polys = dedup_polygons_by_iou(storey_polys, iou_thresh=0.50, containment_thresh=0.80, prefer_larger=True)

        # Graceful architectural fallback ONLY when structural evidence is completely absent for this storey!
        if not storey_polys:
            s_obj = next((s for s in storeys if s["key"] == key), None)
            if s_obj:
                for avid in s_obj.get("arch_view_ids", []):
                    av = arch_by_id.get(avid)
                    if av is None:
                        continue
                    aclipped = clip_view_entities(arch_scan, av)
                    apolys = _extract_column_polygons(aclipped)
                    for p in apolys:
                        storey_polys.append(dict(p, view_id=avid, via="arch_fallback"))
                storey_polys = dedup_polygons_by_iou(storey_polys, iou_thresh=0.50, prefer_larger=True)
                if storey_polys:
                    notes.append({"code": "column_arch_fallback", "storey": key, "count": len(storey_polys)})

        for c in storey_polys:
            columns_out.append(
                {
                    "category": "column",
                    "storey": key,
                    "points": c["points"],
                    "z_bot": round(zb, 1),
                    "z_top": round(zt, 1),
                    "via": c["via"],
                    "view_id": c["view_id"],
                    "handle": c["handle"],
                }
            )

    return columns_out, notes


def _parse_view_beam_annotations(
    texts: Sequence[Tuple[Any, ...]],
) -> List[Dict[str, Any]]:
    """Parse 16G101 flat-method beam annotations (concentrated full labels, shorthand repeated marks,
    local in-situ section overrides, and stacked standalone '(±x.xxx)' elevation offsets).
    """
    annos: List[Dict[str, Any]] = []
    shorthand_raw: List[Tuple[str, str, float, float, float, str]] = []
    standalone_dz: List[Tuple[float, float, float, str]] = []
    full_sec_counts: Dict[str, Counter] = defaultdict(Counter)
    base_sec_counts: Dict[str, Counter] = defaultdict(Counter)

    for txt, tx, ty, th, trot, layer, h in texts:
        t_clean = txt.strip()
        m = _RE_BEAM_LABEL.search(t_clean)
        if m:
            bw, bh = int(m.group(3)), int(m.group(4))
            dz = float(m.group(5)) * 1000.0 if m.group(5) else 0.0
            if 120 <= bw <= 900 and 200 <= bh <= 1800:
                base_k = m.group(1).upper()
                span_k = m.group(2).upper() if m.group(2) else ""
                full_k = f"{base_k}({span_k})" if span_k else base_k
                full_sec_counts[full_k][(bw, bh)] += 1
                base_sec_counts[base_k][(bw, bh)] += 1
                annos.append(
                    {
                        "mark": full_k,
                        "b": bw,
                        "h": bh,
                        "dz": dz,
                        "x": tx,
                        "y": ty,
                        "rot": trot,
                        "layer": layer,
                        "is_concentrated": True,
                    }
                )
            continue

        m_dz = re.fullmatch(r"[（(]([+-]\d+\.\d{2,3})[)）]", t_clean)
        if m_dz:
            dz_val = float(m_dz.group(1)) * 1000.0
            if 50.0 <= abs(dz_val) <= 1800.0:
                standalone_dz.append((tx, ty, dz_val, layer))
            continue

        m_sh = _RE_BEAM_SHORTHAND.fullmatch(t_clean)
        if m_sh:
            base_k = m_sh.group(1).upper()
            span_k = m_sh.group(2).upper() if m_sh.group(2) else ""
            shorthand_raw.append((base_k, span_k, tx, ty, trot, layer))
            continue

        if re.search(r"BEAM|TEXT|梁|标注|文字|JZ|YW", layer, re.I):
            m2 = _RE_B_X_H.search(t_clean)
            if m2:
                bw, bh = int(m2.group(1)), int(m2.group(2))
                if 120 <= bw <= 900 and 200 <= bh <= 1800:
                    annos.append(
                        {
                            "mark": "",
                            "b": bw,
                            "h": bh,
                            "dz": 0.0,
                            "x": tx,
                            "y": ty,
                            "rot": trot,
                            "layer": layer,
                            "is_concentrated": False,
                        }
                    )

    # Resolve 16G101 shorthand repeated beam marks (e.g. 'WKL2(1)' -> 'WKL2(1) 400x1800' defined in the same view)
    for base_k, span_k, tx, ty, trot, layer in shorthand_raw:
        full_k = f"{base_k}({span_k})" if span_k else base_k
        sec = None
        if full_k in full_sec_counts:
            sec = full_sec_counts[full_k].most_common(1)[0][0]
        elif base_k in base_sec_counts and len(base_sec_counts[base_k]) == 1:
            sec = next(iter(base_sec_counts[base_k].keys()))
        if sec is not None:
            annos.append(
                {
                    "mark": full_k,
                    "b": sec[0],
                    "h": sec[1],
                    "dz": 0.0,
                    "x": tx,
                    "y": ty,
                    "rot": trot,
                    "layer": layer,
                    "is_concentrated": True,
                }
            )

    # Attach each standalone '(±x.xxx)' elevation offset 1-to-1 to its nearest beam annotation (up to 2200 mm
    # for 4-5-line stacked 16G101 callout blocks), preferring same layer & concentrated callouts.
    if standalone_dz and annos:
        for zx, zy, zv, zlyr in standalone_dz:
            best_an = None
            best_score = 1e9
            for an in annos:
                if an["dz"] != 0.0:
                    continue
                d = math.hypot(zx - an["x"], zy - an["y"])
                if d > 2200.0:
                    continue
                score = d - (400.0 if an["layer"] == zlyr else 0.0) - (250.0 if an["is_concentrated"] else 0.0)
                if score < best_score:
                    best_score = score
                    best_an = an
            if best_an is not None:
                best_an["dz"] = zv

    return annos


def extract_beams(
    struct_scan: Dict[str, Any],
    struct_views: List[Dict[str, Any]],
    storey_graph: Dict[str, Any],
    columns: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Extract multi-storey 3D beams from structural beam/beam-slab plans and flat-method annotations."""
    # Group candidate beam views by target structural elevation (preferring dedicated struct_beam over struct_beam_slab)
    views_by_z: Dict[float, List[Dict[str, Any]]] = defaultdict(list)
    for sv in struct_views:
        if sv["view_kind"] not in ("struct_beam", "struct_beam_slab"):
            continue
        zs = _resolve_storey_z_for_view(sv, storey_graph)
        for z in zs:
            # Quantize to 10mm for grouping views at the same floor
            zq = round(z / 10.0) * 10.0
            views_by_z[zq].append(sv)

    # Also check foundation plans for ground tie beams (地梁 / 基础梁) ONLY when no dedicated sub-zero beam plan exists!
    has_subzero_beam_plan = any(zq <= 0.0 for zq in views_by_z)
    if not has_subzero_beam_plan:
        for sv in struct_views:
            if sv["view_kind"] == "struct_foundation":
                z_dl = sv["elevations_mm"][0] if sv["elevations_mm"] else storey_graph["foundation_z_mm"]
                if -6000.0 <= z_dl <= 0.0:
                    views_by_z[round(z_dl / 10.0) * 10.0].append(sv)

    beams_out: List[Dict[str, Any]] = []

    for z_top, vlist in sorted(views_by_z.items()):
        # Prefer dedicated struct_beam views first so we get full annotations & avoid duplicates
        vlist.sort(key=lambda v: (0 if v["view_kind"] == "struct_beam" else (1 if v["view_kind"] == "struct_beam_slab" else 2)))
        level_beams: List[Dict[str, Any]] = []
        dedicated_beam_boxes: List[Tuple[float, float, float, float]] = []

        for sv in vlist:
            # Skip redundant struct_beam_slab view when a dedicated struct_beam view already covers the same XY zone at this z_top!
            if sv["view_kind"] == "struct_beam_slab" and dedicated_beam_boxes:
                bx0, by0, bx1, by1 = sv["grid_bbox_global"]
                b_area = max(1.0, (bx1 - bx0) * (by1 - by0))
                covered = False
                for dx0, dy0, dx1, dy1 in dedicated_beam_boxes:
                    ix = max(0.0, min(bx1, dx1) - max(bx0, dx0))
                    iy = max(0.0, min(by1, dy1) - max(by0, dy0))
                    if (ix * iy) / b_area >= 0.70:
                        covered = True
                        break
                if covered:
                    continue

            clipped = clip_view_entities(struct_scan, sv)
            # Parse flat-method beam annotations FIRST (including 16G101 shorthand repeated marks & stacked elevation offsets)
            annos = _parse_view_beam_annotations(clipped["texts"])

            # Constrain max paired beam width using observed flat-method annotations (prevents phantom 700/900mm cross-beam pairing!)
            eff_min_w = 120.0
            eff_max_w = 900.0
            if len(annos) >= 3:
                anno_bs = [an["b"] for an in annos]
                eff_min_w = max(120.0, float(min(anno_bs)) - 40.0)
                eff_max_w = min(900.0, float(max(anno_bs)) + 50.0)

            # Collect beam edge segments
            beam_segs = [
                (x1, y1, x2, y2, h)
                for x1, y1, x2, y2, layer, lt, h in clipped["segments"]
                if _RE_BEAM_LAYER.search(layer) and not _RE_BEAM_EXCLUDE.search(layer)
            ]
            # Fallback for PKPM numeric layers (e.g. '层718') on ground-beam/beam plans with sparse named-layer lines
            if len(beam_segs) < 50 and sv["view_kind"] == "struct_beam":
                pkpm_segs = [
                    (x1, y1, x2, y2, h)
                    for x1, y1, x2, y2, layer, lt, h in clipped["segments"]
                    if re.fullmatch(r"层\d+", layer)
                ]
                if len(pkpm_segs) >= 20:
                    beam_segs = beam_segs + pkpm_segs

            if len(beam_segs) < 4:
                continue

            strips, dominant_widths = pair_parallel_segments(
                beam_segs,
                min_width=eff_min_w,
                max_width=eff_max_w,
                min_length=300.0,
                prefer_multiple_of_5=True,
                max_dominant=8,
            )
            if not strips:
                continue
            if sv["view_kind"] == "struct_beam" and len(strips) >= 10:
                dedicated_beam_boxes.append(sv["grid_bbox_global"])

            # Build leader endpoint map: for each annotation, if near a leader tail, add leader tip point as anchor!
            for an in annos:
                an["anchors"] = [(an["x"], an["y"])]
                for ld in clipped["leaders"]:
                    pts = ld["points"]
                    if len(pts) < 2:
                        continue
                    d_start = math.hypot(pts[0][0] - an["x"], pts[0][1] - an["y"])
                    d_end = math.hypot(pts[-1][0] - an["x"], pts[-1][1] - an["y"])
                    if d_start < 1500.0:
                        an["anchors"].append(pts[-1])
                    elif d_end < 1500.0:
                        an["anchors"].append(pts[0])

            # Modal depth per width across this view's annotations (concentrated labels take priority over local span overrides!)
            conc_depth_by_w: Dict[int, Counter] = defaultdict(Counter)
            depth_by_w: Dict[int, Counter] = defaultdict(Counter)
            for an in annos:
                w_bin_a = round(an["b"] / 50.0) * 50
                depth_by_w[w_bin_a][an["h"]] += 1
                if an.get("is_concentrated"):
                    conc_depth_by_w[w_bin_a][an["h"]] += 1

            # Pass 1: direct annotation binding per beam strip (16G101 §1.0.5: local in-situ override > concentrated label)
            strip_recs: List[Dict[str, Any]] = []
            for st in strips:
                poly = polygon_to_valid_ring(st["points"])
                if poly is None:
                    continue
                p0x, p0y = st["p0"]
                p1x, p1y = st["p1"]
                dx, dy = p1x - p0x, p1y - p0y
                L_st = max(1.0, math.hypot(dx, dy))
                ux, uy = dx / L_st, dy / L_st
                s_ang = math.degrees(math.atan2(dy, dx)) % 180.0
                if s_ang > 179.0:
                    s_ang = 0.0
                line = LineString([st["p0"], st["p1"]])
                bw = st["width_nom"]

                best_h: Optional[int] = None
                best_dz = 0.0
                bound_src: Optional[str] = None

                # (a) Local in-situ span override (原位标注, e.g. '250x400' directly along THIS span)
                best_loc_d = 1500.0
                for an in annos:
                    if an.get("is_concentrated"):
                        continue
                    if abs(an["b"] - bw) > 40.0:
                        continue
                    for ax, ay in an["anchors"]:
                        vx, vy = ax - p0x, ay - p0y
                        t_along = vx * ux + vy * uy
                        if not (-600.0 <= t_along <= L_st + 600.0):
                            continue
                        d_perp = abs(vx * (-uy) + vy * ux)
                        if d_perp < best_loc_d:
                            best_loc_d = d_perp
                            best_h = an["h"]
                            best_dz = an["dz"]
                            bound_src = "local"

                # (b) Concentrated beam annotation (集中标注, full or resolved shorthand mark)
                if bound_src is None:
                    best_conc_score = 3200.0
                    for an in annos:
                        if not an.get("is_concentrated"):
                            continue
                        if abs(an["b"] - bw) > 40.0:
                            continue
                        d = min(line.distance(Point(ax, ay)) for ax, ay in an["anchors"])
                        if d > 3200.0:
                            continue
                        rot_a = float(an.get("rot", 0.0)) % 180.0
                        ang_diff = abs((rot_a - s_ang + 90.0) % 180.0 - 90.0)
                        score = d - (350.0 if ang_diff <= 15.0 else 0.0)
                        if score < best_conc_score:
                            best_conc_score = score
                            best_h = an["h"]
                            best_dz = an["dz"]
                            bound_src = "concentrated"

                q_ang = round(s_ang / 2.0) * 2.0 % 180.0
                rad_q = math.radians(q_ang)
                cq, sq = math.cos(rad_q), math.sin(rad_q)
                u0, u1 = sorted((p0x * cq + p0y * sq, p1x * cq + p1y * sq))
                v_tr = 0.5 * ((p0y + p1y) * cq - (p0x + p1x) * sq)
                strip_recs.append(
                    {
                        "st": st,
                        "poly": poly,
                        "bw": bw,
                        "h": best_h,
                        "dz": best_dz,
                        "src": bound_src,
                        "q_ang": q_ang,
                        "u0": u0,
                        "u1": u1,
                        "v": v_tr,
                    }
                )

            # Pass 2: 16G101 collinear continuous-beam propagation (propagate concentrated label along multi-span axis
            # to unannotated collinear spans of the same width, never overriding direct local/concentrated labels!)
            by_ang: Dict[float, List[int]] = defaultdict(list)
            for idx_r, rec in enumerate(strip_recs):
                by_ang[rec["q_ang"]].append(idx_r)
            for idxs in by_ang.values():
                visited = set()
                for seed in idxs:
                    if seed in visited:
                        continue
                    comp = [seed]
                    visited.add(seed)
                    queue = [seed]
                    while queue:
                        cur = queue.pop()
                        rc = strip_recs[cur]
                        for nxt in idxs:
                            if nxt in visited:
                                continue
                            rn = strip_recs[nxt]
                            if abs(rc["v"] - rn["v"]) <= 120.0 and abs(rc["bw"] - rn["bw"]) <= 40.0:
                                gap_u = max(rn["u0"] - rc["u1"], rc["u0"] - rn["u1"])
                                if gap_u <= 2500.0:
                                    visited.add(nxt)
                                    comp.append(nxt)
                                    queue.append(nxt)
                    conc_members = [strip_recs[k] for k in comp if strip_recs[k]["src"] == "concentrated"]
                    if not conc_members:
                        continue
                    for k in comp:
                        rk = strip_recs[k]
                        if rk["src"] is not None:
                            continue
                        um = 0.5 * (rk["u0"] + rk["u1"])
                        nearest_c = min(conc_members, key=lambda cm: abs(0.5 * (cm["u0"] + cm["u1"]) - um))
                        rk["h"] = nearest_c["h"]
                        rk["dz"] = nearest_c["dz"]
                        rk["src"] = "propagated"

            # Pass 3: finalize beams with concentrated-priority modal depth fallback for any remaining unannotated strip
            for rec in strip_recs:
                st = rec["st"]
                best_h = rec["h"]
                best_dz = rec["dz"]
                if best_h is None:
                    w_bin = round(rec["bw"] / 50.0) * 50
                    if conc_depth_by_w[w_bin]:
                        best_h = conc_depth_by_w[w_bin].most_common(1)[0][0]
                    elif depth_by_w[w_bin]:
                        best_h = depth_by_w[w_bin].most_common(1)[0][0]
                    else:
                        best_h = max(350, min(750, int(round(rec["bw"] * 2.2 / 50.0) * 50)))
                # Clamp reasonable elevation offset (matches standalone_dz upper bound 1800 mm)
                if abs(best_dz) > 1800.0:
                    best_dz = 0.0
                bz_top = round(z_top + best_dz, 1)
                bz_bot = round(bz_top - best_h, 1)
                level_beams.append(
                    {
                        "category": "beam",
                        "poly": rec["poly"],
                        "points": st["points"],
                        "p0": st["p0"],
                        "p1": st["p1"],
                        "width_mm": st["width"],
                        "depth_mm": float(best_h),
                        "z_bot": bz_bot,
                        "z_top": bz_top,
                        "view_id": sv["id"],
                        "handle": st["handles"][0],
                    }
                )

        # Deduplicate overlapping beams at the same elevation (prefer longer full-span beams over short redundant fragments)
        deduped = dedup_polygons_by_iou(level_beams, iou_thresh=0.50, containment_thresh=0.75, prefer_larger=True)
        for b in deduped:
            b.pop("poly", None)
            beams_out.append(b)

    return beams_out


def _extract_slab_voids(clipped: Dict[str, Any]) -> List[Polygon]:
    """Detect slab openings/voids (板洞, HOLE layers, or crossing X-lines inside closed rectangles)."""
    voids: List[Polygon] = []
    # 1. Explicit closed polylines on hole layers
    for pts, layer, lt, h in clipped["closed_polys"]:
        if not _RE_HOLE_LAYER.search(layer):
            continue
        p = polygon_to_valid_ring(pts)
        if p is not None and 0.15e6 <= p.area <= 200e6:
            voids.append(p)
    # 2. Polygonize loose lines on hole layers
    h_segs = [
        LineString([(round(x1, 1), round(y1, 1)), (round(x2, 1), round(y2, 1))])
        for x1, y1, x2, y2, layer, lt, h in clipped["segments"]
        if _RE_HOLE_LAYER.search(layer)
    ]
    if 4 <= len(h_segs) <= 2000:
        try:
            for p in polygonize(h_segs):
                if 0.15e6 <= p.area <= 200e6:
                    voids.append(p)
        except Exception:
            pass
    return voids


def _parse_modal_slab_thickness(clipped: Dict[str, Any], default_mm: float = 120.0, prefer_hollow_general: bool = False) -> float:
    """Parse modal slab thickness from slab plan texts.

    When a dedicated 空心板 (hollow-core slab) plan specifies '其余部分空心板厚度为NNNmm',
    that explicit general floor thickness takes priority; otherwise modal solid slab notes (90..260 mm) are used.
    """
    if prefer_hollow_general:
        gen_vals = []
        all_hvals = []
        for txt, tx, ty, th, trot, layer, h in clipped["texts"]:
            for m in _RE_HOLLOW_SLAB_THICK.finditer(txt):
                val = int(m.group(1))
                if 180 <= val <= 800:
                    all_hvals.append(val)
                    if "其余" in txt or "一般" in txt:
                        gen_vals.append(val)
        if gen_vals:
            return float(Counter(gen_vals).most_common(1)[0][0])
        if all_hvals:
            return float(Counter(all_hvals).most_common(1)[0][0])

    votes: Counter = Counter()
    for txt, tx, ty, th, trot, layer, h in clipped["texts"]:
        if "翼缘" in txt or "保护层" in txt or "面层" in txt or "垫层" in txt:
            continue
        for m in _RE_SLAB_THICK.finditer(txt):
            val = int(m.group(1))
            if 90 <= val <= 260:
                votes[val] += 1
    if votes:
        return float(votes.most_common(1)[0][0])
    return default_mm


def extract_slabs_and_foundations(
    struct_scan: Dict[str, Any],
    struct_views: List[Dict[str, Any]],
    storey_graph: Dict[str, Any],
    columns: List[Dict[str, Any]],
    beams: List[Dict[str, Any]],
    arch_footprints_by_storey: Dict[str, Polygon],
    stair_voids_by_storey: Dict[str, List[Polygon]],
    envelope_trial: bool = False,
) -> List[Dict[str, Any]]:
    """Extract floor slabs, roof slabs, and foundations/footings (IfcSlab / IfcFooting)."""
    slabs_out: List[Dict[str, Any]] = []
    storeys = storey_graph["storeys"]
    non_roof = [s for s in storeys if not s.get("is_roof")]
    roof_s = next((s for s in storeys if s.get("is_roof")), storeys[-1])
    fdn_z = storey_graph["foundation_z_mm"]

    # Map slab views by elevation for thickness & explicit void detection
    slab_views_by_z: Dict[float, List[Dict[str, Any]]] = defaultdict(list)
    for sv in struct_views:
        if sv["view_kind"] in ("struct_slab", "struct_beam_slab", "struct_beam"):
            for z in _resolve_storey_z_for_view(sv, storey_graph):
                slab_views_by_z[round(z / 10.0) * 10.0].append(sv)

    # Group beams by elevation (rounded to 100mm) for structural bay footprint construction
    beams_by_z: Dict[float, List[Dict[str, Any]]] = defaultdict(list)
    for b in beams:
        beams_by_z[round(b["z_top"] / 100.0) * 100.0].append(b)

    # 1. Floor & Roof Slabs for each elevated level (F2..FN, RF, plus F1, plus penthouse & podium roofs!)
    has_basement = any(s["floor_num"] < 0 for s in non_roof)
    # (key, struct_z, arch_z, slab_type, below_key)
    target_levels: List[Tuple[str, float, float, str, Optional[str]]] = []
    for idx, s in enumerate(non_roof):
        if s["floor_num"] < 0:
            target_levels.append((s["key"], s["struct_z_mm"], s["arch_z_mm"], "BASESLAB", None))
        elif s["floor_num"] == 1:
            target_levels.append(("F1", s["struct_z_mm"], s["arch_z_mm"], "FLOOR", "B1" if has_basement else None))
        else:
            prev_key = non_roof[idx - 1]["key"] if idx > 0 else None
            target_levels.append((s["key"], s["struct_z_mm"], s["arch_z_mm"], "FLOOR", prev_key))

    # Main roof slab
    top_non_roof_key = non_roof[-1]["key"] if non_roof else "F1"
    target_levels.append(("RF", roof_s["struct_z_mm"], roof_s["arch_z_mm"], "ROOF", top_non_roof_key))
    # Upper penthouse / stair-tower roof slab when present
    pent_z = storey_graph.get("penthouse_top_z_mm")
    if pent_z is not None and pent_z > roof_s["arch_z_mm"] + 1500.0:
        pent_struct = round(pent_z - storey_graph["finish_delta_mm"], 1)
        target_levels.append(("RF", pent_struct, pent_z, "ROOF", "RF"))

    # Also detect dedicated podium / intermediate roof slab views (e.g. 13.55m屋面板结构平面图 on multi-zone buildings!)
    existing_zs = [t[1] for t in target_levels]
    for sv in struct_views:
        if sv["view_kind"] in ("struct_slab", "struct_beam_slab") and any(n in sv["named_levels"] for n in ("屋面", "屋顶")):
            for ez in _resolve_storey_z_for_view(sv, storey_graph):
                if all(abs(ez - ex) > 350.0 for ex in existing_zs) and ez > 2000.0:
                    target_levels.append(("RF", ez, round(ez + storey_graph["finish_delta_mm"], 1), "ROOF", None))
                    existing_zs.append(ez)

    # Check whether a dedicated penthouse / small-roof view (or embedded 小屋面 plan note) exists
    has_penthouse_view = any(
        any(n in sv.get("named_levels", []) for n in ("小屋面", "出屋面", "机房"))
        for sv in struct_views
    ) or any(
        st.get("is_roof") and len(st.get("arch_view_ids", [])) >= 1 and storey_graph.get("penthouse_top_z_mm")
        for st in storeys
    )
    has_small_roof_note = any(
        "小屋面" in txt or "出屋面" in txt
        for txt, *_ in struct_scan.get("texts", [])
        if txt and len(txt) <= 40
    )

    # Pre-scan struct_foundation views for basement raft slab annotations (e.g. '筏板' / 'BPB1 h=500')
    raft_note_thk_mm: Optional[float] = None
    for sv in struct_views:
        if sv["view_kind"] != "struct_foundation":
            continue
        wc = clip_view_entities(struct_scan, sv, margin_mm=9000.0)
        has_raft_kw = any(re.search(r"筏板|BPB\d*", txt) for txt, *_ in wc["texts"])
        if not has_raft_kw:
            continue
        rvotes: Counter = Counter()
        for txt, *_ in wc["texts"]:
            if "垫层" in txt or "保护层" in txt or "覆土" in txt:
                continue
            for m in re.finditer(r"(?:BPB\d*[^\d]{0,8}[hH]\s*=\s*|筏板[^\d]{0,12}(?:厚|h=|H=)\D{0,4})(\d{3,4})", txt):
                val = int(m.group(1))
                if 300 <= val <= 2000:
                    rvotes[val] += 1
        if rvotes:
            raft_note_thk_mm = float(rvotes.most_common(1)[0][0])
            break

    # First pass: collect F2 structural footprint for F1 fallback when ground floor has open lobbies/entrances
    f2_beam_fp: Optional[Polygon] = None
    f2_storey = next((s for s in non_roof if s["floor_num"] == 2), None)
    if f2_storey is not None:
        f2_blines: List[LineString] = []
        f2_bpolys: List[Polygon] = []
        for zb_k, blist in beams_by_z.items():
            if abs(zb_k - f2_storey["struct_z_mm"]) <= 250.0:
                for b in blist:
                    p0, p1 = b["p0"], b["p1"]
                    L = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
                    if L > 10.0:
                        ux, uy = (p1[0] - p0[0]) / L, (p1[1] - p0[1]) / L
                        f2_blines.append(LineString([(p0[0] - ux * 750.0, p0[1] - uy * 750.0), (p1[0] + ux * 750.0, p1[1] + uy * 750.0)]))
                    bp = polygon_to_valid_ring(b["points"])
                    if bp is not None:
                        f2_bpolys.append(bp)
        if len(f2_blines) >= 4:
            try:
                bays = [p for p in polygonize(unary_union(f2_blines)) if p.area >= 0.5e6]
                if bays:
                    f2_beam_fp = unary_union(bays + f2_bpolys).buffer(150.0).buffer(-150.0)
            except Exception:
                pass

    for key, z_struct, z_arch, slab_type, below_key in target_levels:
        is_penthouse_level = (key == "RF" and below_key == "RF") or (
            slab_type == "ROOF" and z_arch > roof_s["arch_z_mm"] + 500.0
        )
        # Gather voids and modal thickness from matching structural slab views
        voids: List[Polygon] = []
        thickness = 200.0 if slab_type == "BASESLAB" else 120.0
        matched_svs = []
        for zv, svs in slab_views_by_z.items():
            if abs(zv - z_struct) <= 220.0:
                matched_svs.extend(svs)
        # Prioritize dedicated hollow-core slab plans (空心板结构施工图) FIRST when present for a floor,
        # because generic solid-rebar notes (e.g. 板厚120/160) must not override explicit cast-in-place hollow-core floors!
        matched_svs.sort(
            key=lambda v: (
                0 if "空心板" in v.get("title", "") else 1,
                0 if v["view_kind"] == "struct_slab" else (1 if v["view_kind"] == "struct_beam_slab" else 2),
            )
        )
        found_t = False
        is_hollow_floor = False
        bay_h_labels: List[Tuple[float, float, int]] = []
        general_solid_thks: Counter = Counter()
        for sv in matched_svs:
            clipped = clip_view_entities(struct_scan, sv)
            voids.extend(_extract_slab_voids(clipped))
            # Collect explicit per-bay 'h=NNN' / 'h=0' labels from slab/beam-slab plans
            if sv["view_kind"] in ("struct_slab", "struct_beam_slab") and "空心板" not in sv.get("title", ""):
                for txt, tx, ty, _th, _tr, _lyr, _h in clipped["texts"]:
                    m_bh = re.fullmatch(r"[hH]\s*=\s*(\d{1,3})", txt.strip())
                    if m_bh:
                        bval = int(m_bh.group(1))
                        if bval == 0 or 80 <= bval <= 800:
                            bay_h_labels.append((tx, ty, bval))
                    elif "未" in txt and "板厚" in txt and "@" not in txt and "筋" not in txt:
                        for m_gn in re.finditer(r"(?:板厚|厚度|均为|为|h=|H=)\s*(\d{2,3})\s*(?:mm|厚)?", txt):
                            gval = int(m_gn.group(1))
                            if 90 <= gval <= 260:
                                general_solid_thks[gval] += 1
            if not found_t:
                is_hc = "空心板" in sv.get("title", "")
                t_found = _parse_modal_slab_thickness(clipped, default_mm=0.0, prefer_hollow_general=is_hc)
                if t_found < 80.0:
                    wide_clipped = clip_view_entities(struct_scan, sv, margin_mm=6500.0)
                    t_found = _parse_modal_slab_thickness(wide_clipped, default_mm=0.0, prefer_hollow_general=is_hc)
                if t_found >= 80.0:
                    thickness = t_found
                    found_t = True
                    is_hollow_floor = is_hc and t_found >= 240.0

        # When explicit per-bay h=NNN labels exist (>= 3 positive labels), use the modal solid thickness
        # (90..260 mm) as the floor's default thickness so a local hollow-core hall (e.g. h=340/700) never
        # overwrites ordinary h=120 bays across the rest of the building!
        pos_bay_vals = [v for _, _, v in bay_h_labels if v >= 80]
        if len(pos_bay_vals) >= 3:
            solid_bay_vals = [v for v in pos_bay_vals if 90 <= v <= 260]
            if general_solid_thks:
                thickness = float(general_solid_thks.most_common(1)[0][0])
            elif solid_bay_vals:
                thickness = float(Counter(solid_bay_vals).most_common(1)[0][0])
            else:
                thickness = float(Counter(pos_bay_vals).most_common(1)[0][0])

        if envelope_trial and not is_hollow_floor and slab_type in ("FLOOR", "ROOF"):
            from cad2bim.envelope import general_depth
            texts = [row for view in matched_svs if view["view_kind"] in ("struct_slab", "struct_beam_slab")
                     and not view.get("is_detail") and "空心板" not in view["title"]
                     for row in clip_view_entities(struct_scan, view, margin_mm=10000)["texts"]]
            specified = general_depth(texts)
            if specified and specified != thickness:
                storey_graph.setdefault("slab_depth_changes", []).append(
                    dict(level=key, z=z_struct, previous=thickness, specified=specified))
                thickness = float(specified)

        # If this is a basement BASESLAB and struct_foundation explicitly specifies a raft thickness (BPB/筏板 >= 300 mm)
        # at/near this basement elevation, use the real raft thickness and foundation top elevation!
        if slab_type == "BASESLAB" and raft_note_thk_mm is not None and raft_note_thk_mm >= 300.0:
            thickness = raft_note_thk_mm
            if abs(fdn_z - z_struct) <= 450.0 and storey_graph.get("foundation_elev_role", "top") == "top":
                z_struct = fdn_z

        # Place slab with true thickness (ground floor F1 finish floor sits at z_arch = 0.0; upper structural slabs
        # honor use_struct_slab_elev when specified in instruction.md)
        if slab_type == "BASESLAB" or (storey_graph.get("use_struct_slab_elev") and key != "F1"):
            z_top = round(z_struct, 1)
            z_bot = round(z_struct - thickness, 1)
        else:
            z_top = round(z_arch, 1)
            z_bot = round(z_arch - thickness, 1)

        # Construct accurate slab footprint polygon by fusing structural beam bays + architectural floor footprint
        beam_lines: List[LineString] = []
        beam_polys: List[Polygon] = []
        # On F1 ground slab, also accept ground tie beams up to 650 mm below z_struct (e.g. -500 mm 地梁)
        z_tol_lo = 650.0 if key == "F1" else 250.0
        for zb_k, blist in beams_by_z.items():
            if -z_tol_lo <= (zb_k - z_struct) <= 250.0:
                for b in blist:
                    p0, p1 = b["p0"], b["p1"]
                    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
                    L = math.hypot(dx, dy)
                    if L > 10.0:
                        ux, uy = dx / L, dy / L
                        beam_lines.append(LineString([(p0[0] - ux * 750.0, p0[1] - uy * 750.0), (p1[0] + ux * 750.0, p1[1] + uy * 750.0)]))
                    bp = polygon_to_valid_ring(b["points"])
                    if bp is not None:
                        beam_polys.append(bp)

        footprint: Optional[Polygon] = None
        bay_polys: List[Polygon] = []
        if len(beam_lines) >= 4:
            try:
                unioned_lines = unary_union(beam_lines)
                for p in polygonize(unioned_lines):
                    if p.area >= 0.5e6:
                        bay_polys.append(p)
            except Exception:
                pass

        if bay_polys:
            fp_b = unary_union(bay_polys + beam_polys).buffer(150.0).buffer(-150.0)
            if not fp_b.is_empty:
                footprint = fp_b

        # Fuse with architectural floor footprint WITHOUT leaking full-building roof footprint onto a smaller penthouse!
        arch_fp = arch_footprints_by_storey.get(key)
        if arch_fp is None and below_key is not None and not is_penthouse_level:
            arch_fp = arch_footprints_by_storey.get(below_key)
        if is_penthouse_level:
            # For penthouse roof: use ONLY penthouse beam footprint (if present), or smaller penthouse room footprint,
            # or top-floor stairwell core enclosure when 小屋面/出屋面 is noted; NEVER inflate with full building roof!
            if footprint is None:
                if arch_fp is not None and has_penthouse_view:
                    below_fp = arch_footprints_by_storey.get(top_non_roof_key)
                    if below_fp is None or arch_fp.area < 0.65 * below_fp.area:
                        footprint = arch_fp
                if footprint is None and has_small_roof_note:
                    top_svoids = stair_voids_by_storey.get(top_non_roof_key, [])
                    if top_svoids:
                        try:
                            footprint = unary_union([v.buffer(300.0) for v in top_svoids])
                        except Exception:
                            pass
        else:
            if footprint is None and arch_fp is not None:
                footprint = arch_fp
            elif footprint is not None and arch_fp is not None and (below_key is not None or key != "RF"):
                footprint = unary_union([footprint, arch_fp])
            # Ground-floor open-lobby guard: if F1 still has a fragmented/tiny footprint compared to F2 beam bays,
            # recover the F1 slab bounded by F1's wall/column convex envelope!
            if key == "F1" and f2_beam_fp is not None and not f2_beam_fp.is_empty:
                if footprint is None or footprint.area < 0.55 * f2_beam_fp.area:
                    footprint = unary_union([footprint, f2_beam_fp]) if footprint is not None else f2_beam_fp

        if footprint is None or footprint.is_empty:
            continue

        # Close fragmented penthouse stair-tower perimeter beam frames into solid roof slabs!
        if is_penthouse_level and isinstance(footprint, MultiPolygon):
            try:
                closed_ph = footprint.buffer(650.0).buffer(-650.0)
                ph_parts = list(closed_ph.geoms) if isinstance(closed_ph, MultiPolygon) else ([closed_ph] if isinstance(closed_ph, Polygon) else [])
                filled_ph = []
                for pp in ph_parts:
                    if pp.interiors:
                        keep_h = [ir for ir in pp.interiors if Polygon(ir).area > 120e6]
                        filled_ph.append(Polygon(pp.exterior, keep_h))
                    else:
                        filled_ph.append(pp)
                if filled_ph:
                    footprint = unary_union(filled_ph)
            except Exception:
                pass

        # Fill unexplained interior holes in large-span beamless floors (e.g. cast-in-place hollow-core halls
        # enclosed on all sides by the floor slab, BEFORE subtracting real explicit slab voids & stair voids!)
        filled_hole_polys: List[Polygon] = []
        if not is_penthouse_level and (is_hollow_floor or slab_type in ("FLOOR", "ROOF")):
            try:
                if is_hollow_floor and isinstance(footprint, MultiPolygon):
                    # Close narrow column-gap openings between beam-framed hollow-core perimeter strips
                    footprint = footprint.buffer(650.0).buffer(-650.0)
                fparts = list(footprint.geoms) if isinstance(footprint, MultiPolygon) else ([footprint] if isinstance(footprint, Polygon) else [])
                filled_parts: List[Polygon] = []
                for fp_p in fparts:
                    if not fp_p.interiors:
                        filled_parts.append(fp_p)
                        continue
                    keep_holes = []
                    for iring in fp_p.interiors:
                        hp = Polygon(iring)
                        # Fill interior hole if hollow-core floor (<= 400 m2) OR small unclosed interior room (<= 180 m2)
                        max_fill = 400e6 if is_hollow_floor else 180e6
                        if hp.is_valid and hp.area <= max_fill and hp.area < 0.45 * fp_p.area:
                            filled_hole_polys.append(hp)
                            continue
                        keep_holes.append(iring)
                    filled_parts.append(Polygon(fp_p.exterior, keep_holes))
                footprint = unary_union(filled_parts)
            except Exception:
                pass

        # Assign per-bay slab thicknesses & explicit h=0 slab openings from structural slab annotations
        override_bays_by_t: Dict[float, List[Polygon]] = defaultdict(list)
        default_bays: List[Polygon] = []
        if bay_h_labels and not is_penthouse_level and slab_type in ("FLOOR", "ROOF"):
            slab_regions: List[Polygon] = list(bay_polys)
            if bay_polys:
                try:
                    bays_u = unary_union(bay_polys).buffer(160.0)
                    extra_reg = footprint.difference(bays_u)
                    extra_parts = list(extra_reg.geoms) if isinstance(extra_reg, MultiPolygon) else ([extra_reg] if isinstance(extra_reg, Polygon) else [])
                    for ep in extra_parts:
                        if ep.is_valid and ep.area >= 2.0e6:
                            slab_regions.append(ep)
                except Exception:
                    pass
            elif filled_hole_polys:
                slab_regions.extend(filled_hole_polys)

            for rp in slab_regions:
                if not rp.is_valid or rp.area < 0.3e6:
                    continue
                rp_buf = rp.buffer(50.0)
                inside_vals = [val for tx, ty, val in bay_h_labels if rp_buf.contains(Point(tx, ty))]
                if not inside_vals:
                    default_bays.append(rp)
                    continue
                pos_v = [v for v in inside_vals if v >= 80]
                if not pos_v:
                    # Explicit h=0 on upper floors/roof marks a structural slab opening (never void F1 on-grade floor!)
                    if key != "F1":
                        voids.append(rp)
                    else:
                        default_bays.append(rp)
                    continue
                # Pick modal thickness inside bay (tie-break by thickest so hollow-core hall dominates edge tick)
                cnt_v = Counter(pos_v)
                bay_t = float(sorted(cnt_v.items(), key=lambda kv: (-kv[1], -kv[0]))[0][0])
                if abs(bay_t - thickness) >= 20.0:
                    override_bays_by_t[bay_t].append(rp)
                else:
                    default_bays.append(rp)

        # Subtract explicit slab holes + stair shaft voids from the storey below (only on upper floors, NOT F1 ground slab!)
        if key != "F1" and slab_type == "FLOOR":
            if below_key and below_key in stair_voids_by_storey:
                voids.extend(stair_voids_by_storey[below_key])
            if key in stair_voids_by_storey:
                voids.extend(stair_voids_by_storey[key])

        if voids:
            try:
                void_union = unary_union([v.buffer(-50.0) for v in voids if v.area > 0.3e6])
                if not void_union.is_empty:
                    footprint = footprint.difference(void_union)
            except Exception:
                pass

        def _emit_slab_geom(geom_obj, emit_thk: float) -> None:
            emit_zb = round(z_top - emit_thk, 1)
            polys = list(geom_obj.geoms) if isinstance(geom_obj, MultiPolygon) else ([geom_obj] if isinstance(geom_obj, Polygon) else [])
            for poly in polys:
                if poly.area < 0.3e6:
                    continue
                ext = [(round(x, 2), round(y, 2)) for x, y in list(poly.exterior.coords)[:-1]]
                holes = [
                    [(round(x, 2), round(y, 2)) for x, y in list(ring.coords)[:-1]]
                    for ring in poly.interiors
                    if Polygon(ring).area >= 0.15e6
                ]
                slabs_out.append(
                    {
                        "category": "slab",
                        "slab_type": slab_type,
                        "storey": key,
                        "points": ext,
                        "holes": holes,
                        "z_bot": emit_zb,
                        "z_top": z_top,
                        "thickness_mm": round(z_top - emit_zb, 1),
                    }
                )

        if override_bays_by_t:
            rem_fp = footprint
            default_u = unary_union(default_bays) if default_bays else None
            # Emit non-default thickness zones (thickest first), claiming beam strips between same-thickness bays
            for bay_t in sorted(override_bays_by_t.keys(), reverse=True):
                try:
                    other_ov = [p for bt, plist in override_bays_by_t.items() if bt != bay_t for p in plist]
                    reg_t = unary_union([p.buffer(160.0) for p in override_bays_by_t[bay_t]]).intersection(rem_fp)
                    if default_u is not None and not default_u.is_empty:
                        reg_t = reg_t.difference(default_u)
                    if other_ov:
                        reg_t = reg_t.difference(unary_union(other_ov))
                    if not reg_t.is_empty:
                        _emit_slab_geom(reg_t, bay_t)
                        rem_fp = rem_fp.difference(reg_t)
                except Exception:
                    pass
            if rem_fp is not None and not rem_fp.is_empty:
                _emit_slab_geom(rem_fp, thickness)
        else:
            _emit_slab_geom(footprint, thickness)

    # 2. Foundations / Footings from struct_foundation views (IfcFooting / BASESLAB)
    ground_col_pts = [
        Polygon(c["points"]).centroid
        for c in columns
        if c["z_bot"] <= fdn_z + 1000.0 and len(c["points"]) >= 3
    ]
    fdn_role = storey_graph.get("foundation_elev_role", "top")
    raft_polys: List[Dict[str, Any]] = []
    pad_polys: List[Dict[str, Any]] = []

    for sv in struct_views:
        if sv["view_kind"] != "struct_foundation":
            continue
        clipped = clip_view_entities(struct_scan, sv)
        wide_clipped = clip_view_entities(struct_scan, sv, margin_mm=9000.0)

        # Parse foundation thickness from texts (e.g. h=500, H=600, 筏板厚度为600mm, 承台高950)
        is_pile_plan = any(re.search(r"ZH\d|桩径|桩基|灌注桩", txt) for txt, *_ in wide_clipped["texts"])
        fdn_h = 1000.0 if is_pile_plan else (600.0 if fdn_role == "bottom" else 500.0)
        h_votes: Counter = Counter()
        for txt, tx, ty, th, trot, layer, h in wide_clipped["texts"]:
            if "垫层" in txt or "保护层" in txt or "覆土" in txt:
                continue
            for m in re.finditer(r"(?:[hH]\s*=\s*|厚度?(?:为|均为|：|:)?\s*|承台高\s*)(\d{3,4})", txt):
                val = int(m.group(1))
                if 300 <= val <= 2000:
                    h_votes[val] += 1
        if h_votes:
            fdn_h = float(h_votes.most_common(1)[0][0])

        # Extrude UPWARD from 基底标高 (bottom) or DOWNWARD from 基顶标高 (top)
        if fdn_role == "bottom":
            fz_bot, fz_top = round(fdn_z, 1), round(fdn_z + fdn_h, 1)
        else:
            fz_bot, fz_top = round(fdn_z - fdn_h, 1), round(fdn_z, 1)

        def accept_fdn_poly(p: Polygon, is_named: bool) -> None:
            x0, y0, x1, y1 = p.bounds
            min_d, max_d = min(x1 - x0, y1 - y0), max(x1 - x0, y1 - y0)
            # Large raft foundation slab
            if is_named and p.area >= 20e6 and max_d <= 150000.0:
                raft_polys.append({"poly": p, "z_bot": fz_bot, "z_top": fz_top, "slab_type": "BASESLAB"})
                return
            # Pad footing / pile cap enclosing at least one ground column center (700..7500 mm)
            if 700.0 <= min_d and max_d <= 7500.0 and p.area >= 0.60e6:
                if is_named or any(p.contains(cpt) for cpt in ground_col_pts):
                    if is_named or min_d >= 900.0:
                        pad_polys.append({"poly": p, "z_bot": fz_bot, "z_top": fz_top, "slab_type": "FOOTING"})

        # (a) Closed polylines on foundation layers or enclosing ground column centers
        for pts, layer, lt, h in clipped["closed_polys"]:
            if _RE_FDN_EXCLUDE.search(layer) or _RE_COL_LAYER.search(layer) or foundation_beam(layer):
                continue
            p = polygon_to_valid_ring(pts)
            if p is not None:
                accept_fdn_poly(p, bool(_RE_FDN_LAYER.search(layer)))

        # (b) Polygonize loose segments on explicit foundation layers (handles exploded footings like P-1 / S-独立基础!)
        fdn_segs_by_layer: Dict[str, List[LineString]] = defaultdict(list)
        for x1, y1, x2, y2, layer, lt, h in clipped["segments"]:
            if _RE_FDN_EXCLUDE.search(layer) or _RE_COL_LAYER.search(layer) or foundation_beam(layer):
                continue
            if _RE_FDN_LAYER.search(layer) and math.hypot(x2 - x1, y2 - y1) <= 15000.0:
                fdn_segs_by_layer[layer].append(LineString([(round(x1, 1), round(y1, 1)), (round(x2, 1), round(y2, 1))]))
        for layer, segs in fdn_segs_by_layer.items():
            if 4 <= len(segs) <= 5000:
                try:
                    for p in polygonize(unary_union(segs)):
                        accept_fdn_poly(p, True)
                except Exception:
                    pass

        # (c) Circular piles / drilled shafts / round footings drawn as DXF CIRCLE entities on foundation layers
        for cx, cy, r, layer, h in clipped["circles"]:
            if (enabled("P07") and "桩" in layer and "尺寸" in layer and 250 <= r <= 1500
                    and any(cpt.distance(Point(cx,cy))<=100 for cpt in ground_col_pts)):
                storey_graph.setdefault("pile_candidates",[]).append(dict(view=sv["id"], handle=h,
                    center=[cx,cy],radius_mm=r,status="needs_verified_depth"))
                continue
            if _RE_FDN_EXCLUDE.search(layer) or _RE_COL_LAYER.search(layer) or foundation_beam(layer):
                continue
            if _RE_FDN_LAYER.search(layer) and 250.0 <= r <= 3000.0:
                ang_step = 2.0 * math.pi / 24.0
                cpts = [(cx + r * math.cos(k * ang_step), cy + r * math.sin(k * ang_step)) for k in range(24)]
                cp = Polygon(cpts)
                if cp.is_valid and cp.area >= 0.18e6:
                    pad_polys.append({"poly": cp, "z_bot": fz_bot, "z_top": fz_top, "slab_type": "FOOTING"})

    # Deduplicate rafts & pad footings SEPARATELY, largest-first (outer stepped pad absorbs inner pedestal, never vice versa!)
    raft_polys = dedup_polygons_by_iou(raft_polys, iou_thresh=0.65, prefer_larger=True)
    pad_polys = dedup_polygons_by_iou(pad_polys, iou_thresh=0.60, containment_thresh=0.85, prefer_larger=True)
    for fp in raft_polys + pad_polys:
        poly: Polygon = fp["poly"]
        ext = [(round(x, 2), round(y, 2)) for x, y in list(poly.exterior.coords)[:-1]]
        slabs_out.append(
            {
                "category": "slab",
                "slab_type": fp["slab_type"],
                "storey": "FDN",
                "points": ext,
                "holes": [],
                "z_bot": fp["z_bot"],
                "z_top": fp["z_top"],
                "thickness_mm": round(fp["z_top"] - fp["z_bot"], 1),
            }
        )

    return slabs_out
