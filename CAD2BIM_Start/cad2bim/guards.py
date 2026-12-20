"""Conservative CAD evidence checks. No case identifiers or reference data."""
import math
import os
import re
from collections import Counter


def enabled(code):
    """Disable isolated changes when replaying experiments in separate processes."""
    return code not in os.getenv("CAD2BIM_DISABLE", "").upper().replace(" ", "").split(",")


def foundation_beam(layer):
    return enabled("P08") and bool(re.search(r"梁|BEAM|(?:^|[-_$])(?:JZL|DL|LL)(?:$|[-_$])", layer, re.I))


def axis_symbol(poly, clip):
    grid = clip.get("grid_bbox_global")
    if not grid or len(poly.exterior.coords) < 9:
        return False
    x, y = poly.centroid.coords[0]
    if grid[0] <= x <= grid[2] and grid[1] <= y <= grid[3]:
        return False
    radii = [math.hypot(px-x, py-y) for px, py in poly.exterior.coords]
    if max(radii)-min(radii) > 10:
        return False
    if not any(math.hypot(cx-x, cy-y) <= 50 and abs(r-max(radii)) <= 50
               and re.search("轴|AXIS|GRID", layer, re.I)
               for cx, cy, r, layer, _ in clip["circles"]):
        return False
    label = False
    for txt, tx, ty, _, _, layer, _ in clip.get("texts", []):
        dist = math.hypot(tx-x, ty-y)
        if dist <= 1500 and re.search(r"(?:[A-Z]*Z|柱)\s*[-(]?\d", txt, re.I):
            return False
        if dist <= max(radii)+50 and re.search("轴|AXIS|GRID", layer, re.I):
            label |= bool(re.fullmatch(r"[-A-Za-z0-9/]+", txt.strip()))
    return label and not any(
        re.search(r"梁|BEAM|\b[KW]?L\d*", layer, re.I)
        and min(math.hypot(x-a, y-b), math.hypot(x-c, y-d)) <= 1500
        for a,b,c,d,layer,*_ in clip["segments"])


def column_consensus(candidate, sources):
    """Require unique contained rectangular sections from independent plan families."""
    big = candidate["poly"]
    if big.area < .98 * big.envelope.area:
        return None
    votes = []
    for family, view, polys in sources:
        inside = [p for p in polys if big.covers(p["poly"].centroid)]
        if len(inside) > 1:
            return None
        if not inside:
            continue
        small = inside[0]["poly"]
        if (small.area * 4 > big.area + 1 or small.area < .98 * small.envelope.area
                or not big.buffer(1).covers(small) or big.centroid.distance(small.centroid) > 1000):
            return None
        votes.append((family, view, inside[0]))
    if len({f for f, _, _ in votes}) < 2:
        return None
    for _, _, p in votes:
        for _, _, q in votes:
            if (p["poly"].centroid.distance(q["poly"].centroid) > 150
                    or any(abs(p[d]-q[d]) > 50 for d in ("min_d", "max_d"))):
                return None
    # Prefer structural coordinates, retaining eccentricity instead of scaling around the centroid.
    return votes[0][2], [v for _, v, _ in votes]


def default_window_height(schedule):
    heights = Counter(v["height_mm"] for v in schedule.values()
                      if v.get("kind") == "window" and 1200 <= (v.get("height_mm") or 0) <= 2400
                      and v.get("sill_mm") == 900)
    ranked = heights.most_common()
    if ranked and ranked[0][1] >= 2 and (len(ranked)==1 or ranked[0][1] > ranked[1][1]):
        return ranked[0][0]
    return 1800.0
