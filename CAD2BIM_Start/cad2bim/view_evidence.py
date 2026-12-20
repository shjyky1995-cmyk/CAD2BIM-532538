"""Local CAD evidence for view classification, detail exclusion and roof geometry."""
import re
from collections import Counter

from shapely.geometry import LineString, box
from shapely.ops import polygonize, unary_union

from cad2bim.geometry_utils import clip_view_entities
from cad2bim.guards import enabled
from cad2bim.views import rotate_xy


def local_levels(texts):
    levels = Counter()
    for t, *_ in texts:
        m = re.fullmatch(r"(?:标高)?([+-]?\d{1,3}\.\d{2,3})(?:m|米|\(结\))?", t.strip())
        if m:
            levels[round(float(m[1])*1000)] += 1
    return levels


def inset_blocks(scan, view):
    """Require the entire transformed block outside the grid AND an adjacent detail caption."""
    ox, oy = view["origin"]
    rot = view["rotation_deg"]
    grid = box(*view["grid_bbox_global"])
    result = []
    captions = [(rotate_xy(x,y,rot),t) for t,x,y,*_ in scan["texts"]
                if re.search(r"(大样|详图)", t) and len(t) <= 28]
    if not captions:
        return []
    for ins in scan["inserts"]:
        sx,sy = abs(ins["xscale"]),abs(ins["yscale"])
        if not 1.5 <= sx <= 8 or abs(sx-sy) > .01 or re.search(r"LIB|GKZ|门窗库", ins["name"], re.I):
            continue
        x0,y0,x1,y1 = ins["bbox"]
        x,y = zip(*(rotate_xy(i,j,rot) for i in (x0,x1) for j in (y0,y1)))
        bounds = box(min(x)-ox,min(y)-oy,max(x)-ox,max(y)-oy)
        if not 1500 < grid.distance(bounds) < 11000 or bounds.area < 1e6:
            continue
        for (tx,ty),title in captions:
            if min(x)-500 <= tx <= max(x)+500 and min(y)-2000 <= ty <= min(y)+500:
                result.append(dict(handle=ins["handle"], block=ins["name"], scale=sx, caption=title))
                break
    return result


def enrich_views(arch, struct, av, sv, graph):
    roof = graph["roof_z_mm"]
    pent = graph.get("penthouse_top_z_mm")
    roof_struct = next(s["struct_z_mm"] for s in graph["storeys"] if s.get("is_roof"))
    high_roofs = []
    for scan, views in [(arch,av),(struct,sv)]:
        for v in views:
            title = v.get("title") or ""
            if enabled("P01") and v["view_kind"] in ("arch_plan","struct_beam","struct_column"):
                v["excluded_insets"] = inset_blocks(scan,v)
            if (v["view_kind"] != "unknown" and not v.get("symbolic_elev")
                    and not re.search("屋顶|构架",title)):
                continue
            cl = clip_view_entities(scan,v)
            layers = Counter(s[4].upper() for s in cl["segments"])
            levels = local_levels(cl["texts"])
            v["local_levels"] = dict(levels)
            v["local_texts"] = list(dict.fromkeys(t for t,*_ in cl["texts"]
                if len(t)<=42 and re.search(r"层|面|标高|屋|构架|机房|暗柱|配筋|基础|梁|楼梯|卫生间|[+-]?\d+\.\d{2,3}",t)))[:15]
            v["xrefs"] = sorted({l.split("$")[0][:42] for l in layers if "$" in l and re.search(r"\d+F",l)})[:4]
            if v["xrefs"] or (v.get("max_grid_residual_mm") is None or v["max_grid_residual_mm"]>50):
                continue
            if enabled("P09") and v["view_kind"]=="unknown":
                if scan is arch and layers["A-FIXT"]>max(100,layers["A-WALL"]):
                    v.update(view_kind="arch_interior", classification="fixture_layout")
                elif scan is struct and (layers["S-AZ"] or layers["GBZ"]) and any("WALL" in l for l in layers):
                    v.update(view_kind="struct_shear_wall", classification="shear_detail")
                elif (scan is arch and layers["A-ROOF"]>=10 and layers["A-DRAIN"]>=10
                      and any("屋面" in t for t,*_ in cl["texts"])
                      and any(n>=2 and abs(z-roof_struct)<=50 for z,n in levels.items())):
                    v.update(view_kind="arch_roof", classification="drainage_and_roof_level")
            if scan is arch and "屋顶" in title and pent and levels[pent]>=2 and pent>roof+1200:
                high_roofs.append(v)
    if enabled("P10") and pent:
        for v in sv:
            if "构架" not in (v.get("title") or "") or v["elevations_mm"] or v.get("xrefs"):
                continue
            err = v.get("max_grid_residual_mm")
            if err is None or err>50:
                continue
            candidates = [z for z,n in v.get("local_levels",{}).items() if n>=2 and roof-250<=z<=pent]
            if len(candidates)==1:
                v.update(frame_z_mm=candidates[0], classification="explicit_frame_level")
            elif not candidates and any(box(*r["grid_bbox_global"]).buffer(50).covers(
                    box(*v["grid_bbox_global"])) for r in high_roofs):
                # An upper architectural level alone does not prove every beam in this view is high.
                v.update(frame_candidate_mm=pent-graph["finish_delta_mm"], classification="unverified_upper_roof_frame")
            else:
                v["classification"]="unresolved_frame_level"


def drainage_outline(cl):
    """Use closed CAD roof linework only, retaining interior rings and downstream voids."""
    lines = [LineString([(x,y),(u,v)]) for x,y,u,v,l,*_ in cl["segments"] if l.upper()=="A-ROOF"]
    grid = box(*cl["grid_bbox_global"])
    if not lines or not grid.area:
        return None
    faces = [p for p in polygonize(unary_union(lines)) if p.area >= .25*grid.area
             and grid.buffer(1000).covers(p)]
    return faces[0] if len(faces)==1 else None
