"""Read-only candidate checks on model geometry. Distances are in mm."""
import math

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from shapely import STRtree, box
from shapely.geometry import Point, Polygon


def separated(bounds):
    """Connected components for three independent axis gaps <=50. Largest is a heuristic."""
    if not len(bounds):
        return []
    b = np.asarray(bounds, dtype=float)
    rects = box(b[:,0], b[:,1], b[:,3], b[:,4])
    expanded = box(b[:,0]-50,b[:,1]-50,b[:,3]+50,b[:,4]+50)
    i,j = STRtree(rects).query(expanded)
    keep = (i<j) & (b[i,2]<=b[j,5]+50) & (b[j,2]<=b[i,5]+50)
    edges = coo_matrix((np.ones(keep.sum(),dtype=bool),(i[keep],j[keep])),shape=(len(b),len(b)))
    _, labels = connected_components(edges, directed=False)
    main = np.bincount(labels).argmax()
    return [np.flatnonzero(labels==k).tolist() for k in np.unique(labels) if k!=main]


def inspect_model(model):
    bounds, items = [], []
    def add(name, kind, obj, level=None):
        if "points" in obj:
            xs,ys=zip(*obj["points"])
            lo,hi=obj["z_bot"],obj["z_top"]
        else:
            (x,y),(u,v)=obj["p0"],obj["p1"]
            length=max(1,math.hypot(u-x,v-y))
            w=obj.get("width_mm",obj.get("thickness_mm",60))/2
            dx,dy=abs(y-v)*w/length,abs(x-u)*w/length
            xs,ys=[min(x,u)-dx,max(x,u)+dx],[min(y,v)-dy,max(y,v)+dy]
            if kind=="railings":
                lo=min(obj["z0"],obj["z1"])
                hi=max(obj["z0"],obj["z1"])+obj["height_mm"]
            else:
                lo,hi=obj["z_bot"],obj["z_top"]
        bounds.append([min(xs),min(ys),lo,max(xs),max(ys),hi])
        items.append((name,kind,level or obj.get("storey"),obj.get("view_id")))
    for key,prefix in (("columns","COL"),("beams","BM"),("slabs","SLB"),("walls","WL"),
                       ("doors","DR"),("windows","WN"),("railings","RL")):
        for i,obj in enumerate(model.get(key, [])):
            code="FTG" if obj.get("slab_type")=="FOOTING" else "CW" if obj.get("is_curtainwall") else prefix
            mark="-"+obj.get("mark","") if key in ("windows","doors") else ""
            add(f"{code}-{i:04d}{mark}",key,obj)
    stairs = []
    for i,st in enumerate(model.get("stairs",[])):
        for j,f in enumerate(st["flights"]):
            add(f"STF-{i:03d}-{j}","stairs",f,st["storey"])
            if j:
                prev = st["flights"][j-1]
                if abs(f["z_bot"]-prev["z_top"])>50 or not any(
                    abs(ld["z_top"]-f["z_bot"])<=50 and all(
                        Polygon(ld["points"]).distance(Point(p))<=50 for p in (prev["p1"],f["p0"]))
                    for ld in st.get("landings",[])):
                    stairs.append(f"STF-{i:03d}-{j}")
        for j,ld in enumerate(st.get("landings",[])):
            add(f"STL-{i:03d}-{j}","stairs",ld,st["storey"])
    groups=[]
    for ids in separated(bounds):
        kinds=sorted({items[j][1] for j in ids})
        reason=("check_host" if kinds==["railings"] else "check_external_stair" if "stairs" in kinds
                else "check_grid_symbol" if kinds==["columns"] else "check_view_origin")
        groups.append(dict(reason=reason,names=[items[j][0] for j in ids],categories=kinds,
                           storeys=sorted({items[j][2] for j in ids if items[j][2]}),
                           views=sorted({items[j][3] for j in ids if items[j][3]})))
    # Real plan footprints and vertical intervals for a second, narrower contact test.
    support=[o for k in ("columns","walls","beams") for o in model.get(k,[])]
    polys=[Polygon(o["points"]) for o in support]
    tree=STRtree(polys)
    free=[]
    for i,b in enumerate(model.get("beams",[])):
        for endpoint in ("p0","p1"):
            p=Point(b[endpoint])
            if not any(support[k] is not b and support[k]["z_bot"]<=b["z_top"]+50
                       and support[k]["z_top"]>=b["z_bot"]-50
                       for k in tree.query(p,predicate="dwithin",distance=50)):
                free.append(f"BM-{i:04d}/{endpoint}")
    base=[s for s in model.get("slabs",[]) if s.get("storey")=="FDN" or s.get("slab_type")=="BASESLAB"]
    base_tree=STRtree([Polygon(s["points"],s.get("holes",[])) for s in base])
    low=min((c["z_bot"] for c in model.get("columns",[])),default=0)
    unsupported=[]
    for i,c in enumerate(model.get("columns",[])):
        if c["z_bot"]>low+50:
            continue
        if not any(base[k]["z_top"]>=low-50 and base[k]["z_bot"]<=low+50
                   for k in base_tree.query(Polygon(c["points"]),predicate="dwithin",distance=50)):
            unsupported.append(f"COL-{i:04d}")
    return dict(separated=groups, loose_beam_ends=free, unverified_column_bases=unsupported,
                stair_joints=stairs, foundation_present=bool(base),
                counts=dict(separated_groups=len(groups),separated_items=sum(len(g["names"]) for g in groups),
                            loose_beam_ends=len(free),unverified_column_bases=len(unsupported),stair_joints=len(stairs)))
