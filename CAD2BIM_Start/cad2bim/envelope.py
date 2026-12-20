"""Conservative opt-in experiments. All dimensions below are in drawing millimetres."""
import re
from collections import Counter
import numpy as np
from shapely.geometry import box, LineString, Point, Polygon
from shapely.ops import polygonize, unary_union

from cad2bim.geometry_utils import clip_view_entities
from cad2bim.topology import inspect_model


def outline(poly):
    return list(poly.exterior.coords)[:-1]


def line(r):
    return LineString([r[:2],r[2:4]])


def pitched(item, poly, plane, depth):
    pts=outline(poly)
    zs=[plane[0]*x+plane[1]*y+plane[2] for x,y in pts]
    return dict(item,points=pts,plane=plane,depth_mm=depth,z_bot=min(zs)-depth,z_top=max(zs))


def hip_roof(model,arch,struct,av,sv):
    from cad2bim.extract_structure import extract_beams
    g=model["storey_graph"]
    base=g["roof_z_mm"]
    attic=[v for v in sv if "闷顶" in v["title"] and v["view_kind"]=="struct_beam"]
    frames=[v for v in sv if "屋面" in v["title"] and v["view_kind"]=="struct_beam"]
    roofs=[v for v in av if v["view_kind"]=="arch_roof"]
    if len(attic)!=1 or len(frames)!=1 or len(roofs)!=1:
        return
    a=clip_view_entities(arch,roofs[0])
    s=clip_view_entities(struct,frames[0])
    if not any("随坡" in t for t,*_ in s["texts"]):
        return
    edges=unary_union([line(r) for r in s["segments"] if 'PLAN-EDGE' in r[4]])
    lines=[line(r) for r in a["segments"] if 'ROOF' in r[4].upper() and edges.buffer(3).covers(line(r))]
    faces=[p for p in polygonize(unary_union(lines)) if not p.interiors and p.area>1e6]
    border=unary_union(faces)
    if len(faces)<3 or border.geom_type!="Polygon" or border.interiors:
        return
    # Infer one shared pitch from two or more independently labelled ridges.
    pts=set(x for f in faces for x in outline(f))
    ridges=[LineString([p,q]) for p in pts for q in pts if p<q and (p[0]==q[0] or p[1]==q[1])
            and border.boundary.distance(Point(p))>500 and border.boundary.distance(Point(q))>500
            and any(f.boundary.buffer(1).covers(LineString([p,q])) for f in faces)]
    levels=[(round(float(t)*1000),Point(x,y)) for t,x,y,*_ in a['texts'] if re.fullmatch(r"\d+\.\d{3}",t)]
    if sum(z==base for z,p in levels)<2:
        return
    labels={}
    for ridge in ridges:
        vals={z for z,p in levels if z>base+300 and p.distance(ridge)<500}
        if len(vals)==1:
            for pt in ridge.coords:
                labels[pt]=next(iter(vals))
    if len(set(labels.values()))<2:
        return
    planes=[]
    for face in faces:
        xy=outline(face)
        if any(pt not in labels and border.boundary.distance(Point(pt))>1 for pt in xy):
            return
        mat=np.array([[x,y,1.] for x,y in xy])
        heights=[labels.get(pt,base) for pt in xy]
        plane=np.linalg.lstsq(mat,heights,rcond=None)[0]
        if max(abs(mat@plane-heights))>3 or not .05<np.linalg.norm(plane[:2])<1:
            return
        planes.append(plane.tolist())
    if np.ptp([np.linalg.norm(p[:2]) for p in planes])>.01:
        return
    thickness=set()
    for v in sv:
        if "屋面" in v["title"] and v["view_kind"]=="struct_beam_slab":
            for t,*_ in clip_view_entities(struct,v)["texts"]:
                match=re.fullmatch(r"h=(\d{2,3})",t,re.I)
                if match and 70<=int(match[1])<=250:
                    thickness.add(int(match[1]))
    if len(thickness)!=1:
        return
    depth=next(iter(thickness))
    # Attic and roof share a nominal level. Resolve each beam plan independently.
    low=extract_beams(struct,attic,g,model['columns'])
    high=extract_beams(struct,frames,g,model['columns'])
    if not low or not high:
        return
    extra=[]
    for beam in high:
        shape=Polygon(beam["points"])
        for f,plane in zip(faces,planes):
            cut=f.intersection(shape)
            for part in getattr(cut,"geoms",[cut]):
                if part.geom_type!="Polygon" or part.area<1000:
                    continue
                # Omit near-level fragments at the shared eaves.
                if max(plane[0]*x+plane[1]*y+plane[2]-base for x,y in outline(part))<80:
                    continue
                extra.append(pitched(beam,part,plane,beam["depth_mm"]))
    model["beams"][:]=[b for b in model["beams"] if b["view_id"] not in {frames[0]["id"],attic[0]["id"]}]+low+extra
    for f,plane in zip(faces,planes):
        model["slabs"].append(pitched(dict(category="slab",storey="RF",slab_type="ROOF",holes=[],
                                        thickness_mm=depth,view_id=roofs[0]["id"]),f,plane,depth))
    return dict(faces=len(faces),ridges=sorted(set(labels.values())),thickness=depth,attic=len(low),beam_pieces=len(extra))


def footings(model,struct,views):
    log=[]
    for v in views:
        if v["view_kind"]!="struct_foundation":
            continue
        p=clip_view_entities(struct,v)
        pads=[q for q in model['slabs'] if q["slab_type"]=="FOOTING" or
              (q["slab_type"]=="BASESLAB" and q.get("storey")=="FDN"
               and any(l=="独立基础" and len(pts)>2 and Polygon(pts).hausdorff_distance(Polygon(q["points"]))<2
                       for pts,l,*_ in p["closed_polys"]))]
        # Link the annotation end and the footing end of each leader independently.
        notes=[]
        for t,x,y,*_ in p["texts"]:
            m=re.match(r"^(DJj\d+[a-z]?)(?:,(\d+(?:/\d+)*))?",t)
            if m:
                notes.append((m[1],m[2],Point(x,y),t))
        heights={code:sum(map(int,h.split("/"))) for code,h,_,_ in notes if h}
        bases={round(float(m[1])*1000) for t,*_ in clip_view_entities(struct,v,12000)["texts"]
               if (m:=re.search(r"独基底面标高除单独标注外均为(-\d+\.\d+)m",t))}
        raft=[Polygon(q['points'],q.get('holes',[])) for q in model["slabs"]
              if q["slab_type"]=="BASESLAB" and Polygon(q['points']).area>20e6]
        top_is_raft=any("独基顶标高同筏板板面" in t for t,*_ in p['texts'])
        for x,y,u,w,layer,*_ in p["segments"]:
            if "独基集中标注" not in layer:
                continue
            matches=[(k,t,tip) for k,h,pt,t in notes for text,tip in [(Point(x,y),Point(u,w)),(Point(u,w),Point(x,y))]
                     if pt.distance(text)<250 and k in heights]
            if len(matches)!=1:
                continue
            code,t,tip=matches[0]
            linked=[q for q in pads if Polygon(q["points"]).covers(tip)]
            if len(linked)!=1 or not 300<=heights[code]<=1500:
                continue
            pad=linked[0]
            z=pad["z_top"]
            local=re.search(r"\((-?\d+\.\d+)m\)",t)
            pad_poly=Polygon(pad['points'])
            if len(bases)==1 and raft and top_is_raft and all(poly.distance(pad_poly)>100 for poly in raft):
                bottom=round(float(local[1])*1000) if local else next(iter(bases))
                new_top=bottom+heights[code]
                supports=[c for c in model["columns"] if c["z_bot"]==z and c["z_top"]>new_top+300
                          and pad_poly.covers(Polygon(c['points']).centroid)]
                if supports and z<new_top<0:
                    for col in supports:
                        col["z_bot"]=new_top
                    z=new_top
            pad.update(z_bot=z-heights[code],z_top=z,thickness_mm=heights[code])
            log.append([v["id"],code,z,heights[code]])
        # Recover oversized common footings on anonymous CAD layers only when the
        # same layer already supplies verified single pads and a family of DJ tags.
        tags=[t for t,*_ in p["texts"] if re.fullmatch(r"DJ-\d+",t)]
        if len(tags)<4:
            continue
        layers=Counter()
        shapes=[]
        for pts,layer,*_ in p["closed_polys"]:
            if len(pts)!=4:
                continue
            poly=Polygon(pts)
            if not poly.is_valid or poly.area<2e6:
                continue
            if any(poly.hausdorff_distance(Polygon(q["points"]))<2 for q in pads):
                layers[layer]+=1
            shapes.append((poly,layer))
        for poly,layer in shapes:
            if layers[layer]<3 or poly.area>120e6 or poly.area<20e6:
                continue
            if any(poly.intersection(Polygon(q["points"])).area>1e5 for q in pads):
                continue
            same=[q for q in pads if any(t==layer and s.hausdorff_distance(Polygon(q["points"]))<2 for s,t in shapes)]
            elevs={(q["z_bot"],q["z_top"]) for q in same}
            if len(elevs)!=1:
                continue
            bot,top=next(iter(elevs))
            supported=[col for col in model["columns"] if abs(col["z_bot"]-top)<1200
                       and poly.covers(Polygon(col["points"]).centroid)]
            if not 2<=len(supported)<=6:
                continue
            model["slabs"].append(dict(same[0],points=outline(poly),holes=[],view_id=v["id"]))
            log.append([v["id"],"common",len(supported),poly.area])
    return log


def isolate(model,arch,struct,av,sv,master):
    """Quarantine detached clusters outside the grid with adjacent inset/existing building evidence."""
    if not any("原有" in t for t,*_ in arch["texts"]):
        return []
    xs,ys=master["master_axes_x"].values(),master["master_axes_y"].values()
    grid=box(min(xs),min(ys),max(xs),max(ys))
    keys={"SLB":"slabs","COL":"columns","BM":"beams","WL":"walls"}
    remove,log=set(),[]
    for group in inspect_model(model)["separated"]:
        names=group["names"]
        if not all(n.split("-")[0] in keys for n in names):
            continue
        ids=[(keys[n.split("-")[0]],int(n.split("-")[1])) for n in names]
        area=unary_union([Polygon(model[k][j]["points"]).buffer(0) for k,j in ids])
        if grid.distance(area)<1200 or area.area>20e6:
            continue
        for v in av+sv:
            if v["id"] not in group["views"]:
                continue
            part=clip_view_entities(arch if v in av else struct,v)
            clues=[t for t,x,y,*_ in part["texts"] if re.search("原有|雨棚板|大样",t)
                   and Point(x,y).distance(area)<5000 and grid.distance(Point(x,y))>1000]
            if not clues:
                continue
            remove.update(ids)
            log.append(dict(names=names,view=v["id"],evidence=clues[:4]))
            break
    for k,j in sorted(remove,reverse=True):
        del model[k][j]
    return log


def perimeter(model,part,v,base,pent):
    heights=Counter(round(1000*float(m[1])) for t,*_ in part["texts"]
                    if (m:=re.fullmatch(r"女儿墙顶标高\s*(\d+\.\d+)",t)))
    if not heights or max(heights.values())<2 or not pent:
        return
    z=heights.most_common(1)[0][0]
    if not base+500<z<base+4000:
        return
    # Several drawings put the two long edges on a generic window layer. Only
    # pair these as parapets with explicit perimeter elevation callouts.
    segments=[r for r in part['segments'] if r[4].upper()=="WINDOW" and line(r).length>3000]
    existing=[q for q in model['walls'] if q['view_id']==v['id'] and q["storey"]=="RF"]
    if not existing:
        return
    tower=unary_union([Polygon(q["points"]) for q in existing]).envelope
    grid=box(*v["grid_bbox_global"])
    if tower.area>.35*grid.area:
        return
    walls=[]
    for i,r in enumerate(segments):
        for o in segments[i+1:]:
            a,b=line(r),line(o)
            if not 120<=a.distance(b)<=300:
                continue
            x,y,u,w=a.union(b).bounds
            if max(u-x,w-y)>a.length+600 or max(u-x,w-y)>b.length+600:
                continue
            if min(u-x,w-y)>300:
                continue
            panel=box(x,y,u,w)
            if panel.intersection(tower).area>100000:
                continue
            walls.append(panel)
    if len(walls)<4:
        return
    for q in existing:
        if q["z_bot"]==base and q['z_top']<pent:
            q["z_top"]=pent
    occupied=tower
    for panel in walls:
        diff=panel.difference(occupied)
        for piece in getattr(diff,'geoms',[diff]):
            if piece.geom_type=="Polygon" and piece.area>10000:
                model['walls'].append(dict(category="wall",storey="RF",view_id=v["id"],
                   points=outline(piece),z_bot=base,z_top=z,width_mm=panel.area/max(panel.bounds[2]-panel.bounds[0],
                   panel.bounds[3]-panel.bounds[1]),handle="parapet"))
        occupied=occupied.union(panel)
    # Require evidence that an entire lower-storey column grid was repeated as a small roof.
    sources=[q["id"] for q in part.get("column_plans",[]) if "小屋面" in q["title"]]
    high=[q for q in model["columns"] if q.get("view_id") in sources and q["z_top"]==pent]
    low=[q for q in model["columns"] if abs(q["z_top"]-base)<200]
    removed=[]
    if high and len(high)>=.9*len(low) and low:
        for q in high:
            if tower.distance(Polygon(q["points"]))>300:
                removed.append(q)
        model["columns"][:]=[q for q in model["columns"] if q not in removed]
    return dict(top=z,edge_pairs=len(walls),tower=tower.bounds,high=len(high),removed=len(removed))


def stepped_roof(model,arch,part,v,base,pent):
    """A central high bay bounded by a pair of full-depth wall lines and labelled on both sides."""
    if not pent or not 1800<pent-base<5000:
        return
    x0,y0,x1,y1=v["grid_bbox_global"]
    tops=[(round(float(t)*1000),x,y) for t,x,y,*_ in part["texts"] if re.fullmatch(r"\d+\.\d+",t)]
    peaks=[(x,y) for z,x,y in tops if z==pent]
    if len(peaks)!=1:
        return
    interior=sorted(x for x,y,u,w,layer,*_ in part['segments'] if "WALL" in layer.upper()
                    and abs(x-u)<2 and abs(y-w)>.95*(y1-y0) and x0+1500<x<x1-1500)
    interior=[x for x in interior if any(abs(x-p.x)<350 for p in
              (Polygon(q["points"]).centroid for q in model["columns"] if q["z_top"]==pent))]
    if len(interior)!=2 or not interior[0]<peaks[0][0]<interior[1]:
        return
    left,right=interior
    if not (any(x<left for z,x,y in tops if z==base) and any(x>right for z,x,y in tops if z==base)):
        return
    cols=[Polygon(q["points"]).centroid for q in model['columns'] if q['z_top']==pent]
    if not all(any(abs(p.x-x)<350 for p in cols) for x in interior):
        return
    slabs=[q for q in model['slabs'] if q["slab_type"]=="ROOF"]
    if len(slabs)!=1 or slabs[0]['z_top']!=base:
        return
    slab=slabs[0]
    area=Polygon(slab['points'],slab.get('holes',[])).buffer(0)
    center=box(left,y0-2000,right,y1+2000)
    high=area.intersection(center)
    if high.geom_type!="Polygon" or high.area<.2*area.area:
        return
    # Use the original thickness estimate pending resolution of the structural level.
    model['slabs'].remove(slab)
    for region,h in [(area.difference(center),base),(high,pent)]:
        for f in getattr(region,"geoms",[region]):
            if f.geom_type=="Polygon" and f.area>10000:
                model["slabs"].append(dict(slab,points=outline(f),holes=[list(r.coords)[:-1] for r in f.interiors],
                    z_top=h,z_bot=h-slab['thickness_mm']))
    counts=Counter(round(float(t)*1000) for t,*_ in arch['texts'] if re.fullmatch(r'\d+\.\d+',t))
    caps=[z for z,n in counts.items() if n>=3 and 800<z-base<1600 and z<pent]
    wall_widths=[q['width_mm'] for q in model["walls"] if q['z_top']==base and 150<=q['width_mm']<=300]
    if not wall_widths:
        return dict(bay=interior,upper=pent,lower=base)
    width=Counter(wall_widths).most_common(1)[0][0]
    # Anchor the walls to the supported perimeter, not to a projecting cornice.
    for wall in model['walls']:
        if wall["storey"]!="RF" or wall["view_id"]!=v["id"]:
            continue
        shape=Polygon(wall['points'])
        if not center.covers(shape.centroid) and len(caps)==1:
            wall["z_top"]=caps[0]
    high_walls=[q for q in model['walls'] if q['storey']=='RF' and q['view_id']==v['id']
                and center.covers(Polygon(q['points']).centroid)]
    if high_walls and all(max(Polygon(q['points']).bounds[2]-Polygon(q['points']).bounds[0],0)>.85*(right-left)
                          for q in high_walls):
        model['walls'][:]=[q for q in model['walls'] if q not in high_walls]
        for strip in (box(left-width,y0-width/2,left,y1+width/2),box(right,y0-width/2,right+width,y1+width/2),
                      box(left,y0-width/2,right,y0+width/2),box(left,y1-width/2,right,y1+width/2)):
            model['walls'].append(dict(high_walls[0],points=outline(strip),width_mm=width,z_top=pent,handle="upper_bay"))
    return dict(bay=[left,right],upper=pent,lower=base,cap_candidates=caps)


def improve(model,arch,struct,av,sv,master):
    g=model['storey_graph']
    report=dict(base=verify_base(model,struct,sv),depths=g.get("slab_depth_changes",[]),
                pitch=hip_roof(model,arch,struct,av,sv),
                guards=balcony_guards(model,arch,av),ramps=ramp_guards(model,arch,av),
                tower=towers(model,arch,av,master),
                elevator=elevator_cap(model,arch,struct,av,sv),
                recovered=footings(model,struct,sv),
                isolated=isolate(model,arch,struct,av,sv,master))
    for v in av:
        if v["view_kind"]!="arch_roof":
            continue
        part=clip_view_entities(arch,v)
        part['column_plans']=sv
        base,pent=g['roof_z_mm'],g.get('penthouse_top_z_mm')
        report[v["id"]]=dict(parapet=perimeter(model,part,v,base,pent),
                              stepped=stepped_roof(model,arch,part,v,base,pent))
    return report


def elevator_cap(model,arch,struct,av,sv):
    """Recover a local shaft cap. Reject a slab fallback projected onto a different wing."""
    g=model['storey_graph']
    for view in sv:
        if "屋面板" not in view["title"] or len(view.get("elevations_mm",[]))!=1:
            continue
        z=view['elevations_mm'][0]
        if z>=g["roof_z_mm"]-1000:
            continue
        p=clip_view_entities(struct,view)
        notes=[Point(x,y) for t,x,y,*_ in p['texts'] if "电梯井屋面板" in t]
        if not notes:
            continue
        caps=[Polygon(pts) for pts,l,*_ in p['closed_polys'] if len(pts)==4 and
              2e6<Polygon(pts).area<25e6 and any(Polygon(pts).contains(pt) for pt in notes)]
        if len(caps)!=1:
            continue
        rect=caps[0]
        thickness={int(m[1]) for t,x,y,*_ in p["texts"] if (m:=re.fullmatch(r'h=(\d+)',t))
                   and rect.contains(Point(x,y))}
        if len(thickness)!=1:
            continue
        anchors=[]
        widths=[]
        for v in av:
            if v['view_kind']!='arch_plan':
                continue
            q=clip_view_entities(arch,v)
            if sum("EVTR" in r[4] and rect.covers(line(r)) for r in q['segments'])>=4:
                anchors.append(v['id'])
                widths.extend(w['width_mm'] for w in model['walls'] if w['view_id']==v['id']
                              and rect.distance(Polygon(w['points']))<300)
        if len(anchors)<2 or not widths:
            continue
        width=Counter(widths).most_common(1)[0][0]
        if not 100<=width<=350:
            continue
        podium=[q for q in model['slabs'] if q["slab_type"]=="ROOF" and 1500<z-q['z_top']<5000
                and Polygon(q['points']).covers(rect.centroid)]
        if len(podium)!=1:
            continue
        lower=podium[0]["z_top"]
        top=z+g["finish_delta_mm"]
        h=next(iter(thickness))
        if not 100<=h<=350:
            continue
        grid=box(*view["grid_bbox_global"])
        old=[q for q in model['slabs'] if q['slab_type']=="ROOF" and abs(q["z_top"]-top)<1]
        if any(Polygon(q["points"]).intersects(grid.buffer(-100)) for q in old):
            continue
        model['slabs'][:]=[q for q in model['slabs'] if q not in old]
        outer=rect.buffer(width,join_style=2)
        model['slabs'].append(dict(podium[0],points=outline(outer),holes=[],z_bot=z-h,z_top=z,thickness_mm=h,view_id=view["id"]))
        x0,y0,x1,y1=outer.bounds
        for piece in (box(x0,y0,x1,y0+width),box(x0,y1-width,x1,y1),
                      box(x0,y0+width,x0+width,y1-width),box(x1-width,y0+width,x1,y1-width)):
            model['walls'].append(dict(category="wall",storey=podium[0]['storey'],view_id=view['id'],
                   points=outline(piece),z_bot=lower,z_top=z-h,width_mm=width,handle="shaft"))
        return dict(view=view['id'],plans=anchors,shape=rect.bounds,wall=width,top=z,base=lower,
                    rejected_other_wing=len(old))


def towers(model, arch, av, master):
    """Verify one rigid displacement against independent upper roof outlines and lower supports."""
    g=model['storey_graph']
    z,top=g["roof_z_mm"],g.get('penthouse_top_z_mm')
    if not top or not any('机房层' in v['title'] for v in av):
        return
    plans=[v for v in av if v['view_kind']=='arch_roof']
    if len(plans)!=1:
        return
    p=clip_view_entities(arch,plans[0])
    marks=[Point(x,y) for t,x,y,*_ in p["texts"] if re.fullmatch(r"\d+\.\d+",t) and abs(float(t)*1000-top)<1]
    if len(marks)<2:
        return
    targets=[]
    for point in marks:
        candidates=[Polygon(pts) for pts,l,*_ in p["closed_polys"] if len(pts)==4 and Polygon(pts).contains(point)
                    and 10e6<Polygon(pts).area<250e6]
        if len(candidates)<2:
            return
        targets.append(max(candidates,key=lambda f:f.area))
    upper=[q for q in model['slabs'] if q['slab_type']=='ROOF' and q['z_top']==top]
    if len(upper)!=len(targets):
        return
    offsets=[]
    for a,b in zip(sorted((Polygon(q["points"]) for q in upper),key=lambda f:f.area),sorted(targets,key=lambda f:f.area)):
        x,y,u,v=a.bounds
        xx,yy,uu,vv=b.bounds
        if abs(u-x-uu+xx)>300 or max(abs(y-yy),abs(v-vv))>300:
            return
        offsets.append(xx-x)
    if max(offsets)-min(offsets)>50 or abs(offsets[0])<1000:
        return
    dx=offsets[0]
    grid=list(master['master_axes_x'].values())
    if not any(abs((x-y)-dx)<10 for x in grid for y in grid):
        return
    cols=[q for q in model['columns'] if q['z_top']==top and abs(q['z_bot']-z)<250]
    beams=[q for q in model['beams'] if abs(q['z_top']-top)<100]
    lower=[Polygon(q['points']) for q in model['columns'] if abs(q['z_top']-z)<150]
    area=unary_union(targets).buffer(500)
    if not cols or not lower or not beams:
        return
    for obj in cols+beams:
        shifted=Polygon([(x+dx,y) for x,y in obj["points"]])
        if not area.covers(shifted.centroid):
            return
        if obj in cols and not any(shifted.intersection(f).area>.2*shifted.area for f in lower):
            return
    for obj in cols+beams+upper:
        obj["points"]=[(x+dx,y) for x,y in obj["points"]]
        if "holes" in obj:
            obj['holes']=[[(x+dx,y) for x,y in ring] for ring in obj["holes"]]
        for key in ("p0","p1"):
            if key in obj:
                x,y=obj[key]
                obj[key]=(x+dx,y)
    marks=Counter(round(float(t)*1000) for t,*_ in p['texts'] if re.fullmatch(r"\d+\.\d+",t)
                  and 200<=float(t)*1000-top<=1600)
    cap=marks.most_common(1)[0][0] if marks and max(marks.values())>=3 else None
    # Preserve full-height enclosure walls. Only extend outer walls indicated by repeated cap labels.
    changed=0
    for q in model['walls']:
        if cap and q['storey']=='RF' and q['z_top']==top and any(
            target.boundary.distance(Polygon(q['points']).centroid)<250 for target in targets):
            q['z_top']=cap
            changed+=1
    return dict(dx=dx,cols=len(cols),beams=len(beams),roof=len(upper),cap=cap,raised=changed)


def balcony_guards(model,arch,views):
    """Complete double lines only with a labelled balcony, a supporting slab and a connected return."""
    heights=set()
    for t,x,y,*_ in arch["texts"]:
        if "栏杆距地面完成面净高" not in t:
            continue
        run="".join(t1 for u,t1 in sorted((u,t1) for t1,u,v,*_ in arch['texts'] if x<=u<x+5200 and abs(y-v)<35))
        for match in re.finditer(r"(\d\.\d{1,3})米[（(](?:阳台|露台)",run):
            val=round(float(match[1])*1000)
            if 900<=val<=1500:
                heights.add(val)
    if len(heights)!=1:
        return []
    height=next(iter(heights))
    log=[]
    for v in views:
        if v["view_kind"]!="arch_plan":
            continue
        rails=[q for q in model["railings"] if q.get("view_id")==v['id']
               and q.get("via") in ("plan_rail_pair", "balcony_return") and q['z0']>0]
        if not rails:
            continue
        p=clip_view_entities(arch,v)
        marks=[Point(x,y) for t,x,y,*_ in p["texts"] if t in ('阳台','露台')]
        if not marks:
            continue
        raw=[r for r in p["segments"] if re.search("RAIL|栏杆",r[4],re.I) and line(r).length>=500]
        for level in sorted(set(r['storey'] for r in rails)):
            existing=[r for r in rails if r['storey']==level]
            z=existing[0]['z0']
            plates=unary_union([Polygon(q["points"],q.get("holes",[])).buffer(0) for q in model["slabs"]
                                if abs(q['z_top']-z)<200])
            if plates.is_empty:
                continue
            selected=[]
            for j,r in enumerate(raw):
                for o in raw[j+1:]:
                    if r[4]!=o[4]:
                        continue
                    a,b=line(r),line(o)
                    t=a.distance(b)
                    if not 25<=t<=120 or a.hausdorff_distance(b)>2*t+5:
                        continue
                    x,y,u,w=a.union(b).bounds
                    if abs(u-x-t)<1:
                        ends=[((x+u)/2,y+t/2),((x+u)/2,w-t/2)]
                    elif abs(w-y-t)<1:
                        ends=[(x+t/2,(y+w)/2),(u-t/2,(y+w)/2)]
                    else:
                        continue
                    length=LineString(ends)
                    if length.difference(plates.buffer(120)).length>50 or min(length.distance(m) for m in marks)>1800:
                        continue
                    if not any(length.distance(LineString([q["p0"],q["p1"]]))<100 for q in existing):
                        continue
                    selected.append((length,t))
            for length,t in selected:
                similar=[q for q in existing if length.hausdorff_distance(LineString([q['p0'],q['p1']]))<=150]
                if similar:
                    for q in similar:
                        q["height_mm"]=height
                    continue
                if any(length.intersection(LineString([q['p0'],q['p1']]).buffer(100)).length>300 for q in existing):
                    continue
                a,b=length.coords
                q=dict(existing[0],p0=a,p1=b,height_mm=height,thickness_mm=t,via="balcony_return")
                existing.append(q)
                model['railings'].append(q)
                log.append(dict(view=v["id"],level=level,ends=[a,b],height=height))
    return log



def select_foundations(views, spec):
    """Avoid superposing different buildings' foundation plans on the same axis grid."""
    plans = [v for v in views if v["view_kind"] == "struct_foundation"]
    target = set(spec.x_pair + spec.y_pair)
    def axes(v):
        return set(v["axes_x"]) | set(v["axes_y"])
    matches = [v for v in plans if target <= axes(v)]
    if len(matches) != 1:
        return views, []
    anchor = matches[0]
    grid = box(*anchor["grid_bbox_global"])
    skipped = []
    for v in plans:
        if v["title"] != anchor["title"] or axes(v) & axes(anchor) or len(axes(v)) < 4:
            continue
        other = box(*v["grid_bbox_global"])
        if grid.area and grid.intersection(other).area > .95 * max(grid.area, other.area):
            skipped.append(v["id"])
    return [v for v in views if v["id"] not in skipped], skipped


def verify_base(model, struct, views):
    """Reconcile explicit thickness and level notes with the structural grid and column bases."""
    graph = model["storey_graph"]
    old = graph["foundation_z_mm"]
    plans = [v for v in views if v["view_kind"] == "struct_foundation"]
    if len(plans) != 1:
        return
    v = plans[0]
    part = clip_view_entities(struct, v, 14000)
    bases = [q for q in model["slabs"] if q.get("storey") == "FDN"]
    cols = [c for c in model["columns"] if abs(c["z_bot"] - old) < 1]
    notes = {round(float(m[1])*1000) for t,*_ in struct["texts"]
             if (m := re.search(r"除注明外基础顶标高均为(-\d+\.\d+)m", t))}
    water = {round(float(m[1])*1000) for t,*_ in part["texts"]
             if (m := re.search(r"抗水板.*板顶标高[：:]\s*(-\d+\.\d+)m", t))}
    if len(notes) == 1 and notes == water and bases and cols:
        z = next(iter(notes))
        floors = [s for s in graph["storeys"] if s["floor_num"] < 0 and s["struct_z_mm"] == z]
        if (floors and z in v["elevations_mm"] and 0 < z-old <= 1000
                and all(c["z_top"] > z for c in cols)):
            shifted = 0
            for q in model["slabs"]:
                if q["slab_type"] in ("FOOTING", "BASESLAB") and q["z_top"] == old:
                    q.update(z_top=z, z_bot=z-q["thickness_mm"])
                    shifted += 1
            if shifted:
                for c in cols:
                    c["z_bot"] = z
                graph["foundation_z_mm"] = z
                return dict(view=v["id"], old_top=old, top=z, bases=shifted, columns=len(cols))

    labels = {(round(float(m[1])*1000), int(m[2])) for t,*_ in part["texts"]
              if (m := re.search(r"筏板底标高为(-\d+\.\d+)[。；，,]筏板厚度(\d+)mm", t))}
    if len(labels) != 1 or len(cols) < 6 or any(q["slab_type"] == "BASESLAB" for q in model["slabs"]):
        return
    bottom, depth = next(iter(labels))
    top = bottom + depth
    if not (300 <= depth <= 1500 and bottom == old and top < 0):
        return
    grid = box(*v["grid_bbox_global"])
    candidates = []
    for pts, layer, *_ in part["closed_polys"]:
        if len(pts) < 4 or re.search("图框|文字|标注|DIM|TEXT|AXIS",layer,re.I):
            continue
        poly = Polygon(pts)
        if not poly.is_valid or not .55*grid.area < poly.area < 1.3*grid.area:
            continue
        if poly.intersection(grid).area < .65*grid.area:
            continue
        on = [c for c in cols if poly.buffer(50).covers(Polygon(c["points"]).centroid)]
        if len(on) >= .8*len(cols) and all(c["z_top"] > top for c in on):
            candidates.append((poly, on, layer))
    if len(candidates) != 1:
        return
    poly, on, layer = candidates[0]
    # Subtract same-level existing pads to avoid coincident solids.
    coverage = unary_union([Polygon(q["points"]) for q in bases
                            if q["z_bot"] == bottom and q["z_top"] == top])
    shape = poly.difference(coverage)
    if shape.geom_type != "Polygon" or shape.area < .7*poly.area:
        return
    model["slabs"].append(dict(category="slab", slab_type="BASESLAB", storey="FDN", view_id=v["id"],
        points=outline(shape), holes=[list(r.coords)[:-1] for r in shape.interiors],
        z_bot=bottom, z_top=top, thickness_mm=depth))
    for c in on:
        c["z_bot"] = top
    return dict(view=v["id"], layer=layer, raft_m2=round(poly.area/1e6,2),
                added_m2=round(shape.area/1e6,2), columns=len(on), bottom=bottom, depth=depth)


def general_depth(texts):
    """Read the general specification separately from local h labels and topping layers."""
    values = set()
    for t, *_ in texts:
        match = re.search(r"(?:未注明(?:楼)?板厚(?:度)?(?:均)?为|板厚除注明外均为|未注明板均为叠合板[，,]其板厚为|除注明外板厚均为)\s*(\d{3})\s*mm", t, re.I)
        if match and 90 <= int(match[1]) <= 250:
            values.add(int(match[1]))
    return next(iter(values)) if len(values) == 1 else None



def ramp_guards(model, arch, views):
    """Confirm exterior ramp run by grade, outdoor elevation, downward arrow and drawn edges."""
    if not any("坡道" in t and "扶手" in t for t,*_ in arch["texts"]):
        return []
    heights = Counter(q["height_mm"] for q in model["railings"]
                      if q["z0"] == q["z1"] and q.get("via") in ("plan_rail_pair","projecting_facade_rail"))
    if not heights or heights.most_common(1)[0][1] < 3:
        return []
    height = heights.most_common(1)[0][0]
    log = []
    for view in views:
        if view["view_kind"] != "arch_plan" or not re.match("首层|一层", view["title"]):
            continue
        p = clip_view_entities(arch, view)
        y0 = view["grid_bbox_global"][1]
        for t,x,y,*_ in p["texts"]:
            m = re.fullmatch(r"1[:：](1[0-9]|20)", t)
            if not m or y >= y0 or not any(s == '下' and abs(a-x)<1800 and abs(b-y)<450 for s,a,b,*_ in p["texts"]):
                continue
            grades = {round(-float(s)*1000) for s,_,b,*_ in p["texts"]
                      if b < y0 and re.fullmatch(r"-0\.\d{2,3}", s) and .2 <= -float(s) <= .9}
            arrows = [(a,u) for a,b,u,w,l,*_ in p["segments"] if "DIM_SYMB" in l and abs(w-b)<2
                      and abs(b-y)<350 and min(a,u)<x<max(a,u) and abs(u-a)>500]
            if len(arrows) != 1:
                continue
            right = arrows[0][1] > arrows[0][0]
            candidates = set()
            for a,b,u,w,l,*_ in p["segments"]:
                if abs(b-w)>1 or not min(a,u)<x<max(a,u) or not 400<y-b<1400:
                    continue
                for drop in grades:
                    if abs(abs(a-u)-drop*int(m[1]))<=5:
                        candidates.add((min(a,u),max(a,u),b,l,drop))
            if len({(a,u,l,d) for a,u,b,l,d in candidates}) != 1:
                continue
            left,end,b,layer,drop = min(candidates,key=lambda r:r[2])
            if max(r[2] for r in candidates)-b > 120:
                continue
            lines = [w for a,w,u,h,l,*_ in p["segments"] if l==layer and abs(w-h)<1 and
                     abs(min(a,u)-left)<250 and abs(max(a,u)-end)<250 and 25<=w-b<=110]
            inner = [line(r) for r in p["segments"] if r[4]==layer and abs(r[1]-r[3])<1
                     and y+200<r[1]<=y0 and 900<=r[1]-b<=2200]
            sides = [h for h in {seg.bounds[1] for seg in inner}
                     if LineString([(left,h),(end,h)]).difference(unary_union(inner).buffer(3)).length<20]
            if not lines or not sides:
                continue
            inset = max(lines) if len(set(lines))==1 else sum(set(lines))/len(set(lines))
            other = min(sides) if max(sides)-min(sides)<=120 and len(sides)>1 else min(sides)-(inset-b)
            if not 900 <= other-inset <= 2000:
                continue
            for ordinate in [inset,other]:
                a,u = (left,end) if right else (end,left)
                run = LineString([(a,ordinate),(u,ordinate)])
                if any(q["storey"]=="F1" and run.intersection(LineString([q["p0"],q["p1"]]).buffer(75)).length>300
                       for q in model["railings"]):
                    continue
                model["railings"].append(dict(category="railing",storey="F1",view_id=view["id"],
                    p0=(a,ordinate),p1=(u,ordinate),z0=0.,z1=-drop,height_mm=height,
                    thickness_mm=50.,via="ramp_guard"))
                log.append(dict(view=view["id"],grade=t,drop=drop,run=run.length,down_to=u,
                                height_inferred=height))
    return log

