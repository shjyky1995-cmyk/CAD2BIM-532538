"""Read-only contest intake. No IFC inputs. Geometry in original world coordinates (mm)."""
import json, re, gzip, argparse, hashlib, math
from collections import Counter,defaultdict
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import ezdxf
from ezdxf.math import Matrix44
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'CAD2BIM_Start/local/explore'
def save(p,data):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(data,ensure_ascii=True,indent=2,allow_nan=False),encoding='utf8')
def read(p):return json.loads(p.read_text(encoding="utf-8-sig"))
def unit_policy(code,md):
    if code==4:return 'mm_header'
    if code==0 and '单位为毫米' in md:return 'mm_instruction'
    raise ValueError(f'Unresolved/conflicting unit {code}')
def proxies(raw):
    cls=re.findall(rb'(?m)^CLASS\r?\n *1\r?\n([^\r\n]+)',raw)
    names=[x.decode('utf8','replace') for x in cls]
    items=[]
    for m in re.finditer(rb'(?m)^ACAD_PROXY_ENTITY\r?$',raw):
        b=raw[m.end():m.end()+1024].split(b'\n  0\n')[0]
        def field(k):
            a=re.search(rb'(?m)^ *'+str(k).encode()+rb'\r?\n([^\r\n]+)',b)
            return a[1].decode('utf8','replace') if a else ''
        idx=int(field(91) or 0)-500
        items.append(dict(handle=field(5),layer=field(8),class_id=idx+500,entity=names[idx] if 0<=idx<len(names) else '?'))
    return dict(tch_classes=[c for c in names if c.upper().startswith('TCH_')],tch_marker=bool(re.search(rb'(?i)\bTCH_',raw)),proxy_entities=items,proxy_objects=len(re.findall(rb'(?m)^ACAD_PROXY_OBJECT\r?$',raw)))
def process(f):
    group='sample' if 'sample' in f.parts[-4] else 'preliminary'
    d=OUT/group/f.parts[-3];d.mkdir(parents=True,exist_ok=True)
    path=d/f.stem
    md=(f.parents[1]/'instruction.md').read_text('utf-8-sig')
    raw=f.read_bytes();result=proxies(raw);result.update(sha256=hashlib.sha256(raw).hexdigest(),file=str(f.relative_to(ROOT)))
    del raw
    doc=ezdxf.readfile(f);unit=int(doc.header.get('$INSUNITS',0))
    result.update(header=unit,unit=unit_policy(unit,md),version=doc.dxfversion)
    layers={x.dxf.name.upper():x.dxf.linetype for x in doc.layers}
    types=Counter();blocks=Counter();lt=Counter();bylayer=defaultdict(Counter);issues=Counter();depth=Counter()
    records=[];transforms=Counter();inserts=[];insert_meta=[];proxy_preview={}
    for e in doc.entitydb.values():
        if e is not None and e.is_alive and e.dxftype()=='ACAD_PROXY_ENTITY':
            try:proxy_preview[e.dxf.handle]=dict(Counter(x.dxftype() for x in e.virtual_entities()))
            except Exception as err:proxy_preview[e.dxf.handle]=str(err)
    def walk(entities,m,parent,pl,trail,stack,bb=None):
        def upd(pt):
            if bb is not None:
                if pt[0]<bb[0]:bb[0]=pt[0]
                if pt[1]<bb[1]:bb[1]=pt[1]
                if pt[0]>bb[2]:bb[2]=pt[0]
                if pt[1]>bb[3]:bb[3]=pt[1]
        for e in entities:
            t=e.dxftype();a=e.dxf
            layer=parent if a.layer=='0' else a.layer
            line=a.linetype.upper()
            if line=='BYLAYER':line=layers.get(layer.upper(),'CONTINUOUS').upper()
            if line=='BYBLOCK':line=pl
            h=trail+(a.handle or '?')
            types[t]+=1;bylayer[layer][t]+=1;lt[line]+=1;depth[len(stack)]+=1
            def point(p):
                v=m.transform(p)
                pt=[round(v.x,5),round(v.y,5)]
                upd(pt)
                return pt
            if t=='INSERT':
                name=a.name;blocks[name]+=1
                b=e.block()
                if b is None or b.block.is_xref:issues['external_or_missing:'+name]+=1;continue
                if name in stack or len(stack)>=24:issues['cycle_or_depth']+=1;continue
                if a.rotation:transforms['rotation']+=1
                if a.xscale*a.yscale<0:transforms['mirrored']+=1
                if abs(a.xscale)!=abs(a.yscale):transforms['nonuniform']+=1
                for j,ins in enumerate(e.multi_insert() if e.mcount>1 else [e]):
                    key=h+(':'+str(j) if e.mcount>1 else '')
                    ipt=point(ins.dxf.insert)
                    inserts.append([key,name,layer,ipt])
                    cm=ins.matrix44()@m
                    cbb=[1e18,1e18,-1e18,-1e18]
                    attribs={att.dxf.tag:att.plain_text().strip() for att in ins.attribs if att.plain_text().strip()}
                    walk(ins.attribs,m,layer,line,key+'/',stack+(name,),cbb)
                    walk(b,cm,layer,line,key+'/',stack+(name,),cbb)
                    if bb is not None and cbb[0]<=cbb[2]:
                        upd([cbb[0],cbb[1]]);upd([cbb[2],cbb[3]])
                    vx=cm.transform_direction((1,0,0));vy=cm.transform_direction((0,1,0))
                    wsx=math.hypot(vx.x,vx.y);wsy=math.hypot(vy.x,vy.y)
                    if vx.x*vy.y-vx.y*vy.x<0:wsy=-wsy
                    wrot=math.degrees(math.atan2(vx.y,vx.x))%360.0
                    insert_meta.append(dict(handle=key,name=name,layer=layer,insert=ipt,xscale=round(wsx,5),yscale=round(wsy,5),rotation=round(wrot,4),bbox=[round(v,3) for v in cbb] if cbb[0]<=cbb[2] else [ipt[0],ipt[1],ipt[0],ipt[1]],attribs=attribs))
                continue
            def add(kind,data):records.append([kind,layer,line,h,data])
            if t=='LINE':add('L',[point(a.start),point(a.end)])
            elif t in ('LWPOLYLINE','POLYLINE'):
                if t=='POLYLINE' and not e.is_2d_polyline:issues['3d_polyline']+=1;continue
                pts=[point(p) for p in (e.vertices_in_wcs() if t=='LWPOLYLINE' else e.points_in_wcs())]
                if e.has_arc:
                    issues['polyline_with_arc']+=1
                    for j,sub in enumerate(e.virtual_entities()):
                        st=sub.dxftype()
                        if st=='LINE':records.append(['L',layer,line,h+'#'+str(j),[point(sub.dxf.start),point(sub.dxf.end)]])
                        elif st=='ARC':
                            c_pt=point(sub.ocs().to_wcs(sub.dxf.center))
                            rad=round(m.transform_direction((sub.dxf.radius,0,0)).magnitude,4)
                            sa=math.radians(float(sub.dxf.start_angle));ea=math.radians(float(sub.dxf.end_angle))
                            ps=point(sub.ocs().to_wcs((sub.dxf.center.x+sub.dxf.radius*math.cos(sa),sub.dxf.center.y+sub.dxf.radius*math.sin(sa),sub.dxf.center.z)))
                            pe=point(sub.ocs().to_wcs((sub.dxf.center.x+sub.dxf.radius*math.cos(ea),sub.dxf.center.y+sub.dxf.radius*math.sin(ea),sub.dxf.center.z)))
                            records.append(['A',layer,line,h+'#'+str(j),[c_pt,rad,round(math.degrees(math.atan2(ps[1]-c_pt[1],ps[0]-c_pt[0]))%360.0,2),round(math.degrees(math.atan2(pe[1]-c_pt[1],pe[0]-c_pt[0]))%360.0,2)]])
                else:add('C' if e.is_closed else 'P',pts)
            elif t=='ARC':
                c_pt=point(e.ocs().to_wcs(a.center))
                rad=round(m.transform_direction((a.radius,0,0)).magnitude,4)
                sa=math.radians(float(a.start_angle));ea=math.radians(float(a.end_angle))
                ps=point(e.ocs().to_wcs((a.center.x+a.radius*math.cos(sa),a.center.y+a.radius*math.sin(sa),a.center.z)))
                pe=point(e.ocs().to_wcs((a.center.x+a.radius*math.cos(ea),a.center.y+a.radius*math.sin(ea),a.center.z)))
                add('A',[c_pt,rad,round(math.degrees(math.atan2(ps[1]-c_pt[1],ps[0]-c_pt[0]))%360.0,2),round(math.degrees(math.atan2(pe[1]-c_pt[1],pe[0]-c_pt[0]))%360.0,2)])
            elif t in ('TEXT','MTEXT','ATTRIB'):
                s=e.plain_text().strip()
                if s:
                    p=a.insert if t=='MTEXT' or not (a.halign or a.valign) or not a.hasattr('align_point') else a.align_point
                    th=round(float(getattr(a,'char_height' if t=='MTEXT' else 'height',200.0) or 200.0)*m.transform_direction((0,1,0)).magnitude,2)
                    trot_l=float(getattr(a,'rotation',0.0) or 0.0)
                    dv=m.transform_direction((math.cos(math.radians(trot_l)),math.sin(math.radians(trot_l)),0))
                    trot=round(math.degrees(math.atan2(dv.y,dv.x))%360.0,2)
                    add('T',[s,point(p if t=='MTEXT' else e.ocs().to_wcs(p)),th,trot])
            elif t=='CIRCLE':
                add('O',[point(e.ocs().to_wcs(a.center)),round(m.transform_direction((a.radius,0,0)).magnitude,4)])
            elif t=='DIMENSION':
                try:meas=round(float(e.get_measurement()),3)
                except Exception:meas=None
                add('D',[meas,getattr(a,'text',''),point(a.defpoint2) if a.hasattr('defpoint2') else None,point(a.defpoint3) if a.hasattr('defpoint3') else None,point(a.text_midpoint) if a.hasattr('text_midpoint') else None])
            elif t=='HATCH':
                loops=[]
                try:
                    ocs=e.ocs();elev=float(getattr(a,'elevation',(0,0,0))[2]) if a.hasattr('elevation') else 0.0
                    for bp in e.paths:
                        lp=[]
                        if type(bp).__name__=='PolylinePath':
                            lp=[point(ocs.to_wcs((vx,vy,elev))) for vx,vy,_ in bp.vertices]
                        else:
                            for ed in getattr(bp,'edges',()):
                                if type(ed).__name__=='LineEdge':
                                    if not lp:lp.append(point(ocs.to_wcs((ed.start[0],ed.start[1],elev))))
                                    lp.append(point(ocs.to_wcs((ed.end[0],ed.end[1],elev))))
                        if len(lp)>=3:loops.append(lp)
                except Exception:issues['bad_hatch']+=1
                if loops:add('H',[getattr(a,'pattern_name',''),bool(getattr(a,'solid_fill',0)),loops])
            elif t in ('SOLID','3DFACE'):
                try:
                    vs=[a.vtx0,a.vtx1,a.vtx3,a.vtx2] if t=='SOLID' and a.hasattr('vtx3') else [a.vtx0,a.vtx1,a.vtx2]+([a.vtx3] if a.hasattr('vtx3') else [])
                    ocs=e.ocs() if t=='SOLID' else None
                    add('S',[point(ocs.to_wcs(v) if ocs else v) for v in vs])
                except Exception:issues['bad_solid']+=1
            elif t in ('LEADER','MLEADER'):
                try:
                    if t=='LEADER':
                        pts=[point(v) for v in e.vertices]
                        if len(pts)>=2:add('E',[pts,''])
                    else:
                        ctx=getattr(e,'context',None)
                        mtxt=getattr(ctx.mtext,'default_content','') if ctx and getattr(ctx,'mtext',None) else ''
                        for ld in getattr(ctx,'leaders',()) or ():
                            for ln in getattr(ld,'lines',()) or ():
                                pts=[point(v) for v in getattr(ln,'vertices',()) or ()]
                                if len(pts)>=2:add('E',[pts,mtxt])
                except Exception:issues['bad_leader']+=1
            elif t=='ACAD_PROXY_ENTITY':issues['proxy_in_model']+=1
            elif t.upper().startswith('TCH_'):issues['custom_in_model:'+t]+=1
    walk(doc.modelspace(),Matrix44(),'0','CONTINUOUS','',())
    result.update(top=len(doc.modelspace()),expanded=types,layer_types=bylayer,blocks=blocks,linetypes=lt,depth=depth,transforms=transforms,issues=issues,proxy_preview=proxy_preview,records=len(records),insert_meta_count=len(insert_meta))
    with gzip.open(path.with_suffix('.json.gz'),'wt',encoding='utf8',compresslevel=2) as o:
        json.dump(dict(records=records,inserts=inserts,insert_meta=insert_meta),o,ensure_ascii=True,separators=(',',':'))
    save(path.with_suffix('.json'),result)
    return (group,f.parts[-3],f.stem,unit,len(records),len(result['tch_classes']),[a['entity'] for a in result['proxy_entities']],dict(issues.most_common(4)))
def cache(p):
    with gzip.open(p.with_suffix('.json.gz'),'rt',encoding='utf8') as o:return json.load(o)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--jobs',type=int,default=3);ap.add_argument('--only',default='.')
    args=ap.parse_args()
    files=[f for f in sorted(ROOT.glob('AI4E-*-cad2bim/*/input/*.dxf'),reverse=True) if re.search(args.only,f.as_posix())]
    with ProcessPoolExecutor(args.jobs) as ex:
        for info in ex.map(process,files):print(info,flush=True)


