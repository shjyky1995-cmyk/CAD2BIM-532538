"""公开样题试验。仅支持成组正交轴网、矩形柱块、带 Hs 的结构层高表及基顶起算的柱平面。"""
import argparse, io, json, re, zipfile
from pathlib import Path
import ezdxf
import numpy as np
import ifcopenshell.api as api
from ifcopenshell.api import project, root, unit, context, geometry, aggregate, spatial

def targets(md):
    x, y = re.search(r"平面\s*(\S+)\s*轴与\s*(\S+)\s*轴的交点", md).groups()
    directions = re.findall(r"正\s*[XY]\s*由\s*(\S+)\s*轴指向\s*(\S+)\s*轴",md)
    if len(directions)!=2 or [p[0] for p in directions]!=[x,y]:
        raise ValueError("当前原型不能解析此坐标约定")
    return directions

def grid(children, axes):
    labels = {}
    for e in children:
        if e.dxftype()=='INSERT' and re.search('GRID|AXIS|轴',e.dxf.layer+' '+e.dxf.name,re.I):
            for a in e.attribs:
                labels.setdefault(a.dxf.text.strip(),[]).append(tuple(e.dxf.insert)[:2])
    coords=[]
    for dim, pair in enumerate(axes):
        for name in pair:
            points = np.array(labels.get(name,[]))
            if len(points)<2 or np.ptp(points[:,dim])>1 or np.ptp(points[:,1-dim])<1000:
                return None
            coords.append(float(np.mean(points[:,dim])))
    x,x1,y,y1=coords
    if x1>x and y1>y:
        return np.array([x,y]),np.array([x1,y1])

def levels(children):
    t=[(e.dxf.text.strip(),e.dxf.insert.x,e.dxf.insert.y) for e in children if e.dxftype()=='TEXT']
    heads=[x for s,x,y in t if '标高Hs' in s]
    if not heads:return {}
    nums=[(float(s),x,y) for s,x,y in t if re.fullmatch(r'-?\d+\.\d+',s) and abs(x-heads[0])<600]
    result={}
    for label,x,y in t:
        if (label=='基顶' or label.isdigit()) and x<heads[0]:
            hits=[v for v,u,w in nums if abs(y-w)<100]
            if len(hits)==1: result[label]=round(hits[0]*1000)
    return result

def rectangles(children):
    boxes=[]
    for e in children:
        if e.dxftype()!='LWPOLYLINE' or not e.closed or e.has_arc or not re.search(r'COLU|COLS|柱轮廓|砼柱',e.dxf.layer,re.I):continue
        p=np.array(e.get_points("xy"))
        if len(p)!=4:continue
        a,b=p.min(0),p.max(0)
        if (b-a).min()<100 or (b-a).max()>2500:continue
        corners={tuple(np.round(v,3)) for v in p}
        if corners=={(round(x,3),round(y,3)) for x in (a[0],b[0]) for y in (a[1],b[1])}:
            boxes.append(np.array([a,b]))
    return boxes

def infer(m,md):
    axes=targets(md)
    titles=[]
    for e in m.query("TEXT MTEXT"):
        match=re.search(r'基顶\s*[~～至]\s*([二三四五六七八九\d]+)层板面墙柱结构平面图',e.dxf.text)
        if match:
            floor=match[1].translate(str.maketrans('二三四五六七八九','23456789'))
            titles.append((floor,np.array(tuple(e.dxf.insert)[:2]),e.dxf.handle))
    grids=[]; groups=[]; tables=[]
    for ins in m.query("INSERT"):
        b=ins.block()
        if b is None:continue
        if not any((e.dxftype()=='INSERT' and e.attribs) or
                   (e.dxftype()=='TEXT' and '标高Hs' in e.dxf.text) or
                   (e.dxftype()=='LWPOLYLINE' and re.search('COLU|COLS|柱轮廓|砼柱',e.dxf.layer,re.I)) for e in b):continue
        children=[e for e in ins.virtual_entities() if e.dxftype() in ('INSERT','TEXT','LWPOLYLINE')]
        g=grid(children,axes); rects=rectangles(children); lev=levels(children)
        if g:grids.append((*g,ins.dxf.handle))
        if rects:groups.append((rects,ins.dxf.handle))
        if lev:tables.append((lev,ins.dxf.handle))
    options=[]
    for floor,pos,tid in titles:
        pairs={(t['基顶'],t[floor]) for t,h in tables if '基顶' in t and floor in t}
        if len(pairs)!=1:continue
        bottom,top=pairs.pop()
        if bottom>=top:continue
        for a,b,gid in grids:
            span=b-a
            if not (-span[0]<=pos[0]-a[0]<=2*span[0] and -span[1]<pos[1]-a[1]<0):continue
            for boxes,bid in groups:
                centers=np.array([p.mean(0) for p in boxes])
                if not np.all((centers>=a-1500)&(centers<=b+1500)):continue
                if not np.all(np.ptp(centers,axis=0)>0.5*span):continue
                dist=float(np.linalg.norm((pos-a)/span))
                out=[[round(float(x),3),round(float(y),3),bottom,round(float(u),3),round(float(v),3),top] for (x,y),(u,v) in (rect-a for rect in boxes)]
                options.append((dist,dict(origin_mm=a.tolist(),span_mm=span.tolist(),axes=axes,
                    title_handle=tid,grid_handle=gid,columns_handle=bid,level_tables=[h for t,h in tables if t.get('基顶')==bottom and t.get(floor)==top],boxes_mm=out)))
    if not options:raise ValueError('未找到同时满足图名、轴网、层高表和柱轮廓的组合，停止导出。')
    options.sort(key=lambda t:t[0])
    if len(options)>1 and abs(options[0][0]-options[1][0])<0.01 and options[0][1]['boxes_mm']!=options[1][1]['boxes_mm']:
        raise ValueError("柱定位有歧义")
    return options[0][1]

def export(boxes,path):
    f=project.create_file(version='IFC4')
    def new(c,n):return root.create_entity(f,ifc_class='Ifc'+c,name=n)
    pr=new('Project','CAD2BIM - public sample study')
    unit.assign_unit(f,units=[unit.add_si_unit(f,unit_type='LENGTHUNIT',prefix='MILLI')])
    ctx=context.add_context(f,context_type='Model')
    body=context.add_context(f,context_type='Model',context_identifier='Body',target_view='MODEL_VIEW',parent=ctx)
    parent=pr
    for typ in ['Site','Building','BuildingStorey']:
        obj=new(typ,typ)
        aggregate.assign_object(f,products=[obj],relating_object=parent)
        geometry.edit_object_placement(f,product=obj)
        parent=obj
    parent.Elevation=0.
    for k,(x,y,z,u,v,w) in enumerate(boxes,1):
        col=new('Column',f'C{k:03d}')
        spatial.assign_container(f,products=[col],relating_structure=parent)
        rep=geometry.add_wall_representation(f,context=body,length=(u-x)/1000,thickness=(v-y)/1000,height=(w-z)/1000)
        geometry.assign_representation(f,product=col,representation=rep)
        mat=np.eye(4);mat[:3,3]=[x,y,z]
        geometry.edit_object_placement(f,product=col,matrix=mat,is_si=False)
    f.write(str(path))

def run(source,key,out):
    with zipfile.ZipFile(source) as z:
        md=z.read(f'{key}/instruction.md').decode('utf-8-sig')
        raw=z.read(f'{key}/input/structure.dxf').decode('utf-8-sig')
    doc=ezdxf.read(io.StringIO(raw))
    data=infer(doc.modelspace(),md)
    out.mkdir(parents=True,exist_ok=True)
    export(data['boxes_mm'],out/'columns_only.ifc')
    (out/'evidence.json').write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding='utf8')
    print('柱段数',len(data['boxes_mm']),'轴网跨度 mm',data['span_mm'],'柱底/顶 mm',data['boxes_mm'][0][2::3])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path);p.add_argument('key');p.add_argument('out',type=Path)
    a=p.parse_args();run(a.source,a.key,a.out)
