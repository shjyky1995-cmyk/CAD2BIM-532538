"""Produce evidence-linked planar candidates. Preview prisms are explicitly not floor heights."""
from evidence import *
import numpy as np
from shapely.ops import polygonize,unary_union
from shapely.geometry import Polygon
from ifcopenshell.api import project,root,unit,context,geometry,aggregate,spatial
def columns(lines):
    edges=defaultdict(list)
    for a,h,lt in lines:
        x,y,X,Y=map(lambda v:round(v,1),a)
        if math.dist((x,y),(X,Y))<2:continue
        edges[tuple(sorted(((x,y),(X,Y))))].append(h)
    shapes=[]
    for poly in polygonize([LineString(p) for p in edges]):
        rect=poly.minimum_rotated_rectangle
        if not isinstance(rect,Polygon) or poly.area<.993*rect.area:continue
        v=list(rect.exterior.coords)
        a,b=sorted([math.dist(v[0],v[1]),math.dist(v[1],v[2])])
        if a<140 or b>2300 or b/a>4.5:continue
        pts=list(poly.exterior.coords)
        handles=[h for u,w in zip(pts,pts[1:]) for h in edges[tuple(sorted((u,w)))]]
        shapes.append((poly,handles,round(a,1)))
    return shapes
def wallpairs(lines):
    groups=defaultdict(list)
    for (x,y,X,Y),h,lt in lines:
        if math.hypot(X-x,Y-y)<80:continue
        theta=round(math.degrees(math.atan2(Y-y,X-x)),2)%180
        t=math.radians(theta);c,s=math.cos(t),math.sin(t)
        u,v=sorted((x*c+y*s,X*c+Y*s))
        groups[theta].append((((y+Y)*c-(x+X)*s)/2,u,v,h))
    weights=Counter();hyp=[]
    for theta,rows in groups.items():
        rows.sort();t=math.radians(theta);c,s=math.cos(t),math.sin(t)
        for i,(a,x,X,h) in enumerate(rows):
            for j in range(i+1,len(rows)):
                b,y,Y,g=rows[j];w=b-a
                if w>601:break
                lo=max(x,y);hi=min(X,Y);length=hi-lo
                if w<59 or length<80 or abs(w-round(w))>0.6:continue
                k=round(w)
                weights[k]+=min(length,4000)
                hyp.append((k,theta,lo,hi,a,b,h,g,c,s))
    dominant=[k for k,v in weights.most_common(8) if v>=max(200,weights.most_common(1)[0][1]*.025) and k%5==0][:4]
    used=defaultdict(list);out=[]
    for k,theta,lo,hi,a,b,h,g,c,s in sorted(hyp,key=lambda q:-(weights[q[0]]*(q[3]-q[2]))):
        if k not in dominant:continue
        if any(min(hi,end)-max(lo,start)>1 for key in [h,g] for start,end in used[key]):continue
        for key in [h,g]:used[key].append((lo,hi))
        poly=Polygon([(u*c-v*s,u*s+v*c) for u,v in [(lo,a),(hi,a),(hi,b),(lo,b)]])
        out.append((poly,[h,g],k))
    return out,dominant
def generate(d):
    q=read(d/'semantics.json');lines=read(d/'lines.json')
    items=[];stats={};seen=set()
    for e in q['layers']:
        name=e['name'];kind=e['role']
        if kind=='column':polys=columns(lines[name]);ws=[]
        elif kind=='wall':polys,ws=wallpairs(lines[name])
        else:continue
        stats[name]={'count':len(polys),'widths':ws}
        for poly,handles,width in polys:
            key=(kind,poly.normalize().wkb)
            if key in seen:continue
            seen.add(key)
            items.append(dict(kind=kind,layer=name,source=handles,width=width,points=[[round(x,4),round(y,4)] for x,y in list(poly.exterior.coords)[:-1]],via='rule'))
    return dict(unit='mm',scope='plan candidates only, no validated z or openings',view=q['view'],layers=stats,items=items)
def export(data,out):
    f=project.create_file(version='IFC4')
    def new(c,name):return root.create_entity(f,ifc_class='Ifc'+c,name=name)
    pr=new('Project','SECTION TEST ONLY - synthetic 0 to 2500 mm')
    unit.assign_unit(f,units=[unit.add_si_unit(f,unit_type='LENGTHUNIT',prefix='MILLI')])
    ctx=context.add_context(f,context_type='Model')
    body=context.add_context(f,context_type='Model',context_identifier='Body',target_view='MODEL_VIEW',parent=ctx)
    parent=pr
    for typ in ('Site','Building','BuildingStorey'):
        obj=new(typ,typ);aggregate.assign_object(f,products=[obj],relating_object=parent)
        geometry.edit_object_placement(f,product=obj);parent=obj
    for i,item in enumerate(data['items']):
        poly=Polygon(item['points'])
        if not poly.is_valid or poly.area<1:raise ValueError('bad polygon')
        v=list(poly.minimum_rotated_rectangle.exterior.coords)
        u=np.subtract(v[1],v[0]);length=np.linalg.norm(u);c,s=u/length
        w=math.dist(v[1],v[2])
        if abs(poly.area-length*w)>poly.area*.01:raise ValueError('non-rectangle')
        obj=new(item['kind'].title(),f"QA-{i:04d}-{item['kind']}")
        obj.Tag=item['source'][0][:250]
        spatial.assign_container(f,products=[obj],relating_structure=parent)
        rep=geometry.add_wall_representation(f,context=body,length=length/1000,thickness=w/1000,height=2.5)
        geometry.assign_representation(f,product=obj,representation=rep)
        mat=np.eye(4);mat[:2,:2]=[[c,-s],[s,c]]
        mat[:2,3]=np.array(poly.minimum_rotated_rectangle.centroid.coords[0])-mat[:2,:2]@np.array([length/2,w/2])
        geometry.edit_object_placement(f,product=obj,matrix=mat,is_si=False)
    f.write(str(out))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--ifc',action='store_true')
    args=ap.parse_args()
    for p in sorted(OUT.glob('*/*/semantics.json'),reverse=True):
        d=p.parent
        if read(d/'view.json')['status']!='located':continue
        a=generate(d);stem='preview'
        save(d/(stem+'.json'),a)
        print(p.parts[-3],d.name,Counter(x['kind'] for x in a['items']),[(k,v['widths']) for k,v in a['layers'].items() if v['widths']],flush=True)
        if args.ifc and p.parts[-3]=='sample' and a['items']:export(a,d/(stem+'.ifc'))

