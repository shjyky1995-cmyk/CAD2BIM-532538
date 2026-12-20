"""Clip linear evidence to the selected view. Classify roles independently from geometry."""
from locate import *
from shapely.geometry import LineString,box
def role(name):
    s=decode(name).upper().split('$')[-1]
    if re.search(r'标注|文字|填充|图案|面层|立面|剖面|DIM|REIN|HATCH|PATT|NOTE|TEXT|PRHT|STONE|CURT|PARAPET|HOLE|FINISH|MOVE|涂实|轴标|DETAIL|DIMS|构造柱标',s):return 'exclude'
    if re.search(r'墙柱|柱墙',s):return 'review'
    if re.search(r'COLU|COLS|柱|COL\b',s):return 'column'
    if re.search(r'WALL|墙',s):return 'wall'
    if re.search('GRID|AXIS|轴线',s):return 'axis'
    return 'unknown'
def prepare(p):
    view=read(p.parent/'view.json')
    if view['status']!='located':return
    opt=view['options'][0];n=opt['clockwise_quarters'];ox,oy=opt['origin']
    x0,y0,x1,y1=opt['bbox'];roi=box(x0,y0,x1,y1)
    groups=defaultdict(list);hints=defaultdict(Counter);dots=Counter()
    z=defaultdict(list);records=cache(p)['records']
    for t,l,lt,h,v in records:
        l=decode(l)
        if t=='T':
            s=decode(v[0])
            if re.fullmatch(r'\+?[2-7]\.\d{3}',s):z[str(round(float(s)*1000))].append(h)
            continue
        if t not in 'LCP' or len(v)<2:continue
        coords=[rotate(a,n) for a in v]
        if t=='C':coords.append(coords[0])
        for j,(a,b) in enumerate(zip(coords,coords[1:])):
            if max(a[0],b[0])<x0 or min(a[0],b[0])>x1 or max(a[1],b[1])<y0 or min(a[1],b[1])>y1:continue
            if not all(x0<=x<=x1 and y0<=y<=y1 for x,y in (a,b)):
                clip=roi.intersection(LineString([a,b]))
                if clip.is_empty or clip.geom_type!='LineString':continue
                a,b=clip.coords
            if math.dist(a,b)<1:continue
            q=[round(a[0]-ox,3),round(a[1]-oy,3),round(b[0]-ox,3),round(b[1]-oy,3)]
            groups[l].append([q,h+':'+str(j),lt])
            hints[l][t]+=1
            if min(abs(a[0]-b[0]),abs(a[1]-b[1]))<=1:dots[l]+=1
    packet=[]
    for i,(l,lines) in enumerate(sorted(groups.items(),key=lambda kv:-len(kv[1]))):
        packet.append(dict(id='L'+str(i),name=l,role=role(l),segments=len(lines),orthogonal=dots[l],types=hints[l],linetypes=dict(Counter(s[2] for s in lines)),examples=[v[1] for v in lines[:2]]))
    d=p.parent
    save(d/'lines.json',groups)
    heights=[dict(value_mm=int(k),count=len(v),handles=v[:4]) for k,v in sorted(z.items(),key=lambda a:-len(a[1]))[:8]]
    save(d/'semantics.json',dict(view=opt,layers=packet,elevation_hypotheses=heights,warning='Numbers are text frequencies, not established heights.'))
    print(p.parts[-3][0]+d.name,[(v['name'],v['segments']) for v in packet if v['role'] in ['wall','column','review']][:13],[(i['value_mm'],i['count']) for i in heights[:3]],flush=True)
if __name__=='__main__':
    for p in sorted(OUT.glob('*/*/architecture.json'),reverse=True):prepare(p)

