"""Match axes in drawing units. Reject unknown orientation/scale rather than guessing."""
from scan import *
from scipy.spatial import cKDTree
import math
def target(md):
    pairs=re.findall(r'正\s*[XY]\s*由\s*(\S+)\s*轴指向\s*(\S+?)\s*轴',md)
    spans=[float(s)*1000 for s in re.findall(r'两轴间距\s*([\d.]+)\s*米',md)]
    if '以地下室平面' in md:spans=spans[:2]
    explicit=re.search(r'坐标为\s*[(（]([\d.-]+),\s*([\d.-]+)[)）]\s*毫米',md)
    if explicit:
        spans=[]
        for first,last in pairs:
            diffs=dict((a,(b,float(c))) for a,b,c in re.findall(r'([\w/-]+)\s+至\s+([\w/-]+)\s+轴间距\s+(\d+)\s*毫米',md))
            now=first;total=0
            for _ in range(len(diffs)):
                if now not in diffs:break
                now,dx=diffs[now];total+=dx
                if now==last:break
            spans.append(total)
    if len(pairs)!=2 or len(spans)!=2 or min(spans)<=0:raise ValueError('unparsed axis specification')
    return pairs,spans,list(map(float,explicit.groups())) if explicit else None
def decode(s):
    def repl(m):
        return bytes.fromhex(m[1]).decode('gbk','replace')
    return re.sub(r'\\M\+5([A-Fa-f0-9]{4})',repl,s)
def rotate(q,n):
    x,y=q
    return [(x,y),(y,-x),(-x,-y),(-y,x)][n%4]
def oriented(r,n):
    for t,l,lt,h,v in r:
        if t=='T': yield [t,l,lt,h,[decode(v[0]),rotate(v[1],n)]]
        elif t=='O':yield [t,l,lt,h,[rotate(v[0],n),v[1]]]
        elif t in 'LPC' and re.search('axis|grid|轴',l,re.I):yield [t,l,lt,h,[rotate(a,n) for a in v]]
def locate(r,md):
    base=list(oriented(r,0))
    for n in (0,1,3,2):
        res=match(list(oriented(base,n)) if n else base,md)
        if n==0:first=res
        if res['options']:
            for opt in res['options']:
                opt['clockwise_quarters']=n
                opt['cad_origin']=rotate(opt['origin'],-n)
            return res
    return first
def match(r,md):
    labels,spans,known=target(md)
    circles=[v for t,l,lt,h,v in r if t=='O' and 90<=v[1]<=1000]
    tree=cKDTree([v[0] for v in circles]) if circles else None
    tags=defaultdict(list);titles=[]
    basement='以地下室平面' in md
    for t,l,lt,h,v in r:
        if t!='T':continue
        s=re.sub(r'\s+','',v[0]);q=v[1]
        if re.fullmatch(r'(地下室|负一层)(建筑)?平面(布置)?图' if basement else r'(首|一|1|底)层(建筑)?平面(布置)?图',s):
            titles.append((q,h,l,s))
        if s not in labels[0]+labels[1]:continue
        dist,i=tree.query(q) if tree else (1e9,0)
        if tree and dist<=circles[i][1]*1.1:q=circles[i][0]
        elif not re.search('GRID|AXIS|轴',l,re.I):continue
        tags[s].append((q,h))
    grid=[[],[]]
    for t,l,lt,h,v in r:
        if t not in 'LPC':continue
        for a,b in zip(v,v[1:]):
            for i in range(2):
                if abs(a[i]-b[i])<1 and abs(a[1-i]-b[1-i])>5000:
                    grid[i].append((a[i],min(a[1-i],b[1-i]),max(a[1-i],b[1-i]),h))
    pairs=[]
    for dim,(u,v) in enumerate(labels):
        pts=[]
        for q,h in tags[u]:
            for w,g in tags[v]:
                gap=w[dim]-q[dim]
                if abs(gap-spans[dim])<3 and abs(w[1-dim]-q[1-dim])<1000:
                    pts.append((q,h,g,gap))
        if not pts:
            def nearby(q):
                return [(x,h) for x,lo,hi,h in grid[dim] if abs(x-q[dim])<650 and lo-7500<q[1-dim]<hi+7500]
            for q,h in tags[u]:
                for w,g in tags[v]:
                    if abs(w[1-dim]-q[1-dim])>1000:continue
                    matches={(a,b):(ha,hb) for a,ha in nearby(q) for b,hb in nearby(w) if abs(b-a-spans[dim])<3}
                    if len(matches)==1:
                        (a,b),(ha,hb)=next(iter(matches.items()))
                        adj=list(q);adj[dim]=a
                        pts.append((adj,h+'@'+ha,g+'@'+hb,b-a))
        pairs.append(pts)
    options={}
    for xp,xh,xg,dx in pairs[0]:
        for yp,yh,yg,dy in pairs[1]:
            x,y=xp[0],yp[1]
            if known and math.dist([x,y],known)>3:continue
            if abs(xp[1]-y)>160000 or abs(yp[0]-x)>160000:continue
            # Opposing axis bubbles bound each view. Avoid borrowing bubbles of the next view.
            def ends(i,a,b):
                vals=[p[0][1-i] for p in pairs[i] if abs(p[0][i]-a)<3 and abs(p[0][1-i]-b)<160000]
                vals.extend(v[1-i] for v,_ in tags[labels[i][0]] if abs(v[i]-a)<20 and abs(v[1-i]-b)<160000)
                lo=max((v for v in vals if v<b-300),default=None)
                hi=min((v for v in vals if v>b+spans[1-i]-300),default=None)
                return lo,hi
            x0,x1=ends(1,y,x);y0,y1=ends(0,x,y)
            if None in (x0,y0,x1,y1):continue
            if min(abs(xp[1]-z) for z in (y0,y1))>30 or min(abs(yp[0]-z) for z in (x0,x1))>30:continue
            w=x1-x0;height=y1-y0
            if min(w,height)<5000 or x-x0>max(25000,w*.48) or y-y0>max(25000,height*.48):continue
            for (tx,ty),th,tl,title in titles:
                if not (x0-10000<tx<x1+max(35000,w*.4) and y0-20000<ty<y0+max(12000,.33*height)):continue
                score=abs(tx-(x0+x1)/2)/w+abs(ty-y0)/height+(.3 if re.search('TK|FR-LINE|TAB|图框',tl,re.I) else 0)
                key=round(x/50),round(y/50)
                if key not in options or score<options[key]['rank']:
                    options[key]=dict(origin=[x,y],bbox=[x0,y0,x1,y1],axis_labels=labels,spans=[dx,dy],span_error=[round(dx-spans[0],4),round(dy-spans[1],4)],title=title,title_handle=th,axis_handles=[xh,xg,yh,yg],rank=round(score,4))
    ordered=sorted(options.values(),key=lambda a:a['rank'])
    status='located' if ordered else 'review'
    if len(ordered)>1 and ordered[1]['rank']-ordered[0]['rank']<.12:status='ambiguous'
    return dict(status=status,expected=[labels,spans],paired_labels=list(map(len,pairs)),titles=len(titles),options=ordered)
def run(p):
    d=read(p);md=(ROOT/d['file']).parents[1].joinpath('instruction.md').read_text('utf-8-sig')
    r=cache(p)['records']
    try:q=locate(r,md)
    except ValueError as e:q={'status':'review','error':str(e),'options':[]}
    save(p.parent/'view.json',q)
    print(p.parts[-3],p.parent.name,q['status'],q.get('paired_labels'),q.get('titles'),[(list(map(round,i['origin'])),list(map(round,i['bbox'])),i['rank']) for i in q['options'][:3]],flush=True)
if __name__=='__main__':
    for p in sorted(OUT.glob('*/*/architecture.json'),reverse=True):run(p)

