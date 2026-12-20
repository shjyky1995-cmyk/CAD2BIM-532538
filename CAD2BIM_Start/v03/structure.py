"""Structure decides column sections. Architecture supplies grid names and independent checks."""
from views import *
from scipy.spatial import cKDTree
from shapely.geometry import Polygon
import math,numpy as np
def tags(records):
    c=[v for t,l,lt,h,v in records if t=='O' and 90<v[1]<1000]
    kd=cKDTree([v[0] for v in c]) if c else None
    for t,l,lt,h,v in records:
        if t!='T' or not re.fullmatch('[0-9A-Z]{1,3}',v[0]) or not re.search('AXIS|GRID|轴',l,re.I):continue
        p=v[1]
        if kd:
            dist,i=kd.query(p)
            if dist<=1.1*c[i][1]:p=c[i][0]
        yield v[0],p[0],p[1],h
def arch_axes(r,v):
    x,y=v['origin'];a,b,c,d=v['bbox'];ax=[{},{}]
    for s,u,w,h in tags(r):
        if s.isdigit() and min(abs(w-b),abs(w-d))<1100 and a<u<c:ax[0][s]=u-x
        if s.isalpha() and min(abs(u-a),abs(u-c))<1100 and b<w<d:ax[1][s]=w-y
    for i,(a,b) in enumerate(v['axis_labels']):
        ax[i][a]=0;ax[i][b]=v['spans'][i]
    return ax
def titles(r):
    texts=[(decode(v[0]),*v[1],h) for t,l,lt,h,v in r if t=='T' and len(decode(v[0]))<=35 and not re.search('图框|TK|目录|FR-LINE',l,re.I)]
    for s,x,y,h in texts:
        m=re.search(r'标高范围[：:]?(-?\d+\.\d+)[~～](-?\d+\.\d+)',s)
        if m and float(m[1])<=0<float(m[2]):yield 5,s,x,y,h
        elif re.match('^(基础顶|基顶|基础~).*柱.*平面图$',s):yield 4,s,x,y,h
        elif s.endswith('结构平面图') and len(s)<20:
            at=[(x-u,p,g) for p,u,v,g in texts if abs(y-v)<30 and 0<x-u<13000 and re.fullmatch(r'-?\d+\.\d+m',p)]
            if at:
                _,prefix,ph=min(at);s=prefix+s;h=ph+'+'+h
            m=re.search(r'(-?\d+\.\d+)m?(处)?(系梁|梁)?结构平面图',s)
            if m and -.25<=float(m[1])<=0:yield 3,s,x,y,h
            if m and 2.5<=float(m[1])<=6.5:yield 2,s,x,y,h
def grids(records,axes):
    """Group collinear bubbles at each drawing edge, allowing partial grids."""
    data=list(tags(records));rows=[[],[]]
    for i,names in enumerate(axes):
        buckets=defaultdict(list)
        for s,x,y,h in data:
            if s not in names:continue
            a,b=(x,y) if i==0 else (y,x)
            buckets[(round(b/50),round((a-names[s])/3))].append((s,a,b,h))
        for pts in buckets.values():
            if len(set(v[0] for v in pts))<2:continue
            offsets=[v[1]-names[v[0]] for v in pts]
            if max(offsets)-min(offsets)>3:continue
            rows[i].append((float(np.median(offsets)),pts))
    for x,xs in rows[0]:
        for y,ys in rows[1]:
            a,b=xs[0][2],ys[0][2]
            xlo,xhi=min(v[1] for v in xs),max(v[1] for v in xs)
            ylo,yhi=min(v[1] for v in ys),max(v[1] for v in ys)
            if not (xlo-21000<=b<=xhi+21000 and ylo-21000<=a<=yhi+21000):continue
            if xlo+500<b<xhi-500 or ylo+500<a<yhi-500:continue
            # Include displaced edge axes only as limits. Never use their offset for registration.
            adjusted=[]
            for i,pts in enumerate((xs,ys)):
                ext=list(pts);o=(x,y)[i]
                for name,u,w,ref in data:
                    if name not in axes[i] or any(t[0]==name for t in pts):continue
                    first,second=(u,w) if i==0 else (w,u)
                    if abs(second-pts[0][2])<25 and abs(first-o-axes[i][name])<700:
                        ext.append((name,first,second,ref))
                adjusted.append(ext)
            yield x,y,*adjusted
def rectangles(records):
    for t,l,lt,h,v in records:
        if t not in ('C','P') or not re.search(r'^(?:COLU|COLUMN|砼柱|.*_CL|柱轮廓|S-COLUMN-S)$',decode(l),re.I):continue
        if len(v)==5 and v[0]==v[-1]:v=v[:4]
        elif t!='C' or len(v)!=4:continue
        p=Polygon(v);x,y,X,Y=p.bounds
        if p.is_valid and min(X-x,Y-y)>=140 and max(X-x,Y-y)<=2300 and abs(p.area-(X-x)*(Y-y))<1:
            yield decode(l),h,v,(x+X)/2,(y+Y)/2
def hypotheses(d):
    v=read(d/'view.json')['options'][0]
    if v['clockwise_quarters']:raise ValueError('rotated structural plan needs review')
    a=arch_axes(cache(d/'architecture.json')['records'],v)
    r=cache(d/'structure.json')['records'];rects=list(rectangles(r));ts=list(titles(r))
    options={}
    for x,y,xs,ys in grids(r,a):
        # Derive each zone's extents using its own axis rows, not another plan's bbox.
        xl,xh=min(w[1] for w in xs),max(w[1] for w in xs)
        yl,yh=min(w[1] for w in ys),max(w[1] for w in ys)
        for strength,reason,tx,ty,handle in ts:
            if not (xl-9000<=tx<=xh+14000 and yl-17500<=ty<=yl+4500):continue
            groups=defaultdict(list)
            for l,h,p,u,w in rects:
                if xl-1700<=u<=xh+1700 and yl-1800<=w<=yh+1800:
                    groups[l].append(dict(kind='column',layer=l,via='structure',source=[h],points=[[round(U-x,3),round(W-y,3)] for U,W in p]))
            for l,items in groups.items():
                if len(items)<4:continue
                def parent(g):
                    return g[0][3].split('/')[0] if '/' in g[0][3] else None
                shared=parent(xs)==parent(ys) and bool(parent(xs))
                rank=(len(items),int(shared),-abs(xs[0][2]-yl)-abs(ys[0][2]-xl))
                k=(handle,l,round(x),round(y))
                if k in options and options[k]['rank']>=rank:continue
                options[k]=dict(rank=rank,axis_residuals=[{p[0]:round(p[1]-o-a[i][p[0]],3) for p in z} for i,(o,z) in enumerate(((x,xs),(y,ys)))],strength=strength,layer=l,title=reason,title_handle=handle,origin=[x,y],
                  axes=[[p[0] for p in z] for z in [xs,ys]],handles=[[p[3] for p in z] for z in [xs,ys]],
                  bbox=[xl,yl,xh,yh],items=items)
    opts=sorted(options.values(),key=lambda o:(o['strength'],len(o['items'])),reverse=True)
    return opts
if __name__=='__main__':
    for key in CASES:
        d=HOME/key;opts=hypotheses(d);save(d/'plans.json',opts)
        print(key,[(x['title'],x['layer'],len(x['items']),list(map(round,x['origin'])),x['axes']) for x in opts[:6]])

