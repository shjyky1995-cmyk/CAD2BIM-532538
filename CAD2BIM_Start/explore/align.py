"""Structural plan hypotheses by named grid pairs and matched column centres."""
from build import *
from shapely.affinity import translate
def find(d,arch):
    records=cache(d/'structure.json')['records']
    q=arch['view'];spans=q['spans'];labels=q['axis_labels']
    if q['clockwise_quarters'] or '地下室' in q['title']:return []
    cols=[Polygon(x['points']).centroid.coords[0] for x in arch['items'] if x['kind']=='column']
    if len(cols)<4:return []
    tree=cKDTree(cols)
    circles=[v for t,l,lt,h,v in records if t=='O' and 90<=v[1]<=1000]
    index=cKDTree([v[0] for v in circles]) if circles else None
    tags=defaultdict(list);texts=[];rects=defaultdict(list)
    for t,l,lt,h,v in records:
        if t=='T':
            s=decode(v[0]);a=v[1]
            if len(s)<=35 and re.search(r'基顶|基础|柱.*图|标高范围|一层|首层|~|～|结构平面图|^-?\d+\.\d+m$',s):texts.append((s,a,h))
            if s not in labels[0]+labels[1]:continue
            dist,i=index.query(a) if index else (1e9,0)
            if index and dist<=circles[i][1]*1.1:a=circles[i][0]
            elif not re.search('GRID|AXIS|轴',l,re.I):continue
            tags[s].append((a,h))
        elif t in ('P','C') and len(v) in (4,5) and (t=='C' or v[0]==v[-1]):
            if len(v)==5 and v[0]!=v[-1]:continue
            poly=Polygon(v)
            x,y,X,Y=poly.bounds
            if min(X-x,Y-y)<140 or max(X-x,Y-y)>2300 or not poly.is_valid or abs(poly.area-(X-x)*(Y-y))>1:continue
            rects[decode(l)].append(((x+X)/2,(y+Y)/2,h,v))
    anchors=[]
    for i,(u,w) in enumerate(labels):
        a=[]
        for v,h in tags[u]:
            for z,g in tags[w]:
                if abs(z[i]-v[i]-spans[i])<3 and abs(z[1-i]-v[1-i])<1200:a.append((v,h,g))
        anchors.append(a)
    origins={}
    for (x,b),h,g in anchors[0]:
        for (a,y),u,w in anchors[1]:
            if abs(y-b)<160000 and abs(x-a)<160000:origins[round(x,2),round(y,2)]=(x,y,[h,g,u,w])
    options=[]
    for layer,items in rects.items():
        if len(items)<4:continue
        centres=np.array([v[:2] for v in items])
        for x,y,handles in origins.values():
            dist,js=tree.query(centres-[x,y],distance_upper_bound=450)
            match={}
            for i in np.flatnonzero(dist<450):
                j=int(js[i])
                if j not in match or dist[i]<dist[match[j]]:match[j]=int(i)
            if len(match)<max(4,.4*len(cols)):continue
            hints=[(s,h) for s,(a,b),h in texts if x-9000<a<x+q['bbox'][2]-q['origin'][0]+15000 and y-22000<b<y+4000 and len(s)<32]
            strength=0;reason=''
            near=[(s,a,b,h) for s,(a,b),h in texts if x-9000<a<x+q['bbox'][2]-q['origin'][0]+15000 and y-18000<b<y+2000]
            for text,tx,ty,hh in near:
                m=re.search(r'标高范围[：:]?(-?[\d.]+)[~～](-?[\d.]+)',text)
                if m and float(m[1])<=0<float(m[2]):strength,reason=5,text
                if re.match('^(基础顶|基顶|基础~).*柱.*平面图$',text) and strength<4:strength,reason=4,text
                if text.endswith('结构平面图') and len(text)<20 and strength<3:
                    at=[s for s,a,b,h in near if abs(b-ty)<20 and 0<tx-a<12000 and re.fullmatch(r'-?\d+\.\d+m',s)]
                    token=''.join(at)+text
                    m=re.search(r'(-?[\d]+\.[\d]+)m?(处)?(系梁|梁)?结构平面图',token)
                    if m and -0.25<=float(m[1])<=0:strength,reason=3,token
                    elif m and 2.5<=float(m[1])<=6.5 and strength<2:strength,reason=2,token
            if not re.search('COLU|COLS|砼柱|_CL$|柱轮廓',layer,re.I):strength=0
            base=strength>=4
            candidates=[]
            for i in match.values():
                _,_,h,v=items[i]
                candidates.append(dict(kind='column',layer=layer,source=[h],points=[[round(a-x,3),round(b-y,3)] for a,b in v[:4]],via='structure'))
            total=round(sum(Polygon(v['points']).area for v in candidates)/1e6,4)
            options.append(dict(strength=strength,reason=reason,origin=[x,y],layer=layer,axis_handles=handles,base=base,hints=hints[:18],matches=len(match),area=total,items=candidates))
    return sorted(options,key=lambda x:(x['strength'],x['matches'],x['area']),reverse=True)
if __name__=='__main__':
    for d in sorted(OUT.glob('*/*')):
        if not (d/'preview.json').is_file():continue
        opts=find(d,read(d/'preview.json'))
        save(d/'structure_options.json',opts)
        print(d.name,[(o['layer'],o['matches'],o['area'],o['reason'],list(map(round,o['origin'])),[s for s,h in o['hints'] if '柱' in s or '标高范围' in s][:2]) for o in opts[:1]],flush=True)

