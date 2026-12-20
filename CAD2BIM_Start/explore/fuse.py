"""Conservative cross-discipline fusion. Keep unresolved objects visible in QA."""
from build import *
from shapely.geometry import MultiPoint
def centre(v):return Polygon(v['points']).centroid.coords[0]
def consistent(a,b):
    return all(abs(x-y)<2 for x,y in zip(Polygon(a['points']).bounds,Polygon(b['points']).bounds))
def merge(a,opts):
    cols=[v for v in a['items'] if v['kind']=='column']
    walls=[v for v in a['items'] if v['kind']=='wall']
    ev=[];notes=[];drop=[];merged=[]
    if len(cols)>=5:
        # Small disconnected layer groups outside most column positions may be details.
        by=Counter(x['layer'] for x in cols)
        main=[c for c in cols if by[c['layer']]>=max(by.values())*.2]
        hull=MultiPoint([centre(x) for x in main]).convex_hull.buffer(3500)
        isolated={layer for layer in {x['layer'] for x in walls+cols}
                  if not any(hull.intersects(Polygon(c['points'])) for c in walls+cols if c['layer']==layer)}
        drop.extend(x for x in cols+walls if x['layer'] in isolated)
        cols=[x for x in cols if x['layer'] not in isolated]
        walls=[x for x in walls if x['layer'] not in isolated]
    structural=[]
    if opts and cols:
        best=opts[0]
        if best['strength']>=4 and best['matches']>=.7*len(cols):
            structural=best['items'];ev=[best]
        elif best['strength']==3:
            upper=next((o for o in opts if o['strength']==2 and o['layer']==best['layer']),None)
            if upper:
                # A repeated block may have a fixed offset relative to its axis bubbles.
                # Only transfer a consensus if the lower plan also agrees with the architectural centres.
                links=[]
                for v in best['items']:
                    w=min(upper['items'],key=lambda u:math.dist(centre(v),centre(u)))
                    links.append(np.subtract(centre(w),centre(v)))
                delta=np.median(links,axis=0)
                centre_tree=cKDTree([centre(c) for c in cols])
                anchor=np.median([centre_tree.query(centre(v))[0] for v in best['items']])
                repeated=sum(np.linalg.norm(a-delta)<2 for a in links)
                if len(links)>=6 and repeated>=.85*len(links) and anchor<120 and np.linalg.norm(delta)<500:
                    adjusted=[dict(w,points=(np.array(w['points'])-delta).tolist()) for w in upper['items']]
                    notes.append('upper minus lower, mm: '+str(delta.round(3).tolist()))
                else:adjusted=upper['items']
                structural=[v for v in best['items'] if any(consistent(v,w) for w in adjusted)]
                ev=[best,upper]
    if structural:
        tree=cKDTree([centre(c) for c in cols]);used=set()
        for c in structural:
            dist,i=tree.query(centre(c))
            if dist>450 or i in used:continue
            x=Polygon(c['points']);y=Polygon(cols[i]['points'])
            if x.intersection(y).area<.6*min(x.area,y.area) or not .28<x.area/y.area<3.55:continue
            used.add(i);merged.append(dict(c,arch_source=cols[i]['source']))
        for i,c in enumerate(cols):
            if i in used:continue
            if any(Polygon(c['points']).intersection(Polygon(x['points'])).area>.9*Polygon(c['points']).area for x in merged):
                drop.append(c);continue
            if len(used)>=.9*len(cols):drop.append(c)
            else:merged.append(c)
    else:merged=cols
    if not structural:notes.append('no confirmed structural replacement')
    if any(v['via']!='structure' for v in merged):notes.append('architecture-only or partial column coverage')
    if not merged:notes.append('no accepted column geometry')
    info=[{k:e[k] for k in ('origin','layer','reason','axis_handles','matches')} for e in ev]
    return dict(a,items=merged+walls,structural_views=info,excluded=drop,notes=notes,counts=Counter(x['kind'] for x in merged+walls))
if __name__=='__main__':
    for p in sorted(OUT.glob('*/*/preview.json'),reverse=True):
        d=p.parent
        if read(d/'view.json')['status']!='located':continue
        a=merge(read(p),read(d/'structure_options.json') if (d/'structure_options.json').exists() else [])
        save(d/'fused.json',a)
        print(d.name,a['counts'],len(a['excluded']),a['notes'],flush=True)
        if p.parts[-3]=='sample':export(a,d/'fused.ifc')

