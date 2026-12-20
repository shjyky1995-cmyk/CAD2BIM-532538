"""Select corroborated structural footprints; architectural columns are review evidence only."""
from structure import *
from scipy.optimize import linear_sum_assignment
from shapely import STRtree
def bounds(item):
    return np.array(Polygon(item['points']).bounds)
def center(b):return (b[:2]+b[2:])/2
def dims(b):return b[2:]-b[:2]
def dedup(items):
    unique={}
    for v in items:
        b=tuple(bounds(v).round(1))
        if b not in unique:unique[b]=dict(v,source=list(v['source']))
        else:unique[b]['source'].extend(v['source'])
    return list(unique.values())
def matched(a,b):
    if not a or not b:return []
    points=lambda s:np.array([center(bounds(x)) for x in s])
    m=np.linalg.norm(points(a)[:,None,:]-points(b)[None,:,:],axis=2)
    i,j=linear_sum_assignment(m.clip(max=1000))
    return [(int(u),int(v),round(float(m[u,v]),2)) for u,v in zip(i,j) if m[u,v]<1000]
def select(opts):
    notes=[];used=[];cols=[]
    for i,p in enumerate(opts):
        p['id']='S'+str(i+1);p['items']=dedup(p['items'])
    def take(p,items):
        used.append(p['id'])
        cols.extend(dict(v,view_id=p['id']) for v in items)
    direct=[p for p in opts if p['strength']>=4]
    lower=[p for p in opts if p['strength']==3]
    upper=[p for p in opts if p['strength']==2]
    if direct:
        best=direct[0]
        if len(direct)>1 and len(best['items'])==len(direct[1]['items']) and best['origin']!=direct[1]['origin']:
            raise ValueError('ambiguous structural title')
        for b in lower:
            pairs=matched(best['items'],b['items'])
            scale=[dims(bounds(best['items'][i]))/dims(bounds(b['items'][j])) for i,j,_ in pairs]
            doubled=[i for (i,j,_),r in zip(pairs,scale) if np.max(abs(r-2))<.005]
            equal=[i for (i,j,dist),r in zip(pairs,scale) if dist<2 and np.max(abs(r-1))<.005]
            if len(pairs)==len(best['items'])==len(b['items']) and len(doubled)>=max(5,len(pairs)*.5) and len(equal)+len(doubled)==len(pairs):
                # Graphic enlargement relative to local axes. Preserve actual unscaled structural plan.
                notes.append(dict(code='section_scale_conflict',views=[best['id'],b['id']],ratio=2,matched=len(pairs),doubled=len(doubled),unchanged=len(equal),status='check_column_schedule'))
                take(b,b['items']);break
        else:take(best,best['items'])
    else:
        for p in lower:
            candidates=[]
            for u in upper:
                if u['layer']!=p['layer']:continue
                pairs=matched(p['items'],u['items'])
                same=[dict(p['items'][i],confirmed_by=u['items'][j]['source']) for i,j,dist in pairs if np.max(abs(bounds(p['items'][i])-bounds(u['items'][j])))<2]
                candidates.append((len(same),u,same))
            if not candidates:continue
            n,u,same=max(candidates,key=lambda e:e[0])
            if n<.80*len(p['items']):continue
            used.append(u['id']);take(p,same)
            if n<len(p['items']):notes.append(dict(code='unconfirmed_structural',count=len(p['items'])-n,view=p['id']))
    if not cols:raise ValueError('no structural evidence; architectural fallback prohibited')
    for q in opts:
        if q['id'] not in used:continue
        for i,m in enumerate(q['axis_residuals']):
            for axis,delta in m.items():
                if abs(delta)>3:notes.append(dict(code='axis_disagreement',axis=axis,direction=i,delta_mm=delta,view=q['id']))
    return dedup(cols),used,notes
def audit(cols,arch):
    pairs=matched(cols,arch)
    ci={i for i,j,x in pairs};ai={j for i,j,x in pairs};rows=[]
    for i,j,dist in pairs:
        c,a=bounds(cols[i]),bounds(arch[j]);delta=dims(c)-dims(a)
        rows.append(dict(structural=cols[i]['source'],architectural=arch[j]['source'],delta_xy=(center(c)-center(a)).round(3).tolist(),
            delta_section=delta.round(3).tolist(),offset_mm=dist,location_review=dist>50,section_review=bool(max(abs(delta))>5)))
    return dict(matches=rows,structural_only=[c for i,c in enumerate(cols) if i not in ci],architectural_only=[a for j,a in enumerate(arch) if j not in ai])
def assemble(d,opts):
    cols,used,notes=select(opts)
    a=build.generate(d)
    arch=[v for v in a['items'] if v['kind']=='column']
    walls=[dict(v,via='architectural_wall_candidate') for v in a['items'] if v['kind']=='wall']
    check=audit(cols,arch)
    save(d/'position_review.json',check)
    data=dict(unit='mm',scope='cross-section trial only, 0-2500 mm, no true heights',views=used,notes=notes,items=cols+walls)
    save(d/'trial.json',data);save(d/'plans.json',opts)
    return data,check
def postcheck(d,data,check):
    import ifcopenshell,ifcopenshell.geom
    model=ifcopenshell.open(str(d/'trial.ifc'));cfg=ifcopenshell.geom.settings();cfg.set('use-world-coords',True)
    errors=[];flags=[];polys=[];types=[];seen=set()
    for cls in ('IfcColumn','IfcWall'):
        for obj in model.by_type(cls):
            i=int(obj.Name.split('-')[1]);item=data['items'][i]
            if i in seen or cls!='Ifc'+item['kind'].title():errors.append([i,'mapping'])
            seen.add(i)
            if cls=='IfcColumn' and item['via']!='structure':errors.append([i,'source'])
            shape=ifcopenshell.geom.create_shape(cfg,obj)
            xyz=np.asarray(shape.geometry.verts).reshape(-1,3)*1000
            xy=Polygon(item['points']);polys.append(xy);types.append(item['kind'])
            if not np.all(np.isfinite(xyz)) or not xy.is_valid or xy.area<=0:errors.append([i,'invalid'])
            if np.max(abs(np.r_[xyz.min(axis=0),xyz.max(axis=0)]-np.r_[xy.bounds[:2],0,xy.bounds[2:],2500]))>.1:errors.append([i,'geometry'])
            if obj.Tag!=item['source'][0][:250]:errors.append([i,'identity'])
            if cls=='IfcWall' and (item['width']>450 or xy.area/item['width']<100):flags.append([i,'wall_dimension_review'])
    if len(seen)!=len(data['items']):errors.append([-1,'missing'])
    tree=STRtree(polys)
    for i,p in enumerate(polys):
        for j in tree.query(p):
            if j<=i or types[i]!=types[j]:continue
            share=p.intersection(polys[j]).area/min(p.area,polys[j].area)
            if share>.9:flags.append([i,'same_class_overlap',int(j)])
    report=dict(readback=len(seen),errors=errors,flags=flags,notes=data['notes'],unmatched_structure=len(check['structural_only']),
        unmatched_architecture=len(check['architectural_only']),offset_over_50=sum(r['location_review'] for r in check['matches']),
        section_conflicts=sum(r['section_review'] for r in check['matches']))
    save(d/'qa.json',report)
    if errors:raise ValueError(str(errors[:4]))
    return report
if __name__=='__main__':
    for k in CASES:
        d=HOME/k;a,c=assemble(d,read(d/'plans.json'))
        print(k,Counter(v['kind'] for v in a['items']),a['views'],a['notes'],flush=True)
        build.export(a,d/'trial.ifc')
        print(postcheck(d,a,c)['errors'],flush=True)

