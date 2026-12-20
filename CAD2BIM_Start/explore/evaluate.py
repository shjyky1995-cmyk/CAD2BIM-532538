"""Independent sample-only mesh sections in world mm. No data from here enters recognition."""
from scan import *
import ifcopenshell,ifcopenshell.geom as geom
import numpy as np
from shapely.geometry import LineString,box,mapping,shape
from shapely.ops import polygonize,unary_union
from shapely import make_valid
LEVELS=(300,1000,2300)
def cut(v,faces,z):
    tris=v[faces];mask=(tris[:,:,2].min(axis=1)<=z)&(tris[:,:,2].max(axis=1)>z)
    lines=[]
    for tri in tris[mask]:
        a=[]
        for i,j in ((0,1),(1,2),(2,0)):
            u,w=tri[i],tri[j]
            if (u[2]<=z)!=(w[2]<=z):
                a.append(tuple(np.round(u[:2]+(w[:2]-u[:2])*(z-u[2])/(w[2]-u[2]),4)))
        if len(a)==2 and a[0]!=a[1]:lines.append(LineString(a))
    if not lines:return None
    polys=list(polygonize(unary_union(lines)))
    if not polys:raise ValueError('open section')
    # Even/odd rule per entity, including interior rings.
    rings=[type(p)(p.exterior) for p in polys]
    return unary_union([p for p in polys if sum(r.contains(p.representative_point()) for r in rings)%2])
def sections(f):
    model=ifcopenshell.open(str(f))
    cfg=geom.settings();cfg.set('use-world-coords',True)
    results={};errors=[]
    for kind in ('column','wall'):
        groups={z:[] for z in LEVELS}
        for e in model.by_type('Ifc'+kind.title()):
            if not e.Representation:continue
            try:
                sh=geom.create_shape(cfg,e)
                xyz=np.array(sh.geometry.verts).reshape(-1,3)*1000
                faces=np.array(sh.geometry.faces).reshape(-1,3)
                for z in LEVELS:
                    if xyz[:,2].min()<=z<xyz[:,2].max():
                        a=cut(xyz,faces,z)
                        if a is not None and a.area>0:groups[z].append(a)
            except Exception as err:errors.append([e.GlobalId,str(err)])
        results[kind]={str(z):dict(count=len(v),geometry=mapping(unary_union(v))) for z,v in groups.items()}
    results['errors']=errors
    return results
def score(a,b):
    inter=a.intersection(b).area
    ratio=lambda x,y: round(x/y,5) if y else None
    return dict(iou=ratio(inter,a.area+b.area-inter),precision=ratio(inter,a.area),recall=ratio(inter,b.area),extra_m2=round((a.area-inter)/1e6,4),missing_m2=round((b.area-inter)/1e6,4))
def compare(d,source):
    ref=read(d/'reference_sections.json')
    model=sections(source)
    save(d/(source.stem+'_sections.json'),model)
    rows={}
    for k in ['wall','column']:
        rows[k]={}
        for z,x in ref[k].items():
            a=shape(model[k][z]['geometry']);b=shape(x['geometry'])
            rows[k][z]=dict(n_candidate=model[k][z]['count'],n_reference=x['count'],**score(a,b))
    rows['errors']=dict(ref=ref['errors'],model=model['errors'])
    save(d/(source.stem+'_metrics.json'),rows)
    print(d.name,source.name,[(k,rows[k]['1000']) for k in ('column','wall')],list(map(len,rows['errors'].values())),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--reference',action='store_true');ap.add_argument('--model',default='preview.ifc');ap.add_argument('--3d',dest='eval_3d',action='store_true',help='Run 8-category 3D spatial point-set F1 evaluation (0.05m tolerance)');ap.add_argument('--dir',type=Path,default=None,help='Model root directory for --3d (defaults to local/v04/sample if present)')
    args=ap.parse_args()
    if args.eval_3d:
        import sys
        start_dir = Path(__file__).resolve().parents[1]
        sys.path.insert(0, str(start_dir))
        from cad2bim.evaluator import benchmark_dir
        sample_root = ROOT / 'AI4E-2026-sample-cad2bim'
        search_dirs = [args.dir] if args.dir else [OUT / 'sample', start_dir / 'local' / 'v04' / 'sample']
        pm = {}
        for sdir in search_dirs:
            if not sdir.exists():
                continue
            for d in sorted(sdir.glob('???')):
                cand = d / args.model
                if not cand.is_file():
                    cand = d / f'{d.name}.ifc'
                if cand.is_file():
                    pm[d.name] = cand
            if pm:
                break
        benchmark_dir(pm, sample_root, start_dir / 'local' / 'eval_cache')
    else:
        for d in sorted((OUT/'sample').glob('???')):
            if args.reference:
                result=sections(ROOT/'AI4E-2026-sample-cad2bim'/d.name/'reference.ifc')
                save(d/'reference_sections.json',result)
                print(d.name,[(k,result[k]['1000']['count']) for k in ['column','wall']],len(result['errors']),flush=True)
            if (d/args.model).is_file():compare(d,d/args.model)

