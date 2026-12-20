"""Local-only visual QA, with separate trial models and independent sample reference."""
from evaluate import *
from collections import Counter
def path(g):
    if g.is_empty:return ''
    if g.geom_type=='Polygon':
        return ''.join('M'+' '.join(f'{x:.1f},{-y:.1f}' for x,y in r.coords)+'Z' for r in [g.exterior,*g.interiors])
    if hasattr(g,'geoms'):return ''.join(path(a) for a in g.geoms)
    return ''
def main():
    qa={};audit=[]
    for d in sorted(OUT.glob('*/*'),reverse=True):
        if not (d/'architecture.json').exists():continue
        name=('样题 ' if d.parent.name=='sample' else '初赛 ')+d.name
        for s in ['architecture','structure']:
            r=read(d/(s+'.json'));a=r['expanded']
            audit.append([name,'建筑' if s=='architecture' else '结构',r['header'],len(r['blocks']),max(map(int,r['depth'])),len(r['layer_types']),len(r['linetypes']),a.get('LINE',0),a.get('LWPOLYLINE',0)+a.get('POLYLINE',0),len(r['tch_classes']),len(r['proxy_entities']),r['proxy_objects']])
        if d.parent.name!='sample':continue
        ref=read(d/'reference_sections.json')
        qa[d.name]={}
        for mode in ['preview','fused']:
            qa[d.name][mode]={}
            data=read(d/(mode+'_sections.json'));scores=read(d/(mode+'_metrics.json'))
            for k in ('wall','column'):
                qa[d.name][mode][k]={}
                for z,e in ref[k].items():
                    a=shape(data[k][z]['geometry']);b=shape(e['geometry'])
                    x,y,X,Y=a.union(b).bounds
                    qa[d.name][mode][k][z]=dict(metrics=scores[k][z],bounds=[x-1000,-Y-1000,X-x+2000,Y-y+2000],paths=[path(g) for g in [a.intersection(b),b.difference(a),a.difference(b)]])
    payload=json.dumps([dict(sorted(qa.items())),sorted(audit,key=lambda a:(a[0].startswith('初赛'),a[0],a[1]))],ensure_ascii=False)
    template=Path(__file__).with_name('viewer.tpl').read_text('utf8')
    (OUT/'CAD2BIM_墙柱对照.html').write_text(template.replace('%%DATA%%',payload),encoding='utf8')
if __name__=='__main__':main()

