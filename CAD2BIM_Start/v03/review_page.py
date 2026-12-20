"""Post-evaluation viewer. No reference geometry in recognition."""
from views import *
from report import path,shape
def render():
    data={};table=[]
    for key in CASES:
        d=HOME/key;m=read(d/'trial_metrics.json');a=read(d/'trial_sections.json');b=read(d/'reference_sections.json')
        q=read(d/'qa.json');details=read(d/'details.json')
        table.append([key,m['column']['1000']['n_candidate'],m['wall']['1000']['n_candidate'],len(read(d/'beam_labels.json')),
          sum(len(x['titles']) for x in details.values()),sum(len(x['excluded_blocks']) for x in details.values()),
          q['offset_over_50'],q['section_conflicts'],q['unmatched_structure'],q['unmatched_architecture'],len(q['flags'])])
        data[key]={}
        for k in ('wall','column'):
            data[key][k]={}
            for z in ('300','1000','2300'):
                u=shape(a[k][z]['geometry']);v=shape(b[k][z]['geometry']);x,y,X,Y=u.union(v).bounds
                data[key][k][z]=dict(metrics=m[k][z],bounds=[x-1000,-Y-1000,X-x+2000,Y-y+2000],paths=[path(g) for g in (u.intersection(v),v.difference(u),u.difference(v))])
    tpl=Path(__file__).with_name('viewer.tpl')
    if tpl.exists():
        (HOME.parent/'CAD2BIM_五题复核_v0.3.html').write_text(tpl.read_text('utf8').replace('%%DATA%%',json.dumps([data,table],ensure_ascii=False)),encoding='utf8')
    save(HOME.parent/'summary.json',table)
if __name__=='__main__':render()

