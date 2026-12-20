"""独立验算。仅比较穿过首层完成面的柱的世界坐标包围盒，不计算天池得分。"""
import argparse,zipfile,json
from pathlib import Path
import ifcopenshell as ifc
import ifcopenshell.geom as geom
import numpy as np
from scipy.optimize import linear_sum_assignment

def boxes(f):
    cfg=geom.settings()
    cfg.set('use-world-coords',True)
    data=[]
    for c in f.by_type('IfcColumn'):
        shape=geom.create_shape(cfg,c)
        xyz=np.array(shape.geometry.verts).reshape(-1,3)*1000
        if xyz[:,2].min()<=0<xyz[:,2].max():
            data.append((c.Name,np.r_[xyz.min(0),xyz.max(0)]))
    if not data:raise ValueError('没有跨过标高 0 的柱')
    return [n for n,p in data],np.array([p for n,p in data])

def check(source,key,out):
    with zipfile.ZipFile(source) as z:
        ref=ifc.file.from_string(z.read(key+'/reference.ifc').decode('utf8'))
    test=ifc.open(str(out/'columns_only.ifc'))
    a,x=boxes(test);b,y=boxes(ref)
    d=np.abs(x[:,None,:]-y[None,:,:]).max(axis=2)
    ids,js=linear_sum_assignment(d)
    rows=[dict(column=a[i],reference=b[j],delta_mm=(x[i]-y[j]).round(3).tolist(),max_mm=round(float(d[i,j]),3)) for i,j in zip(ids,js)]
    summary=dict(output=len(x),reference=len(y),matched=len(rows),within_1mm=sum(r['max_mm']<=1 for r in rows),within_50mm=sum(r['max_mm']<=50 for r in rows),max_mm=max(r['max_mm'] for r in rows))
    print(summary)
    for row in rows:
        if row['max_mm']>1:print(row)
    (out/'comparison.json').write_text(json.dumps(dict(summary=summary,rows=rows),indent=2,ensure_ascii=False),encoding='utf8')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path);p.add_argument('key');p.add_argument('out',type=Path)
    a=p.parse_args();check(a.source,a.key,a.out)
