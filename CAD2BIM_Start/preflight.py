"""只读检查初赛 ZIP，不联网，不上传，不模拟官方打分。"""
import sys,zipfile,tempfile
from pathlib import Path
from collections import Counter
import ifcopenshell
import ifcopenshell.geom
import ifcopenshell.util.unit
import numpy as np
classes=['IfcBeam','IfcSlab','IfcFooting','IfcRoof','IfcColumn','IfcWall','IfcDoor','IfcWindow','IfcCurtainWall','IfcStair','IfcStairFlight','IfcRailing']
def inspect_file(path):
    model=ifcopenshell.open(str(path))
    if model.schema_identifier not in ('IFC2X3','IFC4'):raise ValueError('版本不符 '+model.schema_identifier)
    if len(model.by_type('IfcProject'))!=1:raise ValueError('项目数量异常')
    unit=ifcopenshell.util.unit.get_project_unit(model,'LENGTHUNIT')
    if not unit or unit.is_a()!='IfcSIUnit' or unit.Name!='METRE' or unit.Prefix not in ('MILLI',None):
        raise ValueError('未明确声明米或毫米 SI 长度单位，请核实')
    counts=Counter();errors=[];ok=0
    cfg=ifcopenshell.geom.settings()
    cfg.set('use-world-coords',True)
    def walk(e,seen):
        if e.id() in seen:return
        seen.add(e.id())
        yield e
        for rel in list(getattr(e,'IsDecomposedBy',()))+list(getattr(e,'IsNestedBy',())):
            for child in getattr(rel,'RelatedObjects',()):
                yield from walk(child,seen)
    checked=set()
    for typ in classes:
        for parent in model.by_type(typ):
            counts[typ]+=1
            for e in walk(parent,checked):
                rep=getattr(e,'Representation',None)
                if not rep or not any((r.RepresentationIdentifier or '').lower()=='body' for r in rep.Representations):continue
                try:
                    shape=ifcopenshell.geom.create_shape(cfg,e)
                    points=np.asarray(shape.geometry.verts).reshape(-1,3)
                    if len(shape.geometry.faces)<12 or not np.isfinite(points).all() or min(np.ptp(points,axis=0))<=0:raise ValueError('几何退化')
                    ok+=1
                except Exception as err:errors.append((e.id(),str(err)))
    if not ok:raise ValueError('未找到可三角化的目标三维 Body')
    print(path.name,model.schema_identifier,unit.Prefix or 'm','可读 Body',ok,'实体数量',dict(counts))
    if errors:print('警告，部分几何异常',len(errors),errors[:3])
    return len(errors)
def main(path):
    names={f'{i:03}.ifc' for i in range(1,11)}
    with zipfile.ZipFile(path) as z, tempfile.TemporaryDirectory() as folder:
        got=z.namelist()
        if len(got)!=10 or set(got)!=names:raise ValueError(f'根目录应恰含十个 IFC，缺少 {sorted(names-set(got))}，多余 {sorted(set(got)-names)}，同时检查重复文件名')
        warnings=0
        for n in sorted(names):
            p=Path(folder)/n
            try:
                p.write_bytes(z.read(n))
                warnings+=inspect_file(p)
            except Exception as err:
                print(n,'需核查',err);warnings+=1
        if warnings:raise SystemExit('存在异常，请在提交前复查。')
        print('基础预检通过。仍需核对坐标、实体闭合性、类别完整性和工程正确性。')
if __name__=='__main__':main(sys.argv[1])
