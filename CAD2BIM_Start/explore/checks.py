"""Run a synthetic fixture and verify artifacts. Never submits files."""
from semantic import *
from scan import process
import tempfile,scan
def reject(fn):
    try:fn()
    except ValueError:return
    raise AssertionError('expected rejection')
def main():
    assert unit_policy(0,'图纸单位为毫米。')=='mm_instruction'
    reject(lambda:unit_policy(0,''))
    reject(lambda:unit_policy(1,'图纸单位为毫米。'))
    assert decode(r'\M+5D6F9')=='柱'
    old=scan.OUT
    with tempfile.TemporaryDirectory() as name:
        try:
            scan.ROOT=Path(name);scan.OUT=Path(name)/'cache'
            p=Path(name)/'sample/000/input/test.dxf';p.parent.mkdir(parents=True)
            (p.parents[1]/'instruction.md').write_text('图纸单位为毫米。',encoding='utf8')
            doc=ezdxf.new();doc.header['$INSUNITS']=0
            inner=doc.blocks.new('inner');inner.add_lwpolyline([(0,0),(5,0),(5,7)])
            outer=doc.blocks.new('outer');outer.add_blockref('inner',(10,0),dxfattribs={'xscale':-1})
            doc.modelspace().add_blockref('outer',(100,50),dxfattribs={'rotation':90,'layer':'WALL'})
            doc.saveas(p);process(p)
            t,l,lt,h,v=cache(scan.OUT/'sample/000/test.json')['records'][0]
            assert l=='WALL' and t=='P' and v==[[100,60],[100,55],[93,55]],(l,v)
        finally:scan.OUT=old;scan.ROOT=ROOT
    assert len(list(OUT.glob('*/*/architecture.json')))==15
    for p in OUT.glob('*/*/architecture.json'):
        for file in [p,p.parent/'structure.json']:
            d=read(file)
            assert hashlib.sha256((ROOT/d['file']).read_bytes()).hexdigest()==d['sha256']
        view=read(p.parent/'view.json')
        if view['status']!='located':continue
        v=view['options'][0]
        assert max(map(abs,v['span_error']))<3
        d=p.parent
        assert generate(d)['items']==read(d/'preview.json')['items']
        result=read(d/'fused.json')
        assert all(x['source'] and Polygon(x['points']).is_valid for x in result['items'])
        q=read(d/'ai_request.json')
        reject(lambda:check(q,{'decisions':[dict(id='XX',role='mixed_check',evidence='Z')]}))
        reject(lambda:check(q,{'decisions':[],'x':900}))
        if p.parts[-3]=='sample':
            for stem in ['preview','fused']:
                m=read(d/(stem+'_metrics.json'))
                assert not any(m['errors'].values())
                for k in ('wall','column'):
                    for z in ('300','1000','2300'):
                        assert 0<=m[k][z]['iou']<=1
                        assert m[k][z]['n_candidate']==sum(x['kind']==k for x in read(d/(stem+'.json'))['items'])
    print('PASS: units, encoding, nested mirrored rotation, input hashes, planar replay, geometry, semantic boundary, section counts')
if __name__=='__main__':main()

