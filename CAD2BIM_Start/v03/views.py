"""Sample-only input, detail quarantine and structural evidence. No reference IFC."""
from pathlib import Path
import sys, re, json, gzip, hashlib
from collections import Counter, defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'explore'))
import scan,locate,evidence,build
from scan import ROOT,read,save,cache
from locate import decode
DATA=ROOT/'AI4E-2026-sample-cad2bim'
HOME=ROOT/'CAD2BIM_Start/local/v03/sample'
CASES=('001','002','003','004','005')
DETAIL=re.compile(r'节点大样|节点详图|大样|详图|局部放大|剖面详|构造示意')
DETAIL_LAYER=re.compile(r'(^|[-_$])(DETL|DETAIL|NODE)([-_$]|$)|大样|详图|节点图',re.I)
BEAM=re.compile(r'(?<![A-Za-z])((?:[A-Z]{0,4}L)[A-Z]?\d+[\w-]*?)\s*[（(]([0-9]+[AB]?)[)）]\s*(\d{3,4})\s*[xX×*]\s*(\d{3,4})(?!\d)',re.I)
def caption(s):
    return bool(DETAIL.search(s) and len(s)<=32 and not re.search('详见|参见|参照|做法见|详参|按图|见图|。|；|说明|如图|如下|本图|^详[图注]*$',s))
def detail_filter(data,discipline):
    inserts=data['inserts'];raw=data['records']
    text=[];blocked={};support=defaultdict(list)
    for t,l,lt,h,v in raw:
        if t!='T':continue
        s=decode(v[0]).strip()
        if caption(s):
            text.append(dict(handle=h,title=s,point=v[1],layer=decode(l)))
            if '/' in h:support[h.rsplit('/',1)[0]].append(h)
    for h,name,l,point in inserts:
        if DETAIL_LAYER.search(decode(name)) or DETAIL_LAYER.search(decode(l)):
            blocked[h]=dict(reason='detail_block_or_layer',name=name,layer=l,point=point)
    # Never remove an entire enclosing sheet just because a detail caption occurs on it.
    kept=[];drop=[];beam=[]
    for r in raw:
        t,l,lt,h,v=r
        parents=h.split('/')[:-1]
        hit=next(('/'.join(parents[:j]) for j in range(1,len(parents)+1) if '/'.join(parents[:j]) in blocked),None)
        if hit or DETAIL_LAYER.search(decode(l)):
            drop.append([h,hit or l]);continue
        if t=='T' and caption(decode(v[0])):continue
        kept.append(r)
        if t=='T' and discipline=='structure':
            for m in BEAM.finditer(decode(v[0])):
                a,b=int(m[3]),int(m[4])
                if 100<=a<=3000 and 100<=b<=5000:
                    beam.append(dict(mark=m[1],span=m[2],width=a,depth=b,handle=h,layer=decode(l),point=v[1],status='unbound_to_span'))
    return dict(records=kept,inserts=inserts),dict(titles=text,excluded_blocks=blocked,excluded_handles=drop,caption_blocks=support),beam
def load_source(key,discipline):
    if key not in CASES or discipline not in ('architecture','structure'):raise ValueError('sample scope')
    f=DATA/key/'input'/(discipline+'.dxf')
    fp=scan.OUT/'sample'/key/(discipline+'.json')
    digest=hashlib.sha256(f.read_bytes()).hexdigest()
    if not fp.exists() or not fp.with_suffix('.json.gz').exists() or read(fp)['sha256']!=digest:
        old=scan.OUT
        try:
            scan.OUT=HOME.parent/'intake';scan.process(f);fp=scan.OUT/'sample'/key/fp.name
        finally:scan.OUT=old
    return read(fp),cache(fp)
def prepare(key):
    if key not in CASES:raise ValueError('sample scope')
    d=HOME/key;d.mkdir(parents=True,exist_ok=True);detail={}
    for discipline in ('architecture','structure'):
        meta,raw=load_source(key,discipline)
        processed,detail[discipline],beams=detail_filter(raw,discipline)
        p=d/(discipline+'.json');save(p,meta)
        with gzip.open(p.with_suffix('.json.gz'),'wt',encoding='utf8',compresslevel=1) as f:
            f.write(json.dumps(processed,ensure_ascii=True,separators=(',',':')))
        if discipline=='architecture':
            arch=processed['records']
        else:save(d/'beam_labels.json',beams)
    save(d/'details.json',detail)
    view=locate.locate(arch,(DATA/key/'instruction.md').read_text('utf-8-sig'))
    save(d/'view.json',view)
    if view['status']!='located':raise ValueError('manual view review required '+key)
    evidence.prepare(d/'architecture.json')
    print(key,'detail/blocks',[(len(x['titles']),len(x['excluded_blocks'])) for x in detail.values()],'beam labels',len(beams),flush=True)
if __name__=='__main__':
    for k in CASES:prepare(k)

