"""Only explicit --live can call DeepSeek. Only abstract data goes to the service."""
import os,sys,http.client,json,hashlib
from pathlib import Path
from collections import Counter
from views import read,save
MODEL='deepseek-flash'
def secret():
    key=os.getenv('DEEPSEEK_API_KEY','').strip()
    if not key and sys.platform=='win32':
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER,'Environment') as env:
                key=winreg.QueryValueEx(env,'DEEPSEEK_API_KEY')[0].strip()
        except OSError:pass
    return key
def identify(plans,details,beams):
    facts=[]
    for i,p in enumerate(plans):
        title_class={5:'含首层的标高范围',4:'基础起算柱平面',3:'近零标高结构平面',2:'上层结构平面'}[p['strength']]
        widths=Counter(tuple(sorted(round(max(v)-min(v)) for v in zip(*item['points']))) for item in p['items'])
        facts.append(dict(id='S'+str(i+1),category=title_class,axes=list(map(len,p['axes'])),rectangles=len(p['items']),
                    dimension_modes=widths.most_common(4),axis_outliers=sum(abs(z)>3 for r in p['axis_residuals'] for z in r.values())))
    facts.append(dict(id='D1',category='详图隔离',titles=sum(len(x['titles']) for x in details.values()),blocks=sum(len(x['excluded_blocks']) for x in details.values())))
    facts.append(dict(id='B1',category='仅有结构梁文字，尚未与梁跨绑定',count=len(beams)))
    return dict(stage='identify',facts=facts)
def inspect_model(qa,trial,prior):
    facts=[dict(id='M1',category='截面与位置差异',**{k:qa[k] for k in ('unmatched_structure','unmatched_architecture','offset_over_50','section_conflicts')}),
           dict(id='M2',category='建模回读',readback=qa['readback'],errors=len(qa['errors']),flags=Counter(v[1] for v in qa['flags']),height='统一试验高度，未处理真实标高或洞口'),
           dict(id='M3',category='前序复核',alerts=[v['issue'] for v in prior.get('findings',[])])]
    for i,n in enumerate(qa['notes']):facts.append(dict(id='N'+str(i+1),**n))
    for i,(index,code,*more) in enumerate(qa['flags'][:12]):
        item=trial['items'][index]
        facts.append(dict(id='G'+str(i+1),category=code,component=index,kind=item['kind'],width_mm=item.get('width'),others=more))
    return dict(stage='inspect',facts=facts)
ISSUES=['detail','wrong_view','axis','scale','section','span','geometry','overlap','opening','height','missing','uncertain']
def payload(packet,model):
    if model not in ('deepseek-flash','deepseek-v4-pro'):raise ValueError('model not supported')
    stage='识图阶段。核查详图混入、结构平面选择、截面放大、梁跨关联。' if packet['stage']=='identify' else 'IFC回读阶段。检查位置偏移、重叠、异常尺寸、缺失、试验高度和洞口。'
    instructions=stage+'仅评估证据中的风险，引用事实ID。结构图定梁柱截面，建筑图核位置。不能生成几何。仅输出 json，格式 {"findings":[{"id":"事实ID","issue":"axis","priority":2,"reason":"需要复核的原因"}]}。无风险返回 {"findings":[]}。priority 为1到3的整数，3最优先。最多8条，issue只能为'+','.join(ISSUES)
    return dict(model=model,max_tokens=1800,thinking={'type':'disabled'},response_format={'type':'json_object'},messages=[dict(role='system',content=instructions),dict(role='user',content=json.dumps(packet,ensure_ascii=False))])
def validate(data,packet):
    if not isinstance(data,dict) or set(data)!={'findings'} or not isinstance(data['findings'],list) or len(data['findings'])>8:raise ValueError('schema')
    allowed={f['id'] for f in packet['facts']}
    for f in data['findings']:
        if not isinstance(f,dict) or set(f)!={'id','issue','priority','reason'}:raise ValueError('extra fields')
        if not isinstance(f['id'],str) or f['id'] not in allowed or f['issue'] not in ISSUES:raise ValueError('unknown evidence')
        if type(f['priority'])!=int or f['priority'] not in (1,2,3) or not isinstance(f['reason'],str) or not 1<=len(f['reason'].strip())<=300:raise ValueError('bad priority/reason')
    return {'findings':sorted(data['findings'],key=lambda f:-f['priority'])}
def request(body,key):
    if not key or not key.isascii() or any(c.isspace() for c in key):raise ValueError('missing or invalid key')
    con=http.client.HTTPSConnection('api.deepseek.com',timeout=65)
    try:
        con.request('POST','/chat/completions',body=json.dumps(body).encode(),headers={'Content-Type':'application/json','Authorization':'Bearer '+key})
        r=con.getresponse()
        if r.status!=200:raise RuntimeError('DeepSeek HTTP '+str(r.status))
        return json.loads(r.read(1048576))
    finally:con.close()
def review(d,packet,live=False,model=MODEL,refresh=False,transport=None):
    name=packet['stage'];body=payload(packet,model)
    save(d/(name+'_request.json'),body)
    fingerprint=hashlib.sha256(json.dumps(body,sort_keys=True).encode()).hexdigest()
    folder=d/('online' if live else 'offline')
    p=folder/(name+'.json')
    if not live:
        result=dict(status='not_called',findings=[])
    else:
        if p.exists() and not refresh:
            prev=read(p)
            if prev['hash']==fingerprint and prev['status']=='ok':
                validate({'findings':prev['findings']},packet);return prev
        try:
            response=transport(body) if transport else request(body,secret())
            choice=response['choices'][0]
            content=choice['message']['content']
            if choice.get('finish_reason')!='stop' or not isinstance(content,str) or not content.strip():raise ValueError('empty or truncated')
            result=validate(json.loads(content),packet)
            result.update(status='ok',usage=response.get('usage',{}))
        except Exception as e:
            # Never echo provider bodies, credentials or unverified text into logs.
            result=dict(status='unavailable',error=str(e) if type(e)==RuntimeError and str(e).startswith('DeepSeek HTTP ') and str(e)[14:].isdigit() else type(e).__name__,findings=[])
    result.update(hash=fingerprint,model=model)
    save(p,result)
    return result

