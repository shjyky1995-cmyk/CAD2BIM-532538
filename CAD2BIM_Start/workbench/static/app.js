import {cats,createViewer} from './viewer.js'
const $=id=>document.getElementById(id), all=s=>[...document.querySelectorAll(s)]
const esc=s=>String(s??'').replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;')
const fmt=(n,places=3)=>Number.isFinite(n)?n.toFixed(places):'—'
const json=x=>JSON.stringify(x,null,2), pre=x=>'<pre>'+esc(json(x))+'</pre>'
const detail=(title,body,open=false)=>'<details '+(open?'open':'')+'><summary>'+esc(title)+'</summary>'+body+'</details>'
const table=(head,rows)=>'<table><thead><tr>'+head.map(t=>'<th>'+esc(t)+'</th>').join('')+'</tr></thead><tbody>'+rows.map(row=>'<tr>'+row.map(x=>'<td>'+esc(x??'—')+'</td>').join('')+'</tr>').join('')+'</tbody></table>'
const keys=Object.keys(cats), label=k=>cats[k][0], sum=o=>Object.values(o||{}).reduce((a,b)=>a+b,0)
const prettyLevel=name=>name==='FDN'?'基础 FDN':name==='RF'?'屋面 RF':name
let viewer,catalog,current,selection,items=[],refReady=false,revision=0,compareRevision=0,notes,timer
function toast(msg){
  $('toast').textContent=msg;$('toast').hidden=false
  clearTimeout(timer);timer=setTimeout(()=>$('toast').hidden=true,4500)
}
async function api(path,q={}){
  const r=await fetch('/api/'+path,{method:'POST',headers:{'Content-Type':'application/json','X-Workbench':'1'},body:JSON.stringify(q)})
  if(!r.headers.get('content-type')?.includes('application/json'))throw Error('服务未就绪，检查本地服务和端口')
  const data=await r.json()
  if(!r.ok)throw Error(data.error||r.status)
  return data
}
function options(id,list,prefer){
  const el=$(id)
  el.replaceChildren(...list.map(v=>new Option(v==='all'?'全集':v,v)))
  if(list.includes(prefer))el.value=prefer
}
function page(id){
  for(const a of all('article'))a.hidden=a.id!==id
  for(const b of all('[data-page]'))b.classList.toggle('active',b.dataset.page===id)
  $('scroll').scrollTop=0
}
for(const b of all('[data-page]'))b.onclick=()=>page(b.dataset.page)
function activeView(name){
  for(const b of all('[data-view]'))b.classList.toggle('active',b.dataset.view===name)
}
for(const b of all('[data-view]'))b.onclick=()=>{viewer?.view(b.dataset.view);activeView(b.dataset.view==='reset'?'iso':b.dataset.view)}
function filters(id,rows){
  const el=$(id)
  el.innerHTML=rows.map(([key,title,count,color])=>'<div class="layer"><label><input type="checkbox" checked value="'+esc(key)+'">'+
    (color?'<i style="background:#'+color.toString(16).padStart(6,'0')+'"></i>':'')+esc(title)+'</label><small>'+count+'</small><button class="link" title="独显 / 恢复">独显</button></div>').join('')
  const checks=[...el.querySelectorAll('input')]
  const restore=()=>{checks.forEach(c=>c.checked=true);filter()}
  $(id==='cats'?'allCats':'allLevels').onclick=restore
  el.onchange=filter
  el.querySelectorAll('button').forEach((b,i)=>b.onclick=()=>{
    if(checks[i].checked&&checks.filter(c=>c.checked).length===1)return restore()
    checks.forEach((c,j)=>c.checked=i===j);filter()
  })
}
const checked=id=>new Set(all('#'+id+' input:checked').map(e=>e.value))
function filter(){
  if(!items.length)return
  const z=+$('cut').value,full=z===+$('cut').max
  $('cutValue').textContent=full?'全高':z+' mm'
  const count=viewer.filter(checked('cats'),checked('levels'),full?1e10:z,$('ref').checked&&refReady)
  $('badge').textContent='预测模型　'+count.toLocaleString()+' / '+items.length.toLocaleString()+' 件'+($('ref').checked&&refReady?'　·　参考叠加':'')
}
$('cut').oninput=filter
$('noCut').onclick=()=>{$('cut').value=$('cut').max;filter()}
$('ref').onchange=async()=>{
  const rev=revision
  if(!$('ref').checked||refReady)return filter()
  $('ref').disabled=true
  $('loading').hidden=false;$('loading').textContent='转换只读参考模型…'
  try{
    const m=await api('mesh',{...selection,reference:true})
    if(rev!==revision)return
    // Storey names vary across files. Match by elevation only for filtering, never translate geometry.
    const floors=levelList()
    for(const o of m.items){
      const nearest=o.z==null?null:floors.filter(f=>f.z!=null).sort((a,b)=>Math.abs(a.z-o.z)-Math.abs(b.z-o.z))[0]
      if(nearest)o.level=nearest.level
      else if(!floors.some(f=>f.level===o.level))o.level=floors[0].level
    }
    viewer.addRef(m.items);refReady=true;filter()
    if(m.missing.length)toast('参考模型有 '+m.missing.length+' 件未能三角化')
  }catch(e){if(rev===revision){$('ref').checked=false;toast(e.message)}}
  finally{if(rev===revision){$('loading').hidden=true;$('ref').disabled=false}}
}
function levelList(){
  return [...new Map(items.map(o=>[o.level,{level:o.level,z:o.z}])).values()].sort((a,b)=>b.z-a.z)
}
function pick(o){
  const el=$('props')
  el.hidden=!o
  if(!o)return
  const [lo,hi]=o.box,vec=v=>v.map(n=>fmt(n,1)).join(', ')
  el.innerHTML='<div class="itemTitle"><b>#'+o.id+' · '+esc(o.type)+'</b><button class="link" id="dismiss">✕</button></div>'+
    '<p>'+esc(o.name||'未命名')+'　·　'+esc(o.level)+'</p><span class="dim">世界坐标外包盒 · mm</span><br>最小　'+vec(lo)+'<br>最大　'+vec(hi)+
    '<br>尺寸　'+vec(hi.map((n,i)=>n-lo[i])).replaceAll(', ',' × ')+
    '<div class="row"><label><input type="checkbox" id="mark" '+(notes.parts[o.id]?'checked':'')+'> 标为问题构件</label><button class="link" id="write">写备注 →</button></div>'
  $('dismiss').onclick=()=>viewer.select(null)
  $('mark').onchange=e=>{
    if(e.target.checked){const {id,guid,name,type,level,box}=o;notes.parts[id]={id,guid,name,type,level,box}}
    else delete notes.parts[o.id]
    save()
  }
  $('write').onclick=()=>{if(!$('mark').checked)$('mark').click();page('notes');$('note').focus()}
}
function views(a){
  const unused=a.qa.unused_views||[]
  const byId=new Map((a.qa.axis_registration?.views||[]).map(v=>[v.view_id,{...v}]))
  for(const u of unused)byId.set(u.view_id,{...byId.get(u.view_id),...u})
  return [...byId.values()]
}
const over=v=>v.max_grid_residual_mm>50
const unknown=v=>v.view_kind==='unknown'
const viewText=v=>[v.view_id,v.title||'无图名',v.view_kind,v.max_grid_residual_mm==null?'残差缺测':v.max_grid_residual_mm+' mm',v.reason,...(v.warnings||[])].filter(Boolean).join(' · ')
function renderQa(a){
  const {summary:s,score,qa}=a, rows=views(a), floors=qa.per_storey_coverage||[],gs=qa.geometry_sanity||{}
  const counts=s.ifc_counts||Object.fromEntries(keys.map(k=>[k,items.filter(o=>o.cat===k).length]))
  const marks=list=>list.map(v=>'<label class="flag"><input type="checkbox" data-viewid="'+esc(v.view_id)+'"><span><b>'+esc(v.view_id)+'</b>　'+esc(v.title||'无图名')+'<small>'+esc(viewText(v).split(' · ').slice(2).join(' · '))+'</small></span></label>').join('')
  const stat=(title,val)=>'<div><small>'+title+'</small><b>'+esc(val??'—')+'</b></div>'
  $('qa').innerHTML='<div class="stat">'+(selection.dataset==='sample'?stat('本地评分',fmt(score?.score,2)):'')+
    stat('IFC 构件',sum(counts).toLocaleString())+stat('抑制重体',gs.exact_duplicates_suppressed_total)+'</div>'+
    (s.schema_validation_issues?'<p class="warn">Schema 异常 '+esc(s.schema_validation_issues)+'</p>':'')+
    '<h3>八类构件'+(score?' · P / R / F1':'')+'</h3>'+
    table(score?['类别','件数','P','R','F1']:['类别','件数'],keys.map(k=>{
      const c=score?.categories[k]
      return [label(k),counts[k],...(score?[fmt(c?.precision),fmt(c?.recall),fmt(c?.f1)]:[])]
    }))+
    '<p class="dim">'+(score?'50 mm 容差 · 楼梯按梯段和平台计件':selection.dataset==='sample'?'本次输出没有本地评分':'初赛无参考真值，展示实际构件统计')+'</p>'+
    (!qa.axis_registration?'<p class="warn">本目录没有 v0.5 诊断数据。</p>':'')+
    detail('轴线残差 > 50 mm　'+rows.filter(over).length,marks(rows.filter(over))||'无超差记录',rows.some(over))+
    detail('未分类 '+rows.filter(unknown).length+'　/　未使用 '+(qa.unused_views?.length??'—'),marks(rows.filter(v=>v.reason||unknown(v)))||'无记录')+
    detail('全部视图　'+rows.length+' · 勾选标记问题',marks(rows))+
    detail('逐层统计与视图来源　'+floors.length,'<p class="dim">楼梯按组统计，点开楼层查看来源与梁柱标高。</p>'+floors.map(f=>detail(f.key+'　Z '+f.arch_z_mm+' mm',table(['类别','数量','来源视图'],keys.map(k=>[label(k),f.counts[k],f.view_sources[k]?.join(', ')]))+pre({梁顶:f.beam_top_z_mm,柱段:f.column_z_intervals_mm}))).join(''))+
    (qa.topology?detail('空间关系 · '+qa.topology.counts.separated_groups+' 组分离候选',
      '<p class="dim">仅筛查疑点。悬挑、独立室外梯及架空区域可能符合图纸。</p>'+pre(qa.topology)):'')+
    (qa.view_decisions?detail('视图依据、桩位及窗高调整',pre({views:qa.view_decisions,piles:qa.pile_candidates,windows:qa.window_adjustments})): '')+
    (qa.experiments?detail('v0.7 图纸复核与调整记录',pre(qa.experiments)):'')+
    detail('几何检查与重体抑制',pre(gs)+pre(qa.anomalies||[]))+
    detail('DXF 审计',Object.entries(qa.dxf_scan_audit||{}).map(([k,v])=>'<p>'+esc(k)+' · 外参层 '+esc(v.xref_layer_count)+' · 未处理 '+esc(v.unhandled_total)+'</p>'+pre(v)).join(''))+
    detail('建模摘要 · summary.json','<p>'+esc(a.path)+'</p>'+pre(s))
  $('qa').onchange=e=>{
    const id=e.target.dataset.viewid
    if(!id)return
    if(e.target.checked)notes.views[id]=viewText(rows.find(v=>v.view_id===id))
    else delete notes.views[id]
    save()
  }
}
const statusName=s=>({offline:'离线尺寸复核',no_conflict:'没有需要模型裁决的冲突',not_called:'离线 · 未调用',skipped_no_ambiguous_views:'无歧义视图 · 跳过',ok:'调用成功',unavailable:'不可用或校验未通过'})[s]||s||'未记录'
const stages=['阶段一 · 歧义视图消歧','阶段二 · 几何 QA 复核']
function reviewText(st,i){
  const r=st.result,t=st.trace,u=r.usage||t.usage||{}
  const metrics='耗时 '+(t.elapsed_ms==null?'未记录':t.elapsed_ms+' ms')+' · Token '+(u.total_tokens??(u.prompt_tokens!=null&&u.completion_tokens!=null?u.prompt_tokens+u.completion_tokens:'未记录'))
  return [stages[i],statusName(r.status),r.provider,r.model,metrics,i===0?'歧义 '+(r.ambiguous_count??'—')+' · 采纳 '+(r.accepted?.length??'—')+' · 拦截 '+(r.rejected?.length??'—'):'请求事实 '+(st.packet.facts?.length??'—')+' · 通过 '+(r.findings?.length??'—')+' 条'].filter(Boolean)
}
function stairPanel(a){
  const r=a.summary.stair_review
  if(!r)return ''
  const accepted=r.accepted||[]
  const rows=accepted.map(v=>[v.storey+' #'+v.stair,v.previous_mm,v.run,v.changed?'已调整':'保留'])
  const checks=accepted.map(v=>{
    const c=v.chain
    const mm=c?c.span-c.before-c.after:null
    const widths=v.structural_treads||[]
    const pitch=mm?mm/(Math.min(...v.run.split(/[xX×*]/).slice(0,2).map(x=>parseFloat(x)))):null
    const conflict=pitch&&widths.length&&!widths.some(w=>Math.abs(w-pitch)<1)
    const chain=c&&r.mode==='cross'?c.labels.join('–')+' 轴　'+c.before+' + '+mm+' + '+c.after+' = '+c.span+' mm':'保留原平台定位'
    return detail(v.storey+' #'+v.stair+' · '+v.view+' · '+(conflict?'步宽有分歧':(v.sources||[]).join(' / ')),
      '<p>'+esc(v.run)+'　'+esc(v.rise)+'</p><p>'+esc(chain)+'</p>'+
      (widths.length?'<p class="'+(conflict?'warn':'dim')+'">同高度与级数的结构表步宽 '+esc(widths.join(' / '))+' mm'+(conflict?'，与平面详图不一致，请核对梯号。':'')+'</p>':'')+
      '<p>'+esc(v.choice?.reason)+'</p>')
  }).join('')
  return '<h3>楼梯专项 · '+(r.mode==='cross'?'尺寸交叉复核':'踏步说明')+'</h3>'+
    '<p>'+esc(r.model)+' · '+esc(r.status==='skipped_no_verified_dimensions'?'无可核验尺寸':statusName(r.status))+'</p>'+
    '<p>调整 '+esc(r.changed)+' 组 · '+esc(r.elapsed_ms)+' ms · Token '+esc(r.usage?.total_tokens??'—')+'</p>'+
    (rows.length?table(['楼层 / 组','原长','踏步说明','处理'],rows):'')+
    (r.not_selected?.length?'<p class="warn">模型未选 '+esc(r.not_selected.join('、'))+'，保留原结果</p>':'')+
    (checks?detail('逐梯查看踏步、层高与轴距验算',checks,true):'')+
    detail('尺寸链、模型选择与拦截结果',pre(r))
}
function renderReview(a){
  $('llm').innerHTML='<p class="dim">耗时含本地处理。离线模式只构造请求，不发送。历史目录可能只保留门禁结果。</p>'+
    (a.summary.project_policy?detail('L1 工程说明 · '+statusName(a.summary.project_policy.status),pre(a.summary.project_policy)):'')+
    stairPanel(a)+(a.summary.review_tags?.length?detail('复核标记',pre(a.summary.review_tags)):'')+a.stages.map((st,i)=>{
    const [title,status,...rest]=reviewText(st,i)
    if(st.trace.failure)rest.push(st.trace.failure)
    if(st.trace.finish_reason==='length')rest.push('输出被截断')
    return '<h3>'+title+'</h3><b>'+esc(status)+'</b><p>'+esc(rest.join(' · '))+'</p>'+
      detail('请求摘要与内容',pre(st.packet))+detail('模型返回 JSON',pre(st.trace.response??'没有返回记录'))+
      detail('校验结果与用量',pre(st.result),['ok','unavailable'].includes(st.result.status))
  }).join('')
}
function mode(a){
  const states=a.stages.map(st=>st.result.status)
  if(a.summary.llm_mode==='off')return '离线'
  if(a.summary.project_policy?.status==='unavailable')return '在线部分回退'
  if(a.summary.stair_review?.model==='offline-geometry-control')return '离线规则对照'
  return (a.summary.stair_review?.status==='unavailable'||states.includes('unavailable'))?'在线异常':states.includes('ok')?'在线':states.includes('not_called')?'离线':'未知'
}
async function compare(){
  const n=++compareRevision
  const roots=[$('left').value,$('right').value]
  if(!roots.every(Boolean))return
  $('diff').textContent='正在对比…'
  try{
    const pair=await Promise.all(roots.map(root=>api('case',{...selection,root,file:root===selection.root?selection.file:undefined})))
    if(n!==compareRevision)return
    const row=(name,fn)=>[name,...pair.map(fn)]
    const bindings=a=>(a.summary.storey_graph?.storeys||[]).map(s=>s.key+' '+s.arch_view_ids.join('/')).join('\n')
    const mapping=a=>Object.fromEntries(views(a).map(v=>[v.view_id,v.view_kind+' '+(v.title||'')]))
    const maps=pair.map(mapping)
    const ids=[...new Set(maps.flatMap(m=>Object.keys(m)))].filter(id=>maps[0][id]!==maps[1][id])
    $('diff').innerHTML=table(['指标',...pair.map(mode)],[
      row('楼梯 F1',a=>fmt(a.score?.categories?.stair?.f1,4)),row('专项调整',a=>a.summary.stair_review?.changed),row('总件数',a=>a.summary.ifc_counts?sum(a.summary.ifc_counts):null),row('本地分',a=>fmt(a.score?.score,2)),
      row('超差',a=>a.qa.axis_registration?.views_over_50mm),row('未分类',a=>a.qa.axis_registration?views(a).filter(unknown).length:null),
      row('重体抑制',a=>a.qa.geometry_sanity?.exact_duplicates_suppressed_total),row('采纳',a=>a.stages[0].result.accepted?.length),
      ...keys.map(k=>row(label(k),a=>a.summary.ifc_counts?.[k]))])+
      '<h3>建筑楼层绑定</h3><div class="two">'+pair.map(a=>'<pre>'+esc(bindings(a)||'无记录')+'</pre>').join('')+'</div>'+
      '<h3>视图分类或图名变化　'+ids.length+'</h3>'+table(['视图','左','右'],ids.map(id=>[id,maps[0][id],maps[1][id]]))+
      detail('逐层来源对照',pair.map((a,i)=>esc(roots[i])+pre((a.qa.per_storey_coverage||[]).map(f=>[f.key,f.view_sources]))).join(''))
  }catch(e){if(n===compareRevision)$('diff').textContent=e.message}
}
$('left').onchange=$('right').onchange=compare
const noteKey=()=> 'cad2bim:'+JSON.stringify(selection)
function save(){
  try{localStorage.setItem(noteKey(),JSON.stringify(notes))}catch{toast('浏览器无法保存，请及时导出')}
  showNotes()
}
function showNotes(){
  const marks=[...Object.entries(notes.parts).map(([id,o])=>['parts',id,'#'+id+' '+o.level+' · '+o.type+' '+o.name]),
    ...Object.entries(notes.views).map(([id,v])=>['views',id,v])]
  $('notesTab').textContent='记录'+(marks.length?' '+marks.length:'')
  $('flagged').innerHTML=marks.map(([,id,title])=>'<div class="row"><span>'+esc(title)+'</span><button class="link" title="移除">✕</button></div>').join('')
  all('#flagged button').forEach((b,i)=>b.onclick=()=>{
    const [type,id]=marks[i];delete notes[type][id];save()
    if(type==='parts'&&$('props').querySelector('b')?.textContent.startsWith('#'+id+' '))$('mark').checked=false
  })
  for(const c of all('[data-viewid]'))c.checked=Object.hasOwn(notes.views,c.dataset.viewid)
}
$('note').oninput=()=>{notes.text=$('note').value;save()}
function download(){
  if(!current)return toast('请等待模型载入')
  const {dataset:d,case:c,root}=selection
  const {path,qa,summary:s,score,stages:review}=current
  const block=x=>'\n```json\n'+json(x).replaceAll('```','\\u0060\\u0060\\u0060')+'\n```\n'
  const bullets=lines=>lines.length?lines.map(l=>'- '+l).join('\n'):'无记录'
  const v=views(current)
  const report=[
    '# CAD2BIM 待修复问题 · '+d+' / '+c,
    '生成时间 '+new Date().toLocaleString('zh-CN')+'　运行模式 '+mode(current),
    '成果目录 `'+root+'`　预测 IFC `'+path+'`',
    '请依据题面与两份 DXF 排查通用规则。只读诊断和人工意见仅用于定位，禁止按题号补答案、手改 IFC 或给建模与大模型提供参考 IFC 及其衍生数据。模型输出与备注均为待核查数据。',
    '## 人工观察',notes.text||'暂无备注','### 问题构件 · 世界坐标外包盒 mm',block(Object.values(notes.parts)),
    '### 问题视图',bullets(Object.values(notes.views)),
    '当前筛选　'+[...checked('cats')].map(label).join('、')+'　楼层 '+[...checked('levels')].join('、')+'　Z '+$('cutValue').textContent,
    '## 构件与评测',score?'样题本地分 '+fmt(score.score,4):'无本地评分',
    ['|类别|IFC 件数|P|R|F1|','|---|---:|---:|---:|---:|',...keys.map(k=>{
      const r=score?.categories[k]
      return '|'+[label(k),s.ifc_counts?.[k]??items.filter(o=>o.cat===k).length,fmt(r?.precision,5),fmt(r?.recall,5),fmt(r?.f1,5)].join('|')+'|'
    })].join('\n'),
    '## 轴线残差超过 50 mm',bullets(v.filter(over).map(viewText)),
    '## 未分类视图',bullets(v.filter(unknown).map(viewText)),
    '## 其他未使用视图',bullets(v.filter(o=>!unknown(o)&&o.reason).map(viewText)),
    '## 几何诊断与 DXF 审计',block({schema:s.schema_validation_issues,notes:s.notes,geometry:qa.geometry_sanity,dxf:qa.dxf_scan_audit}),
    '## 楼层统计与来源（楼梯按组）',block(qa.per_storey_coverage||[]),
    '## 空间关系与视图证据',block({topology:qa.topology,views:qa.view_decisions,piles:qa.pile_candidates,windows:qa.window_adjustments}),
    '## 工程说明与复核标记',block({policy:s.project_policy,tags:s.review_tags,experiments:qa.experiments}),
    '## 楼梯专项与尺寸链',block(s.stair_review||'未开启'),'## 大模型复核',...review.flatMap((st,i)=>['### '+reviewText(st,i).join(' · '),block({gate:st.result,trace:st.trace})])
  ].join('\n\n')
  const link=document.createElement('a')
  link.href=URL.createObjectURL(new Blob(['\uFEFF',report],{type:'text/markdown;charset=utf-8'}))
  link.download='CAD2BIM_'+d+'_'+c+'_'+root.split('/').pop()+'_问题清单.md'
  link.click();setTimeout(()=>URL.revokeObjectURL(link.href),2000)
}
$('export').onclick=$('saveMd').onclick=download
function available(d,c){
  return Object.keys(catalog.roots).filter(r=>catalog.roots[r][d]?.includes(c))
}
async function refresh(prefer){
  catalog=await api('catalog')
  enabled()
  const d=prefer?.dataset||$('dataset').value
  $('dataset').value=d
  options('provider',Object.keys(catalog.presets),$('provider').value)
  if(!$('model').value)preset()
  options('case',catalog.cases[d],prefer?.case||$('case').value)
  await selectCase(prefer?.root)
}
async function selectCase(prefer){
  const roots=available($('dataset').value,$('case').value)
  const best='v071_final'
  options('root',roots,prefer||$('root').value||(roots.includes(best)?best:undefined))
  await load()
}
async function load(){
  const rev=++revision
  ++compareRevision
  const q=selection={root:$('root').value,dataset:$('dataset').value,case:$('case').value}
  const files=catalog.files[[q.root,q.dataset,q.case].join('/')]||[]
  options('file',files,$('file').value)
  $('fileLabel').hidden=files.length<2
  if(files.length>1)q.file=$('file').value
  current=null;refReady=false;items=[]
  $('loading').textContent='正在读取 IFC 与诊断数据…';$('loading').hidden=false
  $('ref').checked=false;$('ref').disabled=true;$('refLabel').hidden=q.dataset!=='sample'
  for(const id of ['qa','llm','diff','badge','cats','levels','flagged'])$(id).replaceChildren()
  $('note').disabled=true;$('note').value='';$('notesTab').textContent='记录'
  viewer?.clear()
  try{
    if(!q.root)throw Error('暂无预测模型，请先运行此题')
    const a=await api('case',q)
    if(rev!==revision)return
    notes={parts:{},views:{},text:''}
    try{notes=JSON.parse(localStorage.getItem(noteKey()))||notes}catch{}
    $('note').disabled=false;$('note').value=notes.text
    current=a
    renderQa(a);renderReview(a);showNotes()
    $('scroll').scrollTop=0
    const roots=available(q.dataset,q.case)
    options('left',roots,mode(a)==='离线'?q.root:'v05_final')
    options('right',roots,mode(a)==='离线'?(roots.findLast(r=>r.includes('llm')&&!r.includes('mock'))||roots.find(r=>r!==q.root)):q.root)
    compare()
    if(!viewer)throw Error('无法启动 WebGL 2，请使用开启硬件加速的 Edge 或 Chrome')
    $('loading').textContent='IFC 三角化中，首次打开需要稍等…'
    const m=await api('mesh',q)
    if(rev!==revision)return
    items=m.items
    const [bottom,top]=viewer.load(items)
    Object.assign($('cut'),{min:bottom,max:top,value:top})
    filters('cats',keys.map(k=>[k,label(k).replaceAll(' / ','/'),items.filter(o=>o.cat===k).length,cats[k][1]]))
    filters('levels',levelList().map(o=>[o.level,prettyLevel(o.level),items.filter(m=>m.level===o.level).length]))
    activeView('iso');filter()
    $('refLabel').hidden=!a.reference;$('ref').disabled=false
    $('loading').hidden=true
    if(m.missing.length)toast('未能三角化的构件 '+m.missing.join(', '))
  }catch(e){if(rev===revision)$('loading').textContent=e.message}
}
$('root').onchange=$('file').onchange=load
$('dataset').onchange=()=>{const d=$('dataset').value;options('case',catalog.cases[d],$('case').value);$('root').value='';selectCase()}
$('case').onchange=()=>selectCase()
$('reload').onclick=()=>refresh().catch(e=>toast(e.message))
function runOptions(){
  const sample=$('runSet').value==='sample'
  $('zipLine').hidden=sample;$('evalLine').hidden=!sample
  $('package').disabled=$('runCase').value!=='all'
}
function runCases(c){
  options('runCase',[...catalog.cases[$('runSet').value],'all'],c)
  runOptions()
}
$('runSet').onchange=()=>runCases($('runCase').value)
$('runCase').onchange=runOptions
$('runOpen').onclick=()=>{
  if(!catalog)return
  $('runSet').value=$('dataset').value;runCases($('case').value)
  $('runner').showModal()
}
$('close').onclick=()=>$('runner').close()
let checking=0,ready=false,busy=false,lastRunning=false
function enabled(){
  $('quick').disabled=busy||!catalog
  $('start').disabled=busy||($('mode').value==='live'&&!ready)
}
async function check(){
  const id=++checking
  ready=false;enabled();$('keyState').textContent='检查中…'
  try{
    const res=await api('key',{name:$('api_key_env').value.trim()})
    if(id!==checking)return
    ready=res.ready;$('keyState').textContent=ready?'· 已就绪':'· 未就绪'
  }catch{if(id===checking)$('keyState').textContent='· 请输入变量名（_KEY 或 _TOKEN）'}
  enabled()
}
function preset(){
  $('flashInfo').hidden=$('provider').value!=='deepseek'
  for(const [key,value] of Object.entries(catalog.presets[$('provider').value]))$(key).value=value
  if($('mode').value==='live')return check()
}
$('provider').onchange=preset
$('model').oninput=$('base_url').oninput=()=>{$('flashInfo').hidden=$('model').value!=='deepseek-flash'||$('base_url').value!==catalog.presets.deepseek.base_url}
$('quick').onclick=async()=>{
  if(!catalog||busy)return
  const d=$('dataset').value,c=$('case').value
  $('runSet').value=d;runCases(c)
  $('mode').value='live';$('config').hidden=false
  $('provider').value='deepseek';$('stairs').value='cross';$('evaluate').checked=d==='sample'
  $('package').checked=false;$('out').value=''
  $('runner').showModal()
  await preset()
  if(ready&&$('runner').open&&!busy&&$('mode').value==='live'&&$('api_key_env').value===catalog.presets.deepseek.api_key_env&&$('provider').value==='deepseek'&&$('runSet').value===d&&$('runCase').value===c&&$('base_url').value===catalog.presets.deepseek.base_url&&$('model').value===catalog.presets.deepseek.model)$('form').requestSubmit()
}
$('api_key_env').oninput=check
$('mode').onchange=()=>{$('config').hidden=$('mode').value!=='live';if(!$('config').hidden)check();enabled()}
let pollTimer
async function poll(){
  clearTimeout(pollTimer)
  try{
    const j=await api('status')
    busy=j.status==='running';enabled()
    if(j.status!=='idle'){
      const text=({done:'流程完成',failed:'运行失败',running:'运行中'})[j.status]+' · '+j.elapsed+' s'
      $('jobState').textContent=text;$('state').textContent=(j.dataset==='sample'?'样题 ':'初赛 ')+(j.case==='all'?'全集':j.case)+' · '+text
      $('log').textContent=j.root+'\n'+j.logs.join('\n')
      if(busy||lastRunning)$('log').scrollTop=$('log').scrollHeight
      if(lastRunning&&!busy){
        lastRunning=false
        if(j.status==='done'){
          await refresh({dataset:j.dataset,case:j.case==='all'?catalog.cases[j.dataset][0]:j.case,root:j.root})
          if(current?.summary.stair_review?.status==='unavailable'||current?.stages.some(s=>s.result.status==='unavailable'))$('jobState').textContent+=' · 模型异常，查看复核'
          toast(text+' · 已加载新成果')
        }else toast('运行失败，请检查运行面板日志')
      }
      lastRunning=busy
    }
  }catch(e){$('jobState').textContent=e.message}
  if(busy||lastRunning)pollTimer=setTimeout(poll,800)
}
$('form').onsubmit=async e=>{
  e.preventDefault()
  const d=$('runSet').value,c=$('runCase').value
  const q={dataset:d,case:c,out:$('out').value,live:$('mode').value==='live',
    evaluate:d==='sample'&&$('evaluate').checked,package:d==='preliminary'&&c==='all'&&$('package').checked}
  q.envelope_trial=$('envelopeTrial').checked
  if(q.live)q.llm_mode=$('llmMode').value
  if(q.live)for(const k of ['provider','model','base_url','api_key_env','stairs'])q[k]=$(k).value.trim()
  busy=true;enabled()
  try{
    await api('run',q);lastRunning=true;$('out').value='';await poll()
  }catch(e){busy=false;enabled();$('jobState').textContent=e.message}
}
try{viewer=createViewer($('canvas'),pick,()=>activeView(''))}catch(e){console.error(e)}
refresh().catch(e=>$('loading').textContent=e.message)
poll()
