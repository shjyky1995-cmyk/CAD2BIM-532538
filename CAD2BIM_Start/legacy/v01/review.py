"""将样题比对结果生成离线校核页，参考答案仅在验算阶段读取。"""
import json,sys,html
from pathlib import Path
out=Path(sys.argv[1])
ev=json.loads((out/'evidence.json').read_text(encoding='utf8'))
check=json.loads((out/'comparison.json').read_text(encoding='utf8'))
s=check['summary']
span=ev['span_mm']
ax=ev['axes']
scale=min(390/span[0],535/span[1])
def xy(x,y):return 82+scale*x,590-scale*y
drawing=[]
for i in [0,1]:
    x,y=xy(span[0]*i,span[1]*i)
    drawing.append(f'<path d="M{x} 24V625 M32 {y}H519" stroke="#91a8be" stroke-dasharray="9 4 2 4" fill="none"/><text x="{x}" y="642">{html.escape(ax[0][i])}</text><text x="20" y="{y+5}">{html.escape(ax[1][i])}</text>')
rows=[]
for r in check['rows']:
    k=r['column']
    x,y,z,u,v,w=ev['boxes_mm'][int(k[1:])-1]
    a,b=xy(x,v);c,d=xy(u,y)
    xy0=xy(x-r['delta_mm'][0],v-r['delta_mm'][4]);xy1=xy(u-r['delta_mm'][3],y-r['delta_mm'][1])
    size=f'{u-x:g} × {v-y:g}'
    msg=f'{k}  {size} mm  |  X {x:g} ～ {u:g}  Y {y:g} ～ {v:g}  Z {z:g} ～ {w:g} mm'
    drawing.append(f'<g data-k="{k}" tabindex="0"><title>{msg}</title><rect x="{a}" y="{b}" width="{c-a}" height="{d-b}"/><rect class="ref" x="{xy0[0]}" y="{xy0[1]}" width="{xy1[0]-xy0[0]}" height="{xy1[1]-xy0[1]}"/><text x="{c+5}" y="{(b+d)/2+4}">{k}</text></g>')
    rows.append(f'<tr tabindex="0" data-k="{k}" data-msg="{msg}"><td>{k}</td><td>{size}</td><td>{z:g}</td><td>{w:g}</td><td>{r["max_mm"]:.3f}</td></tr>')
page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>CAD2BIM · 柱段复核</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#edf2f6;color:#142c44;font:15px/1.6 "Microsoft Yahei",sans-serif;font-variant-numeric:tabular-nums}main{max-width:1170px;margin:auto;padding:24px}header{background:#102d49;color:white;padding:24px 30px;border-top:5px solid #27c1a8}small{letter-spacing:2px;color:#84e0d3}h1{font-size:26px;margin:6px 0 14px}h2{font-size:17px;margin:0 0 12px}strong{font-size:22px}section{display:grid;grid-template-columns:1fr 1.12fr;gap:14px;margin:14px 0}article{background:white;padding:20px;min-width:0}svg{width:100%;max-height:620px}rect{fill:#a0e5d8}.ref{stroke:#115084;stroke-width:1.6;fill:none}text{fill:#244767;font-size:13px;font-weight:600}g,tr{cursor:pointer}g.active rect:first-of-type{fill:#fb9d38}g.active text{fill:#b44914}tr.active{background:#ffedcf}table{width:100%;border-collapse:collapse;text-align:right;font-size:14px}tr{border-bottom:1px solid #e1e8ee}th,td{padding:5px 4px}td:first-child,th:first-child{text-align:left}th{background:#edf4fa}aside{min-height:55px;background:#e6f6f3;padding:10px;color:#145652;margin-top:15px}footer,p{font-size:13px;color:#48627b}footer{padding:5px}p{margin:6px 0}@media(max-width:820px){section{grid-template-columns:1fr}main{padding:10px}article{padding:12px}table{font-size:12px}header{padding:15px}h1{font-size:21px}}
</style><main><header><small>CAD2BIM　 /　 公开样题　 '''+html.escape(out.name)+'''</small><h1>基顶至楼面柱段　·　IFC 回读校核</h1>'''
page+=f"""生成 <strong>{s['output']}</strong> 根　 参考 <strong>{s['reference']}</strong> 根　 误差 ≤ 1 mm <strong>{s['within_1mm']}</strong> 根　 最大偏差 <strong>{s['max_mm']:.3f}</strong> mm</header>
<section><article><h2>柱截面叠合图</h2><p>绿色为生成截面，蓝框为参考外包范围。仅绘定位边轴，图中不含墙梁。</p><svg viewBox="0 0 550 660">{''.join(drawing)}</svg><p>定位跨度　X {span[0]:.0f} mm　 /　Y {span[1]:.0f} mm</p></article>
<article><h2>逐根对照　·　单位 mm</h2><table><thead><tr><th>编号</th><th>截面 X × Y</th><th>底标高</th><th>顶标高</th><th>最大偏差</th></tr></thead><tbody>{''.join(rows)}</tbody></table><aside id="info"></aside><p>点击编号或柱截面，查看六个边界坐标。编号为程序生成的临时编号。</p></article></section>"""
page+='''<footer>本页仅核对跨越 Z = 0 的柱。将导出 IFC 和参考 IFC 解析到世界坐标后，按外包盒六个边界的最大绝对差进行一对一匹配。外包盒相同不代表内部几何完全一致，结果不等同于天池空间采样 F1 或整题成绩。</footer></main>
<script>
let el=[...document.querySelectorAll('[data-k]')];function focusCol(k){el.forEach(n=>n.classList.toggle('active',n.dataset.k===k));document.getElementById('info').textContent=el.find(n=>n.dataset.k===k&&n.dataset.msg).dataset.msg}el.forEach(n=>{for(let e of ['click','focus','mouseenter'])n.addEventListener(e,()=>focusCol(n.dataset.k))});if(el.length)focusCol(el[0].dataset.k)
</script></html>'''
(out/'review.html').write_text(page,encoding='utf8')
