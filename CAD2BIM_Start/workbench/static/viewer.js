import * as T from './three.js'
import {OrbitControls} from './OrbitControls.js'

export const cats={
  beam:['梁',0x547dbc],slab:['板 / 基础 / 屋面',0x98aec3],column:['柱',0x626892],
  wall:['墙',0xe2d4b9],door:['门',0xcb8054],window:['窗 / 幕墙',0x50b8ce],
  stair:['楼梯',0x9c82cc],railing:['栏杆',0x329689]
}
const V=T.Vector3
const groupKey=o=>o.cat+'|'+o.level

export function createViewer(el,onPick,onRotate) {
  const renderer=new T.WebGLRenderer({antialias:true,alpha:true})
  renderer.setPixelRatio(Math.min(devicePixelRatio,2))
  el.append(renderer.domElement)
  const scene=new T.Scene(), camera=new T.OrthographicCamera()
  camera.up.set(0,0,1)
  const controls=new OrbitControls(camera,renderer.domElement)
  controls.zoomToCursor=true
  controls.minZoom=.12
  controls.maxZoom=140
  const ray=new T.Raycaster(), center=new V()
  const clip=new T.Plane(new V(0,0,-1),1e9)
  renderer.clippingPlanes=[clip]
  const models=new T.Group(), reference=new T.Group()
  scene.add(models,reference,new T.HemisphereLight(0xffffff,0xc5d3e9,1.8))
  const sun=new T.DirectionalLight(0xfff8eb,2)
  sun.position.set(6,-4,10)
  scene.add(sun)
  let grid,scale=1,picked,press,queued=false
  function draw(){
    if(queued)return
    queued=true
    requestAnimationFrame(()=>{queued=false;renderer.render(scene,camera)})
  }
  controls.addEventListener('change',draw)
  controls.addEventListener('start',onRotate)
  function resize(){
    const w=el.clientWidth,h=el.clientHeight
    if(!w||!h)return
    renderer.setSize(w,h)
    const half=scale/Math.min(w,h*.83)/2
    Object.assign(camera,{left:-half*w,right:half*w,top:half*h,bottom:-half*h})
    camera.updateProjectionMatrix()
    draw()
  }
  new ResizeObserver(resize).observe(el)
  function view(name){
    const dir={top:[0,-.000001,1],side:[1,0,0],front:[0,-1,0]}[name]||[.86,-1.32,.78]
    camera.position.copy(center).addScaledVector(new V(...dir).normalize(),scale*3)
    camera.near=1
    camera.far=scale*30
    camera.zoom=1
    controls.target.copy(center)
    controls.update()
    resize()
  }
  function dispose(obj){
    obj.removeFromParent()
    obj.traverse(o=>{o.geometry?.dispose();o.material?.dispose()})
  }
  function select(o){
    if(picked)dispose(picked)
    picked=null
    if(o){
      const geo=new T.BufferGeometry()
      geo.setAttribute('position',new T.Float32BufferAttribute(o.v,3))
      geo.setIndex(o.f)
      picked=new T.Mesh(geo,new T.MeshBasicMaterial({color:0xffaf13,side:T.DoubleSide,polygonOffset:true,polygonOffsetUnits:-3,polygonOffsetFactor:-2}))
      picked.userData={item:o}
      scene.add(picked)
    }
    onPick(o)
    draw()
  }
  // Merge by category and storey. Face ranges retain each STEP id for picking.
  function batch(group,items,ref){
    const buckets=new Map()
    for(const o of items){
      const k=groupKey(o)
      if(!buckets.has(k))buckets.set(k,[])
      buckets.get(k).push(o)
    }
    for(const chunk of buckets.values()){
      const pos=[],idx=[],edges=[],ranges=[]
      for(const o of chunk){
        const offset=pos.length/3
        for(const v of o.v)pos.push(v)
        for(const i of o.f)idx.push(i+offset)
        for(const i of o.edges)edges.push(i+offset)
        ranges.push({end:idx.length/3,item:o})
      }
      const geo=new T.BufferGeometry(), vertices=new T.Float32BufferAttribute(pos,3)
      geo.setAttribute('position',vertices)
      geo.setIndex(idx)
      const mat=ref ? new T.MeshBasicMaterial({color:0xef3975,opacity:.13,transparent:true,depthWrite:false,side:T.DoubleSide,polygonOffset:true,polygonOffsetUnits:-2,polygonOffsetFactor:-1})
        : new T.MeshStandardMaterial({color:cats[chunk[0].cat][1],flatShading:true,roughness:.88,side:T.DoubleSide,polygonOffset:true,polygonOffsetFactor:1,polygonOffsetUnits:1})
      const mesh=new T.Mesh(geo,mat)
      mesh.userData={item:chunk[0],ranges}
      const lines=new T.BufferGeometry()
      lines.setAttribute('position',vertices)
      lines.setIndex(edges)
      const wire=new T.LineSegments(lines,new T.LineBasicMaterial({color:ref?0xea2862:0x293e55,transparent:true,opacity:ref ? .75 : .33,depthWrite:false}))
      mesh.add(wire)
      group.add(mesh)
    }
    draw()
  }
  function clear(){
    select(null)
    for(const g of [models,reference])for(const m of [...g.children])dispose(m)
    if(grid)dispose(grid)
    reference.visible=false
  }
  function load(items){
    clear()
    const box=new T.Box3()
    for(const o of items)for(const p of o.box)box.expandByPoint(new V(...p))
    box.getCenter(center)
    scale=box.getSize(new V()).length()*1.12
    grid=new T.GridHelper(scale*3,60,0x9caebb,0xb5c8d8)
    grid.rotation.x=Math.PI/2
    grid.position.set(center.x,center.y,box.min.z-50)
    grid.material.transparent=true;grid.material.opacity=.34;grid.material.depthWrite=false
    scene.add(grid)
    batch(models,items,false)
    view('iso')
    return [Math.floor(box.min.z),Math.ceil(box.max.z)]
  }
  function filter(categories,levels,z,showRef){
    clip.constant=z
    reference.visible=showRef
    const visible=o=>categories.has(o.cat)&&levels.has(o.level)&&o.box[0][2]<=z
    let count=0
    for(const group of [models,reference]){
      for(const mesh of group.children){
        const {item,ranges}=mesh.userData
        mesh.visible=categories.has(item.cat)&&levels.has(item.level)
        if(group===models&&mesh.visible)for(const r of ranges)if(visible(r.item))count++
      }
    }
    if(picked&&!visible(picked.userData.item))select(null)
    draw()
    return count
  }
  el.addEventListener('pointerdown',e=>{press=[e.clientX,e.clientY]})
  el.addEventListener('pointerup',e=>{
    if(e.button!==0||!press||Math.hypot(press[0]-e.clientX,press[1]-e.clientY)>4)return
    const b=el.getBoundingClientRect()
    ray.setFromCamera({x:2*(e.clientX-b.left)/b.width-1,y:1-2*(e.clientY-b.top)/b.height},camera)
    const hit=ray.intersectObjects(models.children.filter(m=>m.visible),false).find(h=>clip.distanceToPoint(h.point)>=0)
    select(hit?.object.userData.ranges.find(r=>hit.faceIndex<r.end)?.item)
  })
  return {load,view,clear,filter,select,addRef:items=>batch(reference,items,true)}
}