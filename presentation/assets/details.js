// Bind only the live deck. Overview clones keep their original navigation.
(()=>{
 const box=document.createElement('dialog')
 box.id='inspect'
 box.innerHTML='<nav></nav><article><img alt="当前样图"><img alt="叠加图" hidden><em hidden></em><input type="range" aria-label="左侧原图，右侧校正" hidden></article>'
 document.body.append(box)
 const bar=box.querySelector('nav'), area=box.querySelector('article')
 const [base,layer,line,slider]=area.children
 slider.oninput=()=>area.style.setProperty('--pos',slider.value+'%')
 area.onpointermove=e=>{
   const r=area.getBoundingClientRect()
   area.style.setProperty('--point',((e.clientX-r.x)/r.width*100)+'% '+((e.clientY-r.y)/r.height*100)+'%')
 }
 area.onclick=e=>{if(e.target!==slider)area.classList.toggle('zoom')}
 for(const type of ['wheel','touchstart','touchend','keydown'])box.addEventListener(type,e=>e.stopPropagation())
 const extras={
   rectify:[['02_quad','四角']],
   fusion:[['04_inliers_2','F003 配准'],['T03weights','T03 权重']],
   order:[['J02_Emodel','UVDoc AB'],['J02_Fmodel','UVDoc BA']],
   real:[['T01_A','T01 首帧'],['T03_A','T03 首帧']]
 }
 // Keep alternate views decoded even if connectivity drops mid-talk.
 const cache=new Map()
 const sources=[...Object.values(extras).flat().map(([name])=>'assets/'+name+'.webp'),
   ...Array.from(document.querySelectorAll('#deck figure img'),im=>im.src)]
 window.detailImagesReady=Promise.all(sources.map(async src=>{
   if(src.startsWith('data:')||location.protocol==='file:')return
   const response=await fetch(src)
   if(response.ok)cache.set(src,URL.createObjectURL(await response.blob()))
 }))
 function open(slide,index){
   const id=slide.dataset.slideId
   const items=Array.from(slide.querySelectorAll('figure img'),im=>[im.src,im.alt.split(' · ')[0]])
   if(id==='order'){items[0][1]='传统 AB';items[1][1]='传统 BA'}
   if(id==='rectify'){items[0][1]='原图';items[1][1]='校正'}
   for(const [name,label] of extras[id]||[])items.push(['assets/'+name+'.webp',label])
   bar.replaceChildren()
   const add=(label,fn)=>{
     const b=document.createElement('button')
     b.textContent=label;b.onclick=fn;bar.append(b);return b
   }
   function show(i,mode='single'){
     base.src=cache.get(items[i][0])||items[i][0]
     layer.hidden=mode==='single'
     line.hidden=slider.hidden=mode!=='split'
     layer.className=mode==='risk'?'risk':'top'
     if(!layer.hidden){const src=items[mode==='risk'?4:1][0];layer.src=cache.get(src)||src}
     if(!slider.hidden){slider.value=50;slider.oninput()}
     Array.from(bar.children).forEach((b,k)=>b.setAttribute('aria-pressed',k===(mode==='single'?i:items.length)))
   }
   items.forEach(([,name],i)=>add(name,()=>show(i)))
   if(id==='rectify')add('拖动对比',()=>show(0,'split'))
   if(id==='fusion')add('不确定区叠加',()=>show(3,layer.hidden?'risk':'single'))
   add('局部放大',()=>area.classList.toggle('zoom'))
   add('关闭 ×',()=>box.close())
   area.classList.remove('zoom')
   show(id==='rectify'?0:index,id==='rectify'?'split':'single')
   box.showModal()
 }
 document.querySelectorAll('#deck .slide').forEach(s=>s.querySelectorAll('figure').forEach((fig,i)=>{
   fig.title='点击放大与切换';fig.onclick=()=>open(s,i)
 }))
})()
