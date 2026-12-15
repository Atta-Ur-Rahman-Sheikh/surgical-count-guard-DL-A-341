export default function({parentElement, data, setTriggerValue}) {
 const root = parentElement.querySelector('#cg')
 if (!root) return
 root.querySelectorAll('[data-page]').forEach(button=>{
   button.disabled=data.running && button.dataset.page!=='video'
   button.title=button.disabled?'Stop the video to switch views':''
 })
 root.sendScan=setTriggerValue
 if (root.dataset.ready) {
   root.receiveScan(data.answer)
   return
 }
 root.dataset.ready = 'true'
 const $ = sel => root.querySelector(sel)
 const all = sel => [...root.querySelectorAll(sel)]
 const icon = name => '<svg aria-hidden="true"><use href="#'+name+'"/></svg>'
 const show = id => {
   all('main').forEach(section => section.hidden = section.id !== id)
   all('nav button').forEach(btn => {
     if (btn.dataset.page === id) btn.setAttribute('aria-current','page')
     else btn.removeAttribute('aria-current')
   })
   document.body.classList.toggle('video-mode',id==='video')
 }
 all('[data-page]').forEach(btn=>btn.onclick=()=>show(btn.dataset.page))
 show(data.running || document.body.classList.contains('video-mode')?'video':'count')
 const radial = '<svg class="radial" viewBox="0 0 100 100" aria-hidden="true"><circle cx="50" cy="50" r="38" stroke="currentColor" stroke-width="14" stroke-dasharray="1 3.974" opacity=".7"/><path stroke="currentColor" stroke-width="2" d="M50 36v28M36 50h28"/></svg>'
 const motion = matchMedia('(prefers-reduced-motion: reduce)')
 function reveal(el){
   el.scrollIntoView({block:'nearest',behavior:motion.matches?'instant':'smooth'})
 }
 function pulse(el){
   if(!motion.matches) el.animate([{opacity:.5,transform:'translateY(3px)'},{opacity:1,transform:'none'}],{duration:210})
 }
 const verdict = $('#verdict')
 const message = $('.message')
 function status(text,tone){
   const guidance=tone==='idle'
   $('#hint').textContent=guidance?text:''
   verdict.hidden=guidance
   message.textContent=guidance?'':text
   verdict.dataset.tone=tone
 }
 let verified=false
 const complete = input => input.value!=='' && input.validity.valid
 function refresh(confirm=false){
   verified=confirm===true
   const before=pictures.before.zone.classList.contains('filled')
   const after=pictures.after.zone.classList.contains('filled')
   const started=all('.row input').some(i=>i.value!==''||i.validity.badInput)
   let answered=0, missing=0, extra=0, total=0, invalid=false
   for(const row of rows){
     const [a,b]=row.querySelectorAll('input')
     for(const input of [a,b]){
       const pic=pictures[input.dataset.stage]
       input.disabled=pic.pending || !pic.zone.classList.contains('filled')
       const original=input.dataset.detected
       input.parentElement.classList.toggle('edited',original!==undefined && input.value!==original)
       input.title=original===undefined?'Manual entry':'YOLO11s V2 estimate: '+original
       input.previousElementSibling.disabled=input.disabled || (complete(input) && +input.value===0)
       input.nextElementSibling.disabled=input.disabled || +input.value>=9999
       input.setAttribute('aria-invalid',String(!input.validity.valid))
       invalid ||= !input.validity.valid
     }
     const ready=complete(a)&&complete(b)
     const delta=ready ? +b.value - +a.value : null
     const change=row.querySelector('.delta')
     row.classList.toggle('missing',delta<0)
     row.classList.toggle('extra',delta>0)
     change.textContent=!ready?'—':delta===0?'✓':delta>0?'+'+delta:'−'+Math.abs(delta)
     change.setAttribute('aria-label',!ready?'Uncounted':delta===0?'Match':Math.abs(delta)+(delta>0?' extra':' missing'))
     if(ready){
       answered++
       total+=+a.value
       missing+=Math.max(0,-delta)
       extra+=Math.max(0,delta)
     }
   }
   const full=answered===rows.length
   $('#clear').disabled=!before&&!after&&!started
   $('#zeros').disabled=!(before&&after)||!started||full||invalid
   $('#next').disabled=full||!(before||after)
   const edits=all('.quantity.edited').length
   $('#progress').textContent=answered+' / '+rows.length+' classes'+(edits?' · '+edits+' edited':'')
   $('.meter div').style.transform='scaleX('+answered/rows.length+')'
   for (const [id,done] of Object.entries({before,after,tally:verified})){
     const step=$('#s-'+id)
     step.classList.toggle('done',done)
     step.setAttribute('aria-label',step.textContent+(done?', complete':', incomplete'))
     if(id===(!before?'before':!after?'after':'tally'))step.setAttribute('aria-current','step')
     else step.removeAttribute('aria-current')
   }
   const pending=pictures.before.pending||pictures.after.pending
   $('#zeros').disabled ||= !!pending
   $('#next').disabled ||= !!pending
   $('#verify').hidden=!full||verified||!!pending
   $('#export').hidden=!verified
   const differences=[]
   if(missing)differences.push(missing+' missing')
   if(extra)differences.push(extra+' extra')
   const issues=differences.join(' · ')
   const totals=total+' before · '+(total-missing+extra)+' after'
   $('#summary').textContent=totals+' · '+(issues||(!total?'Empty inventory':'All counts match'))
   if(pending)status('Counting instruments…','idle')
   else if(invalid)status('Use whole numbers from 0 to 9999.'+(issues?' Other rows show '+issues:''),'unsure')
   else if(issues)status((full?(verified?'Reviewed · ':'Check counts · ')+totals+' · ':'Review ')+issues+(full?'':' · '+(rows.length-answered)+' rows left'),'missing')
   else if(!before||!after)status('Add the '+(!before?'before':'after')+' photo to '+(!before?'begin.':'continue.'),'idle')
   else if(!full)status('Count each row. Enter 0 for absent instruments.','idle')
   else if(!total)status('Empty inventory · Check both photos and the entered counts.','unsure')
   else if(!verified)status(totals+' · Counts agree. Check every row.','draft')
   else status('✓ All counts match · '+totals+' · Reviewed','match')
 }
 const pictures={}
 // One request at a time: Streamlit can merge rapid events on the same trigger.
 let active=null
 function pump(){
   if(active)return
   const pic=Object.values(pictures).find(p=>p.pending)
   if(!pic)return
   const id=crypto.randomUUID?.() || crypto.getRandomValues(new Uint32Array(4)).join('-')
   const timer=setTimeout(()=>root.receiveScan({id,error:true}),60000)
   active={pic,id,timer,generation:pic.generation}
   try{
     const img=pic.zone.querySelector('img')
     const ratio=Math.min(1,1600/Math.max(img.naturalWidth,img.naturalHeight))
     const canvas=document.createElement('canvas')
     canvas.width=Math.max(1,Math.round(img.naturalWidth*ratio))
     canvas.height=Math.max(1,Math.round(img.naturalHeight*ratio))
     canvas.getContext('2d').drawImage(img,0,0,canvas.width,canvas.height)
     root.sendScan('scan',{id,jpeg:canvas.toDataURL('image/jpeg',.94).split(',')[1]})
   }catch{root.receiveScan({id,error:true})}
 }
 function paint(pic){
   const img=pic.zone.querySelector('img')
   img.src=pic.marked&&pic.showBoxes?pic.marked:pic.original
   pic.toggle.textContent=pic.showBoxes?'Hide boxes':'Show boxes'
   pic.toggle.hidden=!pic.marked
 }
 function annotate(pic,boxes){
   const img=pic.zone.querySelector('img')
   const canvas=document.createElement('canvas')
   const scale=1600/Math.max(img.naturalWidth,img.naturalHeight)
   const w=canvas.width=Math.round(img.naturalWidth*scale)
   const h=canvas.height=Math.round(img.naturalHeight*scale)
   const ctx=canvas.getContext('2d')
   ctx.drawImage(img,0,0,w,h)
   ctx.font='bold 22px Arial'
   for(const [,,x,y,u,v] of boxes){
     for(const [line,color] of [[6,'#170906'],[3,'#ffce91']]){
       ctx.strokeStyle=color;ctx.lineWidth=line
       ctx.strokeRect(x*w,y*h,(u-x)*w,(v-y)*h)
     }
   }
   for(const [c,,x,y] of boxes){
     const name=names[c], width=ctx.measureText(name).width+14
     const left=Math.max(0,Math.min(w-width,x*w)), top=Math.max(0,Math.min(h-31,y*h-31))
     ctx.fillStyle='#210d08';ctx.fillRect(left,top,width,31)
     ctx.fillStyle='#fff5ea';ctx.fillText(name,left+7,top+23)
   }
   return canvas.toDataURL('image/jpeg',.93)
 }
 root.receiveScan=answer=>{
   if(!active||answer?.id!==active.id)return
   const {pic,generation,timer}=active
   clearTimeout(timer)
   active=null
   if(pic.generation===generation){
     pic.pending=false
     if(answer.error){
       pic.note.textContent='Detection failed. Enter counts manually.'
     }else{
       rows.forEach((row,i)=>{
         const input=row.querySelector('input[data-stage="'+pic.stage+'"]')
         input.value=input.dataset.detected=String(answer.counts[i])
       })
       const n=answer.boxes.length
       pic.note.textContent=n?n+' detected':'No detections · Check zeros'
       if(n){
         try{pic.marked=annotate(pic,answer.boxes);pic.showBoxes=true;paint(pic)}
         catch{pic.note.textContent=n+' detected · Original view'}
       }
     }
     refresh()
   }
   pump()
 }
 for (const stage of ['before','after']){
   const box=$('#'+stage)
   box.innerHTML='<div class="top"><h3><span class="seq">0'+(stage==='before'?1:2)+'</span> '+(stage==='before'?'Before':'After')+'</h3><button class="camera" aria-label="Use camera for '+stage+' photo">'+icon('camera')+'Camera</button></div>'+
    '<button class="zone" aria-label="Add the '+stage+' photo">'+radial+'<b>Add the '+stage+' photo</b><span>Drop an image or browse files</span></button>'+
    '<input type="file" accept="image/*" hidden><input type="file" accept="image/*" capture="environment" hidden>'
   const zone=box.querySelector('.zone')
   const initial=zone.innerHTML
   const [file,camera]=box.querySelectorAll('input')
   const bar=document.createElement('div'),note=document.createElement('span'),toggle=document.createElement('button')
   bar.className='scanbar';bar.hidden=true;toggle.hidden=true
   note.setAttribute('role','status')
   bar.append(note,toggle);box.append(bar)
   const pic=pictures[stage]={stage,file,zone,initial,generation:0,bar,note,toggle,pending:false}
   toggle.onclick=()=>{pic.showBoxes=!pic.showBoxes;paint(pic)}
   const replace=document.createElement('button')
   replace.textContent='Replace'
   replace.setAttribute('aria-label','Replace '+stage+' photo and clear its counts')
   replace.hidden=true
   replace.onclick=()=>file.click()
   box.querySelector('.top').append(replace)
   pictures[stage].replace=replace
   zone.onclick=()=>{
     const image=zone.querySelector('img')
     if(!image)return file.click()
     $('#viewer h3').textContent=stage==='before'?'Before':'After'
     $('#viewer .view').replaceChildren(image.cloneNode())
     $('#viewer').showModal()
   }
   box.querySelector('.camera').onclick=()=>camera.click()
   async function preview(blob){
     if(!blob)return
     const generation=pic.load=(pic.load||0)+1
     if(blob.size>200*1024*1024){
       status('Photo exceeds 200 MB. Resize it and try again.','unsure');reveal(verdict);return
     }
     if(!/^image\/(jpeg|png|webp|avif|bmp)$/i.test(blob.type)){
       status('Unsupported photo. Choose a JPEG, PNG, WebP, AVIF or BMP file.','unsure');reveal(verdict);return
     }
     const img=new Image()
     img.alt=stage+' table photo'
     img.src=URL.createObjectURL(blob)
     try{
       await img.decode()
       if(generation!==pic.load) return
       pic.generation++
       all('input[data-stage="'+stage+'"]').forEach(i=>{i.value='';delete i.dataset.detected})
       if(pic.original)URL.revokeObjectURL(pic.original)
       pic.original=img.src;pic.marked=null;toggle.hidden=true
       pic.pending=!!root.sendScan
       bar.hidden=false;note.textContent=pic.pending?'Counting…':'Manual entry'
       zone.replaceChildren(img)
       zone.classList.add('filled')
       zone.setAttribute('aria-label','Enlarge '+stage+' photo')
       box.querySelector('.camera').hidden=true
       replace.hidden=false
       refresh()
       pump()
       pulse(img)
     }catch{
       if(generation!==pic.load)return
       status('Photo could not be opened. Try another image.','unsure');reveal(verdict)
     }finally{
       if(!zone.contains(img)) URL.revokeObjectURL(img.src)
     }
   }
   for (const input of [file,camera]) input.onchange=()=>{preview(input.files[0]);input.value=''}
   zone.ondragover=e=>{e.preventDefault();zone.classList.add('over')}
   zone.ondragleave=()=>zone.classList.remove('over')
   zone.ondrop=e=>{e.preventDefault();zone.classList.remove('over');preview(e.dataTransfer.files[0])}
 }
 const names = data.names.map(n=>n[0].toUpperCase()+n.slice(1).replaceAll('_',' '))
 const rows=names.map((name,index)=>{
    const row=document.createElement('div')
    row.className='row'
    const label=document.createElement('span')
    label.textContent=name
    row.append(label)
    for (const stage of ['before','after']){
      const input=document.createElement('input')
      input.type='number';input.min=0;input.step=1;input.max=9999;input.placeholder='–'
      input.inputMode='numeric';input.dataset.stage=stage
      input.setAttribute('aria-label',name+' '+stage)
      input.oninput=refresh
      const cell=document.createElement('div')
      cell.className='quantity'
      cell.dataset.stage=stage
      const adjust=amount=>{
        const button=document.createElement('button')
        button.textContent=amount===1?'+':'−'
        if(amount<0)button.title='Decrease or set an empty count to zero'
        button.setAttribute('aria-label',(amount===1?'Increase ':'Decrease ')+name+' '+stage)
        button.onclick=()=>{
          if(!input.validity.valid){input.focus();return}
          input.value=String(Math.max(0,Math.min(9999,Number(input.value)+amount)))
          refresh()
        }
        return button
      }
      cell.append(adjust(-1),input,adjust(1))
      row.append(cell)
    }
    const difference=document.createElement('span')
    difference.className='delta'
    difference.setAttribute('role','img')
    row.append(difference)
    $('.rows').append(row)
    return row
 })
 $('#close').onclick=()=>$('#viewer').close()
 $('#viewer').onclose=()=>$('.view').replaceChildren()
 $('#next').onclick=()=>{
   const first=all('.row input').find(i=>!i.disabled&&!complete(i))
   if(first){first.focus({preventScroll:true}); reveal(first)}
 }
 for(const stage of ['before','after']){
   $('#s-'+stage).onclick=()=>{
     const zone=pictures[stage].zone
     zone.focus({preventScroll:true})
     reveal(zone)
   }
 }
 $('#s-tally').onclick=()=>{
   const target=$('.tally')
   target.focus({preventScroll:true})
   reveal(target)
 }
 $('#zeros').onclick=()=>{
   all('.row input').forEach(i=>{if(!i.value&&i.validity.valid)i.value=0})
   refresh()
   pulse($('#progress'))
   reveal(verdict.hidden?$('.section-head'):verdict)
 }
 $('#verify').onclick=()=>$('#review').showModal()
 $('#revise').onclick=()=>$('#review').close()
 $('#accept').onclick=()=>{$('#review').close();refresh(true)}
 $('#export').onclick=()=>{
   if(!verified)return
   const lines=rows.map((row,index)=>{
     const [a,b]=row.querySelectorAll('input')
     return [names[index],+a.value,+b.value,+b.value- +a.value,a.dataset.detected??'',b.dataset.detected??'']
   })
   const csv=[['Instrument','Reviewed before','Reviewed after','Change','YOLO11s V2 before','YOLO11s V2 after'],...lines].map(row=>row.join(',')).join('\r\n')
   const link=document.createElement('a')
   link.href=URL.createObjectURL(new Blob([csv],{type:'text/csv;charset=utf-8'}))
   link.download='count-guard-reviewed.csv'
   link.click()
   setTimeout(()=>URL.revokeObjectURL(link.href),1000)
 }
 $('#clear').onclick=()=>$('#confirm').showModal()
 $('#cancel').onclick=()=>$('#confirm').close()
 $('#discard').onclick=()=>{
   $('#confirm').close()
   for(const [stage,pic] of Object.entries(pictures)){
     pic.generation++
     pic.load=(pic.load||0)+1
     if(pic.original)URL.revokeObjectURL(pic.original)
     pic.original=pic.marked=null;pic.pending=false;pic.bar.hidden=true
     pic.replace.hidden=true
     $('#'+stage+' .camera').hidden=false
     pic.zone.innerHTML=pic.initial
     pic.zone.classList.remove('filled')
     pic.zone.setAttribute('aria-label','Add the '+stage+' photo')
   }
   all('.row input').forEach(i=>{i.value='';delete i.dataset.detected})
   $('.scroll').scrollTop=0
   refresh()
 }
 refresh()
}
