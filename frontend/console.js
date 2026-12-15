export default function({parentElement, data}) {
 const root = parentElement.querySelector('#cg')
 if (!root) return
 root.querySelectorAll('[data-page]').forEach(button=>{
   button.disabled=data.running && button.dataset.page!=='video'
   button.title=button.disabled?'Stop the video to switch views':''
 })
 if (root.dataset.ready) return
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
    message.textContent=text
    if(tone) verdict.dataset.tone=tone
    else delete verdict.dataset.tone
    if(tone) {
      pulse(message)
      reveal(verdict)
    }
 }
 function complete(input){
   return input.value!=='' && input.validity.valid
 }
 function refresh(){
   const before=pictures.before.zone.classList.contains('filled')
   const after=pictures.after.zone.classList.contains('filled')
   const answered=rows.filter(row=>[...row.querySelectorAll('input')].every(complete)).length
   const started=all('.row input').some(input=>input.value!==''||input.validity.badInput)
   $('#clear').disabled=!before&&!after&&!started
   $('#zeros').disabled=!(before&&after)||!started||answered===rows.length
   $('#next').disabled=answered===rows.length
   $('#progress').textContent=answered+' / '+rows.length+' rows'
   $('.meter div').style.transform='scaleX('+answered/rows.length+')'
   for (const [id,done] of Object.entries({before,after,tally:answered===rows.length})){
     $('#s-'+id).classList.toggle('done',done)
   }
   $('#begin span').textContent=!before?'Add before photo':!after?'Add after photo':answered<rows.length?'Continue tally':'Review counts'
   status(!before?'Add the before photo to begin.':!after?'Add the after photo to continue.':
     answered===rows.length?'Ready to compare.': 'Enter both quantities for each row. Use 0 for absent tools.')
   all('.row').forEach(el=>el.classList.remove('missing','extra','incomplete'))
 }
 const pictures={}
 for (const stage of ['before','after']){
   const box=$('#'+stage)
   box.innerHTML='<div class="top"><h3><span class="seq">0'+(stage==='before'?1:2)+'</span> '+(stage==='before'?'Before':'After')+'</h3><button class="camera" aria-label="Use camera for '+stage+' photo">'+icon('camera')+'Camera</button></div>'+
    '<button class="zone" aria-label="Add the '+stage+' photo">'+radial+'<b>Add the '+stage+' photo</b><span>Drop an image or browse files</span></button>'+
    '<input type="file" accept="image/*" hidden><input type="file" accept="image/*" capture="environment" hidden>'
   const zone=box.querySelector('.zone')
   const initial=zone.innerHTML
   const [file,camera]=box.querySelectorAll('input')
   pictures[stage]={file,zone,initial,generation:0}
   const replace=document.createElement('button')
   replace.textContent='Replace'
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
     const generation=++pictures[stage].generation
     if(!/^image\/(jpeg|png|webp|avif|bmp)$/i.test(blob.type)){
       status('Unsupported photo. Choose a JPEG, PNG, WebP, AVIF or BMP file.','unsure');return
     }
     const img=new Image()
     img.alt=stage+' table photo'
     img.src=URL.createObjectURL(blob)
     try{
       await img.decode()
       if(generation!==pictures[stage].generation) return
       all('input[data-stage="'+stage+'"]').forEach(i=>i.value='')
       const old=zone.querySelector('img')
       if(old)URL.revokeObjectURL(old.src)
       zone.replaceChildren(img)
       zone.classList.add('filled')
       zone.setAttribute('aria-label','Enlarge '+stage+' photo')
       box.querySelector('.camera').hidden=true
       replace.hidden=false
       refresh()
       pulse(img)
     }catch{
       if(generation!==pictures[stage].generation)return
       status('Photo could not be opened. Try another image.','unsure')
     }finally{
       if(generation!==pictures[stage].generation || !zone.contains(img)) URL.revokeObjectURL(img.src)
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
      row.append(input)
    }
    $('.rows').append(row)
    return row
 })
 $('#close').onclick=()=>$('#viewer').close()
 $('#viewer').onclose=()=>$('.view').replaceChildren()
 $('#next').onclick=()=>{
   const first=all('.row input').find(i=>!complete(i))
   if(first){first.focus({preventScroll:true}); reveal(first)}
 }
 $('#begin').onclick=()=>{
   for(const stage of ['before','after']){
     const pic=pictures[stage]
     if(!pic.zone.classList.contains('filled')){
       reveal(pic.zone)
       pic.file.click()
       return
     }
   }
   if($('#next').disabled)$('#check').click()
   else $('#next').click()
 }
 $('#zeros').onclick=()=>{
    all('.row input').forEach(i=>{if(!i.value&&i.validity.valid)i.value=0})
    refresh()
    pulse($('#progress'))
 }
 $('#check').onclick=()=>{
    const missing=[],extra=[],unknown=[]
    let total=0
    rows.forEach((row,i)=>{
      const [a,b]=row.querySelectorAll('input')
      const valid=a.value&&b.value&&a.validity.valid&&b.validity.valid
      const diff=valid?Number(a.value)-Number(b.value):0
      row.classList.toggle('incomplete',!valid)
      if(!valid)unknown.push(i)
      else total+=Number(a.value)
      row.classList.toggle('missing',diff>0)
      row.classList.toggle('extra',diff<0)
      if(diff)(diff>0?missing:extra).push(Math.abs(diff)+' × '+names[i].toLowerCase())
    })
    const priority=row=>row.classList.contains('missing')?0:row.classList.contains('extra')?1:row.classList.contains('incomplete')?2:3
    ;[...rows].sort((a,b)=>priority(a)-priority(b)).forEach(row=>$('.rows').append(row))
    $('.rows').scrollTop=0
    const issues=[]
    if(missing.length) issues.push('Missing: '+missing.join(', '))
    if(extra.length) issues.push('Extra: '+extra.join(', '))
    if(unknown.length) issues.push(unknown.length+' incomplete '+(unknown.length===1?'row':'rows')+' — use whole numbers from 0 to 9999')
    if(issues.length)status(issues.join(' · '),missing.length?'missing':'unsure')
    else if(!total||all('.zone.filled').length!==2)status('Check both photos and enter a nonempty inventory.','unsure')
    else status('Manual totals match · Verify independently','match')
 }
 $('#clear').onclick=()=>$('#confirm').showModal()
 $('#cancel').onclick=()=>$('#confirm').close()
 $('#discard').onclick=()=>{
   $('#confirm').close()
   for(const [stage,pic] of Object.entries(pictures)){
     pic.generation++
     const image=pic.zone.querySelector('img')
     if(image)URL.revokeObjectURL(image.src)
     pic.replace.hidden=true
     $('#'+stage+' .camera').hidden=false
     pic.zone.innerHTML=pic.initial
     pic.zone.classList.remove('filled')
     pic.zone.setAttribute('aria-label','Add the '+stage+' photo')
   }
   all('.row input').forEach(i=>i.value='')
   rows.forEach(row=>$('.rows').append(row))
   $('.rows').scrollTop=0
   refresh()
 }
 refresh()
}
