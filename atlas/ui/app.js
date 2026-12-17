'use strict';
const $ = id => document.getElementById(id)
const token = location.hash.slice(1)
let recommend=false, build, cards, pos, feed='scenery', lastNotes='', state, pressing=false, flash=''
const api = async (action, extra={}) => {
  const r = await fetch('/api',{method:'POST',headers:{'Content-Type':'application/json','X-Atlas':token},
    body:JSON.stringify({action,...extra})})
  if(!r.ok) throw Error('Reopen Atlas to reconnect.')
  const data=await r.json()
  if(data.error) throw Error(data.error)
  return data
}
function status(text){
  $('status').textContent=text
  $('progress').hidden=!text && !state?.recovery
}
function draw(){
  const p=cards[pos]
  $('region').textContent='FRANCE / '+p.region.toUpperCase()
  $('place').textContent=p.name
  $('description').textContent=p.description
  $('art').src='/'+p.art
  $('count').textContent=[pos+1,cards.length].map(v=>String(v).padStart(2,'0')).join(' / ')
  $('copy').textContent=point()+'  ⧉'
}
const point=()=>cards[pos].lat.toFixed(5)+', '+cards[pos].lon.toFixed(5)
function move(n){ if(cards){pos=(pos+n+cards.length)%cards.length; draw()} }
$('next').onclick=()=>move(1)
$('prev').onclick=()=>move(-1)
const spot=document.querySelector('.spot')
spot.onkeydown=e=>{if(['ArrowLeft','ArrowRight'].includes(e.key)){move(e.key=='ArrowRight'?1:-1);e.preventDefault()}}
let sx=0
spot.ontouchstart=e=>{sx=e.touches[0].clientX}
spot.ontouchend=e=>{const dx=e.changedTouches[0].clientX-sx;if(Math.abs(dx)>55){e.preventDefault();move(dx<0?1:-1)}}
$('copy').onclick=async()=>{
  const text=point()
  try{await navigator.clipboard.writeText(text); $('copy').textContent='Coordinates copied ✓';setTimeout(draw,1400)}
  catch{window.prompt('Copy coordinates',text)}
}
function notes(){
  const data=state.feeds[feed], key=feed+JSON.stringify(data)
  if(key===lastNotes)return
  lastNotes=key
  const root=$('notes')
  root.replaceChildren()
  function add(tag,text,parent=root){
    const el=document.createElement(tag); el.textContent=text;parent.append(el);return el
  }
  for(const tab of ['scenery','original']){
    $(tab).classList.toggle('active',tab===feed)
    $(tab).setAttribute('aria-pressed',tab===feed)
  }
  const updated=data.updated?' • '+(data.offline?'Cached ':'Checked ')+new Date(data.updated*1000).toLocaleString():''
  add('small',(feed==='scenery'?'SCENERY':'ORIGINAL • INFORMATION ONLY')+(data.offline?' • Offline':'')+updated)
  if(!data.items?.length){
    add('p',data.offline?'No cached notes. You can still play Scenery.':data.items?'No published '+(feed==='scenery'?'Scenery':'original')+' notes yet.':'Checking for published notes…')
  }
  for(const [i,r] of (data.items||[]).entries()){
    const box=i?add('details',''):root
    if(i)add('summary',r.title+'  ·  '+r.date,box)
    else add('h3',r.title,box)
    add('small',r.tag+'  /  '+r.date,box)
    const brief=r.body.length>230?r.body.slice(0,230).replace(/\s+\S*$/,'')+'…':r.body
    const para=add('p',brief,box)
    if(brief!==r.body){
      const b=add('button','Read more',box); b.className='expand'
      b.onclick=()=>{const open=para.textContent===brief;para.textContent=open?r.body:brief;b.textContent=open?'Show less':'Read more'}
    }
    const repo=feed==='original'?'TecnaGamer':'wyo-backroads'
    if(/^[\w.-]+$/.test(r.tag)){
      const a=add('a','GitHub release (external)',box)
      a.href='https://github.com/'+repo+'/BeamNG.Earth/releases/tag/'+r.tag
      a.target='_blank';a.rel='noreferrer noopener'
    }
  }
}
function render(d){
  state=d
  const disabled=d.busy||pressing||d.recovery
  for(const id of ['official','play','spawn','save']) $(id).disabled=disabled
  $('cancel').hidden=!d.cancel
  $('restore').hidden=!d.recovery
  $('installed').textContent=d.installed?'Original '+build.original+' verified':d.local?'Verified local original available':'Original not installed in Atlas'
  status(flash||[d.status,d.runtime].filter(Boolean).join(' • '))
  notes()
}
async function act(action,extra={}){
  if(pressing)return
  flash='';pressing=true;render(state)
  try{state=await api(action,extra)}
  catch(e){flash=e.message}
  finally{pressing=false;render(state)}
}
$('scenery').onclick=()=>{feed='scenery';notes()}
$('original').onclick=()=>{feed='original';notes()}
$('play').onclick=()=>act('scenery')
$('spawn').onclick=()=>act('scenery',{id:cards[pos].id})
$('cancel').onclick=()=>act('cancel')
$('restore').onclick=()=>act('recover')
$('official').onclick=()=>{
  if(state.installed)return act('original',{approved:true})
  $('approveTitle').textContent='BeamNG.Earth '+build.original
  $('source').textContent=(state.local?'Copy the verified local Windows application':'Download the official Windows application')+
    ' from TecnaGamer/BeamNG.Earth on GitHub (external). '+(build.originalSize/1e6).toFixed(1)+' MB. Atlas checks the file before launch.'
  $('approve').textContent=state.local?'Copy and play':'Download and play'
  $('consent').showModal()
}
$('approve').onclick=()=>{$('consent').close();act('original',{approved:true})}
document.querySelectorAll('.close').forEach(b=>b.onclick=()=>b.closest('dialog').close())
$('prefs').onclick=()=>{
  if(!state)return
  recommend=false
  $('cover').value=state.prefs.cover;$('workers').value=state.prefs.workers
  $('options').showModal()
}
$('reset').onclick=()=>{recommend=true;$('cover').value='dense';$('workers').value='0'}
$('save').onclick=()=>{$('options').close();act('settings',{recommended:recommend,cover:$('cover').value,workers:+$('workers').value})}
for(const id of ['folder','logs','share']) $(id).onclick=()=>{$('options').close();act(id)}
async function init(){
  try{
    const d=await api('init')
    build=d.build;cards=d.cards;pos=d.index
    $('dest').textContent='Private storage • '+d.dest
    $('version').textContent='COMMUNITY EDITION  /  '+build.scenery
    $('number').textContent='COMMUNITY LAUNCHER   '+build.atlas
    $('build').textContent='Scenery '+build.scenery+' • Modified '+build.foundation+' • '+(build.commit||'source').slice(0,10)
    draw();render(d)
    setInterval(async()=>{
      if(pressing)return
      try{const d=await api('state');if(!pressing)render(d)}
      catch{status('Lost connection. Reopen Atlas.')}
    },2400)
  }catch(e){status(e.message)}
}
init()
