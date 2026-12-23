const $ = id => document.getElementById(id);
const city = JSON.parse($('cityData').textContent), flight = JSON.parse($('flightData').textContent);
const aqua='#59edcd', gold='#ffb46b', pale='#91b9db', muted='#8599ae', red='#ff716c';
const names={crossing:'Pedestrian crossing',braking:'Lead car brakes',waiting:'Pedestrian waiting',clear:'Clear lane'};
const policies=['reactive','predictive'];
const cap=s=>s.charAt(0).toUpperCase()+s.slice(1);
const clamp=(n,a,b)=>Math.max(a,Math.min(n,b));
const fixed=(value,places=1,suffix='')=>value==null?'—':value.toFixed(places)+suffix;
function format(t){
  const ticks=Math.round(t*10);
  return String(Math.floor(ticks/600)).padStart(2,'0')+':'+(ticks%600/10).toFixed(1).padStart(4,'0');
}
const key=(label,c)=>'<span style="--k:'+c+'">'+label+'</span>';
const meter=(name,value)=>'<div><small>'+name+'</small>'+value+'</div>';
const timeOf=f=>f.time_s ?? f.time;
let ridge=false, playing=false, time=0, end=0, rate=1, frames=[], policy='predictive', view='chase';
let animation, plane, loading=false, selected='crossing', previous=null, lastDraw=0;
function canvas(id){
  const el=$(id), ctx=el.getContext('2d'), w=el.clientWidth, h=el.clientHeight, scale=Math.min(devicePixelRatio,2);
  if(el.width!==Math.round(w*scale)||el.height!==Math.round(h*scale)){
    el.width=Math.round(w*scale);el.height=Math.round(h*scale);
  }
  ctx.setTransform(scale,0,0,scale,0,0);ctx.clearRect(0,0,w,h);
  ctx.font='10px ui-monospace, monospace';ctx.lineCap='round';ctx.lineJoin='round';
  return {ctx,w,h};
}
function path(ctx,color,points,width=1,dashes=[]){
  ctx.strokeStyle=color;ctx.lineWidth=width;ctx.setLineDash(dashes);ctx.beginPath();
  points.forEach(([x,y],i)=>i?ctx.lineTo(x,y):ctx.moveTo(x,y));ctx.stroke();ctx.setLineDash([]);
}
function dot(ctx,color,x,y,r){
  ctx.fillStyle=color;ctx.beginPath();ctx.arc(x,y,r,0,Math.PI*2);ctx.fill();
}
function lidar(f){
  const {ctx:c,w,h}=canvas('map'), scale=Math.min((h-16)/41,w/31), ox=w/2, oy=h-6*scale;
  const screen=(x,y)=>[ox+y*scale,oy-x*scale];
  c.fillStyle='#163337';c.fillRect(ox-scale*1.24,oy-34*scale,scale*2.48,34*scale);
  for(let i=-30;i<=30;i+=5)path(c,'#192635',[screen(-6,i),screen(38,i)]);
  for(let m=0;m<=35;m+=5){
    const y=oy-m*scale;
    path(c,'#1d2d39',[[0,y],[w,y]]);
    if(m%10===0){c.fillStyle=muted;c.fillText(m+' m',10,y-4);}
  }
  for(const sign of [-1,1])path(c,'#49897e',[screen(0,sign*1.24),screen(34,sign*1.24)],1,[4,4]);
  c.fillStyle='#76bef4';
  for(const [x,y] of f.xy){
    const [u,v]=screen(x/100,y/100);
    c.fillRect(u-1,v-1,2.1,2.1);
  }
  const d=f.decision;
  if(d.gap!==null){
    const p=screen(d.gap,d.lateral);
    const at=t=>screen(d.gap-t*d.closing_speed,d.lateral+t*d.lateral_speed);
    if(policy==='predictive'){
      const stop=Math.min(3,d.gap/Math.max(d.closing_speed,0.1));
      path(c,gold,[p,at(stop)],1.8,[4,4]);
      dot(c,gold,...at(stop),2.5);
    }
    dot(c,'#ffb46b38',...p,10);dot(c,gold,...p,4);
  }
  c.fillStyle=aqua;c.beginPath();c.roundRect(ox-0.925*scale,oy,1.85*scale,4.75*scale,2);c.fill();
  c.fillStyle='#124743';c.fillRect(ox-0.72*scale,oy+scale,scale*1.44,1.08*scale);
  $('readings').innerHTML=meter('Track range',fixed(d.gap,1,' m'))+meter('Closing',fixed(d.closing_speed,1,' m/s'))+
    meter('Request',fixed(d.acceleration,1,' m/s²'));
}
if(city.failure){
  city.clips.failure=city.failure;
  const r=city.failure.predictive.result;
  const label='Review · city '+r.seed;
  $('scenario').add(new Option(label,'failure'));
  $('review').textContent='Replay '+r.outcome+' · seed '+r.seed+' ↗';
  $('review').onclick=()=>{
    policy='predictive';selected='failure';$('scenario').value=selected;
    change();window.scrollTo({top:0,behavior:'smooth'});
  };
}
let terrainMap;
function movingMap(f){
  const {ctx:c,w,h}=canvas('map'), size=Math.min(w-6,h-6), left=(w-size)/2, top=(h-size)/2;
  const grid=flight.terrain;
  if(!terrainMap){
    const map=document.createElement('canvas'), n=grid.count;map.width=map.height=n;
    const m=map.getContext('2d'), image=m.createImageData(n,n);
    for(let i=0;i<n*n;i++){
      const p=4*((n-1-Math.floor(i/n))*n+i%n), v=grid.elevation[i], k=grid.surface[i];
      const a=1+v/170+(v-grid.elevation[Math.max(0,i-n)])/17;
      const rgb=k===5?[19,82,119]:k===7?[126,142,140]:k===9?[61,85,91]:[26*a,44*a,49*a];
      image.data.set([...rgb,255],p);
    }
    m.putImageData(image,0,0);terrainMap=map;
  }
  c.drawImage(terrainMap,left,top,size,size);
  const pt=([n,e])=>[w/2+e/grid.size*size,h/2-n/grid.size*size];
  const marks=flight.mission.waypoints.map(pt);
  path(c,'#7998ad',[marks.at(-1),...marks],1,[3,3]);
  path(c,aqua,frames.filter((s,i)=>s.time_s<=time && i%6===0).map(s=>pt(s.position_ned_m)),2);
  marks.forEach((p,i)=>dot(c,i===f.waypoint_index?gold:'#a6bcc8',...p,i===f.waypoint_index?4:2.5));
  const [x,y]=pt(f.position_ned_m);
  c.save();c.translate(x,y);c.rotate(Math.atan2(f.velocity_ned_mps[1],f.velocity_ned_mps[0]));
  c.fillStyle='#fff';c.beginPath();c.moveTo(0,-10);c.lineTo(6,6);c.lineTo(0,3);c.lineTo(-6,6);c.fill();c.restore();
  c.fillStyle=muted;c.fillText('N ↑',left+10,top+17);
  $('readings').innerHTML=meter('Above ground',fixed(f.agl_m,0,' m'))+meter('Cmd heading',fixed(f.command?.heading_deg,0,'°'))+
    meter('Waypoint',(f.waypoint_index+1)+' / '+marks.length);
}
function lines(){
  if(ridge)return [[aqua,frames.map(f=>[f.time_s,-f.position_ned_m[2]])],
                   [gold,frames.map(f=>[f.time_s,-f.position_ned_m[2]-f.agl_m])]];
  return policies.map((p,i)=>[i?aqua:gold,city.clips[selected][p].frames.map(f=>[f.time,f.speed])]);
}
let series=[];
const graphX=(w,t,max)=>38+(w-54)*t/max;
function graph(){
  const {ctx:c,w,h}=canvas('graph'), max=Math.max(...series.map(s=>s[1].at(-1)[0]),0.2);
  const high=ridge?Math.ceil(Math.max(...series[0][1].map(i=>i[1]))/50)*50:15;
  const pt=([t,y])=>[graphX(w,t,max),h-21-(h-34)*y/high];
  c.fillStyle=muted;
  for(const v of [0,high/2,high]){
    const [x,y]=pt([0,v]);path(c,'#263442',[[x,y],[w-15,y]]);
    c.fillText(String(v),8,y+3);
  }
  if(!ridge){
    policies.forEach((name,i)=>{
      const clip=city.clips[selected][name], t=clip.result.first_brake_s;
      if(t==null)return;
      const x=graphX(w,t,max);
      path(c,i?'#59edcd82':'#ffb46b80',[[x,8],[x,h-21]],1,[3,4]);
      dot(c,i?aqua:gold,x,pt([t,(clip.frames.find(f=>f.time>=t)||clip.frames.at(-1)).speed])[1],3);
    });
  }
  const ticks=w<500?4:8;
  for(let i=0;i<=ticks;i++){
    const t=i*max/ticks, x=graphX(w,t,max);
    c.fillText(fixed(t,ridge?0:1,'s'),x-10,h-5);
  }
  series.forEach(([col,values],i)=>path(c,col,values.map(pt),ridge||policy===policies[i]?2.1:1.4,
    (!ridge&&policy!==policies[i])?[5,4]:[]));
  const x=graphX(w,time,max);
  path(c,'#dbeeff',[[x,5],[x,h-16]],1.2);
  for(const [col,values] of series){
    if(time>values.at(-1)[0])continue;
    const i=values.findIndex(v=>v[0]>=time), b=values[i], a=values[Math.max(0,i-1)];
    const fraction=b[0]===a[0]?0:(time-a[0])/(b[0]-a[0]);
    dot(c,col,x,pt([time,a[1]+(b[1]-a[1])*fraction])[1],3.8);
  }
}
function draw(force=false){
  const i=clamp(Math.floor(time*(ridge?5:10)+0.00001),0,frames.length-1);
  const f=time>=end?frames.at(-1):frames[i];
  if(f!==previous||force){
    if(!ridge){
      $('camera').src='data:image/jpeg;base64,'+f.image;
      $('speed').textContent=f.speed.toFixed(1);$('decision').textContent=f.decision.reason;
      const reason=f.decision.reason;
      $('decision').style.color=reason==='Contact'?red:
        f.decision.acceleration<-.6||reason==='Timeout'||reason==='Off Route'?gold:aqua;
      lidar(f);
    }else{
      $('speed').textContent=f.airspeed_mps.toFixed(1);
      $('decision').textContent=f.command?'Adapter active':'Fallback';
      $('decision').style.color=f.command?aqua:gold;movingMap(f);
    }
    graph();previous=f;
  }
  if(ridge&&plane)plane.render(time,view);
  $('scrub').value=time;$('elapsed').textContent=format(time);$('clock').textContent='T + '+format(time);
}
function play(on){
  if(on && time>=end)time=0;
  playing=on;lastDraw=performance.now();
  $('play').textContent=on?'Ⅱ':'▶';$('play').setAttribute('aria-label',on?'Pause':'Play');
  cancelAnimationFrame(animation);
  if(on)animation=requestAnimationFrame(loop);
}
function loop(now){
  if(!playing)return;
  time=Math.min(end,time+Math.min(0.2,Math.max(0,now-lastDraw)/1000)*rate);lastDraw=now;
  draw();if(time>=end)play(false);else animation=requestAnimationFrame(loop);
}
function seek(t){play(false);time=clamp(t,0,end);draw(true);}
function toggle(id,current){
  $(id).querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',b.dataset.id===current));
}
function change(reset=true){
  play(false);
  const clip=city.clips[selected][policy];
  frames=ridge?flight.frames:clip.frames;
  end=timeOf(frames.at(-1));series=lines();previous=null;
  $('scrub').max=end;$('duration').textContent=format(end);
  $('category').textContent=ridge?'02   /   FIXED-WING SIMULATION':'01   /   LONGITUDINAL PLANNING';
  $('title').textContent=ridge?'Ridgeview lake circuit':names[clip.result.case];
  $('feed').textContent=ridge?'RIDGEVIEW   /   3D':'CITY '+clip.result.seed+(clip.result.wet?'   /   WET ROAD':'   /   DRY ROAD');
  $('unit').textContent=ridge?'M/S AIRSPEED':'M/S';
  $('sensor').textContent=ridge?'FLIGHT PATH':'BUMPER LIDAR';
  $('rate').textContent=ridge?'5 HZ':'10 HZ';
  $('legend').innerHTML=ridge?key('Flown',aqua)+key('Route',pale)+key('Next',gold):
    key('Returns',pale)+key('Ego',aqua)+key(policy==='predictive'?'Forecast':'Track',gold);
  $('chartTitle').textContent=ridge?'ALTITUDE   /   M':'SPEED   /   M/S';
  $('chartKey').innerHTML=ridge?key('Aircraft',aqua)+key('Ground',gold):key('Reactive',gold)+key('Predictive',aqua);
  const r=clip.result;
  $('caption').textContent=ridge?'Fury-inspired visual · Aerosonde physics. Drag to orbit and scroll to zoom. Select the altitude trace to jump to any point.':
    cap(policy)+' · '+cap(r.outcome)+' at '+fixed(r.time_s,2,' s')+
    (r.first_brake_s==null?' · No brake request':' · First brake request at '+fixed(r.first_brake_s,1,' s'))+
    (r.min_gap_m==null?'':' · Minimum clearance '+fixed(r.min_gap_m,2,' m'))+
    (selected==='failure'?'. Recorded during review of the first incomplete predictive trial.':'. This replay uses a separate city seed from the evaluation.');
  toggle('policy',policy);toggle('view',view);
  if(reset)time=ridge?Math.min(19,end*0.3):Math.min(1.5,end/2);
  time=Math.min(time,end);
  draw(true);
}
async function page(){
  ridge=location.hash==='#ridge';
  document.querySelectorAll('nav a').forEach(a=>{if(a.hash===(ridge?'#ridge':'#city'))a.setAttribute('aria-current','page');else a.removeAttribute('aria-current');});
  for(const id of ['camera','cityControls','cityReport'])$(id).hidden=ridge;
  for(const id of ['sky','flightControls','flightReport'])$(id).hidden=!ridge;
  $('unsupported').hidden=true;
  $('speedFactor').innerHTML=(ridge?[1,4,8,16]:[0.25,0.5,1,2]).map(s=>'<option value="'+s+'">'+s+'×</option>').join('');
  rate=ridge?4:1;$('speedFactor').value=rate;change();
  if(ridge&&!plane&&!loading){
    loading=true;
    try{
      const THREE=await import('THREE_MODULE');
      plane=createFlightView(THREE,$('sky'),flight,()=>draw(true));
      if(ridge)draw(true);
    }catch(err){console.warn(err.message);$('unsupported').hidden=!ridge;}
    finally{loading=false;}
  }
}
function download(name,body,type){
  const href=URL.createObjectURL(new Blob([body],{type}));
  const a=document.createElement('a');a.href=href;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(href),1000);
}
function report(){
  const wet=$('conditions').value;
  $('review').hidden=!city.failure || (wet!=='all' && city.failure.predictive.result.wet!==(wet==='wet'));
  const rows=city.trials.filter(r=>wet==='all'||r.wet===(wet==='wet'));
  const seeds=new Set(rows.map(r=>r.seed));
  $('study').textContent=rows.length+' runs · '+seeds.size+' cities · Matched seeds '+Math.min(...seeds)+'–'+Math.max(...seeds);
  let html='';
  for(const test of ['all',...Object.keys(names)])for(const p of policies){
    const r=rows.filter(v=>v.policy===p&&(test==='all'||v.case===test));
    const jerks=r.map(v=>v.p95_jerk_mps3).filter(v=>v!=null).sort((a,b)=>a-b);
    const mid=jerks.length/2;
    const median=jerks.length?(jerks[Math.floor(mid)]+jerks[Math.ceil(mid)-1])/2:null;
    html+='<tr class="'+(test==='all'?'total':'')+'"><td>'+(names[test]||'All scenarios')+'</td><td style="color:'+
      (p==='reactive'?gold:aqua)+'">'+cap(p)+'</td><td>'+r.filter(v=>v.success).length+' / '+r.length+
      '</td><td>'+r.filter(v=>v.contact).length+'</td><td>'+r.filter(v=>v.outcome==='timeout').length+
      '</td><td>'+fixed(median,2,' m/s³')+'</td></tr>';
  }
  $('results').innerHTML=html;
  const failed=rows.filter(r=>!r.success).sort((a,b)=>a.policy.localeCompare(b.policy));
  $('failed').textContent='Inspect '+failed.length+' incomplete runs';
  $('failures').innerHTML=failed.map(r=>'<tr><td>'+r.seed+'</td><td>'+names[r.case]+'</td><td>'+(r.wet?'Wet':'Dry')+
   '</td><td>'+cap(r.policy)+'</td><td>'+cap(r.outcome)+'</td><td>'+fixed(r.min_gap_m,2,' m')+'</td></tr>').join('');
  $('export').onclick=()=>download('braking-'+wet+'.csv',[Object.keys(rows[0]),...rows.map(r=>Object.values(r))].map(v=>v.join(',')).join('\n'),'text/csv');
}
$('adapter').textContent=flight.adapter+'  ·  '+flight.status;
$('summary').innerHTML=meter('Flight time',format(flight.frames.at(-1).time_s))+meter('Minimum AGL',fixed(Math.min(...flight.frames.map(f=>f.agl_m)),1,' m'))+
  meter('Adapter samples',flight.frames.length)+meter('Fallback samples',flight.faults.length);
$('faults').hidden=!flight.faults.length;$('faultLog').textContent=JSON.stringify(flight.faults,null,2);
$('log').onclick=()=>download('ridgeview.json',JSON.stringify({adapter:flight.adapter,model:flight.model,status:flight.status,mission:flight.mission,frames:flight.frames,faults:flight.faults}),'application/json');
$('scenario').onchange=e=>{selected=e.target.value;change();};
$('conditions').onchange=report;
$('view').onclick=e=>{if(e.target.dataset.id){view=e.target.dataset.id;toggle('view',view);plane?.reset();draw(true);}};
$('policy').onclick=e=>{if(e.target.dataset.id){policy=e.target.dataset.id;change(false);}};
$('play').onclick=()=>play(!playing);$('restart').onclick=()=>seek(0);
$('speedFactor').onchange=e=>rate=+e.target.value;
$('scrub').oninput=e=>seek(+e.target.value);
$('graph').onpointerdown=e=>{
  const box=e.target.getBoundingClientRect();
  const max=Math.max(.2,...series.map(s=>s[1].at(-1)[0]));
  seek((e.clientX-box.left-38)/(box.width-54)*max);
};
window.addEventListener('resize',()=>draw(true));window.addEventListener('hashchange',page);
report();page();
