import {boundary, lines, spark, architecture} from "./plots.js";
import {otherView} from "./views.js";

const paths={
 panel:"M3 4h18v16H3z M9 4v16",menu:"M3 6h18M3 12h18M3 18h18",
 lab:"M3 17l4-7 4 4 4-10 6 8",digit:"M4 4h6v6H4z M14 4h6v6h-6z M4 14h6v6H4z M14 14h6v6h-6z",
 graph:"M6 5l12 2-6 12z M4 3h4v4H4z M16 5h4v4h-4z M10 17h4v4h-4z",
 optim:"M3 5v14h18M5 7c3 0 2 9 7 9l7-1M5 10c3 3 7 1 13 1",bench:"M4 19V9h3v10z M10 19V4h3v15z M16 19v-7h3v7z",
 cpu:"M6 6h12v12H6z M9 2v4m6-4v4M9 18v4m6-4v4M2 9h4m-4 6h4m12-6h4m-4 6h4 M10 10h4v4h-4z",
 play:"m7 4 13 8-13 8z",reset:"M4 10a8 8 0 1 1 0 5M4 4v6h6",pause:"M8 5v14M16 5v14",
 stop:"M6 6h12v12H6z",expand:"M8 3H3v5m13-5h5v5M3 16v5h5m13-5v5h-5",close:"M5 5l14 14M19 5 5 19",
 tune:"M4 6h5m4 0h7M4 12h10m4 0h2M4 18h3m4 0h9 M9 3v6m5 0v6m-7 0v6",
 map:"M3 5l6-2 6 3 6-2v15l-6 2-6-3-6 2z M9 3v15m6-12v15",layers:"m3 8 9-5 9 5-9 5z M3 12l9 5 9-5M3 16l9 5 9-5",
 curve:"M3 5v14h18M6 7q2 8 5 7t8 2",moon:"M3 14c0-9 10-12 12-4M9 15c3 8 12 5 12-3",
 xor:"M3 4h6v6H3z M14 14h6v6h-6z M15 4l4 4m0-4-4 4 M4 15l4 4m0-4-4 4",linear:"M3 18 20 5M5 7l1 0m9 10h1",
 zoom:"M4 10h12M10 4v12",minus:"M4 10h12"
};
const icon=name=>`<svg class="ico" viewBox="0 0 24 24" aria-hidden="true"><path d="${paths[name]}"/></svg>`;
export const $=s=>document.querySelector(s);
const routes={training:["Training lab","lab"],digits:["Digit lab","digit"],graphs:["Graph explorer","graph"],optimizers:["Optimizer lab","optim"],benchmarks:["Benchmarks","bench"]};
for(const [id,[label,symbol]] of Object.entries(routes)){
  $(["training","digits","graphs"].includes(id)?"#labnav":"#researchnav").insertAdjacentHTML("beforeend",`<a href="#${id}" data-route="${id}">${icon(symbol)}${label}</a>`);
}
for(const e of document.querySelectorAll("[data-icon]"))e.innerHTML=icon(e.dataset.icon);
const menu=$("#menu");menu.onclick=()=>menu.setAttribute("aria-expanded",String(document.body.classList.toggle("menu-open")));
let noticeTimer;
function error(err){const n=$("#notice");n.textContent=err.message;n.hidden=false;clearTimeout(noticeTimer);noticeTimer=setTimeout(()=>n.hidden=true,6000)}
async function api(path,body){
  const res=await fetch("/api/"+path,body===undefined?{}:{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
  const data=await res.json();if(!res.ok)throw new Error(data.error||"Request failed.");return data;
}
const head=(title,sub,actions="")=>`<div class="heading"><div><h1>${title}</h1><p>${sub}</p></div><div class="actions">${actions}</div></div>`;
const panelHead=(title,sym,tools="")=>`<div class="panelhead"><h2>${icon(sym)}${title}</h2><div class="tools">${tools}</div></div>`;
const button=(id,label,sym,primary=false)=>`<button class="btn ${primary?"primary":""}" id="${id}">${icon(sym)}${label}</button>`;
const field=(name,label,control)=>`<label class="field" for="${name}">${label}${control}</label>`;
const input=(id,min,max,step)=>`<input id="${id}" type="number" min="${min}" max="${max}" step="${step}" required>`;
const select=(id,opts)=>`<select id="${id}">${opts.map(s=>`<option>${s}</option>`).join("")}</select>`;
const legend=`<div class="legend"><span><i class="swatch"></i>Class 0</span><span><i class="swatch square teal"></i>Class 1</span></div>`;
let page="",s,defaults,pending=false,cleanup=()=>{},serial=0;
const isActive=k=>["running","paused","pausing","stopping"].includes(k);
const statusLabel={recorded:"Reference run",ready:"Initialized",running:"Running",complete:"Completed",paused:"Paused",pausing:"Pausing",stopped:"Stopped",stopping:"Stopping",error:"Run failed"};
function trainLayout(){
  $("#main").innerHTML=head("Neural training lab","Train a classifier and inspect its decision surface as it learns.",
    button("reference","Load reference","curve")+button("reset","Reset","reset")+button("stop","Stop","stop")+button("start","Start training","play",true))+
    `<section class="metrics" aria-label="Training metrics" id="metrics"></section><div class="labgrid"><section class="panel decision-panel">
    ${panelHead("Decision boundary","map",`<select id="split" aria-label="Visible samples"><option value="all">All samples</option><option value="train">Training</option><option value="val">Validation</option></select><button class="icon-button" id="expand" aria-label="Expand decision boundary">${icon("expand")}</button>`)}
    <div class="plotframe"><canvas id="boundary" class="decision" role="img" aria-label="Model predictions and labeled data on two feature axes"></canvas></div>
    <div class="plotfoot">${legend}<span class="aux" id="samples"></span></div><div class="runfoot"><span id="trainacc"></span><span id="runmeta"></span></div></section>
    <section class="panel config">${panelHead("Configuration","tune")}<form id="config"><fieldset><div class="field">Dataset<div class="seg" aria-label="Dataset">
    ${[["moons","Moons","moon"],["xor","XOR","xor"],["linear","Linear","linear"]].map(([k,l,i])=>`<button type="button" data-set="${k}">${icon(i)}${l}</button>`).join("")}</div></div><div class="formgrid">
    ${field("layers","Hidden layers",input("layers",0,3,1))}${field("width","Layer width",input("width",2,64,1))}
    ${field("optimizer","Optimizer",select("optimizer",["SGD","Momentum","Adam","AdamW"]))}${field("lr","Learning rate",input("lr",.00001,.5,"any"))}
    ${field("batch","Batch size",input("batch",8,128,1))}${field("epochs","Epochs",input("epochs",1,200,1))}
    ${field("seed","Random seed",input("seed",0,4294967295,1))}
    <label class="field" for="noise"><span class="cfg-label">Noise <output id="noiseval"></output></span><input id="noise" type="range" min="0" max=".5" step=".01"></label>
    </div></fieldset></form><p class="config-summary" id="optcfg"></p></section></div>
    <div class="secondary"><section class="panel">${panelHead("Loss history","curve",'<div class="legend"><span><i class="swatch"></i>Train</span><span><i class="swatch teal"></i>Validation</span></div>')}
    <canvas class="chart" id="loss" role="img" aria-label="Training and validation cross-entropy by completed epoch"></canvas></section>
    <section class="panel">${panelHead("Network architecture","layers",'<span id="params" class="status"></span>')}<div id="arch" title="Each layer shows up to five representative nodes. B is the batch size."></div><div class="layer-list" id="sizes"></div></section></div>`;
  const badge=document.createElement("span");badge.id="phase";badge.className="status";
  $(".heading h1").after(badge);$(".heading h1").parentElement.classList.add("training-heading");
  $("#reference").onclick=()=>act("reference",{});
  $("#reset").onclick=()=>act("reset",{});$("#stop").onclick=()=>act("stop",{});
  $("#start").onclick=()=>{if(s.status==="running")act("pause",{});else if(s.status==="paused")act("resume",{});else if($("#config").reportValidity())act("start",getConfig())};
  $("#config").onsubmit=e=>e.preventDefault();
  $("#noise").oninput=e=>$("#noiseval").value=Number(e.target.value).toFixed(2);
  $("#config").onchange=()=>{if($("#config").reportValidity())act("preview",getConfig())};
  for(const el of document.querySelectorAll("[data-set]"))el.onclick=()=>act("preview",{...getConfig(),dataset:el.dataset.set});
  $("#expand").onclick=()=>{$("#expanded").showModal();paint()};
  $("#split").onchange=()=>{paint();sampleLabel()};
  const resize=new ResizeObserver(paint);resize.observe($("#boundary"));cleanup=()=>resize.disconnect();
}
function getConfig(){
  const c={dataset:s.config.dataset};
  for(const key of Object.keys(defaults))if(key!=="dataset")c[key]=key==="optimizer"?$("#"+key).value:Number($("#"+key).value);
  return c;
}
function sampleLabel(){
  const n=$("#split").value==="val"?s.validation_count:$("#split").value==="train"?s.train_count:s.points.length;
  $("#samples").textContent=n+" samples · 64 × 64 grid";
}
function paint(){
  if(page!=="training"||!s||!$("#boundary"))return;
  boundary($("#boundary"),s,$("#split").value);
  if($("#expanded").open)boundary($("#largeplot"),s,$("#split").value);
  lines($("#loss"),[{color:"#baa3ff",pts:s.history.map(v=>[v.epoch,v.loss])},
                      {color:"#68ded1",dashed:true,pts:s.history.map(v=>[v.epoch,v.val_loss])}]);
}
function trainState(syncForm){
  const c=s.config, active=isActive(s.status), last=s.history.at(-1);
  if(syncForm)for(const [k,v] of Object.entries(c))if(k!=="dataset")$("#"+k).value=v;
  for(const e of document.querySelectorAll("[data-set]"))e.setAttribute("aria-pressed",String(e.dataset.set===c.dataset));
  $("#noiseval").value=Number($("#noise").value).toFixed(2);
  $("#config fieldset").disabled=active||pending;
  $("#phase").innerHTML=`<i class="dot"></i>${statusLabel[s.status]}`;$("#phase").dataset.status=s.status;
  $("#runmeta").textContent=`Epoch ${s.epoch}/${c.epochs} · Batch ${s.batch}/${s.batches}`;
  $("#optcfg").textContent=c.optimizer+" · "+(c.optimizer==="SGD"?"momentum 0":c.optimizer==="Momentum"?"momentum 0.9":"β₁ .9 · β₂ .999 · ε 1e−8"+(c.optimizer==="AdamW"?" · decay .01":""));
  $("#reference").hidden=active||s.status==="recorded";$("#reference").disabled=pending;
  $("#trainacc").textContent="Training accuracy "+(100*last.accuracy).toFixed(1)+"%";
  $("#samples").title="Decision surface evaluated at epoch "+s.boundary_epoch;
  $("#stop").hidden=!active;$("#stop").disabled=pending||s.status==="stopping";
  $("#start").disabled=pending||["stopping","pausing"].includes(s.status);
  const [sym,word]=s.status==="running"?["pause","Pause"]:s.status==="paused"?["play","Resume"]:["play","Start training"];
  $("#start").innerHTML=icon(sym)+word;$("#reset").disabled=pending;
  const metric=(title,value,unit,mini="")=>`<div class="metric"><span>${title}</span><strong>${value}</strong><small>${unit}</small>${mini}</div>`;
  $("#metrics").innerHTML=metric("Training loss",last.loss.toFixed(4),"",spark(s.history.map(x=>x.loss),"#b39af6"))+
    metric("Validation loss",last.val_loss.toFixed(4),"",spark(s.history.map(x=>x.val_loss),"#76d2c7"))+
    metric("Validation accuracy",(100*last.val_accuracy).toFixed(1),"%",spark(s.history.map(x=>x.val_accuracy),"#76d2c7"))+
    metric("Training time",s.seconds.toFixed(2),"s");
  $("#metrics").title=`Loss and accuracy at completed epoch ${last.epoch}. Training accuracy ${(last.accuracy*100).toFixed(2)}%. Time measures active minibatch updates.`;
  $("#params").textContent=s.parameters.toLocaleString()+" parameters";
  $("#arch").innerHTML=architecture(c);
  const widths=[2,...Array(c.layers).fill(c.width),2];
  $("#sizes").innerHTML=widths.slice(1).map((n,i)=>`<span>Linear ${widths[i]}→${n} · ${(widths[i]+1)*n} params</span>`).join("");
  sampleLabel();paint();
}
async function act(path,body){
  if(pending)return;pending=true;++serial;trainState(false);
  try{s=await api(path,body)}catch(e){error(e);s=await api("state")}finally{pending=false;if(page==="training")trainState(true)}
}
async function route(){
  const key=location.hash.slice(1), id=Object.hasOwn(routes,key)?key:"training";page=id;const ticket=++serial;
  cleanup();cleanup=()=>{};document.body.classList.remove("menu-open");menu.setAttribute("aria-expanded","false");
  for(const a of document.querySelectorAll("[data-route]")){if(a.dataset.route===id)a.setAttribute("aria-current","page");else a.removeAttribute("aria-current")}
  $("#page-name").textContent=routes[id][0];document.title=routes[id][0]+" · GRADIENT Studio";
  try{
    if(id==="training"){const state=await api("state");if(ticket!==serial)return;s=state;trainLayout();trainState(true)}
    else{await otherView(id,{api,$,head,panelHead,button,icon,error,current:()=>ticket===serial,setCleanup:fn=>cleanup=fn})}
  }catch(e){error(e)}
}
async function poll(){
  if(page==="training"&&!pending&&s&&$("#metrics")){
    const ticket=serial;
    try{const next=await api("state");if(ticket===serial&&!pending&&page==="training"){
      const changed=JSON.stringify(next.config)!==JSON.stringify(s.config);
      if(changed||next.status!==s.status||next.seconds!==s.seconds||next.history.length!==s.history.length){s=next;trainState(changed);if(s.message)error(new Error(s.message))}
    }}catch(e){error(e)}
  }
  setTimeout(poll,page==="training"&&s&&isActive(s.status)?250:1800);
}
$(".skip").onclick=e=>{e.preventDefault();$("#main").focus()};
$("#close-expand").onclick=()=>$("#expanded").close();
try{
  const rt=await api("runtime");defaults=rt.defaults;$("#runtime").textContent="Python "+rt.python;$("#runtime").title="NumPy "+rt.numpy;
  window.addEventListener("hashchange",route);await route();poll();
}catch(e){error(e)}
