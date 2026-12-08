// Optional verification tool. Node built-ins only; Chrome DevTools travels over pipes.
import assert from "node:assert/strict";
import {spawn} from "node:child_process";
import {once} from "node:events";
import {mkdtemp, mkdir, writeFile, rm} from "node:fs/promises";
import {tmpdir} from "node:os";
import {join} from "node:path";
import {setTimeout as delay} from "node:timers/promises";
const base=process.argv[2]||"http://127.0.0.1:8765";
assert.equal(new URL(base).hostname,"127.0.0.1");
const out=process.argv[3]||"studio/screenshots",profile=await mkdtemp(join(tmpdir(),"gradient8-profile-"));
await mkdir(out,{recursive:true});
const chrome=spawn(process.env.CHROME||"google-chrome",["--headless","--disable-gpu","--no-first-run",
  "--no-default-browser-check","--disable-background-networking","--disable-component-update",
  "--disable-sync","--remote-debugging-pipe","--user-data-dir="+profile,"about:blank"],
  {stdio:["ignore","ignore","pipe","pipe","pipe"]});
const pending=new Map(),errors=[],messages=[];let seq=0,buffer="",session,stderr="";
chrome.stderr.on("data",b=>stderr=(stderr+b.toString()).slice(-2000));
chrome.stdio[4].setEncoding("utf8");chrome.stdio[4].on("data",chunk=>{
  buffer+=chunk;let pos;
  while((pos=buffer.indexOf("\0"))!==-1){const msg=JSON.parse(buffer.slice(0,pos));buffer=buffer.slice(pos+1);
    if(msg.method==="Runtime.exceptionThrown")errors.push(msg.params.exceptionDetails.exception?.description||msg.params.exceptionDetails.text);
    if(msg.method==="Log.entryAdded"&&msg.params.entry.level==="error")errors.push(msg.params.entry.text);
    if(msg.id&&pending.has(msg.id)){const {yes,no,timer}=pending.get(msg.id);pending.delete(msg.id);clearTimeout(timer);
      if(msg.error)no(new Error(msg.error.message));else yes(msg.result);}
  }
});
function send(method,params={},sid=session){
  return new Promise((yes,no)=>{const id=++seq;const timer=setTimeout(()=>{pending.delete(id);no(new Error("CDP timeout: "+method+" "+stderr))},8000);
    pending.set(id,{yes,no,timer});chrome.stdio[3].write(JSON.stringify({id,method,params,sessionId:sid})+"\0");
  });
}
async function js(expression){const r=await send("Runtime.evaluate",{expression,returnByValue:true,awaitPromise:true});
  if(r.exceptionDetails)throw new Error(r.exceptionDetails.exception?.description||r.exceptionDetails.text);return r.result.value}
async function until(expression){for(let i=0;i<100;i++){if(await js(expression))return;await delay(65)}throw new Error("Timeout: "+expression+"; alert "+await js('document.querySelector("#notice")?.textContent'))}
async function click(id){await js(`document.querySelector(${JSON.stringify(id)}).click()`)}
async function snap(name){await js("new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)))");
  const {data}=await send("Page.captureScreenshot",{format:"png"});await writeFile(join(out,name+".png"),Buffer.from(data,"base64"));messages.push("screenshot "+name)}
const film=process.env.GRADIENT_DEMO_DIR;
let frame=0;
async function captureFrames(count){
  if(!film)return;
  await mkdir(film,{recursive:true});
  for(let i=0;i<count;i++){
    const {data}=await send("Page.captureScreenshot",{format:"png"});
    await writeFile(join(film,String(++frame).padStart(3,"0")+".png"),Buffer.from(data,"base64"));
    await delay(110);
  }
}
async function resize(width,height,mobile=false){await send("Emulation.setDeviceMetricsOverride",{width,height,deviceScaleFactor:1,mobile})}
async function nav(id,selector){await click('[data-route="'+id+'"]');await until('!!document.querySelector('+JSON.stringify(selector)+')')}
const phase='document.querySelector("#phase")?.textContent';
try{
  const ver=await send("Browser.getVersion");
  const {targetId}=await send("Target.createTarget",{url:"about:blank"});session=(await send("Target.attachToTarget",{targetId,flatten:true})).sessionId;
  await send("Runtime.enable");await send("Page.enable");await send("Log.enable");await resize(1440,950);
  await send("Page.navigate",{url:base});await until('!!document.querySelector("#params")?.textContent');
  await js('fetch("/api/reference",{method:"POST",headers:{"Content-Type":"application/json"},body:"{}"})');await until(phase+'==="Reference run" && !document.querySelector("#start").disabled');
  await snap("training-lab");await click("#expand");await until('document.querySelector("dialog").open');await click("#close-expand");
  await js('let e=document.querySelector("#batch");e.value=8;e.dispatchEvent(new Event("change",{bubbles:true}))');
  await until(phase+'==="Initialized"');
  if(film){
    await js('let ep=document.querySelector("#epochs");ep.value=200;ep.dispatchEvent(new Event("change",{bubbles:true}))');
    await until('!document.querySelector("#start").disabled && document.querySelector("#runmeta").textContent.includes("/200")');
    await captureFrames(2);
  }
  await click("#start");await until(phase+'==="Running"');
  await until('document.querySelector("#runmeta").textContent.match(/Epoch [1-9]/)');
  await captureFrames(5);await click("#start");await until(phase+'==="Paused"');
  await captureFrames(2);const paused=await js('document.querySelector("#runmeta").textContent');await delay(350);assert.equal(await js('document.querySelector("#runmeta").textContent'),paused);
  await click("#start");await until(phase+'==="Running"');await captureFrames(4);await click("#stop");await until(phase+'==="Stopped"');
  await captureFrames(2);await click("#reset");await until(phase+'==="Initialized"');await click("#reference");await until(phase+'==="Reference run"');messages.push("training start/pause/resume/stop/reset, preview and expanded plot passed");
  await nav("digits","#pixels");await until('document.querySelector("#guess").textContent!=="—"');await snap("digit-lab");
  await click("#clear");assert.equal(await js('document.querySelector("#guess").textContent'),"—");
  const pos=await js('(()=>{const r=document.querySelector(".pixel:nth-child(12)").getBoundingClientRect();return {x:r.x+r.width/2,y:r.y+r.height/2}})()');
  await send("Input.dispatchMouseEvent",{type:"mousePressed",button:"left",clickCount:1,...pos});
  await send("Input.dispatchMouseEvent",{type:"mouseReleased",button:"left",clickCount:1,...pos});
  assert.match(await js('document.querySelector(".pixel:nth-child(12)").ariaLabel'),/intensity 16/);
  await click("#infer");await until('document.querySelector("#guess").textContent!=="—"');
  assert.equal(await js('document.querySelectorAll("#probs progress").length'),10);messages.push("draw, clear, ten inference probabilities passed");
  await nav("graphs","#graphpane svg");await click("#in");await click("#fit");
  await js('let g=document.querySelector("#graph-name");g.value="branched-tensor";g.dispatchEvent(new Event("change"))');
  await until('document.querySelector("#graphstats").textContent.startsWith("7 nodes")');await snap("graph-explorer");
  await nav("optimizers","#study");await snap("optimizer-lab");
  await nav("benchmarks","#inferbench table");
  const prior=await js('document.querySelector("#inferbench").textContent');
  await js('let bench=document.querySelector("#workload");bench.value="add";bench.dispatchEvent(new Event("change"))');
  assert.notEqual(await js('document.querySelector("#inferbench").textContent'),prior);
  await snap("benchmarks");
  await nav("training","#boundary");await resize(390,844,true);
  assert(await js('document.documentElement.scrollWidth<=innerWidth'));
  await click("#menu");await until('document.body.classList.contains("menu-open")');await nav("digits","#pixels");await click("#menu");await nav("training","#boundary");await snap("training-mobile");
  messages.push("graph selector/zoom, recorded charts, mobile menu and layout passed");
  assert.deepEqual(errors,[]);console.log(JSON.stringify({browser:ver.product,viewport:[1440,950],mobile:[390,844],messages,errors,liveDemoFrames:frame},null,2));
}finally{
  const exited=once(chrome,"exit").catch(()=>{});await send("Browser.close",{},undefined).catch(()=>chrome.kill());await exited;await rm(profile,{recursive:true,force:true});
}
