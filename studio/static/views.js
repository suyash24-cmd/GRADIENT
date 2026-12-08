import {lines} from "./plots.js";
const palette=["#b69afa","#67d9ca","#ebbd7e","#8aaae3"];
const table=(headers,rows)=>`<div class="tablewrap"><table><thead><tr>${headers.map(h=>`<th scope="col">${h}</th>`).join("")}</tr></thead><tbody>${rows.map(r=>`<tr>${r.map((c,i)=>i?`<td>${c}</td>`:`<th scope="row">${c}</th>`).join("")}</tr>`).join("")}</tbody></table></div>`;
const label={a7:"GRADIENT a7",a8:"GRADIENT a8",torch:"PyTorch",numpy:"NumPy",sgd:"SGD",momentum:"Momentum",adam:"Adam",adamw:"AdamW"};
const fmt=(x,d=2)=>Number(x).toLocaleString("en-US",{minimumFractionDigits:d,maximumFractionDigits:d});
const percent=x=>fmt(100*x,2)+"%";

async function digits({$,api,head,panelHead,button,current,error}){
  const info=await api("digits");if(!current())return;
  $("#main").innerHTML=head("Handwritten digit lab","Draw on the 8 × 8 grid and inspect the model’s ten class probabilities.")+`<div class="studygrid">
  <section class="panel">${panelHead("Digit input","digit",button("clear","Clear","reset"))}
  <div class="panelbody"><label class="pickrow">Dataset example <select id="digit-ex" class="select">${info.samples.map(s=>`<option value="${s.label}">Digit ${s.label}</option>`).join("")}<option value="draw" disabled>Custom drawing</option></select></label>
  <div class="digitgrid" id="pixels" role="group" aria-label="Drawing grid. Drag to draw, or toggle pixels with the keyboard."></div>
  <div class="pickrow">${button("infer","Run inference","play",true)}<span class="aux">64 pixels · intensity 0–16</span></div></div></section>
  <section class="panel">${panelHead("Class probabilities","bench")}<div class="panelbody"><div id="guess" class="resultlabel" aria-live="polite">—</div><p class="aux">Predicted digit</p><div id="probs" class="probs"></div></div></section></div>
  <section class="panel evidence-note"><div class="panelbody"><h2>Model provenance</h2><p class="notes">GRADIENT 64 → 64 → 10 ReLU classifier. The Studio weights resume the verified epoch-one checkpoint and complete the original 30-epoch schedule. Example inputs come from the validation split of the UCI training file. Arbitrary drawings can differ from the dataset’s handwriting.</p><p class="caption">Phase 5 historical official test accuracy: <strong>${percent(info.historical_test_accuracy)}</strong>. Studio checkpoint validation: ${percent(info.validation_accuracy)}. Seed 3500 · float32 · Adam 0.001.</p><small class="mono hash">Checkpoint SHA-256 · ${info.weights_sha256}</small></div></section>`;
  let pixels=[],version=0,last=-1,drawing=false;
  const grid=$("#pixels");
  for(let i=0;i<64;i++){
    const el=document.createElement("button");el.className="pixel";el.dataset.i=i;
    el.onkeydown=e=>{if(e.key===" "||e.key==="Enter"){e.preventDefault();pixels[i]=pixels[i]?0:16;changed()}};grid.append(el);
  }
  function output(p=null){
    $("#guess").textContent=p?p.prediction:"—";
    $("#probs").innerHTML=Array.from({length:10},(_,i)=>`<div class="prob ${p&&p.prediction===i?"topclass":""}"><strong>${i}</strong><progress aria-label="Digit ${i}" max="1" value="${p?p.probabilities[i]:0}"></progress><span>${p?percent(p.probabilities[i]):"—"}</span></div>`).join("");
  }
  function draw(){
    for(let i=0;i<64;i++){const el=grid.children[i],v=pixels[i]/16;
      el.style.backgroundColor=`rgb(${Math.round(22+184*v)} ${Math.round(22+164*v)} ${Math.round(28+218*v)})`;
      el.setAttribute("aria-label",`Row ${1+(i>>3)}, column ${1+i%8}, intensity ${pixels[i]}`);}
  }
  function changed(){version++;$("#digit-ex").value="draw";draw();output()}
  function brush(e){
    const el=document.elementFromPoint(e.clientX,e.clientY)?.closest(".pixel");
    if(!el||!grid.contains(el))return;
    const i=Number(el.dataset.i);if(i===last)return;last=i;pixels[i]=16;
    for(const j of [i-8,i+8,i-1,i+1])if(j>=0&&j<64&&Math.abs(j%8-i%8)<=1)pixels[j]=Math.max(pixels[j],4);
    changed();
  }
  grid.onpointerdown=e=>{drawing=true;last=-1;grid.setPointerCapture(e.pointerId);brush(e)};
  grid.onpointermove=e=>{if(drawing)brush(e)};grid.onlostpointercapture=()=>drawing=false;
  async function infer(){const id=version;try{const p=await api("infer",{pixels});if(current()&&version===id)output(p)}catch(e){error(e)}}
  function pick(){version++;pixels=[...info.samples[Number($("#digit-ex").value)].pixels];draw();output();infer()}
  $("#digit-ex").onchange=pick;$("#digit-ex").value="3";$("#infer").onclick=infer;$("#clear").onclick=()=>{pixels=Array(64).fill(0);changed()};pick();
}

async function graphs({$,head,panelHead,button,current,error}){
  if(!current())return;
  const examples={"shared-scalar":["Shared scalar","a = x × x; output = a × a + a, with x = 3. The two edges from x preserve both operand positions."],
    "branched-tensor":["Branched tensor","A ReLU result feeds two branches before multiplication and summation."],
    "mlp-loss":["MLP cross-entropy","Two examples pass through a 2 → 3 → 2 ReLU network and a class-last cross-entropy loss."]};
  $("#main").innerHTML=head("Graph explorer","Inspect the actual nodes and operand slots exported by GRADIENT.")+`<section class="panel">
  ${panelHead("Computation graph","graph",`<select aria-label="Graph example" id="graph-name">${Object.entries(examples).map(([k,[v]])=>`<option value="${k}">${v}</option>`).join("")}</select>`)}
  <div class="graphwindow" tabindex="0" aria-label="Computation graph. Scroll or drag to pan." id="graphpane"></div>
  <div class="runfoot"><span id="graphstats"></span><div class="actions">${button("out","Zoom out","minus")}${button("fit","Fit","expand")}${button("in","Zoom in","zoom")}</div></div></section>
  <section class="panel evidence-note"><div class="panelbody"><h2>Example notes</h2><p class="notes" id="explain"></p><p class="caption">Node text and numbered operand edges come directly from <code>gradient.graph.to_svg</code>. Leaf gradients were computed before export.</p></div></section>`;
  const pane=$("#graphpane");let svg,scale=1,natural=0,seq=0;
  function zoom(fit=false,factor=1){if(!svg)return;scale=fit?Math.min(pane.clientWidth/natural,pane.clientHeight/svg.viewBox.baseVal.height):Math.max(.1,Math.min(5,scale*factor));
    svg.setAttribute("width",natural*scale);svg.setAttribute("height",svg.viewBox.baseVal.height*scale)}
  async function load(){
    const key=$("#graph-name").value, ticket=++seq;
    try{const r=await fetch("/api/graph/"+key);if(!r.ok)throw new Error("Graph unavailable.");
      const xml=new DOMParser().parseFromString(await r.text(),"image/svg+xml");
      if(!current()||ticket!==seq)return;svg=document.importNode(xml.documentElement,true);pane.replaceChildren(svg);natural=svg.viewBox.baseVal.width;zoom(true);
      $("#graphstats").textContent=svg.querySelectorAll("g.node").length+" nodes · "+svg.querySelectorAll("g.edge").length+" operand edges";
      $("#explain").textContent=examples[key][1];
    }catch(e){error(e)}
  }
  let drag;
  pane.onpointerdown=e=>{drag=[e.clientX,e.clientY,pane.scrollLeft,pane.scrollTop];pane.setPointerCapture(e.pointerId)};
  pane.onpointermove=e=>{if(drag){pane.scrollLeft=drag[2]+drag[0]-e.clientX;pane.scrollTop=drag[3]+drag[1]-e.clientY}};
  pane.onlostpointercapture=()=>drag=null;
  $("#graph-name").onchange=load;$("#in").onclick=()=>zoom(false,1.4);$("#out").onclick=()=>zoom(false,1/1.4);$("#fit").onclick=()=>zoom(true);await load();
}

async function optimizers({$,api,head,panelHead,current,setCleanup}){
  const {runs}=await api("optimizers");if(!current())return;
  $("#main").innerHTML=head("Optimizer laboratory","Compare the recorded Phase 5 runs with identical initial weights, split and minibatch order.")+`<div class="bodygap"><section class="panel">
  ${panelHead("Loss trajectories","curve",'<select aria-label="Loss series" id="series"><option value="val_loss">Validation loss</option><option value="train_loss">Training loss</option></select>')}
  <canvas id="study" class="studygraph" aria-label="Recorded optimizer loss by epoch"></canvas><div id="optimlegend" class="plotfoot"></div></section>
  <section class="panel">${panelHead("Recorded results","optim",'<span class="status">Phase 5</span>')}
  ${table(["Optimizer","Learning rate","Final val. loss","Validation accuracy","Training time"],runs.map(r=>[label[r.name],r.lr,fmt(r.history.at(-1).val_loss,4),percent(r.accuracy),fmt(r.seconds,3)+" s"]))}
  <div class="info">Two moons · 2 → 32 → 32 → 2 · 20 epochs · batch 64 · seed 3500. Duration measures minibatch training. Each optimizer used its predeclared learning rate.</div></section></div>`;
  for(const [i,r] of runs.entries()){const el=document.createElement("span");el.textContent="━ "+label[r.name];el.style.color=palette[i];$("#optimlegend").append(el)}
  const plot=()=>lines($("#study"),runs.map((r,i)=>({color:palette[i],pts:r.history.map(x=>[x.epoch,x[$("#series").value]])})));
  $("#series").onchange=plot;const obs=new ResizeObserver(plot);obs.observe($("#study"));setCleanup(()=>obs.disconnect());plot();
}

async function benchmarks({$,api,head,panelHead,current,setCleanup}){
  const d=await api("benchmarks");if(!current())return;
  const fetchRow=(caseName,scope,b,dtype="float32")=>d.timing.find(r=>r.case===caseName&&r.scope===scope&&r.backend===b&&r.dtype===dtype);
  const interval=r=>fmt(r.median_us)+" ["+fmt(r.q1_us)+", "+fmt(r.q3_us)+"]";
  const workloads=[["add","Broadcast add"],["multiply_sum","Broadcast multiply + sum"],["mm64","64² matmul"],["mm256","256² matmul"],["asym","Asymmetric matmul"],["large","Large asymmetric matmul"],["mlp32","Batch-32 MLP"]];
  $("#main").innerHTML=head("Benchmark explorer","Explore the frozen Phase 7 CPU measurements and their process-to-process variation.")+`<div class="bodygap"><section class="panel">
  ${panelHead("Inference latency","bench",`<select id="workload" aria-label="Inference workload">${workloads.map(([k,v])=>`<option value="${k}">${v}</option>`).join("")}</select>`)}
  <div id="inferbench"></div></section><div class="studygrid"><section class="panel">${panelHead("Training throughput","lab")}${table(["Batch","a8 examples/s","PyTorch examples/s"],[1,32,128].map(n=>[n,...["a8","torch"].map(b=>fmt(fetchRow("mlp"+n,"step",b).examples_per_sec,0))]))}
  <div class="info">Complete Adam step · 64 → 64 → 10 ReLU · float32</div></section><section class="panel">${panelHead("Packed matmul backward","layers")}
  ${table(["Measurement","a7","a8"],[["Median (ms)",...["a7","a8"].map(b=>fmt(fetchRow("large","backward",b).median_us/1000))],["Q1–Q3 (ms)",...["a7","a8"].map(b=>{const r=fetchRow("large","backward",b);return fmt(r.q1_us/1000)+"–"+fmt(r.q3_us/1000)})],...["traced_mib","peak_rss_mib"].map((k,i)=>[["Traced peak (MiB)","Peak RSS (MiB)"][i],...["a7","a8"].map(b=>fmt(d.allocation.find(a=>a.backend===b)[k]))])])}</section></div>
  <section class="panel">${panelHead("Training memory","cpu",'<span class="status">1,000 updates</span>')}<canvas id="memplot" class="studygraph" aria-label="Median current RSS in MiB across training steps"></canvas><div class="info">Current RSS (MiB) · violet: a7 · teal: a8 · amber: PyTorch</div>
  ${table(["Backend","Process peak RSS [Q1, Q3], MiB","Live output refs"],["a7","a8","torch"].map(b=>{const r=d.memory.find(x=>x.backend===b&&x.scenario==="1000");return [label[b],fmt(r.peak_mib)+" ["+fmt(r.q1_mib)+", "+fmt(r.q3_mib)+"]",r.max_refs_alive+" / "+r.refs_checked]}))}
  </section><section class="panel"><div class="panelbody"><h2>Measurement conditions</h2><p class="notes">AMD Ryzen 5 3500U · Fedora 44 · battery power · logical CPU 2 · one BLAS thread and one PyTorch intra/inter-op thread. Five warmups, twenty timed samples, five fresh processes. Tables use the median and quartiles of process medians. a7/a8 use the paired sweep; NumPy/PyTorch use the three-backend sweep.</p><p class="caption">GRADIENT widens float32 matmul adjoints to float64. PyTorch uses native float32 here. NumPy supplies inference timings. Peak RSS includes interpreter and allocator memory; weak references track sampled outputs.</p></div></section></div>`;
  function inference(){const k=$("#workload").value;$("#inferbench").innerHTML=table(["Backend","Median [Q1, Q3], µs","IQR, µs"],["numpy","a8","torch"].map(b=>{const r=fetchRow(k,"inference",b);return [label[b],interval(r),fmt(r.iqr_us)]}))}
  $("#workload").onchange=inference;$("#workload").value="mlp32";inference();
  const plot=()=>lines($("#memplot"),["a7","a8","torch"].map((k,i)=>({color:palette[i],pts:d.traces[k]})),{xLabel:"Training step",digits:0});
  const obs=new ResizeObserver(plot);obs.observe($("#memplot"));setCleanup(()=>obs.disconnect());plot();
}
export async function otherView(page,ctx){await ({digits,graphs,optimizers,benchmarks})[page](ctx)}
