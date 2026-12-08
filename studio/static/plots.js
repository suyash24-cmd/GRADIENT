const colors={violet:"#baa3ff",teal:"#68ded1",grid:"#383b46",label:"#a4a8b7"};
const mono='10px "IBM Plex Mono",monospace';
function surface(canvas){
  const w=canvas.clientWidth,h=canvas.clientHeight,d=Math.min(devicePixelRatio||1,2);
  canvas.width=Math.round(w*d);canvas.height=Math.round(h*d);
  const ctx=canvas.getContext("2d");ctx.scale(d,d);
  return {ctx,w,h};
}
function stroke(ctx,x,y,u,v){ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(u,v);ctx.stroke()}
function text(ctx,value,x,y,align="left"){ctx.fillStyle=colors.label;ctx.font=mono;ctx.textAlign=align;ctx.fillText(value,x,y)}
export function boundary(canvas,s,split="all"){
  const {ctx,w,h}=surface(canvas),l=45,r=w-12,t=10,b=h-32;
  if(r<=l||b<=t||!s.boundary)return;
  const n=s.resolution,p=s.boundary,[xmin,xmax,ymin,ymax]=s.bounds;
  const xx=x=>l+(x-xmin)/(xmax-xmin)*(r-l),yy=y=>b-(y-ymin)/(ymax-ymin)*(b-t);
  const gx=i=>l+i*(r-l)/(n-1),gy=j=>b-j*(b-t)/(n-1);
  ctx.save();ctx.beginPath();ctx.rect(l,t,r-l,b-t);ctx.clip();
  const sw=(r-l)/(n-1),sh=(b-t)/(n-1);
  for(let j=0;j<n;j++)for(let i=0;i<n;i++){
    const v=p[j*n+i]/255;
    const a=[49,41,71],z=[24,62,64];
    ctx.fillStyle='rgb('+a.map((q,k)=>Math.round(q+(z[k]-q)*v)).join(',')+')';
    ctx.fillRect(gx(i)-sw/2,gy(j)-sh/2,sw+1,sh+1);
  }
  // Predictions are sampled at grid vertices. Interpolate the contour crossings.
  for(const level of [32,80,127.5,175,223]){
    ctx.beginPath();ctx.strokeStyle=level===127.5?"#d5d5df":"#8b9da966";
    ctx.lineWidth=level===127.5?1.4:.7;ctx.setLineDash(level===127.5?[]:[3,4]);
    for(let j=0;j<n-1;j++)for(let i=0;i<n-1;i++){
      const values=[p[j*n+i],p[j*n+i+1],p[(j+1)*n+i+1],p[(j+1)*n+i]];
      const dx=[0,1,1,0],dy=[0,0,1,1],hits=[];
      for(let a=0;a<4;a++){
        const z=(a+1)%4;
        if((values[a]<level)===(values[z]<level))continue;
        const f=(level-values[a])/(values[z]-values[a]);
        hits.push([gx(i+dx[a]+f*(dx[z]-dx[a])),gy(j+dy[a]+f*(dy[z]-dy[a]))]);
      }
      for(let k=1;k<hits.length;k+=2){ctx.moveTo(...hits[k-1]);ctx.lineTo(...hits[k])}
    }ctx.stroke();
  }
  ctx.setLineDash([2,5]);ctx.strokeStyle="#adb2c22b";ctx.lineWidth=.8;
  for(let x=Math.ceil(xmin);x<=xmax;x++)stroke(ctx,xx(x),t,xx(x),b);
  for(let y=Math.ceil(ymin*2)/2;y<=ymax;y+=.5)stroke(ctx,l,yy(y),r,yy(y));
  ctx.setLineDash([]);
  s.points.forEach(([x,y],i)=>{
    if(split==="train"&&i>=s.train_count||split==="val"&&i<s.train_count)return;
    const u=xx(x),v=yy(y);ctx.fillStyle=s.labels[i]?colors.teal:colors.violet;
    ctx.strokeStyle=s.labels[i]?"#1d4543":"#352b4a";ctx.lineWidth=.9;
    ctx.beginPath();
    if(s.labels[i]){ctx.roundRect(u-2.65,v-2.65,5.3,5.3,.7)}
    else ctx.arc(u,v,3.05,0,2*Math.PI);
    ctx.fill();ctx.stroke();
  });ctx.restore();
  for(let x=Math.ceil(xmin);x<=xmax;x++)text(ctx,x,xx(x),b+13,"center");
  for(let y=Math.ceil(ymin*2)/2;y<=ymax;y+=.5)text(ctx,y.toFixed(1),l-7,yy(y)+3,"right");
  text(ctx,"Feature 1",(l+r)/2,h-2,"center");
  ctx.save();ctx.translate(10,(t+b)/2);ctx.rotate(-Math.PI/2);text(ctx,"Feature 2",0,0,"center");ctx.restore();
}
export function lines(canvas,series,{xLabel="Epoch",digits=2}={}){
  const {ctx,w,h}=surface(canvas),l=47,r=w-14,t=12,b=h-31;
  const all=series.flatMap(s=>s.pts);
  if(!all.length||w<70)return;
  const xmax=Math.max(1,...all.map(p=>p[0])),ymax=Math.max(.001,...all.map(p=>p[1]))*1.06;
  const x=v=>l+(r-l)*v/xmax,y=v=>b-(b-t)*v/ymax;
  for(let i=0;i<4;i++){const v=ymax*i/3;ctx.strokeStyle=colors.grid;ctx.setLineDash([2,4]);stroke(ctx,l,y(v),r,y(v));text(ctx,v.toFixed(digits),l-7,y(v)+3,"right")}
  ctx.setLineDash([]);
  for(let i=0;i<5;i++){const v=xmax*i/4;text(ctx,Math.round(v),x(v),b+14,"center")}
  for(const s of series){
    ctx.strokeStyle=s.color;ctx.lineWidth=1.8;ctx.setLineDash(s.dashed?[4,3]:[]);ctx.beginPath();
    s.pts.forEach(([a,z],i)=>{if(i)ctx.lineTo(x(a),y(z));else ctx.moveTo(x(a),y(z))});ctx.stroke();
    const [ex,ey]=s.pts.at(-1);ctx.fillStyle=s.color;ctx.beginPath();ctx.arc(x(ex),y(ey),2.3,0,7);ctx.fill();
  }
  ctx.setLineDash([]);text(ctx,xLabel,(l+r)/2,h-1,"center");
}
export function spark(values,color){
  if(values.length<2)return "";
  const lo=Math.min(...values),range=Math.max(...values)-lo||1;
  const pts=values.map((a,i)=>(1+42*i/(values.length-1)).toFixed(1)+","+(22-19*(a-lo)/range).toFixed(1)).join(" ");
  return '<svg class="spark" viewBox="0 0 45 25" aria-hidden="true"><polyline points="'+pts+'" stroke="'+color+'" fill="none" stroke-width="1.4"/></svg>';
}
export function architecture(c){
  const sizes=[2,...Array(c.layers).fill(c.width),2],ns=sizes.length;
  const x=i=>34+i*288/(ns-1),num=i=>Math.min(sizes[i],5);
  const y=(i,j)=>68+(j-(num(i)-1)/2)*17;
  let edges="",nodes="",labels="";
  for(let i=0;i<ns;i++){
    const color=i===0?"#8e9cb7":i===ns-1?"#69dacf":"#b09aeb";
    for(let j=0;j<num(i);j++){
      if(i)for(let k=0;k<num(i-1);k++) edges+='<line x1="'+x(i-1)+'" y1="'+y(i-1,k)+'" x2="'+x(i)+'" y2="'+y(i,j)+'" stroke="#514b62" stroke-width=".8"/>';
      nodes+='<circle cx="'+x(i)+'" cy="'+y(i,j)+'" r="4.8" stroke="'+color+'" stroke-width="1.6" fill="#23212d"/>';
    }
    const name=i===0?"INPUT":i===ns-1?"LOGITS":"RELU "+i;
    labels+='<text x="'+x(i)+'" y="14" fill="#acabb8" font-size="9">'+name+'</text><text x="'+x(i)+'" y="134" fill="'+color+'" font-size="11">B × '+sizes[i]+'</text>';
  }
  return '<svg class="arch" role="img" aria-label="Network layers '+sizes.join(', ')+'" viewBox="0 0 356 148" text-anchor="middle">'+edges+nodes+labels+'</svg>';
}
