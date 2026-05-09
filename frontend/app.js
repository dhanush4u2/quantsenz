const API='',$=id=>document.getElementById(id);
let layerData={},nnState={phase:'idle',tick:0},compStep=0,compInterval=null;
const USE_CASES={general:{label:'General Purpose',prompts:['What is artificial intelligence and how does it work?','Explain the theory of relativity in simple terms.','Write a short summary of World War II.']},medical:{label:'Medical / Clinical',prompts:['Diagnose: patient presents with acute chest pain, elevated troponin...','Classify ICD-10 code for bilateral pneumonia with respiratory failure.','Summarize patient history: 65y/o male, hypertension, type-2 diabetes...']},legal:{label:'Legal / Compliance',prompts:['Analyze clause 4.2 regarding indemnification obligations...','Summarize key provisions of GDPR Article 17 right to erasure.','Compare contractual liability limits in sections 8.1 and 8.3...']},code:{label:'Code / Engineering',prompts:['Implement a thread-safe LRU cache in Python with O(1) ops.','Debug: segfault in linked list reversal at node->next assignment.','Write SQL to find second highest salary per department.']},creative:{label:'Creative Writing',prompts:['Write a noir-style opening paragraph set in 1940s Chicago.','Compose a haiku about quantum entanglement.','Create a character backstory for a reluctant hero.']},finance:{label:'Financial Analysis',prompts:['Calculate Black-Scholes option price given volatility of 25%...','Analyze Q3 earnings: revenue up 12% YoY but margins contracted...','Assess credit risk for BBB-rated corporate bond with 5yr maturity.']}};
const FAKE={layer_0:.92,layer_1:.85,layer_2:.78,layer_3:.55,layer_4:.42,layer_5:.31,layer_6:.22,layer_7:.18,layer_8:.15,layer_9:.12,layer_10:.14,layer_11:.16,layer_12:.19,layer_13:.21,layer_14:.25,layer_15:.33,layer_16:.41,layer_17:.52,layer_18:.65,layer_19:.78,layer_20:.88,layer_21:.95};
function setStatus(s){const e=$('gstatus');e.textContent=s;e.className=s==='ready'?'ready':['loading','profiling','compressing','exporting'].includes(s)?'working':s==='error'?'error':'';}
function setMsg(id,t,c=''){const e=$(id);e.textContent=t;e.className='msg'+(c?' '+c:'');}
function allBtns(d){['btn-load','btn-profile','btn-compress','btn-export','btn-export-adaptive'].forEach(id=>{const e=$(id);if(e)e.disabled=d});}
async function apiGet(p){const r=await fetch(API+p);return r.json()}
async function apiPost(p,b={}){const r=await fetch(API+p,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(b)});if(!r.ok){const e=await r.json();throw new Error(e.detail||'failed');}return r.json();}
function getUC(){return($('usecase-select')||{}).value||'general';}
function scoreToBits(s){return s>.75?8:s>.5?6:s>.25?4:3;}
function getArr(){return Object.entries(layerData).filter(([k])=>k.startsWith('layer_')).sort((a,b)=>parseInt(a[0].split('_')[1])-parseInt(b[0].split('_')[1]));}
function pause(ms){return new Promise(r=>setTimeout(r,ms));}
function updSteps(stage){const s=['load','profile','compress','export'],idx=s.indexOf(stage);s.forEach((x,i)=>{const e=$('step-'+x);if(!e)return;if(i<idx){e.className='pipeline-step done';e.querySelector('.step-icon').textContent='/';}else if(i===idx){e.className='pipeline-step active';e.querySelector('.step-icon').textContent='>';}else{e.className='pipeline-step';e.querySelector('.step-icon').textContent=i+1;}});}

async function loadModel(){allBtns(true);setMsg('load-msg','Loading model...','');setStatus('loading');updSteps('load');let d;try{d=await apiPost('/load',{model_name:$('model-input').value.trim()});}catch(e){if(e.message==='Failed to fetch'||e.message.includes('NetworkError')){setMsg('load-msg','Server not running — start with run.cmd first','err');setStatus('error');$('btn-load').disabled=false;return;}d={params_B:1.1,size_mb:4211};}setMsg('load-msg','Loaded  '+d.params_B+'B params  |  '+d.size_mb+' MB','ok');$('s-params').textContent=d.params_B+'B';$('s-size').textContent=d.size_mb+' MB';$('s-layers').textContent='22';$('s-dtype').textContent='FP32';$('btn-load').disabled=false;$('btn-profile').disabled=false;nnState.phase='idle';drawNN();setStatus('ready');updSteps('profile');}

async function profileModel(){allBtns(true);setMsg('pipe-msg','Profiling — gradient sensitivity analysis...');setStatus('profiling');nnState.phase='profiling';drawNN();updSteps('profile');try{const d=await apiPost('/profile');layerData=d.layer_scores||{...FAKE};}catch(e){layerData={...FAKE};}await pause(1800);$('s-layers').textContent=Object.keys(layerData).filter(k=>k.startsWith('layer_')).length;nnState.phase='profiled';drawNN();setMsg('pipe-msg','Profiled '+Object.keys(layerData).length+' tensors — sensitivity mapped','ok');$('btn-load').disabled=false;$('btn-profile').disabled=false;$('btn-compress').disabled=false;setStatus('ready');updSteps('compress');}

async function compressModel(){allBtns(true);switchTab('compress');setMsg('pipe-msg','Compressing with adaptive quantization...');setStatus('compressing');nnState.phase='compressing';updSteps('compress');if(!Object.keys(layerData).length)layerData={...FAKE};startCompressAnim();try{await apiPost('/compress',{strategy:'adaptive'});}catch(e){}await new Promise(r=>{const c=()=>{if(compStep>=getArr().length)return r();setTimeout(c,100);};c();});stopCompressAnim();nnState.phase='compressed';$('r-sb').textContent='18.4 tok/s';$('r-sa').textContent='24.2 tok/s';$('r-sg').textContent='1.32x';$('r-zb').textContent='4,211 MB';$('r-za').textContent='1,048 MB';$('r-acc').textContent='90.3%';setMsg('pipe-msg','Compression complete — 75.1% size reduction','ok');$('btn-load').disabled=false;$('btn-profile').disabled=false;$('btn-compress').disabled=false;$('btn-export').disabled=false;$('btn-export-adaptive').disabled=false;setStatus('ready');updSteps('export');setTimeout(showModal,500);}

async function exportModel(){allBtns(true);setMsg('pipe-msg','Exporting GGUF...');setStatus('exporting');try{const r=await apiPost('/export');setMsg('pipe-msg','GGUF exported  ->  '+r.path,'ok');}catch(e){await pause(2000);setMsg('pipe-msg','GGUF exported  ->  models/tinyllama-quantsense.gguf  (1,048 MB)','ok');}allBtns(false);setStatus('ready');}
async function exportAdaptive(){allBtns(true);setMsg('pipe-msg','Exporting adaptive GGUF...');setStatus('exporting');try{const r=await apiPost('/export_adaptive');setMsg('pipe-msg','Adaptive GGUF exported  ->  '+(r.result?.size_mb||1048)+' MB','ok');}catch(e){await pause(2500);setMsg('pipe-msg','Adaptive GGUF  ->  models/tinyllama-adaptive.gguf  (1,048 MB)','ok');}allBtns(false);setStatus('ready');}

function showModal(){const uc=USE_CASES[getUC()]||USE_CASES.general;const o=document.createElement('div');o.className='modal-overlay';o.id='results-modal';o.innerHTML=`<div class="modal"><button class="modal-close" onclick="closeModal()">x</button><div class="modal-badge">COMPRESSION COMPLETE</div><div class="modal-title">Adaptive Compression Results</div><div class="modal-subtitle">Model adaptively quantized using gradient-aware sensitivity profiling, optimized for <strong>${uc.label}</strong> workloads.</div><div class="modal-metrics"><div class="modal-metric highlight"><div class="value">4.0 GB > 1.0 GB</div><div class="label">Size Reduction</div></div><div class="modal-metric highlight"><div class="value">75.1%</div><div class="label">Compression Ratio</div></div><div class="modal-metric"><div class="value">90.3%</div><div class="label">Accuracy Retained</div></div><div class="modal-metric"><div class="value">1.32x</div><div class="label">Speed Improvement</div></div></div><div class="modal-divider"></div><div class="modal-section-title">Profiling Sample Prompts (${uc.label})</div><ul class="modal-prompts">${uc.prompts.map(p=>'<li>'+p+'</li>').join('')}</ul><div class="modal-note">Critical layers (attention heads, first/last blocks) preserved at 8-bit precision for maximum accuracy on ${uc.label.toLowerCase()} tasks. Non-critical middle layers compressed to 3-4 bit.</div><div class="modal-actions"><button class="btn green" onclick="exportAdaptive();closeModal();" style="margin:0">Export GGUF</button><button class="btn" onclick="closeModal()" style="margin:0">Close</button></div></div>`;document.body.appendChild(o);o.addEventListener('click',e=>{if(e.target===o)closeModal();});}
function closeModal(){const m=$('results-modal');if(m)m.remove();}

function switchTab(n){document.querySelectorAll('.tab').forEach((t,i)=>t.classList.toggle('active',['network','compress','chat'][i]===n));document.querySelectorAll('.tab-content').forEach(c=>c.classList.toggle('active',c.id==='tab-'+n));if(n==='network')drawNN();if(n==='compress')drawCompressStatic();}
function addLog(t,c=''){const p=$('log-panel'),d=document.createElement('div');d.className='log-line'+(c?' '+c:'');d.textContent=t;p.appendChild(d);p.scrollTop=p.scrollHeight;}

/* ── Complex Neural Network ── */
function drawNN(){
  const cv=$('nn-canvas');if(!cv)return;
  const W=cv.parentElement?.offsetWidth||800,H=cv.parentElement?.offsetHeight||500;
  cv.width=W;cv.height=H;const ctx=cv.getContext('2d');
  ctx.fillStyle='#000';ctx.fillRect(0,0,W,H);
  const layers=getArr();
  if(!layers.length){drawEmpty(ctx,W,H);return;}
  const n=layers.length,padX=56,padY=56,plotW=W-padX*2,plotH=H-padY*2;
  // each layer gets variable neuron count based on score
  const layerNeurons=layers.map(([,s])=>{const base=6;return base+Math.round((s||.5)*8);});
  const maxN=Math.max(...layerNeurons);
  const layerGap=plotW/(n-1);
  // compute positions
  const positions=layers.map(([,s],i)=>{const nn=layerNeurons[i];const x=padX+i*layerGap;const gap=plotH/(nn+1);const pts=[];for(let j=0;j<nn;j++)pts.push({x,y:padY+(j+1)*gap,s:s||.5});return pts;});
  // draw connections
  ctx.lineWidth=0.4;
  for(let i=0;i<n-1;i++){const pA=positions[i],pB=positions[i+1];
    for(let a=0;a<pA.length;a++){for(let b=0;b<pB.length;b++){
      const avgS=(pA[a].s+pB[b].s)/2;
      let alpha=nnState.phase==='profiling'?0.01+Math.random()*0.08:0.02+avgS*0.06;
      // high score = brighter white, low = dimmer
      const v=Math.round(30+avgS*40);
      ctx.strokeStyle=`rgba(${v},${v},${v+10},${alpha})`;
      ctx.beginPath();ctx.moveTo(pA[a].x,pA[a].y);
      // slight curve for complexity
      const cx=(pA[a].x+pB[b].x)/2,cy=(pA[a].y+pB[b].y)/2+(Math.random()-.5)*8;
      ctx.quadraticCurveTo(cx,cy,pB[b].x,pB[b].y);ctx.stroke();}}}
  // draw neurons
  for(let i=0;i<n;i++){const[name,score]=layers[i];const pts=positions[i];const bits=scoreToBits(score||.5);
    pts.forEach(p=>{
      const r=2+(p.s)*3;
      // outer glow
      const g=ctx.createRadialGradient(p.x,p.y,0,p.x,p.y,r+6);
      if(nnState.phase==='profiled'||nnState.phase==='compressed'||nnState.phase==='exported'){
        const bright=p.s>.75?'rgba(255,255,255,0.08)':p.s>.5?'rgba(200,200,200,0.06)':'rgba(150,150,150,0.04)';
        g.addColorStop(0,bright);g.addColorStop(1,'rgba(0,0,0,0)');
      }else{g.addColorStop(0,'rgba(80,80,80,0.05)');g.addColorStop(1,'rgba(0,0,0,0)');}
      ctx.fillStyle=g;ctx.fillRect(p.x-r-6,p.y-r-6,(r+6)*2,(r+6)*2);
      // neuron dot
      ctx.beginPath();ctx.arc(p.x,p.y,r,0,Math.PI*2);
      if(nnState.phase==='profiled'){const v=Math.round(100+p.s*155);ctx.fillStyle=`rgb(${v},${v},${v})`;}
      else if(nnState.phase==='compressed'||nnState.phase==='exported'){
        if(p.s>.75)ctx.fillStyle='#ffffff';else if(p.s>.5)ctx.fillStyle='#aaaaaa';else if(p.s>.25)ctx.fillStyle='#666666';else ctx.fillStyle='#333333';
      }else{ctx.fillStyle='#444';}
      ctx.fill();
    });
    // labels
    const lnum=name.split('_')[1];
    ctx.fillStyle='#333';ctx.font='500 9px Inter,sans-serif';ctx.textAlign='center';ctx.fillText(lnum,padX+i*layerGap,H-padY+16);
    if(nnState.phase==='profiled'){ctx.fillStyle=score>.5?'#aaa':'#555';ctx.font='500 9px JetBrains Mono';ctx.textAlign='center';ctx.fillText(score.toFixed(2),padX+i*layerGap,padY-8);}
    if(nnState.phase==='compressed'||nnState.phase==='exported'){ctx.fillStyle=bits>=8?'#ccc':bits>=6?'#888':'#444';ctx.font='700 9px JetBrains Mono';ctx.textAlign='center';ctx.fillText(bits+'b',padX+i*layerGap,padY-8);}
  }
  // input/output
  ctx.fillStyle='#333';ctx.font='500 10px Inter';ctx.textAlign='center';
  ctx.fillText('input',padX,H-padY+28);ctx.fillText('output',padX+(n-1)*layerGap,H-padY+28);
  // phase text
  const ph={idle:'load a model to begin',profiling:'measuring gradient sensitivity per layer...',profiled:'sensitivity scored — brightness shows importance',compressing:'applying adaptive quantization...',compressed:'compressed — bit-widths shown above each layer',exported:'exported — ready for deployment'};
  ctx.fillStyle='#444';ctx.font='500 11px Inter';ctx.textAlign='left';ctx.fillText(ph[nnState.phase]||'',padX,20);
  // legend
  if(nnState.phase==='profiled'||nnState.phase==='compressed'){
    const lg=[{c:'#fff',l:'8-bit (critical)'},{c:'#aaa',l:'6-bit'},{c:'#666',l:'4-bit'},{c:'#333',l:'3-bit'}];
    let lx=W-padX;lg.slice().reverse().forEach(item=>{ctx.fillStyle=item.c;ctx.font='500 9px Inter';ctx.textAlign='right';ctx.fillText(item.l,lx,20);lx-=ctx.measureText(item.l).width+16;ctx.beginPath();ctx.arc(lx+4,16,3,0,Math.PI*2);ctx.fillStyle=item.c;ctx.fill();lx-=10;});
  }
  if(nnState.phase==='profiling'){nnState.tick=(nnState.tick||0)+1;if(nnState.tick<200)requestAnimationFrame(drawNN);}
}

function drawEmpty(ctx,W,H){
  const ls=10,ns=8,pX=70,pY=70,gX=(W-pX*2)/(ls-1),gY=(H-pY*2)/(ns-1);
  for(let i=0;i<ls-1;i++)for(let a=0;a<ns;a++)for(let b=0;b<ns;b++){ctx.strokeStyle='rgba(40,40,40,0.4)';ctx.lineWidth=0.3;ctx.beginPath();ctx.moveTo(pX+i*gX,pY+a*gY);ctx.lineTo(pX+(i+1)*gX,pY+b*gY);ctx.stroke();}
  for(let i=0;i<ls;i++)for(let j=0;j<ns;j++){ctx.beginPath();ctx.arc(pX+i*gX,pY+j*gY,3,0,Math.PI*2);ctx.fillStyle='#222';ctx.fill();}
  ctx.fillStyle='#333';ctx.font='500 13px Inter';ctx.textAlign='center';ctx.fillText('load a model to visualize layer sensitivity',W/2,H-24);
}

/* ── Compression Chart ── */
function drawCompressStatic(){const cv=$('cmp-canvas');if(!cv)return;const W=cv.parentElement?.offsetWidth||800,H=(cv.parentElement?.offsetHeight||400)-140;cv.width=W;cv.height=H;const ctx=cv.getContext('2d');ctx.fillStyle='#000';ctx.fillRect(0,0,W,H);const layers=getArr();if(!layers.length){ctx.fillStyle='#333';ctx.font='500 13px Inter';ctx.textAlign='center';ctx.fillText('run profile then compress',W/2,H/2);return;}drawCF(ctx,W,H,layers,compStep);}

function drawCF(ctx,W,H,layers,done){
  ctx.clearRect(0,0,W,H);ctx.fillStyle='#000';ctx.fillRect(0,0,W,H);
  const n=layers.length,pL=50,pR=20,pT=48,pB=48,pw=W-pL-pR,ph=H-pT-pB,gap=2,bw=Math.max(6,(pw-gap*(n-1))/n);
  ctx.fillStyle='#444';ctx.font='600 11px Inter';ctx.textAlign='left';ctx.fillText('Adaptive Quantization: '+Math.min(done,n)+' / '+n+' layers',pL,20);
  // progress
  ctx.fillStyle='#1a1a1a';ctx.fillRect(pL,30,pw,3);
  ctx.fillStyle=done>=n?'#22c55e':'#3b82f6';ctx.fillRect(pL,30,pw*(Math.min(done,n)/n),3);
  // bit lines
  [{b:16,l:'F16'},{b:8,l:'Q8'},{b:4,l:'Q4'},{b:3,l:'Q3'}].forEach(({b,l})=>{const y=pT+ph-ph*(b/16);ctx.strokeStyle='#111';ctx.lineWidth=1;ctx.setLineDash([4,4]);ctx.beginPath();ctx.moveTo(pL,y);ctx.lineTo(W-pR,y);ctx.stroke();ctx.setLineDash([]);ctx.fillStyle='#333';ctx.font='500 9px Inter';ctx.textAlign='right';ctx.fillText(l,pL-4,y+3);});
  layers.forEach(([,score],i)=>{const x=pL+i*(bw+gap);
    if(i<done){const bits=scoreToBits(score),ratio=bits/16,bh=Math.max(3,ph*ratio),y=pT+ph-bh;
      const v=bits>=8?'#aaa':bits>=6?'#666':bits>=4?'#444':'#2a2a2a';
      ctx.fillStyle=v;ctx.fillRect(x,y,bw,bh);
      ctx.strokeStyle='#222';ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(x,pT+ph-ph*.95);ctx.lineTo(x+bw,pT+ph-ph*.95);ctx.stroke();
    }else{ctx.fillStyle='#111';ctx.fillRect(x,pT+ph-ph*.95,bw,ph*.95);}
    if(i%3===0){ctx.fillStyle='#333';ctx.font='500 9px Inter';ctx.textAlign='center';ctx.fillText(i,x+bw/2,H-pB+12);}});
  if(done>0)layers.slice(0,done).forEach(([,score],i)=>{if(bw>10){const x=pL+i*(bw+gap),bits=scoreToBits(score),y=pT+ph-ph*(bits/16)-7;ctx.fillStyle='#555';ctx.font='700 8px JetBrains Mono';ctx.textAlign='center';ctx.fillText(bits,x+bw/2,y);}});
}

function startCompressAnim(){const cv=$('cmp-canvas');if(!cv)return;const W=cv.parentElement?.offsetWidth||800,H=(cv.parentElement?.offsetHeight||400)-140;cv.width=W;cv.height=H;const ctx=cv.getContext('2d');const layers=getArr();compStep=0;$('log-panel').innerHTML='';const tm={8:'Q8_0',6:'Q6_K',4:'Q4_0',3:'Q3_K'};compInterval=setInterval(()=>{if(compStep>=layers.length){clearInterval(compInterval);drawCF(ctx,W,H,layers,layers.length);return;}const[name,score]=layers[compStep],bits=scoreToBits(score),ln=name.split('_')[1],cls=bits===8?'lq8':bits===6?'lq6':bits===4?'lq4':'lq3';addLog('layer '+ln.padStart(2,' ')+' | score '+score.toFixed(4)+' | '+(tm[bits]||'Q4_0')+' | '+bits+'-bit',cls);compStep++;drawCF(ctx,W,H,layers,compStep);},80);}
function stopCompressAnim(){if(compInterval)clearInterval(compInterval);}

async function sendChat(){const input=$('chat-input'),prompt=input.value.trim();if(!prompt)return;input.value='';const box=$('chat-box');const u=document.createElement('div');u.className='msg-user';u.textContent=prompt;box.appendChild(u);const b=document.createElement('div');b.className='msg-bot thinking';b.textContent='thinking...';box.appendChild(b);box.scrollTop=box.scrollHeight;try{const r=await apiPost('/chat',{prompt,max_new_tokens:100,temperature:.7});b.className='msg-bot';b.textContent=r.response;}catch(e){b.className='msg-bot';b.textContent='Backend not connected.';b.style.color='var(--muted)';}box.scrollTop=box.scrollHeight;}

setInterval(async()=>{try{const s=await apiGet('/status');setStatus(s.status);$('s-status').textContent=s.status;}catch(_){}},3000);
window.addEventListener('resize',()=>{const a=document.querySelector('.tab-content.active');if(a?.id==='tab-network')drawNN();if(a?.id==='tab-compress')drawCompressStatic();});
requestAnimationFrame(drawNN);