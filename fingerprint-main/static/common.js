const $=s=>document.querySelector(s),$$=s=>[...document.querySelectorAll(s)];
async function api(path,body){const o={credentials:"same-origin"};if(body!==undefined){o.method="POST";o.headers={"Content-Type":"application/json"};o.body=JSON.stringify(body)}
 const r=await fetch(path,o),j=await r.json().catch(()=>({}));if(!r.ok)throw new Error(j.error||"Request failed ("+r.status+")");return j}
const esc=s=>String(s).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const pct=x=>Math.round(x*100)+"%";
const pctx=x=>x<.01?"<1%":x>.99?">99%":pct(x);   /* probabilities near 0 or 1 */
let ME=null;
async function initNav(){
 try{ME=(await api("/api/me")).user}catch(e){}
 const here=location.pathname,L=[["/","Home"],["/tapping","Tapping test"],["/performance","Performance"],["/about","Why Fingerprint"],["/community","Community"],["/stories","Stories"],["/monitor","Monitor"],["/doctors","Find a doctor"],["/chat","Ask"]];
 $("nav").innerHTML='<a class="logo" href="/"><svg class="fpi" viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M12 3a8 8 0 0 0-8 8v2M20 13v-2a8 8 0 0 0-5-7.4M8 21c.7-1.6 1-3.4 1-5.2V11a3 3 0 0 1 6 0v3c0 2.4.4 4.3 1.3 6M12 11v4.5c0 1.8-.3 3.6-1 5M4 16c.2-.9.3-1.8.3-2.7M20 16.5c0 1.5.2 2.8.6 4"/></svg>FINGER<i>PRINT</i></a>'+L.map(([h,t])=>`<a href="${h}" class="${h===here?"on":""}">${t}</a>`).join("")+
  (ME?`<a href="/account" class="${here==="/account"?"on":""}">Account</a><a id="lo">Log out (${esc(ME.name.split(" ")[0])})</a>`:`<a href="/login" class="${here==="/login"?"on":""}">Login</a><a href="/register" class="${here==="/register"?"on":""}">Register</a>`);
 if(ME)$("#lo").onclick=async()=>{await api("/api/logout",{});location.href="/"};
 if(!$("footer")){const f=document.createElement("footer");f.innerHTML='<span>Fingerprint · research prototype, <b>not a medical device</b>. Only a doctor can diagnose Parkinson’s.</span><span><a href="/privacy">Privacy</a><a href="/doctors">Find a doctor</a><a href="/performance">How accurate is it?</a></span>';document.body.appendChild(f)}
 fx();return ME}
/* ---------- the screening result: needs BOTH steps, typing (20 windows) and the tapping test ---------- */
const SCREEN={low:["Low concern","Your typing and tapping together look like the healthy group's."],
 unsure:["Not sure","You are in the zone where the model makes too many mistakes to say either way. Keep typing (or run the Monitor), repeat the tapping test another day, and see a doctor if you are worried."],
 high:["Higher concern","Your typing and tapping together look more like the Parkinson's group's. This is not a diagnosis; consider discussing it with a neurologist."]};
function stepsHTML(c){const t=c.typing;
 return `<div class="steps2"><div class="${c.steps.typing?"done":""}"><b>${c.steps.typing?"✓ ":""}Step 1 · Typing</b>${c.steps.typing?`done, ${t.windows} windows`:`${t.windows} of ${t.needed} windows · <a href="/">type more</a>`}</div>`+
  `<div class="${c.steps.tapping?"done":""}"><b>${c.steps.tapping?"✓ ":""}Step 2 · Tapping</b>${c.steps.tapping?`done, ${Math.round(c.tapping.score)} presses`:`<a href="/tapping">take the 2-minute test</a>`}</div></div>`}
function screenHead(c){return c.ready?SCREEN[c.result.verdict][0]:c.steps.typing?"One step left: the tapping test":`Step 1 of 2: ${c.typing.windows} of ${c.typing.needed} typing windows`}
function bars(obj,color){return Object.entries(obj).map(([k,v])=>`<div class="bar"><span>${esc(k)}</span><div class="trk"><i style="left:0;width:${v*100}%;background:${color||"var(--ac)"}"></i></div><span class="v">${pct(v)}</span></div>`).join("")}
/* ---------- futuristic FX: neural-network background, cursor light, reveal-on-scroll ---------- */
let FXON=false;
function fx(){
 if(!FXON){FXON=true;const c=document.createElement("canvas");c.id="bg";document.body.prepend(c);const x=c.getContext("2d"),still=matchMedia("(prefers-reduced-motion:reduce)").matches;
  let W,H,N=[],m={x:-999,y:-999};const size=()=>{const d=Math.min(devicePixelRatio||1,2);W=c.width=innerWidth*d;H=c.height=innerHeight*d;x.setTransform(d,0,0,d,0,0);
   N=Array.from({length:Math.min(80,Math.floor(innerWidth*innerHeight/20000))},()=>({x:Math.random()*innerWidth,y:Math.random()*innerHeight,vx:(Math.random()-.5)*.35,vy:(Math.random()-.5)*.35,r:Math.random()*1.6+.6}))};
  size();addEventListener("resize",size);
  addEventListener("pointermove",e=>{m.x=e.clientX;m.y=e.clientY;document.body.style.setProperty("--mx",e.clientX+"px");document.body.style.setProperty("--my",e.clientY+"px")});
  const draw=()=>{x.clearRect(0,0,innerWidth,innerHeight);for(const a of N){if(!still){a.x+=a.vx;a.y+=a.vy}if(a.x<0||a.x>innerWidth)a.vx*=-1;if(a.y<0||a.y>innerHeight)a.vy*=-1;
    const dm=Math.hypot(a.x-m.x,a.y-m.y);x.fillStyle=dm<160?"rgba(224,159,62,.95)":"rgba(255,243,176,.5)";x.beginPath();x.arc(a.x,a.y,a.r,0,7);x.fill();
    for(const b of N){const d=Math.hypot(a.x-b.x,a.y-b.y);if(d<130){x.strokeStyle=`rgba(${dm<160?"224,159,62":"111,179,196"},${(1-d/130)*.28})`;x.lineWidth=.7;x.beginPath();x.moveTo(a.x,a.y);x.lineTo(b.x,b.y);x.stroke()}}}
   if(!still&&!document.hidden)requestAnimationFrame(draw);else if(!still)setTimeout(()=>requestAnimationFrame(draw),500)};draw()}
 const io=new IntersectionObserver(es=>es.forEach(e=>{if(e.isIntersecting){e.target.classList.add("in");io.unobserve(e.target)}}),{threshold:.08});
 $$(".card:not(.rv),.rv").forEach((e,i)=>{e.classList.add("rv");e.style.transitionDelay=Math.min(i%6,5)*60+"ms";io.observe(e)});
 $$("[data-count]").forEach(e=>{if(e.dataset.done)return;e.dataset.done=1;const t=+e.dataset.count,dec=+(e.dataset.dec||0),t0=performance.now();
  (function f(n){const k=Math.min(1,(n-t0)/1400),v=t*(1-Math.pow(1-k,3));e.textContent=(dec?v.toFixed(dec):Math.round(v).toLocaleString())+(e.dataset.suf||"");if(k<1)requestAnimationFrame(f)})(t0)})}
