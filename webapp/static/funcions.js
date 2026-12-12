"use strict";
/* ===================================================================
   Funcions entre visites de l'app Alè (es carrega després de l'script principal d'index.html):
   1. Check-in setmanal del pacient (ALSFRS-R autoadministrat, pes i símptomes d'alarma), que recalcula el risc.
   2. Safata "Entre visites" del metge, ordenada per prioritat.
   3. Informe de visita en un clic (plantilles, sense IA generativa: cada frase surt de les dades).
   4. Banc de veu (message banking) per a un comunicador futur.
   5. Dubtes: respostes escrites a partir de fonts publicades i citades (prototip), amb cerca per paraules clau (no és un model generatiu).
   Dades de la demo: sintètiques.
   =================================================================== */

/* ---------- 1. Check-in: ítems de l'ALSFRS-R en llenguatge planer (opcions de 4 a 0) ---------- */
const CK_ITEMS = [
  ['q1', 'Parlar', ['Parlo normal', 'Es nota algun canvi en la parla', 'De vegades m\'han de demanar que repeteixi', 'Parlo, però també necessito escriure o fer gestos', 'No m\'entenen quan parlo']],
  ['q2', 'Saliva', ['Normal', 'Una mica més de saliva; potser bavejo de nit', 'Força saliva; bavejo una mica', 'Molta saliva; bavejo sovint', 'Bavejo constantment, necessito un mocador']],
  ['q3', 'Empassar', ['Menjo normal', 'M\'ennuego de vegades', 'He hagut de canviar la textura del menjar', 'Necessito la sonda per complementar', 'Només m\'alimento per la sonda']],
  ['q4', 'Escriure a mà', ['Normal', 'Més lent o desendreçat, però s\'entén', 'No totes les paraules s\'entenen', 'Puc agafar el bolígraf però no escriure', 'No puc agafar el bolígraf']],
  ['q6', 'Vestir-me i rentar-me', ['Normal', 'Ho faig sol/a, però amb més esforç', 'De vegades necessito ajuda', 'Necessito l\'ajuda d\'una persona', 'Depenc del tot d\'una altra persona']],
  ['q7', 'Girar-me al llit i posar-me bé la roba', ['Normal', 'Ho faig sol/a, però a poc a poc', 'Ho faig sol/a, amb molta dificultat', 'Puc començar, però no acabar sol/a', 'No puc']],
  ['q8', 'Caminar', ['Normal', 'Algunes dificultats', 'Camino amb ajuda (bastó, caminador o una persona)', 'No camino, però puc moure les cames', 'No puc moure les cames']],
  ['q9', 'Pujar escales', ['Normal', 'A poc a poc', 'Una mica inestable o em canso', 'Necessito ajuda', 'No puc']],
  ['r1', 'Ofec', ['No em falta l\'aire', 'Em falta l\'aire en caminar', 'Em falta l\'aire en menjar, rentar-me o vestir-me', 'Em falta l\'aire en repòs, assegut o estirat', 'Em falta molt l\'aire; necessito suport per respirar']],
  ['r2', 'Respirar estirat al llit', ['Cap problema', 'Em costa una mica dormir per l\'ofec (2 coixins o menys)', 'Necessito més de 2 coixins per dormir', 'Només puc dormir assegut/da', 'No puc dormir per l\'ofec']],
  ['r3', 'Màquina per respirar', ['No en faig servir', 'La faig servir de tant en tant', 'La faig servir tota la nit', 'La faig servir de nit i de dia', 'Respirador invasiu (traqueostomia)']],
];
const ITEM_SHORT = {q1:'Parla', q2:'Salivació', q3:'Deglució', q4:'Escriptura', q6:'Vestir-se', q7:'Girar-se al llit', q8:'Caminar', q9:'Escales', r1:'Dispnea', r2:'Ortopnea', r3:'Suport respiratori'};
const CK_ALARMS = [
  ['ennuegar', 'Aquesta setmana t\'has ennuegat o has tossit menjant més que abans?', 'S\'ennuega més menjant'],
  ['cap_son', 'Et lleves amb mal de cap, o tens molta son durant el dia?', 'Mal de cap al matí o son de dia'],
  ['febre', 'Has tingut febre, o tos amb mocs?', 'Febre o tos amb mocs'],
];
const ALARM_SHORT = Object.fromEntries(CK_ALARMS.map(a => [a[0], a[2]]));

// Check-ins sintètics de la demo (un per pacient, menys en Pere, que el té pendent).
const HOME_SEED = {
  p1: {id:'demo-p1', date:'2026-12-11T19:20:00', synthetic:true, weight_kg:57,
       answers:{q1:2,q2:2,q3:3,q4:4,q6:3,q7:4,q8:3,q9:3,r1:4,r2:4,r3:4},
       alarms:{ennuegar:true, cap_son:false, febre:false}, message:'Aquesta setmana m\'he ennuegat dues vegades amb l\'aigua. Menjar em cansa més.'},
  p2: {id:'demo-p2', date:'2026-12-10T09:05:00', synthetic:true, weight_kg:77,
       answers:{q1:4,q2:4,q3:4,q4:2,q6:2,q7:3,q8:2,q9:1,r1:2,r2:2,r3:4},
       alarms:{ennuegar:false, cap_son:true, febre:false}, message:'Em falta l\'aire quan em vesteixo. Em desperto cansat i amb mal de cap, i ara dormo amb tres coixins.'},
  p3: {id:'demo-p3', date:'2026-12-09T18:40:00', synthetic:true, weight_kg:57.5,
       answers:{q1:4,q2:4,q3:4,q4:3,q6:3,q7:3,q8:3,q9:3,r1:4,r2:4,r3:4},
       alarms:{ennuegar:false, cap_son:false, febre:false}, message:''},
};
PATIENTS.forEach(p => { p.clinic = p.visits.slice(); p.home = HOME_SEED[p.id] ? [{...HOME_SEED[p.id], reviewed:false}] : []; p.bank = []; mergeHome(p); });
STATE.bankProposed = {}; STATE.reminded = {};
// Temes per a la propera visita (els escriu el pacient) i propers passos (els comparteix el metge). Un tema sintètic de la demo.
PATIENTS.forEach(p => { p.topics = p.id === 'p1' ? {date:'2026-12-11T19:25:00', synthetic:true, items:['Vull saber si haver de menjar triturat vol dir que necessitaré la sonda.']} : {date:null, items:[]}; p.plan = {date:null, items:[]}; });

// Cada check-in és una visita "de casa" sense espirometria: el model fa servir l'última capacitat vital coneguda.
function mergeHome(p){
  const start = new Date(p.start);
  const hv = p.home.map(h => ({day:Math.round((new Date(h.date) - start)/DAY), tube:false, home:true, cid:h.id, ...h.answers,
                               ...(Number.isFinite(h.weight_kg) ? {weight_kg:h.weight_kg} : {})}));
  p.visits = [...p.clinic, ...hv].sort((a, b) => a.day - b.day);
}
async function syncExtra(){
  if (!SERVER) return;
  await Promise.all(PATIENTS.map(async p => {
    try{
      const [r1, r2] = await Promise.all([fetch('/api/checkin/'+p.id), fetch('/api/voicebank/'+p.id)]);
      if (r1.ok){ (await r1.json()).forEach(h => { const old = p.home.find(x => x.id === h.id); if (old) old.reviewed = h.reviewed; else p.home.push(h); }); mergeHome(p); }
      if (r2.ok){ const list = await r2.json(); p.bank = p.bank.filter(b => b.src !== 'server').concat(list.map(b => ({...b, src:'server'}))); }
      const [t, pl] = await Promise.all(['topics', 'plan'].map(k => fetch(`/api/notes/${k}/${p.id}`).then(r => r.ok ? r.json() : null)));
      if (t?.date) p.topics = t; if (pl?.date) p.plan = pl;
    }catch(e){}
  }));
}
const lastHome = p => p.home.length ? p.home[p.home.length-1] : null;
const recentHome = p => { const h = lastHome(p); return h && (+TODAY - new Date(h.date)) < 7*DAY ? h : null; };
const lastClinicIdx = p => p.visits.map(v => !v.home).lastIndexOf(true);
const wPct = (a, b) => 100*(a - b)/b;
const sgn = x => (x >= 0 ? '+' : '−') + Math.abs(x).toFixed(1).replace('.', ',');
function itemChanges(a, b){ // ítems que han canviat de la visita a a la b (negatiu = pitjor)
  return CK_ITEMS.map(([k]) => k).filter(k => Number.isFinite(a?.[k]) && Number.isFinite(b?.[k]) && a[k] !== b[k])
                 .map(k => ({k, from:a[k], to:b[k], worse:b[k] < a[k]}));
}
// Comparació justa: el mateix dia, però amb les respostes de l'última visita a la consulta. Afegir una visita de casa
// ja mou una mica el risc per si sola (temps transcorregut, dies des de l'espirometria); així la diferència és només
// el que el pacient ha dit que ha canviat.
const CF_CACHE = {};
async function predictVisits(p, visits, target){
  const key = JSON.stringify([p.id, target, visits.map(v => [v.day, ...CK_ITEMS.map(([k]) => v[k]), v.fvc_pct, v.weight_kg])]);
  if (CF_CACHE[key]) return CF_CACHE[key];
  let out = null;
  if (API){
    try{ const r = await fetch('/api/predict', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({target,
           case:{age_at_first:p.age, sex:p.sex, bulbar_onset:p.bulbar, onset_day:p.onset_day, visits:visits.map(({home, cid, ...v}) => v)}})});
         if (r.ok) out = await r.json(); }catch(e){}
  } else out = demoPredict({...p, visits}, target, visits.length-1);
  return CF_CACHE[key] = out || {status:'unavailable'};
}
function unchangedVisits(p){
  const ci = lastClinicIdx(p), li = p.visits.length-1, c = p.visits[ci];
  const v = {...p.visits[li], ...Object.fromEntries(CK_ITEMS.map(([k]) => [k, c[k]]))}, w = lastFinite(p.visits.slice(0, ci+1), 'weight_kg');
  if (w != null) v.weight_kg = w;
  return [...p.visits.slice(0, li), v];
}
async function homeDelta(p){ // risc a 12 mesos (procediment): sense canvis → amb el check-in
  const li = p.visits.length-1;
  const [a, b] = await Promise.all([predictVisits(p, unchangedVisits(p), 'joint_proc'), predict(p, 'joint_proc', li)]);
  const val = (pr, j) => pr.cif ? pr.cif[12][j] : pr.next?.status === 'ok' && pr.next.event === (j ? 'respiration' : 'nutrition') ? pr.next.risk['12'] : null;
  return [['Gastrostomia', 0], ['VNI', 1]].map(([n, j]) => ({n, a:val(a, j), b:val(b, j)})).filter(x => x.b != null);
}
function deltaHtml(risk){
  return risk.length ? `<div class="small muted" style="margin-bottom:4px">Risc a 12 mesos · si no hagués canviat res → amb les respostes d'aquesta setmana</div><div class="delta">${risk.map(x => {
      const d = x.a == null ? 0 : Math.round(100*x.b) - Math.round(100*x.a), cls = d > 0 ? 'up' : d < 0 ? 'dn' : '';
      return `<span>${x.n}</span><span>${x.a == null ? '' : pct(x.a)+' → '}<span class="${cls}">${pct(x.b)}${d ? ` (${d > 0 ? '↑' : '↓'}${Math.abs(d)} punt${Math.abs(d) === 1 ? '' : 's'})` : ''}</span></span>`; }).join('')}</div>` : '';
}
function lastFinite(vs, key){ for (let i = vs.length-1; i >= 0; i--) if (Number.isFinite(vs[i][key])) return vs[i][key]; return null; }

/* ---------- 2. Safata "Entre visites" ---------- */
async function inboxRow(p){
  const h = recentHome(p), s = voiceStatus(p), ci = lastClinicIdx(p), li = p.visits.length-1;
  const row = {p, h, s, alarms: h ? CK_ALARMS.filter(([k]) => h.alarms?.[k]).map(a => a[2]) : [], changes:[], risk:[]};
  if (h && li > ci){
    row.changes = itemChanges(p.visits[ci], p.visits[li]);
    row.risk = await homeDelta(p);
    const wNow = p.visits[li].weight_kg, wBefore = lastFinite(p.visits.slice(0, li), 'weight_kg');
    if (Number.isFinite(wNow) && wBefore) row.dw = wPct(wNow, wBefore);
  }
  const up = Math.max(0, ...row.risk.map(x => (x.b - (x.a ?? x.b))));
  const open = h && !h.reviewed;
  row.prio = (s.level === 'alert' ? 50 : s.level === 'warn' ? 10 : 0) + (open ? 20*row.alarms.length + 3*row.changes.filter(c => c.worse).length + 100*up + 1 : 0);
  row.cls = !h ? 'cold' : h.reviewed ? 'done' : (row.alarms.length || s.level === 'alert') ? 'hot' : (row.changes.some(c => c.worse) || s.level === 'warn' || up > 0) ? 'mid' : 'cold';
  return row;
}
async function renderInbox(){
  const box = document.getElementById('inbox');
  if (!box.innerHTML) box.innerHTML = '<div class="muted">Calculant…</div>';
  const rows = await Promise.all(PATIENTS.map(inboxRow));
  rows.sort((a, b) => (a.cls === 'done') - (b.cls === 'done') || (!a.h) - (!b.h) || b.prio - a.prio);
  const riskHtml = r => deltaHtml(r.risk);
  box.innerHTML = rows.map(r => {
    const {p, h, s} = r, first = p.name.split(' ')[0];
    if (!h) return `<div class="ibx cold"><div><b>${p.name}</b><div class="small muted">${p.bulbar ? 'Inici bulbar' : 'Inici espinal'}</div></div>
      <div><span class="chip">Pendent</span> No ha enviat el check-in aquesta setmana. ${VBADGE[s.level]}</div>
      <div class="acts">${STATE.reminded[p.id] ? '<span class="small muted">Recordatori enviat ✓</span>' : `<button class="btn" onclick="STATE.reminded['${p.id}']=true;renderInbox()">Recordar-li-ho</button>`}<button class="btn" onclick="openPatient('${p.id}')">Obrir fitxa</button></div></div>`;
    const ch = r.changes.map(c => `<span class="chip ${c.worse ? 'red' : ''}">${ITEM_SHORT[c.k]} ${c.from}→${c.to}</span>`).join('');
    return `<div class="ibx ${r.cls}">
      <div><b>${p.name}</b><div class="small muted">${p.age} anys · ${p.bulbar ? 'inici bulbar' : 'inici espinal'}</div>
        <div class="small" style="margin-top:6px">${I('checkin')} ${fmt(new Date(h.date))}${h.synthetic ? ' <span class="tag">sintètic</span>' : ''}</div>
        <div style="margin-top:4px">${VBADGE[s.level]}</div></div>
      <div>${r.alarms.map(a => `<span class="chip red">${I('alert')} ${a}</span>`).join('')}${ch}${Number.isFinite(r.dw) && Math.abs(r.dw) >= .05 ? `<span class="chip ${r.dw < 0 ? 'red' : ''}">Pes ${sgn(r.dw)}%</span>` : ''}
        ${!r.alarms.length && !r.changes.length ? '<span class="small muted">Sense canvis respecte a la visita.</span>' : ''}
        ${h.message ? `<div class="quote">«${h.message.replace(/</g, '&lt;')}»</div>` : ''}
        ${s.level === 'alert' || s.level === 'warn' ? `<div class="small muted" style="margin-top:6px">${I('wave')} ${s.text}</div>` : ''}
        <div style="margin-top:10px">${riskHtml(r)}</div></div>
      <div class="acts"><button class="btn primary" onclick="openPatient('${p.id}')">Obrir fitxa</button>
        ${r.cls === 'hot' ? `<button class="btn danger" onclick="schedule('${p.id}')">Avançar visita</button>` : ''}
        ${h.reviewed ? '<span class="small muted">Revisat ✓</span>' : `<button class="btn" onclick="reviewCheckin('${p.id}')">Revisat, sense canvis</button>`}</div></div>`;
  }).join('');
  const n = rows.filter(r => r.cls === 'hot').length;
  document.getElementById('nav-inbox').textContent = n || '';
  document.getElementById('inbox-sub').textContent = `${rows.filter(r => r.h).length} de ${rows.length} pacients han enviat el check-in aquesta setmana · ${n} per revisar primer.`;
}
async function reviewCheckin(id){
  const p = byId(id), h = lastHome(p); if (!h) return;
  h.reviewed = true;
  if (SERVER && !h.synthetic) try{ await fetch('/api/checkin/review', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({patient:id, id:h.id})}); }catch(e){}
  renderInbox(); if (!document.getElementById('v-detail').classList.contains('hidden')) renderHomeCard(p);
}
function renderHomeCard(p){
  const h = recentHome(p), box = document.getElementById('d-home');
  if (!h){ box.innerHTML = ''; return; }
  const ci = lastClinicIdx(p), ch = itemChanges(p.visits[ci], p.visits[p.visits.length-1]);
  const al = CK_ALARMS.filter(([k]) => h.alarms?.[k]).map(a => `<span class="chip red">${I('alert')} ${a[2]}</span>`).join('');
  box.innerHTML = `<div class="notice ${al ? 'warn' : 'info'}"><div class="row"><b>${I('checkin')} Des de casa · ${fmt(new Date(h.date))}</b>${h.synthetic ? '<span class="tag">sintètic</span>' : ''}<span class="spacer"></span>
      ${h.reviewed ? '<span class="small muted">Revisat ✓</span>' : `<button class="btn" onclick="reviewCheckin('${p.id}')">Marcar revisat</button>`}</div>
    <div style="margin-top:6px">${al}${ch.map(c => `<span class="chip ${c.worse ? 'red' : ''}">${ITEM_SHORT[c.k]} ${c.from}→${c.to}</span>`).join('') || (al ? '' : '<span class="small">Sense canvis respecte a la visita.</span>')}</div>
    ${h.message ? `<div class="quote">«${h.message.replace(/</g, '&lt;')}»</div>` : ''}
    <div id="d-home-delta" style="margin-top:8px"></div>
    <div class="row" style="margin-top:8px"><button class="btn" onclick="const t=document.getElementById('d-home-all');t.classList.toggle('hidden');this.textContent=t.classList.contains('hidden')?'Veure totes les respostes':'Amagar les respostes'">Veure totes les respostes</button></div>
    <div id="d-home-all" class="hidden" style="margin-top:8px">${allAnswersHtml(p, h)}</div>
    <div class="small muted" style="margin-top:6px">El risc d'aquesta fitxa ja inclou aquestes respostes (ALSFRS-R autoadministrat, sense espirometria nova).</div></div>`;
  homeDelta(p).then(r => { const el = document.getElementById('d-home-delta'); if (el && STATE.patient === p.id) el.innerHTML = deltaHtml(r); });
}

// Totes les respostes del check-in, amb el text que va triar el pacient i el valor de l'última visita a la consulta.
function allAnswersHtml(p, h){
  const c = p.visits[lastClinicIdx(p)], dC = fmt(new Date(+new Date(p.start) + c.day*DAY));
  const rows = CK_ITEMS.map(([k, , opts]) => {
    const v = h.answers[k], o = c[k], cls = Number.isFinite(o) && v < o ? 'up' : Number.isFinite(o) && v > o ? 'dn' : '';
    return `<tr><td>${ITEM_SHORT[k]}</td><td style="text-align:center">${o ?? '—'}</td><td style="text-align:center"><b class="${cls}">${v}</b></td><td class="small">${opts[4 - v]}</td></tr>`;
  });
  const wc = lastFinite(p.clinic, 'weight_kg');
  rows.push(`<tr><td>Pes</td><td style="text-align:center">${wc ?? '—'}</td><td style="text-align:center"><b>${h.weight_kg ?? '—'}</b></td><td class="small">${Number.isFinite(h.weight_kg) && wc ? sgn(wPct(h.weight_kg, wc)) + '% respecte a la consulta' : 'no informat'}</td></tr>`);
  CK_ALARMS.forEach(([k, q]) => rows.push(`<tr><td colspan="2" class="small">${q}</td><td style="text-align:center"><b class="${h.alarms?.[k] ? 'up' : ''}">${h.alarms?.[k] ? 'Sí' : 'No'}</b></td><td></td></tr>`));
  return `<div style="overflow:auto;background:#fff;border-radius:10px;border:1px solid var(--line)"><table class="answers"><thead><tr><th>Ítem</th><th style="text-align:center">Consulta ${dC}</th><th style="text-align:center">Casa ${fmt(new Date(h.date))}</th><th>Resposta del pacient</th></tr></thead><tbody>${rows.join('')}</tbody></table></div>
    <div class="small muted" style="margin-top:4px">Escala 0–4 de l'ALSFRS-R (4 = normal). En vermell, el que ha empitjorat; en verd, el que ha millorat.</div>`;
}

/* ---------- 3. Informe de visita ---------- */
let REPORT = {html:'', text:''};
async function visitReport(){
  const p = byId(STATE.patient), dlg = document.getElementById('dlg-rep');
  document.getElementById('rep-b').innerHTML = '<div class="muted">Preparant l\'informe…</div>'; document.getElementById('rep-ok').textContent = '';
  dlg.showModal();
  const li = p.visits.length-1, cur = p.visits[li], clin = p.visits.filter(v => !v.home);
  const prev = cur.home ? clin[clin.length-1] : clin[clin.length-2];
  const dOf = v => fmt(new Date(+new Date(p.start) + v.day*DAY));
  const [pp_, pn] = await Promise.all([predict(p, 'joint_proc', li), predict(p, 'joint_nec', li)]);
  const s = voiceStatus(p), h = recentHome(p), sec = [];
  // 1. Evolució
  const ev = [];
  if (prev){
    const ch = itemChanges(prev, cur);
    ev.push(ch.length ? 'ALSFRS-R, ítems que han canviat: ' + ch.map(c => `${ITEM_SHORT[c.k].toLowerCase()} ${c.from}→${c.to}`).join(', ') + '.' : 'ALSFRS-R: cap ítem ha canviat.');
    const sub = (v, ks) => ks.reduce((a, k) => a + v[k], 0);
    ev.push(`Subescala bulbar ${sub(prev, ['q1','q2','q3'])}→${sub(cur, ['q1','q2','q3'])} de 12; respiratòria ${sub(prev, ['r1','r2','r3'])}→${sub(cur, ['r1','r2','r3'])} de 12.`);
  }
  const fv = p.visits.filter(v => Number.isFinite(v.fvc_pct));
  if (fv.length) ev.push(`Capacitat vital: ${fv.length > 1 ? fv[fv.length-2].fvc_pct + '% → ' : ''}${fv[fv.length-1].fvc_pct}% (${dOf(fv[fv.length-1])}${cur.home ? '; el check-in de casa no inclou espirometria' : ''}).`);
  const w0 = p.visits[0].weight_kg, wv = p.visits.filter(v => Number.isFinite(v.weight_kg)), wn = wv[wv.length-1]?.weight_kg, wp = wv[wv.length-2]?.weight_kg;
  if (wn && wp) ev.push(`Pes: ${wp} → ${wn} kg (${sgn(wPct(wn, wp))}%; ${sgn(wPct(wn, w0))}% des de la primera visita).`);
  sec.push({h:`1. Evolució${prev ? ' des del ' + dOf(prev) : ''}`, items:ev});
  // 2. Des de casa
  const home = [];
  if (h){
    const al = CK_ALARMS.filter(([k]) => h.alarms?.[k]).map(a => a[2].toLowerCase());
    home.push(`Check-in del ${fmt(new Date(h.date))}: ${al.length ? 'símptomes d\'alarma: ' + al.join('; ') : 'sense símptomes d\'alarma'}.`);
    if (h.message) home.push(`Missatge del pacient: «${h.message}»`);
  } else home.push('Sense check-in de casa aquesta setmana.');
  home.push(`Veu (seguiment setmanal): ${s.text}`);
  if (p.bank.length) home.push(`Banc de veu: ${p.bank.length} frases gravades.`);
  if (p.topics.items.length) home.push(`El pacient vol parlar de: ${p.topics.items.map(t => `«${t}»`).join('; ')}`);
  sec.push({h:'2. Entre visites', items:home});
  // 3. Risc
  const rk = [];
  const riskLines = (pr, n1, n2, lab) => {
    if (pr.cif){
      const c6 = pr.cif[6], c12 = pr.cif[12], o = orderText(c12);
      rk.push(`${lab}: ${n1} primer ${pct(c6[0])} a 6 m i ${pct(c12[0])} a 12 m; ${n2} primer ${pct(c6[1])} i ${pct(c12[1])}.${pr.any ? ` En qualsevol ordre (12 m): ${n1.toLowerCase()} ${pct(pr.any['12'][0])}, ${n2} ${pct(pr.any['12'][1])}.` : ''} Totes dues en 12 m: ${pct(pr.both)}. ${o.long.replace(/<[^>]+>/g, '')}.`);
    } else if (pr.next?.status === 'ok'){
      rk.push(`${lab}: ja consta ${pr.next.observed === 'nutrition' ? n1.toLowerCase() : n2}; risc de ${pr.next.event === 'nutrition' ? n1.toLowerCase() : n2} ${pct(pr.next.risk['6'])} a 6 m i ${pct(pr.next.risk['12'])} a 12 m (model d'un sol esdeveniment).`);
    } else rk.push(`${lab}: ${riskStatus[pr.status] || 'no disponible'}.`);
  };
  riskLines(pp_, 'Gastrostomia', 'VNI', 'Procediment');
  riskLines(pn, 'Deglució ≤2', 'CV <50%', 'Necessitat');
  if (API && pp_.cif){
    const e = await explain(p, 'joint_proc');
    const top = (k, mode) => e?.status === 'ok' && e[mode] ? e[mode].groups.map(x => ({l:x.label, v:x.c['12'][k]})).filter(x => x.v >= .005).sort((a, b) => b.v - a.v).slice(0, 3) : [];
    const t0 = top(0, 'longitudinal'), t1 = top(1, 'longitudinal');
    if (t0.length || t1.length) rk.push('Què ha fet pujar el risc des de la visita anterior: ' + [t0.length ? 'gastrostomia: ' + t0.map(x => `${x.l.toLowerCase()} (${pp(x.v)})`).join(', ') : '', t1.length ? 'VNI: ' + t1.map(x => `${x.l.toLowerCase()} (${pp(x.v)})`).join(', ') : ''].filter(Boolean).join('; ') + '. Associacions del model, no causes.');
  }
  if (pp_.demo) rk.push('Mode demostració: xifres il·lustratives.');
  sec.push({h:'3. Risc estimat (model Alè, validació interna)', items:rk});
  // 4. Punts per tractar: només s'hi afegeixen si hi ha un motiu a les dades, i el motiu es mostra
  const pts = [], why = [];
  const nut = [], resp = [], com = [];
  if (cur.q3 <= 3) nut.push(`deglució ${cur.q3}/4`);
  if (h?.alarms?.ennuegar) nut.push('s\'ennuega més (casa)');
  if (wn && w0 && wn < w0) nut.push(`pes ${sgn(wPct(wn, w0))}% des de la primera visita`);
  if (pp_.cif && orderText(pp_.cif[12]).cls === 'nut') nut.push('el model preveu la gastrostomia abans');
  const PLAIN = {nut:'Revisarem amb la logopeda i la dietista com t\'empasses i com mantenir el pes. Parlarem amb calma de la sonda d\'alimentació, perquè puguis decidir amb temps i sense presses.',
    resp:'Revisarem com respires, sobretot de nit, i t\'explicarem com t\'ajudaria la mascareta per dormir (VNI).', com:'Et proposem començar el teu banc de veu, a la pestanya «La meva veu».',
    febre:'Si tens febre o tos amb mocs, truca a la unitat.', msg:'Hem llegit el teu missatge i en parlarem a la visita.', topics:'Parlarem dels temes que ens has apuntat.', pref:'Parlarem del que és important per a tu i de com vols que et cuidem.'};
  const plain = [];
  if (nut.length) plain.push(PLAIN.nut);
  if (nut.length) pts.push(['Nutrició: valoració de la deglució (logopèdia) i del pes (dietista). Parlar de la gastrostomia aviat i tornar-hi periòdicament, segons la deglució, el pes, la respiració i les preferències del pacient (EAN 2024).', nut]);
  if (cur.r1 <= 3) resp.push(`dispnea ${cur.r1}/4`);
  if (cur.r2 <= 3) resp.push(`ortopnea ${cur.r2}/4`);
  if (h?.alarms?.cap_son) resp.push('mal de cap al matí o son de dia (casa)');
  if (pp_.cif && orderText(pp_.cif[12]).cls === 'resp') resp.push('el model preveu la VNI abans');
  if (resp.length) plain.push(PLAIN.resp);
  if (resp.length) pts.push(['Respiració: valorar la funció respiratòria (capacitat vital i símptomes nocturns) i parlar de la VNI. Si hi ha insuficiència respiratòria, primer la VNI i la gastrostomia amb la VNI establerta (EAN 2024). La VNI millora la supervivència i la qualitat de vida si no hi ha afectació bulbar greu (Bourke 2006).', resp]);
  if (cur.q1 <= 3) com.push(`parla ${cur.q1}/4`);
  if (s.level === 'alert' || s.level === 'warn') com.push('canvi a la veu entre visites');
  if (com.length) plain.push(PLAIN.com);
  if (com.length) pts.push([`Comunicació: logopèdia i comunicació augmentativa; proposar el banc de veu ara, mentre la parla és intel·ligible (Costello 2021)${p.bank.length ? ` (ja té ${p.bank.length} frases)` : ''}.`, com]);
  if (h?.alarms?.febre) plain.push(PLAIN.febre);
  if (h?.alarms?.febre) pts.push(['Febre o tos amb mocs: descartar infecció respiratòria o aspiració.', ['check-in de casa']]);
  if (h?.message){ plain.push(PLAIN.msg); pts.push(['Respondre el missatge del pacient.', ['check-in de casa']]); }
  if (p.topics.items.length){ plain.push(PLAIN.topics); pts.push(['Parlar dels temes que ha apuntat el pacient.', ['El meu espai']]); }
  if (STATE.extraVisits[p.id]) plain.unshift(`Ens veurem abans: el ${fmt(new Date(STATE.extraVisits[p.id]))}.`);
  plain.push(PLAIN.pref); REPORT.plain = plain; REPORT.pid = p.id;
  pts.push(['Revisar les preferències del pacient i, si escau, les voluntats anticipades.', []]);
  sec.push({h:'4. Punts per tractar (suggeriments; la decisió és clínica)', items:pts.map(([t, w]) => t + (w.length ? ` [Motiu: ${w.join('; ')}]` : ''))});
  const head = `Informe de seguiment · ELA`, who = `${p.name} · ${p.age} anys · inici ${p.bulbar ? 'bulbar' : 'espinal'} · ${clin.length} visites${p.home.length ? ' + check-in de casa' : ''} · ${TODAY.toLocaleDateString('ca-ES')}`;
  const foot = 'Generat per Alè (prototip de recerca, bitsxLaMarató 2026). Text fet amb plantilles a partir de les dades; cap frase és generada per IA. No és un producte sanitari.';
  REPORT.text = [head, who, ''].concat(...sec.map(x => [x.h, ...x.items.map(i => '- ' + i), ''])).concat(foot).join('\n');
  REPORT.html = `<h2>${head}</h2><div class="muted small">${who}</div>` + sec.map(x => `<h3>${x.h}</h3><ul>${x.items.map(i => `<li>${i.replace(/</g, '&lt;').replace(/\[Motiu: ([^\]]+)\]/, '<span class="small muted">· motiu: $1</span>')}</li>`).join('')}</ul>`).join('') + `<p class="small muted" style="margin-top:14px">${foot}</p>`;
  document.getElementById('rep-b').innerHTML = REPORT.html;
}
async function copyReport(){
  try{ await navigator.clipboard.writeText(REPORT.text); document.getElementById('rep-ok').textContent = 'Copiat ✓ Enganxa-ho a la història clínica.'; }
  catch(e){ document.getElementById('rep-ok').textContent = 'No s\'ha pogut copiar: selecciona el text a mà.'; }
}
function printReport(){
  const w = window.open('', '_blank'); if (!w) return;
  w.document.write(`<!DOCTYPE html><html lang="ca"><head><meta charset="utf-8"><title>Informe</title><style>body{font:14px/1.5 -apple-system,Segoe UI,Arial,sans-serif;max-width:720px;margin:30px auto;color:#1d2433}h3{margin:16px 0 4px}.muted{color:#5f6878}.small{font-size:12px}li{margin:3px 0}</style></head><body>${REPORT.html}</body></html>`);
  w.document.close(); w.focus(); w.print();
}

/* ---------- Compartir els propers passos (des de l'informe) ---------- */
function sharePlan(){
  const p = byId(REPORT.pid), items = REPORT.plain || [];
  ask('Compartir amb el pacient', `<p class="small muted" style="margin-top:0">El pacient ho veurà a «El meu espai», en aquest llenguatge i sense cap xifra de risc. Desmarca el que no s'hagi parlat a la visita.</p>
    ${items.map((t, i) => `<label class="row" style="align-items:flex-start;gap:8px;margin:6px 0"><input type="checkbox" checked data-sp="${i}" style="margin-top:4px"><span class="small">${t}</span></label>`).join('')}
    <input class="in" id="sp-extra" placeholder="Afegeix un pas (opcional)" style="margin-top:8px">`, async () => {
      const chosen = items.filter((_, i) => document.querySelector(`[data-sp="${i}"]`)?.checked), extra = document.getElementById('sp-extra').value.trim();
      await saveNote(p, 'plan', extra ? [...chosen, extra] : chosen);
      document.getElementById('rep-ok').textContent = 'Compartit amb el pacient ✓'; renderTopicsCard(p);
    });
}
async function saveNote(p, kind, items){
  let out = {date:new Date().toISOString(), items};
  if (SERVER) try{ const r = await fetch(`/api/notes/${kind}/${p.id}`, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({items})}); if (r.ok) out = await r.json(); }catch(e){}
  p[kind] = out;
}
function renderTopicsCard(p){
  const box = document.getElementById('d-topics'); if (!box) return;
  const t = p.topics.items, pl = p.plan;
  box.innerHTML = (t.length ? `<div class="notice info"><b>${I('chat')} Vol parlar de</b>${p.topics.synthetic ? ' <span class="tag">sintètic</span>' : ''}<ul style="margin:6px 0 0;padding-left:20px">${t.map(x => `<li>${x.replace(/</g, '&lt;')}</li>`).join('')}</ul></div>` : '')
    + (pl.date ? `<div class="small muted" style="margin:-4px 0 10px">${I('check')} Propers passos compartits amb el pacient el ${fmt(new Date(pl.date))}</div>` : '');
}

/* ---------- El meu espai (pacient): res que li ensenyi com empitjora ---------- */
function renderMe(p){
  document.getElementById('me-topics').innerHTML = p.topics.items.length
    ? p.topics.items.map((x, i) => `<div class="topic"><span>${x.replace(/</g, '&lt;')}</span><button class="btn" onclick="delTopic(${i})" aria-label="Treure">Treure</button></div>`).join('')
    : '<div class="small muted">Encara no hi has apuntat res.</div>';
  document.getElementById('me-plan').innerHTML = p.plan.items.length
    ? `<div class="small muted">Després de la visita del ${fmt(new Date(p.plan.date))}:</div><ul class="steps-pt">${p.plan.items.map(x => `<li>${I('checkc')}<span>${x.replace(/</g, '&lt;')}</span></li>`).join('')}</ul>`
    : '<div class="small muted">Després de la visita, el teu equip et deixarà aquí el que vau acordar, perquè ho puguis tornar a llegir amb calma.</div>';
  const nv = (p.voice || []).length, nc = p.home.length, nb = p.bank.length;
  document.getElementById('me-done').innerHTML = `<div class="tiles"><div class="tile"><b>${nv}</b><span class="small">gravacions de veu</span></div><div class="tile"><b>${nc}</b><span class="small">vegades «Com estàs»</span></div><div class="tile"><b>${nb}</b><span class="small">frases teves guardades</span></div></div>
    <div class="small">Gràcies. El que envies ajuda el teu equip a anticipar-se i a preparar les coses amb temps, perquè les decisions les puguis prendre tu, amb calma.</div>`;
}
async function addTopic(){
  const el = document.getElementById('me-new'), t = el.value.trim(), p = byId(document.getElementById('pt-select').value);
  if (!t) return; el.value = '';
  const items = [...p.topics.items, t].slice(-20);
  await saveNote(p, 'topics', items); renderMe(p);
}
async function delTopic(i){
  const p = byId(document.getElementById('pt-select').value);
  await saveNote(p, 'topics', p.topics.items.filter((_, j) => j !== i)); renderMe(p);
}

/* ---------- 4. Banc de veu ---------- */
const BANK_PHRASES = ['Hola, com estàs?', 'T\'estimo', 'Gràcies', 'Sí', 'No', 'Bon dia', 'Bona nit', 'Tinc set', 'Tinc fred', 'Em fa mal', 'Necessito ajuda, si us plau', 'Pots venir un moment?', 'Estic cansat, vull descansar', 'Estic bé, no pateixis', 'Ho sento', 'Quina gràcia!'];
let bankRec = null;
function renderBank(p){
  const done = new Map(p.bank.map(b => [b.phrase, b]));
  const all = [...BANK_PHRASES, ...p.bank.map(b => b.phrase).filter(x => !BANK_PHRASES.includes(x)), ...(STATE.bankExtra?.[p.id] || []).filter(x => !done.has(x) && !BANK_PHRASES.includes(x))];
  document.getElementById('bank-progress').textContent = `${done.size} de ${all.length} frases gravades`;
  document.getElementById('bank-list').innerHTML = all.map((t, i) => {
    const b = done.get(t), on = bankRec?.phrase === t;
    return `<div class="phr"><span class="t">${b ? I('checkc', 'ok-i') : I('circle', 'todo-i')} ${t.replace(/</g, '&lt;')}</span>
      ${b ? `<button class="play" onclick="playBank(this,'${p.id}','${b.id}')">▶ Escolta</button>` : ''}
      <button class="rec ${on ? 'on' : ''}" onclick="toggleBankRec(${i})" aria-label="${on ? 'Atura' : 'Grava'}">${on ? '■' : '●'}</button></div>`;
  }).join('');
  STATE.bankList = all;
}
function addPhrase(){
  const el = document.getElementById('bank-new'), t = el.value.trim(), p = byId(document.getElementById('pt-select').value);
  if (!t) return; STATE.bankExtra = STATE.bankExtra || {}; (STATE.bankExtra[p.id] = STATE.bankExtra[p.id] || []).push(t.slice(0, 200)); el.value = ''; renderBank(p);
}
async function toggleBankRec(i){
  const p = byId(document.getElementById('pt-select').value), phrase = STATE.bankList[i];
  if (bankRec){ const same = bankRec.phrase === phrase; await stopBankRec(p); if (same) return; }
  try{
    const stream = await navigator.mediaDevices.getUserMedia({audio:{echoCancellation:true, noiseSuppression:true}});
    const ctx = new (window.AudioContext || window.webkitAudioContext)(), src = ctx.createMediaStreamSource(stream), proc = ctx.createScriptProcessor(4096, 1, 1), chunks = [];
    proc.onaudioprocess = e => chunks.push(new Float32Array(e.inputBuffer.getChannelData(0)));
    src.connect(proc); proc.connect(ctx.destination);
    bankRec = {phrase, stream, ctx, proc, chunks, timer:setTimeout(() => stopBankRec(p), 15000)};
    renderBank(p);
  }catch(e){ ask('Micròfon no disponible', 'No s\'ha pogut accedir al micròfon. Comprova els permisos del navegador.', () => {}); }
}
async function stopBankRec(p){
  const r = bankRec; if (!r) return; bankRec = null; clearTimeout(r.timer); r.proc.disconnect(); r.stream.getTracks().forEach(t => t.stop());
  const n = r.chunks.reduce((a, c) => a + c.length, 0), x = new Float32Array(n); let o = 0; r.chunks.forEach(c => { x.set(c, o); o += c.length; });
  const wav = encodeWav(x, r.ctx.sampleRate); r.ctx.close();
  if (n / r.ctx.sampleRate < .5){ renderBank(p); return; }
  let entry = {id:'local-' + Date.now(), phrase:r.phrase, date:new Date().toISOString(), src:'local', url:URL.createObjectURL(wav)};
  if (SERVER) try{
    const fd = new FormData(); fd.append('patient', p.id); fd.append('phrase', r.phrase); fd.append('audio', wav, 'frase.wav');
    const res = await fetch('/api/voicebank', {method:'POST', body:fd}); if (res.ok) entry = {...await res.json(), src:'server'};
  }catch(e){}
  p.bank = p.bank.filter(b => b.phrase !== r.phrase).concat(entry);
  renderBank(p);
}
function bankUrl(p, id){ const b = p.bank.find(x => x.id === id); return b.src === 'server' ? `/api/voicebank/${p.id}/${b.id}` : b.url; }
function playBank(btn, pid, id){
  if (PLAYER){ PLAYER.pause(); PLAYER = null; } if (PLAYBTN){ PLAYBTN.classList.remove('on'); PLAYBTN = null; }
  PLAYER = new Audio(bankUrl(byId(pid), id)); PLAYBTN = btn; btn.classList.add('on');
  PLAYER.onended = PLAYER.onerror = () => { btn.classList.remove('on'); PLAYBTN = null; PLAYER = null; };
  PLAYER.play().catch(() => btn.classList.remove('on'));
}
function renderBankCard(p){
  const s = voiceStatus(p), cur = p.visits[p.visits.length-1], box = document.getElementById('d-bank');
  const why = [cur.q1 <= 3 ? `parla ${cur.q1}/4` : '', s.level === 'alert' || s.level === 'warn' ? 'canvi a la veu' : ''].filter(Boolean);
  const list = p.bank.slice(-6).map(b => `<button class="play" onclick="playBank(this,'${p.id}','${b.id}')">▶ ${b.phrase.replace(/</g, '&lt;')}</button>`).join(' ');
  box.innerHTML = `<h4 style="margin:16px 0 4px">${I('chat')} Banc de veu</h4><div class="small">${p.bank.length ? `${p.bank.length} frases gravades amb la seva veu. ${list}` : '<span class="muted">Encara no ha gravat cap frase.</span>'}</div>`
    + (why.length && p.bank.length < 10 ? `<div class="notice info small" style="margin-top:8px">La parla ha començat a canviar (${why.join(', ')}). És un bon moment per proposar el banc de veu, mentre la veu és clara.
       ${STATE.bankProposed[p.id] ? '<b>Proposat al pacient ✓</b>' : `<button class="btn" style="margin-left:6px" onclick="STATE.bankProposed['${p.id}']=true;renderBankCard(byId('${p.id}'))">Proposar-ho al pacient</button>`}</div>` : '');
}

/* ---------- 5. Dubtes: respostes escrites a partir de fonts publicades i citades ---------- */
const EAN = {t:'Guia EAN 2024', doi:'10.1111/ene.16264'};
const FAQ = [
  {q:'Què és la gastrostomia?', kw:['gastrostomia','sonda','tub','peg','panxa','estomac','alimentar'],
   a:'És un tub prim que va de la pell de la panxa a l\'estómac. Serveix per prendre menjar, aigua i medicació quan empassar costa, no és segur o es perd pes. <b>No vol dir deixar de menjar per la boca</b>: molta gent continua menjant el que pot i vol, i el tub ajuda a arribar on cal. Es posa en un procediment curt a l\'hospital.', src:[EAN]},
  {q:'Quan s\'ha de fer la gastrostomia?', kw:['quan','quan cal','quan s ha','quan m he','quan la','moment','massa tard'],
   a:'La guia europea recomana <b>parlar-ne aviat</b>, abans que faci falta, i tornar-hi periòdicament segons com empasses, el pes, la respiració i el que tu vulguis. Si la respiració ja està afectada, normalment es posa primer la mascareta (VNI) i després la gastrostomia. Per això aquesta app intenta anticipar què arribarà abans.', src:[EAN]},
  {q:'És perillosa la gastrostomia?', kw:['perill','risc','segura','segur','complicacio','dolor','fa mal','posar se la','operacio'], not:['vni','mascareta','ventilacio'],
   a:'Com qualsevol procediment, té riscos. En un estudi del Regne Unit amb 330 persones amb ELA, les tres maneres habituals de posar-la van ser igual de segures. El teu equip et pot explicar els riscos en el teu cas concret.', src:[{t:'ProGas 2015', doi:'10.1016/S1474-4422(15)00104-0'}]},
  {q:'Què és la VNI (la mascareta per respirar)?', kw:['vni','ventilacio','mascareta','respirar','maquina','bipap','respirador','nit'],
   a:'És una màquina petita amb una mascareta que ajuda els músculs de la respiració, sobretot de nit. <b>No és una intubació</b> i te la pots treure quan vulguis. En un assaig clínic, en persones sense afectació greu per empassar, va allargar la vida i en va millorar la qualitat; en les altres, va millorar el son i els símptomes.', src:[{t:'Bourke 2006', doi:'10.1016/S1474-4422(05)70326-4'}, EAN]},
  {q:'Quan he de trucar a la unitat sense esperar?', kw:['trucar','he de trucar','urgencia','urgent','alarma','febre','ofec','mal de cap','son','perdo pes','esperar'],
   a:'Truca si t\'ennueges més sovint o tens tos en menjar, si perds pes sense voler, si et lleves amb mal de cap o tens molta son de dia, si et costa respirar estirat, o si tens febre amb tos o mocs. <b>Si l\'ofec és fort o de cop, truca al 112.</b>', src:[EAN]},
  {q:'M\'ennuego menjant. Què puc fer?', kw:['ennueg','empassar','liquids','textura','espessidor','tos','beure','se m en va'],
   a:'Explica-ho al teu equip: el logopeda pot valorar com empasses i recomanar-te canvis de textura (per exemple, espessir els líquids) i postures que ajuden. Menja a poc a poc, assegut/da i sense distraccions. Si t\'ennueges sovint, no esperis la visita.', src:[EAN]},
  {q:'Què és el banc de veu?', kw:['banc','veu','gravar','comunicador','perdre la veu','parlar','missatges','frases'],
   a:'És gravar ara la teva veu, mentre és clara, per poder-la fer servir més endavant en un comunicador: frases teves o una veu sintètica que s\'assembli a la teva. Qui ho ha fet diu que és una manera de continuar sent un mateix, i val més començar aviat. Ho tens a la pestanya <b>La meva veu</b>.', src:[{t:'Costello 2021', doi:'10.1080/07434618.2021.2021554'}, {t:'Krikheli 2026', doi:'10.1080/07434618.2026.2729996'}]},
  {q:'Puc decidir no fer-me la gastrostomia o la VNI?', kw:['no vull','dir que no','puc no','decidir','rebutjar','negar','voluntats','anticipades','triar','obligat','opcio'],
   a:'<b>Sí.</b> Són opcions, no obligacions, i pots canviar d\'opinió. És important parlar-ne amb temps amb l\'equip i la família i, si vols, deixar-ho escrit al document de voluntats anticipades.', src:[EAN]},
  {q:'Què fa l\'app amb la meva veu?', kw:['gravacio','gravacions','setmanal','privacitat','dades','puntuacio','escolta','veu'],
   a:'Les gravacions de cada setmana les analitza i, si cal, les escolta el teu equip, per detectar canvis en la parla entre visites. Es guarden al servidor de l\'hospital i no es comparteixen. No veuràs cap puntuació: és una eina per al teu equip, i una sola gravació dolenta no vol dir res.', src:[]},
  {q:'L\'app em diu quant temps em queda?', kw:['quant temps','morir','mort','esperanca de vida','pronostic','em queda','curar','viure'],
   a:'<b>No.</b> L\'app estima què és més probable que arribi abans (ajuda per menjar o per respirar) per preparar-ho amb temps. No calcula l\'esperança de vida, i les xifres són de grups de persones, no una certesa per a tu. Qualsevol dubte sobre això, parla-ho amb el teu equip.', src:[]},
  {q:'Quines ajudes i suport tinc?', kw:['ajuda','ajudes','dependencia','suport','associacio','diners','cuidador','fundacio','treballador social'],
   a:'El treballador social de la unitat t\'ajuda amb la llei de dependència i les ajudes tècniques. A Catalunya, la Fundació Miquel Valls acompanya les persones amb ELA i les seves famílies; a tot l\'Estat, també hi ha adELA i ConELA.', src:[]},
  {q:'Per què em pregunten cada setmana com estic?', kw:['questionari','preguntes','setmana','com estic','check','formulari','omplir'],
   a:'Són les mateixes preguntes de la consulta. Les teves respostes arriben al teu equip i actualitzen l\'estimació de risc sense esperar la visita. S\'ha demostrat que aquest qüestionari es respon bé des de casa.', src:[{t:'Bakker 2020', doi:'10.1136/jnnp-2019-321138'}]},
];
const norm = t => t.toLowerCase().normalize('NFD').replace(/[̀-ͯ]/g, '').replace(/[^a-z0-9 ]/g, ' ');
let CHAT = [];
function faqScore(f, q){
  const n = ' ' + norm(q) + ' ', words = new Set(n.split(/\s+/).filter(w => w.length > 3));
  if ((f.not || []).some(k => n.includes(' ' + k))) return 0;  // p. ex. «és segura la VNI?» no és la pregunta de la gastrostomia
  // paraula clau = inici de paraula (perill → perillosa); les expressions de més d'una paraula són més específiques i pesen el doble
  return f.kw.reduce((a, k) => a + (n.includes(' ' + norm(k)) ? (k.includes(' ') ? 2 : 1) : 0), 0) + .3*norm(f.q).split(/\s+/).filter(w => w.length > 3 && words.has(w)).length;
}
function renderFaq(){
  const c = document.getElementById('chat');
  if (!CHAT.length) CHAT.push({bot:true, html:'Hola! Pots preguntar-me sobre la gastrostomia, la VNI, què fer si t\'ennueges, el banc de veu o les ajudes. Només responc amb textos preparats a partir de guies i estudis, i et dic d\'on surten.'});
  c.innerHTML = CHAT.map(m => `<div class="bub ${m.bot ? 'bot' : 'me'}">${m.html}</div>`).join('');
  const shown = new Set(CHAT.filter(m => m.fi != null).map(m => m.fi));
  document.getElementById('chat-sugg').innerHTML = FAQ.map((f, i) => [f, i]).filter(([, i]) => !shown.has(i)).slice(0, 5)
    .map(([f, i]) => `<button onclick="askFaq(${i})">${f.q}</button>`).join('');
  c.lastElementChild?.scrollIntoView({block:'nearest'});
}
function askFaq(i){
  const el = document.getElementById('chat-in'), q = i == null ? el.value.trim() : FAQ[i].q;
  if (!q) return; el.value = '';
  CHAT.push({bot:false, html:q.replace(/</g, '&lt;')});
  let best = i ?? -1, sc = 0;
  if (i == null) FAQ.forEach((f, j) => { const x = faqScore(f, q); if (x > sc){ sc = x; best = j; } });
  if (best >= 0 && (i != null || sc >= 1)){
    const f = FAQ[best];
    CHAT.push({bot:true, fi:best, html:`<b>${f.q}</b><br>${f.a}<div class="src">${f.src.length ? 'Font: ' + f.src.map(s => `<a href="https://doi.org/${s.doi}" target="_blank" rel="noopener">${s.t}</a>`).join(' · ') : ''}</div>`});
  } else CHAT.push({bot:true, html:'No tinc cap resposta preparada per a aquesta pregunta, i prefereixo no inventar-me-la. Pregunta-ho al teu equip: ho pots escriure al missatge del <b>Com estàs</b> i ho veuran.'});
  renderFaq();
}

/* ---------- pacient: pestanyes, tasques de la setmana i check-in ---------- */
function ptab(t){
  document.querySelectorAll('.ptab').forEach(b => b.classList.toggle('on', b.dataset.p === t));
  document.querySelectorAll('.ptpane').forEach(x => x.classList.toggle('hidden', x.id !== 'pt-' + t));
  window.scrollTo(0, 0);
}
function renderTodo(p){
  const ck = !!recentHome(p) || STATE.ckSent?.[p.id], vo = STATE.sent[p.id];
  const card = (done, ic, tint, t, sub, tab) => `<button class="todo" onclick="ptab('${tab}')"><span class="ibox ${tint}">${I(ic)}</span><span class="t"><b>${t}</b><div class="small muted">${sub}</div></span>${done ? '<span class="badge b-ok">Fet ✓</span>' : '<span class="badge b-warn">Pendent</span>'}</button>`;
  document.getElementById('pt-todo').innerHTML = card(ck, 'checkin', 't-plum', 'Com estàs', 'Les preguntes de la consulta, des de casa · 2 min', 'checkin')
    + card(vo, 'mic', 't-resp', 'Gravació de veu', '8 sons curts · 3 min', 'voice')
    + `<button class="todo" onclick="ptab('me')"><span class="ibox t-plum">${I('heart')}</span><span class="t"><b>El meu espai</b><div class="small muted">${p.plan.items.length ? 'El teu equip t\'ha deixat els propers passos' : 'Apunta el que vols parlar a la visita'}</div></span>${p.plan.items.length ? '<span class="badge b-ok">Nou</span>' : ''}</button>`
    + `<button class="todo" onclick="ptab('bank')"><span class="ibox t-nut">${I('chat')}</span><span class="t"><b>La meva veu</b><div class="small muted">Grava frases teves per al futur</div></span><span class="badge b-info">${p.bank.length} frases</span></button>`
    + `<button class="todo" onclick="ptab('faq')"><span class="ibox t-warn">${I('help')}</span><span class="t"><b>Tens dubtes?</b><div class="small muted">Gastrostomia, VNI, ajudes… respostes amb la font</div></span></button>`
    + (STATE.reminded[p.id] && !ck ? '<div class="notice info small">El teu equip et recorda que tens pendent el <b>Com estàs</b> d\'aquesta setmana.</div>' : '');
}
let CK = null;
function renderCheckinForm(p){
  const last = p.visits[p.visits.length-1], lw = lastFinite(p.visits, 'weight_kg');
  if (!CK || CK.pid !== p.id) CK = {pid:p.id, answers:Object.fromEntries(CK_ITEMS.map(([k]) => [k, last[k]])), prev:{...last}, weight:lw, alarms:{}, message:''};
  document.getElementById('ck-form').innerHTML = CK_ITEMS.map(([k, lab, opts]) => `<div class="item"><div class="lab">${lab}</div><div class="opts">${opts.map((o, i) => {
      const v = 4 - i; return `<button class="opt ${CK.answers[k] === v ? 'on' : ''} ${CK.answers[k] === v && v !== CK.prev[k] ? 'chg' : ''}" onclick="CK.answers['${k}']=${v};renderCheckinForm(byId('${p.id}'))">${o}</button>`; }).join('')}</div></div>`).join('')
    + `<div class="item"><div class="lab">Pes d'aquesta setmana (kg)</div><input class="in" type="number" step="0.1" min="25" max="250" style="max-width:160px" value="${CK.weight ?? ''}" onchange="CK.weight=parseFloat(this.value)"></div>`
    + CK_ALARMS.map(([k, q]) => `<div class="item"><div class="lab">${q}</div><div class="yn">${[['Sí', true], ['No', false]].map(([l, v]) => `<button class="opt ${!!CK.alarms[k] === v ? 'on' : ''}" onclick="CK.alarms['${k}']=${v};renderCheckinForm(byId('${p.id}'))">${l}</button>`).join('')}</div></div>`).join('')
    + `<div class="item"><div class="lab">Vols dir alguna cosa al teu equip? <span class="small muted">(opcional; no és per a urgències)</span></div><textarea class="in" rows="3" maxlength="600" oninput="CK.message=this.value">${(CK.message || '').replace(/</g, '&lt;')}</textarea></div>`;
}
async function sendCheckin(){
  const p = byId(document.getElementById('pt-select').value), box = document.getElementById('ck-msg');
  const w = Number.isFinite(CK.weight) && CK.weight >= 25 && CK.weight <= 250 ? Math.round(CK.weight*10)/10 : null;
  const body = {patient:p.id, answers:CK.answers, weight_kg:w, alarms:Object.fromEntries(CK_ALARMS.map(([k]) => [k, !!CK.alarms[k]])), message:CK.message || ''};
  let entry = {...body, id:'local-' + Date.now(), date:new Date().toISOString(), reviewed:false};
  if (SERVER){
    try{ const r = await fetch('/api/checkin', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)}); const j = await r.json();
         if (!r.ok){ box.innerHTML = `<div class="notice warn">${j.detail || 'No s\'ha pogut enviar.'}</div>`; return; } entry = j; }
    catch(e){ box.innerHTML = '<div class="notice warn">S\'ha interromput la connexió. Torna-ho a provar.</div>'; return; }
  }
  p.home.push(entry); mergeHome(p); STATE.ckSent = STATE.ckSent || {}; STATE.ckSent[p.id] = true; CK = null;
  const urgent = body.alarms.febre || body.answers.r1 <= 1;
  box.innerHTML = `<div class="notice good"><b>Enviat!</b> El teu equip ho veurà avui. Gràcies.</div>`
    + (urgent ? '<div class="notice warn">Has indicat símptomes que poden ser importants. <b>Si l\'ofec és fort o de cop, truca al 112</b>; si no, truca a la unitat.</div>' : '');
  renderTodo(p); renderCheckinForm(p);
}
