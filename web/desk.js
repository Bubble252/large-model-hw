const el = id => document.getElementById(id);
const cases = {
  '301308': {name:'江波龙', year:'2024', day:'2025-05-30', question:'江波龙 2024 年加权平均净资产收益率如何披露？如有更正，请比较前后数值并给出处。'},
  '600519': {name:'贵州茅台', year:'2023', day:'2024-04-30', question:'贵州茅台 2023 年营业收入是多少？请给出原值和年报页码。'}
};
let generation = 0;
async function get(path, options) {
  const response = await fetch(path,options);
  const data = await response.json();
  if (!response.ok) throw Error(data.error || '档案读取失败');
  return data;
}
function node(tag,text) {
  const result = document.createElement(tag);
  result.textContent = text;
  return result;
}
function source(item) {
  const box = node('div','');
  box.className = 'card';
  box.append(node('small',item.date+' 披露　·　'+item.metric+'　'+item.value+item.unit));
  const link = node('a',item.title+' · 第 '+item.page+' 页 ↗');
  link.href = item.url+'#page='+item.page;
  link.target = '_blank';
  link.rel = 'noreferrer';
  box.append(link);
  return box;
}
function compare(current, previous) {
  const panel = el('comparison');
  panel.replaceChildren();
  panel.hidden = true;
  if (!current || !previous) return;
  const old = previous.evidence.at(-1);
  const latest = current.evidence.at(-1);
  if (!old || !latest || old.metric !== latest.metric || old.unit !== latest.unit || old.id === latest.id) return;
  for (const [r,e] of [[previous,old],[current,latest]]) {
    const column = node('div','');
    column.append(node('small','V'+r.dossier.version+' · 截止 '+r.dossier.as_of),node('b',e.value+e.unit));
    const link = node('a','原文第 '+e.page+' 页 ↗');
    link.href=e.url+'#page='+e.page; link.target='_blank'; link.rel='noreferrer';
    column.append(link); panel.append(column);
  }
  panel.hidden=false;
}
async function loadRecord(code,version,current) {
  const base='/api/dossiers/'+code+'/';
  const record=await get(base+version);
  const parent=record.dossier.parent_version;
  const previous=parent ? await get(base+parent) : null;
  if (current === generation) {
    show(record);
    compare(record,previous);
  }
}
function show(record) {
  compare(null,null);
  const evidence = record?.evidence || [];
  const latest = evidence.at(-1);
  el('metric').textContent = latest ? latest.year+' 年 · '+latest.metric : '';
  el('value').textContent = latest ? latest.value+latest.unit : '';
  el('stamp').textContent = record ? 'V'+record.dossier.version+'　/　'+record.dossier.as_of : '';
  el('changes').textContent = record?.delta != null ? '披露更正　'+evidence[0].value+'% → '+latest.value+'%　（'+record.delta+' 个百分点）' : '';
  el('answer').textContent = record ? record.answer.replace(/\*\*/g,'') : '提交查询后，研究结论将保存在此档案。';
  el('count').textContent = evidence.length+' 份原件';
  el('cards').replaceChildren(...evidence.map(source));
  if (!evidence.length) el('cards').append(node('p',record ? '本次查询没有可引用的公告。' : '等待查证'));
  el('audit').hidden = !record;
  el('trace').textContent = (record?.trace || []).filter(e=>e.event==='tool'||e.data.tool_calls)
    .map(e=>JSON.stringify(e.data,null,2)).join('\n\n');
}
async function history(code, current, preferred) {
  const base = '/api/dossiers/'+code;
  const versions = await get(base);
  if (current !== generation) return;
  el('versions').replaceChildren(...versions.map(v=>new Option('V'+v.version+' · '+v.cutoff,v.version)));
  el('versions').disabled = !versions.length;
  if (!versions.length) return show(null);
  if (preferred) el('versions').value = preferred;
  await loadRecord(code,el('versions').value,current);
}
async function selectCompany(code) {
  const current = ++generation;
  const c = cases[code];
  el('company').value = code;
  el('name').textContent = c.name;
  el('subtitle').textContent = code+'　/　'+c.year+' 年度报告';
  el('cutoff').max = c.day;
  el('cutoff').value = c.day;
  el('question').value = c.question;
  el('status').textContent = '';
  el('versions').replaceChildren();
  show(null);
  for (const button of document.querySelectorAll('.stock'))
    button.setAttribute('aria-pressed',button.dataset.code === code);
  try { await history(code,current); }
  catch (err) { if (current === generation) el('status').textContent=err.message; }
}
document.querySelectorAll('.stock').forEach(button=>button.onclick=()=>selectCompany(button.dataset.code));
el('company').onchange = ()=>selectCompany(el('company').value);
el('versions').onchange = async ()=>{
  const current = ++generation;
  try {
    await loadRecord(el('company').value,el('versions').value,current);
  } catch(err) { if (current === generation) el('status').textContent=err.message; }
};
el('query').onsubmit = async event=>{
  event.preventDefault();
  const current = ++generation;
  const code = el('company').value;
  const body = {code,cutoff:el('cutoff').value,question:el('question').value};
  const controls = [...el('query').elements,...document.querySelectorAll('.stock'),el('versions')];
  controls.forEach(input=>input.disabled=true);
  el('status').textContent='正在调用单卡模型，检索并核对公告…';
  try {
    const record=await get('/api/ask',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
    await history(code,current,record.dossier.version);
    el('status').textContent='已保存 V'+record.dossier.version;
  } catch(err) { el('status').textContent='查询未完成：'+err.message; }
  finally {
    controls.forEach(input=>input.disabled=false);
    el('versions').disabled=!el('versions').options.length;
  }
};
selectCompany('301308');
