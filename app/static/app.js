const $ = (id) => document.getElementById(id);
const setBusy = (button, busy, label) => { button.disabled = busy; button.dataset.label ||= button.textContent; button.textContent = busy ? label : button.dataset.label; };
async function request(url, options) {
  const response = await fetch(url, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.detail || `Request failed (${response.status})`);
  return data;
}
$('ingestBtn').addEventListener('click', async () => {
  const file = $('file').files[0]; const text = $('text').value.trim();
  if (!file && !text) { $('ingestStatus').textContent = 'Paste some text or choose a file first.'; return; }
  const form = new FormData(); form.append('title', $('title').value.trim() || (file ? file.name : 'Pasted document'));
  if (file) form.append('file', file); else form.append('text', text);
  setBusy($('ingestBtn'), true, 'Indexing…'); $('ingestStatus').textContent = 'Extracting, chunking, embedding and indexing…';
  try { const d = await request('/api/documents', {method:'POST', body:form}); $('ingestStatus').textContent = `Indexed ${d.chunks_indexed} chunks · ${d.tokens_estimated.toLocaleString()} estimated tokens · ${d.ingestion_ms} ms`; }
  catch(e) { $('ingestStatus').textContent = e.message; }
  finally { setBusy($('ingestBtn'), false); }
});
$('askBtn').addEventListener('click', async () => {
  const question = $('question').value.trim(); if (question.length < 3) { $('queryStatus').textContent = 'Enter a question of at least 3 characters.'; return; }
  setBusy($('askBtn'), true, 'Thinking…'); $('queryStatus').textContent = 'Searching and reranking evidence…';
  try {
    const d = await request('/api/query', {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question})});
    $('answer').textContent = d.answer;
    $('metrics').innerHTML = '';
    const m = d.metrics || {}; const metrics = [['Total',`${m.total_ms ?? '—'} ms`],['Retrieved',m.retrieval_count ?? 0],['Reranked',m.reranked_count ?? 0],['Input tokens',m.estimated_input_tokens ?? '—'],['Output tokens',m.estimated_output_tokens ?? '—'],['Est. cost',`$${Number(m.estimated_cost_usd || 0).toFixed(6)}`]];
    metrics.forEach(([k,v]) => {const el=document.createElement('div');el.className='metric';el.textContent=`${k} · ${v}`;$('metrics').appendChild(el);});
    $('sources').innerHTML = '';
    (d.sources || []).forEach(s => {const card=document.createElement('article');card.className='source';const top=document.createElement('div');top.className='source-top';const name=document.createElement('span');name.textContent=`[${s.citation}] ${s.title || 'Untitled'}`;const score=document.createElement('small');score.textContent=`${s.source || ''} · score ${s.rerank_score}`;top.append(name,score);const p=document.createElement('p');p.textContent=s.text;card.append(top,p);$('sources').appendChild(card);});
    $('answerPanel').classList.remove('hidden'); $('queryStatus').textContent = 'Answer generated from reranked context.'; $('answerPanel').scrollIntoView({behavior:'smooth',block:'start'});
  } catch(e) { $('queryStatus').textContent = e.message; }
  finally { setBusy($('askBtn'), false); }
});
