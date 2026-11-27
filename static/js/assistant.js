/* AI Assistant: chat (with RAG sources), student profile and document management */
(function () {
  'use strict';
  const { $, $$, esc, md, api, toast } = window.SW;
  const body = $('#chat-body'), input = $('#chat-input'), sendBtn = $('#send-btn');
  if (!body) return;
  let busy = false;

  const scroll = () => { body.scrollTop = body.scrollHeight; };
  const welcome = () => {
    body.innerHTML = `<div class="msg bot">Hi! I'm the SpendWise AI Assistant. Ask me about budgeting, saving, spending habits or financial planning.
      Fill in the <strong>My numbers</strong> tab for personalised help, and upload PDFs in <strong>Documents</strong> if you want answers grounded in your own material.</div>`;
  };

  function sourcesHtml(sources) {
    if (!sources || !sources.length) return '';
    const cited = sources.filter((s) => s.cited), other = sources.filter((s) => !s.cited);
    const item = (s) => `<div class="src ${s.cited ? 'cited' : ''}"><b>[${s.n}] ${esc(s.doc_name)}</b> · page ${esc(s.page)} · similarity ${s.similarity}<br><span class="muted">${esc(s.snippet)}</span></div>`;
    return `<div class="sources">
      ${cited.length ? `<div><strong>Sources cited in this answer</strong>${cited.map(item).join('')}</div>` : '<div class="muted">The answer did not cite a specific excerpt.</div>'}
      ${other.length ? `<details style="margin-top:.4rem"><summary class="muted">Other retrieved excerpts (${other.length})</summary>${other.map(item).join('')}</details>` : ''}</div>`;
  }

  function addMsg(role, content, sources, extra = '') {
    const d = document.createElement('div');
    d.className = 'msg ' + (role === 'user' ? 'user' : role === 'err' ? 'err' : 'bot');
    d.innerHTML = (role === 'user' || role === 'err') ? `<p>${esc(content)}</p>` : md(content) + sourcesHtml(sources) + extra;
    body.appendChild(d); scroll(); return d;
  }

  function profile() {
    const g = (id) => ($(id)?.value || '').trim();
    return { monthly_income: g('#pf-income'), actual_expenses: g('#pf-actual'), predicted_expenses: g('#pf-predicted'), savings_goal: g('#pf-goal') };
  }

  async function send(text) {
    text = (text || '').trim();
    if (!text || busy) return;
    busy = true; sendBtn.disabled = true; input.value = ''; input.style.height = 'auto';
    addMsg('user', text);
    const typing = document.createElement('div');
    typing.className = 'msg bot'; typing.innerHTML = '<div class="typing"><i></i><i></i><i></i></div>';
    body.appendChild(typing); scroll();
    try {
      const r = await api('/rag-chat', { method: 'POST', json: { message: text, profile: profile(), use_documents: $('#use-docs').checked } });
      typing.remove();
      let note = '';
      if (r.documents_searched && !r.grounded) note = '<p class="muted small">Your documents were searched, but nothing relevant enough was found, so this answer is NOT based on them.</p>';
      addMsg('bot', r.answer, r.sources, note);
    } catch (e) {
      typing.remove(); addMsg('err', e.message);
    } finally { busy = false; sendBtn.disabled = false; input.focus(); }
  }

  sendBtn.addEventListener('click', () => send(input.value));
  input.addEventListener('keydown', (e) => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send(input.value); } });
  input.addEventListener('input', () => { input.style.height = 'auto'; input.style.height = Math.min(input.scrollHeight, 140) + 'px'; });
  $$('[data-suggest]').forEach((b) => b.addEventListener('click', () => send(b.dataset.suggest)));
  $('#clear-btn').addEventListener('click', async () => {
    try { await api('/clear-chat', { method: 'POST', json: {} }); welcome(); toast('Chat cleared'); } catch (e) { toast(e.message, true); }
  });

  /* restore conversation after reload */
  (async () => {
    try {
      const r = await api('/chat-history');
      if (!r.messages.length) return welcome();
      body.innerHTML = '';
      r.messages.forEach((m) => addMsg(m.role === 'user' ? 'user' : 'bot', m.content, m.sources));
    } catch (e) { welcome(); }
  })();

  /* tabs */
  $$('.tabs button').forEach((b) => b.addEventListener('click', () => {
    $$('.tabs button').forEach((x) => x.classList.toggle('on', x === b));
    $$('[data-panel]').forEach((p) => (p.hidden = p.dataset.panel !== b.dataset.tab));
  }));

  /* documents */
  const list = $('#doc-list'), drop = $('#drop'), file = $('#file-input'), status = $('#upload-status');
  function renderDocs(docs) {
    if (!docs.length) { list.innerHTML = '<p class="muted small">No documents yet. Upload a PDF to enable document-grounded answers.</p>'; return; }
    list.innerHTML = docs.map((d) => `<div class="doc"><span class="pill ${d.status === 'ready' ? 'ok' : 'bad'}">${esc(d.status)}</span>
      <div class="meta"><div class="name" title="${esc(d.filename)}">${esc(d.filename)}</div>
      <div class="muted small">${d.pages ?? '?'} pages · ${d.chunks} chunks · ${esc((d.uploaded_at || '').slice(0, 10))}</div></div>
      <button class="btn btn-danger btn-sm" data-del="${esc(d.id)}">Delete</button></div>`).join('');
    $$('[data-del]', list).forEach((b) => b.addEventListener('click', async () => {
      if (!confirm('Delete this document and its stored embeddings?')) return;
      try { const r = await api('/documents/' + b.dataset.del, { method: 'DELETE' }); renderDocs(r.documents); toast('Document deleted'); }
      catch (e) { toast(e.message, true); }
    }));
  }
  async function upload(files) {
    if (!files.length) return;
    const fd = new FormData(); Array.from(files).forEach((f) => fd.append('files', f));
    status.innerHTML = '<div class="alert info"><span class="spinner"></span> Reading, chunking and embedding your PDF(s)… this can take a minute.</div>';
    try {
      const r = await api('/upload-document', { method: 'POST', form: fd });
      status.innerHTML = r.results.map((x) => x.ok
        ? `<div class="alert ok"><strong>${esc(x.filename)}</strong>${x.pages} pages → ${x.chunks} chunks indexed${x.pages_without_text ? ` (${x.pages_without_text} page(s) had no text)` : ''}.</div>`
        : `<div class="alert bad"><strong>${esc(x.filename)}</strong>${esc(x.error)}</div>`).join('');
      renderDocs(r.documents);
    } catch (e) {
      const results = e.data && e.data.results;
      status.innerHTML = results ? results.map((x) => `<div class="alert bad"><strong>${esc(x.filename)}</strong>${esc(x.error)}</div>`).join('')
        : `<div class="alert bad">${esc(e.message)}</div>`;
    } finally { file.value = ''; }
  }
  drop.addEventListener('click', () => file.click());
  drop.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); file.click(); } });
  file.addEventListener('change', () => upload(file.files));
  ['dragenter', 'dragover'].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add('over'); }));
  ['dragleave', 'drop'].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove('over'); }));
  drop.addEventListener('drop', (e) => upload(e.dataTransfer.files));
  api('/documents').then((r) => renderDocs(r.documents)).catch(() => {});
})();
