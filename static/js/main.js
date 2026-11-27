/* SpendWise AI - shared helpers, theme/sidebar, prediction form and budget form */
(function () {
  'use strict';
  const CUR = document.body.dataset.currency || '₹';
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));

  const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const money = (n, d = 0) => (n === null || n === undefined || isNaN(n)) ? 'n/a'
    : (n < 0 ? '-' : '') + CUR + Math.abs(Number(n)).toLocaleString('en-IN', { minimumFractionDigits: d, maximumFractionDigits: d });
  const num = (n, d = 0) => Number(n).toLocaleString('en-IN', { maximumFractionDigits: d });

  /* minimal, XSS-safe markdown: everything is escaped first, then a few patterns are re-introduced */
  function md(text) {
    const lines = esc(text).split(/\r?\n/);
    let html = '', list = null;
    const inline = (t) => t.replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>').replace(/(^|[\s(])\*(?!\s)(.+?)\*(?=[\s).,;:!?]|$)/g, '$1<em>$2</em>')
      .replace(/`([^`]+)`/g, '<code>$1</code>').replace(/\[(\d{1,2})\]/g, '<sup class="cite">[$1]</sup>');
    const close = () => { if (list) { html += `</${list}>`; list = null; } };
    for (const raw of lines) {
      const line = raw.trim();
      let m;
      if ((m = line.match(/^[-*•]\s+(.*)/))) { if (list !== 'ul') { close(); html += '<ul>'; list = 'ul'; } html += `<li>${inline(m[1])}</li>`; }
      else if ((m = line.match(/^\d+[.)]\s+(.*)/))) { if (list !== 'ol') { close(); html += '<ol>'; list = 'ol'; } html += `<li>${inline(m[1])}</li>`; }
      else if (!line) { close(); }
      else if ((m = line.match(/^#{1,4}\s+(.*)/))) { close(); html += `<p><strong>${inline(m[1])}</strong></p>`; }
      else { close(); html += `<p>${inline(line)}</p>`; }
    }
    close();
    return html;
  }

  async function api(url, { method = 'GET', json, form } = {}) {
    const opts = { method, headers: { Accept: 'application/json' } };
    if (json !== undefined) { opts.headers['Content-Type'] = 'application/json'; opts.body = JSON.stringify(json); }
    if (form) opts.body = form;
    let res;
    try { res = await fetch(url, opts); }
    catch (e) { throw new Error('Cannot reach the server. Is the Flask app still running?'); }
    let data = null;
    try { data = await res.json(); } catch (e) { /* not JSON */ }
    if (!res.ok) {
      const err = new Error((data && data.error) || `Request failed (${res.status})`);
      err.details = (data && data.details) || {}; err.status = res.status; err.data = data;
      throw err;
    }
    return data;
  }

  function toast(msg, bad = false) {
    const t = document.createElement('div');
    t.className = 'toast' + (bad ? ' bad' : '');
    t.textContent = msg;
    $('#toasts').appendChild(t);
    setTimeout(() => t.remove(), 4500);
  }

  const palette = ['#5b5bf0', '#10b981', '#f59e0b', '#ef4444', '#06b6d4', '#a855f7', '#ec4899', '#84cc16', '#f97316', '#64748b'];

  function chartDefaults() {
    if (!window.Chart) return;
    const cs = getComputedStyle(document.documentElement);
    Chart.defaults.color = cs.getPropertyValue('--muted').trim() || '#64748b';
    Chart.defaults.borderColor = cs.getPropertyValue('--border').trim() || '#e3e8f2';
    Chart.defaults.font.family = cs.getPropertyValue('--font').trim() || 'system-ui';
    Chart.defaults.plugins.legend.labels.usePointStyle = true;
    Chart.defaults.maintainAspectRatio = false;
  }
  chartDefaults();

  /* ---- theme + sidebar ---- */
  $('#theme-btn')?.addEventListener('click', () => {
    const next = document.documentElement.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
    document.documentElement.setAttribute('data-theme', next);
    try { localStorage.setItem('sw-theme', next); } catch (e) { /* storage blocked */ }
    chartDefaults();
    document.dispatchEvent(new CustomEvent('sw:themechange'));
  });
  const sidebar = $('#sidebar'), scrim = $('#scrim');
  const toggleMenu = (open) => { sidebar.classList.toggle('open', open); scrim.classList.toggle('open', open); };
  $('#menu-btn')?.addEventListener('click', () => toggleMenu(!sidebar.classList.contains('open')));
  scrim?.addEventListener('click', () => toggleMenu(false));

  window.SW = { $, $$, esc, md, money, num, api, toast, palette, chartDefaults };

  /* ---- Prediction form ---- */
  const pForm = $('#predict-form');
  if (pForm) {
    const out = $('#predict-result');
    pForm.addEventListener('submit', async (e) => {
      e.preventDefault();
      $$('.field', pForm).forEach((f) => { f.classList.remove('invalid'); const er = $('.err', f); if (er) er.textContent = ''; });
      const payload = Object.fromEntries(new FormData(pForm).entries());
      const btn = $('button[type=submit]', pForm);
      btn.disabled = true; btn.innerHTML = '<span class="spinner"></span> Predicting…';
      try {
        const r = await api('/predict', { method: 'POST', json: payload });
        const best = r.all_models.find((m) => m.is_best);
        out.innerHTML = `
          <div class="fade-in">
            <div class="muted small">Estimated total expenses</div>
            <div class="result-amount">${money(r.prediction)}</div>
            <p><span class="pill">Model: ${esc(r.model)}</span> <span class="pill ${r.reliability === 'low' ? 'bad' : r.reliability === 'moderate' ? 'warn' : 'ok'}">Reliability: ${esc(r.reliability)}</span></p>
            ${r.explanation.map((t) => `<p>${esc(t)}</p>`).join('')}
            ${r.warnings.map((w) => `<div class="alert warn">${esc(w)}</div>`).join('')}
            <h3 class="mt">All four models for this profile</h3>
            <div class="table-wrap"><table><thead><tr><th>Model</th><th class="num">Prediction</th><th class="num">R² (test)</th></tr></thead><tbody>
              ${r.all_models.map((m) => `<tr class="${m.is_best ? 'best' : ''}"><td>${esc(m.model)}${m.is_best ? ' ✓ selected' : ''}</td><td class="num">${money(m.prediction)}</td>
                <td class="num">${perfR2()[m.model] !== undefined ? perfR2()[m.model].toFixed(3) : '–'}</td></tr>`).join('')}
            </tbody></table></div>
            <p class="small muted mt">Dataset average: ${money(r.dataset_mean)} · typical error (MAE): ${money(r.metrics.MAE)}.
              Predictions are in the dataset's units, shown with ${esc(CUR)}. <a href="/budget">Use it in the budget generator →</a></p>
          </div>`;
      } catch (err) {
        Object.entries(err.details || {}).forEach(([k, v]) => {
          const f = pForm.querySelector(`[name="${k}"]`)?.closest('.field');
          if (f) { f.classList.add('invalid'); const er = $('.err', f); if (er) er.textContent = v; }
        });
        out.innerHTML = `<div class="alert bad"><strong>Could not predict</strong>${esc(err.message)}</div>`;
      } finally { btn.disabled = false; btn.textContent = 'Predict expenses'; }
    });
  }
  function perfR2() { return window.__PERF_R2 || {}; }

  /* ---- Budget form ---- */
  const bForm = $('#budget-form');
  if (bForm) {
    const out = $('#budget-result');
    let lastPayload = null, lastNarrative = '', chart = null;
    const collect = () => ({
      monthly_income: bForm.monthly_income.value, savings_target: bForm.savings_target.value,
      expected_expenses: bForm.expected_expenses.value, include_tuition: bForm.include_tuition.checked,
      prioritize: $$('input[name=prioritize]:checked', bForm).map((c) => c.value),
      reduce: $$('input[name=reduce]:checked', bForm).map((c) => c.value),
    });
    $('#use-predicted')?.addEventListener('click', (e) => { bForm.expected_expenses.value = e.currentTarget.dataset.amount; });

    bForm.addEventListener('submit', async (e) => {
      e.preventDefault();
      $$('.field', bForm).forEach((f) => { f.classList.remove('invalid'); const er = $('.err', f); if (er) er.textContent = ''; });
      lastPayload = collect();
      const btn = $('button[type=submit]', bForm);
      btn.disabled = true; btn.innerHTML = '<span class="spinner"></span> Building budget…';
      out.innerHTML = '';
      try {
        const r = await api('/budget/generate', { method: 'POST', json: { ...lastPayload, explain: true } });
        lastNarrative = r.narrative || '';
        render(r);
      } catch (err) {
        Object.entries(err.details || {}).forEach(([k, v]) => {
          const f = bForm.querySelector(`[name="${k}"]`)?.closest('.field');
          if (f) { f.classList.add('invalid'); const er = $('.err', f); if (er) er.textContent = v; }
        });
        out.innerHTML = `<div class="alert bad"><strong>Could not build the budget</strong>${esc(err.message)}</div>`;
      } finally { btn.disabled = false; btn.textContent = 'Generate budget'; }
    });

    function render(r) {
      const p = r.plan;
      const status = { within_budget: ['ok', 'Within budget', 'Your expected expenses fit inside what is left after saving.'],
        needs_reduction: ['warn', 'Reduction needed', `You need to trim about ${money(p.gap)} from expected expenses to hit your savings target.`],
        target_not_feasible: ['bad', 'Target not fully achievable', `Even after sensible cuts you are short by ${money(p.shortfall)}.`] }[p.status];
      out.innerHTML = `<div class="fade-in">
        <div class="alert ${status[0]}"><strong>${status[1]}</strong>${esc(status[2])}</div>
        <div class="grid g4">
          <div class="card kpi"><span class="label">Income</span><span class="value">${money(p.inputs.monthly_income)}</span></div>
          <div class="card kpi accent"><span class="label">Savings target</span><span class="value">${money(p.monthly_savings_target)}</span><span class="sub">${p.savings_rate_pct}% of income</span></div>
          <div class="card kpi"><span class="label">Spendable</span><span class="value">${money(p.spendable)}</span></div>
          <div class="card kpi primary"><span class="label">Achievable savings</span><span class="value">${money(p.achievable_savings)}</span></div>
        </div>
        <div class="grid g-main mt">
          <div class="card"><h3>Suggested category budget</h3><div class="table-wrap"><table><thead><tr><th>Category</th><th>Type</th><th class="num">Est. current</th><th class="num">Suggested</th><th class="num">Change</th></tr></thead><tbody>
            ${p.rows.map((x) => `<tr><td>${esc(x.label)}</td><td>${esc(x.group)}</td><td class="num">${money(x.estimated_current)}</td><td class="num"><strong>${money(x.suggested_budget)}</strong></td>
              <td class="num" style="color:${x.change < 0 ? 'var(--danger)' : 'var(--muted)'}">${x.change === 0 ? '–' : money(x.change)}</td></tr>`).join('')}
            <tr><td colspan="2"><strong>Total</strong></td><td class="num"><strong>${money(p.expected_total)}</strong></td><td class="num"><strong>${money(p.total_budget)}</strong></td><td></td></tr>
          </tbody></table></div></div>
          <div class="card"><h3>Budget split</h3><div class="chart-box"><canvas id="budget-chart"></canvas></div></div>
        </div>
        <div class="grid g2 mt">
          <div class="card"><h3>Recommendations</h3><ul class="insights">${p.recommendations.map((t) => `<li>${esc(t)}</li>`).join('')}</ul></div>
          <div class="card"><h3>AI explanation</h3>
            ${r.narrative ? `<div>${md(r.narrative)}</div>` : `<div class="alert warn"><strong>AI explanation unavailable</strong>${esc(r.narrative_error || 'Gemini did not return text.')}<br>The numbers above are still correct — they are calculated by the app, not by the AI.</div>`}
          </div>
        </div>
        <div class="card mt"><h3>How these numbers were made</h3><ul class="insights">${p.notes.map((t) => `<li>${esc(t)}</li>`).join('')}</ul>
          <div class="mt" style="display:flex;gap:.6rem;flex-wrap:wrap"><button class="btn btn-ghost" data-export="html">Download report (HTML / print to PDF)</button><button class="btn btn-ghost" data-export="csv">Download CSV</button></div></div>
      </div>`;
      if (chart) chart.destroy();
      chart = new Chart($('#budget-chart'), { type: 'doughnut',
        data: { labels: p.rows.map((x) => x.label), datasets: [{ data: p.rows.map((x) => x.suggested_budget), backgroundColor: palette, borderWidth: 0 }] },
        options: { cutout: '62%', plugins: { legend: { position: 'bottom' }, tooltip: { callbacks: { label: (c) => ` ${c.label}: ${money(c.parsed)}` } } } } });
      $$('[data-export]', out).forEach((b) => b.addEventListener('click', () => doExport(b.dataset.export)));
    }

    async function doExport(fmt) {
      try {
        const res = await fetch('/budget/export', { method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ ...lastPayload, narrative: lastNarrative, format: fmt }) });
        if (!res.ok) throw new Error((await res.json()).error || 'Export failed');
        const blob = await res.blob();
        const a = document.createElement('a');
        a.href = URL.createObjectURL(blob); a.download = fmt === 'csv' ? 'spendwise_budget.csv' : 'spendwise_budget_report.html';
        document.body.appendChild(a); a.click(); a.remove(); URL.revokeObjectURL(a.href);
      } catch (err) { toast(err.message, true); }
    }
  }
})();
