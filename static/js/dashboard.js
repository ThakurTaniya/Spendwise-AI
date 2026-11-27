/* Dashboard, Spending Analytics and Model Performance charts */
(function () {
  'use strict';
  const { $, $$, esc, money, num, api, toast, palette } = window.SW;
  const page = document.body.dataset.page;
  const charts = {};
  const draw = (id, config) => { charts[id]?.destroy(); const el = document.getElementById(id); if (el) charts[id] = new Chart(el, config); };
  const moneyTip = { callbacks: { label: (c) => ` ${c.dataset.label ? c.dataset.label + ': ' : ''}${money(c.parsed.y ?? c.parsed)}` } };
  const query = (extra = {}) => {
    const p = new URLSearchParams();
    $$('[data-filter]').forEach((s) => { if (s.value) p.set(s.dataset.filter, s.value); });
    Object.entries(extra).forEach(([k, v]) => p.set(k, v));
    return p.toString();
  };
  const showEmpty = (msg) => { $('#content').hidden = true; const e = $('#empty'); e.hidden = false; e.textContent = msg; };
  const showContent = () => { $('#content').hidden = false; $('#empty').hidden = true; };

  /* ---------------- Dashboard ---------------- */
  async function loadDashboard() {
    try {
      const d = await api('/api/dashboard?' + query());
      if (d.empty) return showEmpty('No students match these filters. Try removing one.');
      showContent();
      const s = d.stats;
      const kpis = [
        ['Total students', num(s.total_students), ''], ['Avg monthly income', money(s.avg_monthly_income), 'primary'],
        ['Avg total expenses', money(s.avg_total_expenses), ''], ['Avg expenses excl. tuition', money(s.avg_non_tuition_expenses), ''],
        ['Highest expenses', money(s.highest_expenses), ''], ['Lowest expenses', money(s.lowest_expenses), 'accent']];
      $('#kpis').innerHTML = kpis.map(([l, v, c]) => `<div class="card kpi ${c} fade-in"><span class="label">${l}</span><span class="value">${v}</span></div>`).join('');
      const cats = d.categories;
      draw('c-dist', { type: 'doughnut', data: { labels: cats.map((c) => c.label), datasets: [{ data: cats.map((c) => c.share_pct), backgroundColor: palette, borderWidth: 0 }] },
        options: { cutout: '60%', plugins: { legend: { position: 'right' }, tooltip: { callbacks: { label: (c) => ` ${c.label}: ${c.parsed}% of spending` } } } } });
      draw('c-avg', { type: 'bar', data: { labels: cats.map((c) => c.label), datasets: [{ label: 'Average spend', data: cats.map((c) => c.average), backgroundColor: palette[0], borderRadius: 8 }] },
        options: { indexAxis: 'y', plugins: { legend: { display: false }, tooltip: { callbacks: { label: (c) => ` ${money(c.parsed.x)}` } } }, scales: { x: { ticks: { callback: (v) => num(v) } } } } });
      const iv = d.income_vs_expenses;
      draw('c-scatter', { type: 'scatter', data: { datasets: [{ label: 'Students', data: iv.scatter, backgroundColor: palette[0] + '88', pointRadius: 3 }] },
        options: { plugins: { legend: { display: false }, tooltip: { callbacks: { label: (c) => ` income ${num(c.parsed.x)} → expenses ${num(c.parsed.y)}` } } },
          scales: { x: { title: { display: true, text: 'Monthly income' } }, y: { title: { display: true, text: 'Total expenses' } } } } });
      if (iv.bands.length) {
        draw('c-bands', { type: 'bar', data: { labels: iv.bands.map((b) => b.label), datasets: [
          { label: 'Avg income', data: iv.bands.map((b) => b.avg_income), backgroundColor: palette[1], borderRadius: 6 },
          { label: 'Avg total expenses', data: iv.bands.map((b) => b.avg_expenses), backgroundColor: palette[0], borderRadius: 6 }] },
          options: { plugins: { tooltip: moneyTip }, scales: { x: { title: { display: true, text: 'Monthly income band (5 equal-sized groups)' } } } } });
      }
      $('#corr').textContent = iv.correlation === null ? '' : `Correlation between income and total expenses: ${iv.correlation}`;
      $('#insights').innerHTML = d.insights.map((t) => `<li>${esc(t)}</li>`).join('');
      $('#note').textContent = d.note;
      $('#summary-out').innerHTML = '';
    } catch (e) { showEmpty(e.message); }
  }

  $('#summary-btn')?.addEventListener('click', async (ev) => {
    const btn = ev.currentTarget; btn.disabled = true; btn.innerHTML = '<span class="spinner"></span> Writing…';
    const body = {}; $$('[data-filter]').forEach((s) => { if (s.value) body[s.dataset.filter] = s.value; });
    try {
      const r = await api('/api/summary', { method: 'POST', json: body });
      $('#summary-out').innerHTML = `<div class="alert info fade-in">${window.SW.md(r.summary)}</div>`;
    } catch (e) { $('#summary-out').innerHTML = `<div class="alert bad">${esc(e.message)}</div>`; }
    finally { btn.disabled = false; btn.textContent = 'Generate AI summary'; }
  });

  /* ---------------- Analytics ---------------- */
  async function loadAnalytics() {
    try {
      const group = $('#group-by').value;
      const d = await api('/api/analytics?' + query({ group_by: group }));
      if (d.empty) return showEmpty('No students match these filters. Try removing one.');
      showContent();
      const keys = d.category_stats.map((c) => c.key);
      draw('a-stack', { type: 'bar', data: { labels: d.groups.map((g) => `${g.group} (n=${g.n})`),
        datasets: keys.map((k, i) => ({ label: d.labels[k], data: d.groups.map((g) => g.categories[k]), backgroundColor: palette[i % palette.length], borderRadius: 2 })) },
        options: { plugins: { tooltip: moneyTip, legend: { position: 'bottom' } }, scales: { x: { stacked: true, title: { display: true, text: d.group_label } }, y: { stacked: true, ticks: { callback: (v) => num(v) } } } } });
      draw('a-total', { type: 'bar', data: { labels: d.groups.map((g) => g.group),
        datasets: [{ label: 'Avg total expenses', data: d.groups.map((g) => g.avg_total), backgroundColor: palette[0], borderRadius: 8 },
                   { label: 'Avg monthly income', data: d.groups.map((g) => g.avg_income), backgroundColor: palette[1], borderRadius: 8 }] },
        options: { plugins: { tooltip: moneyTip }, scales: { y: { beginAtZero: true, ticks: { callback: (v) => num(v) } } } } });
      const sorted = [...d.category_stats].sort((a, b) => b.mean - a.mean);
      draw('a-rank', { type: 'bar', data: { labels: sorted.map((c) => c.label), datasets: [{ label: 'Mean spend', data: sorted.map((c) => c.mean), backgroundColor: sorted.map((_, i) => palette[i % palette.length]), borderRadius: 8 }] },
        options: { indexAxis: 'y', plugins: { legend: { display: false } }, scales: { x: { type: 'logarithmic', title: { display: true, text: 'Mean spend (log scale so small categories stay visible)' } } } } });
      const list = (arr) => arr.map((c) => `<li><strong>${esc(c.label)}</strong> — mean ${money(c.mean)}</li>`).join('');
      $('#highest').innerHTML = list(d.highest); $('#lowest').innerHTML = list(d.lowest);
      $('#stats-body').innerHTML = d.category_stats.map((c) => `<tr><td>${esc(c.label)}</td><td class="num">${money(c.mean)}</td><td class="num">${money(c.median)}</td>
        <td class="num">${money(c.min)}</td><td class="num">${money(c.max)}</td><td class="num">${money(c.std)}</td></tr>`).join('');
      $('#insights').innerHTML = d.insights.map((t) => `<li>${esc(t)}</li>`).join('');
      $('#note').textContent = d.note;
      const iv = d.income_vs_expenses;
      draw('a-bands', { type: 'line', data: { labels: iv.bands.map((b) => b.label), datasets: [
        { label: 'Avg income', data: iv.bands.map((b) => b.avg_income), borderColor: palette[1], backgroundColor: palette[1] + '33', fill: true, tension: .3 },
        { label: 'Avg total expenses', data: iv.bands.map((b) => b.avg_expenses), borderColor: palette[0], backgroundColor: palette[0] + '33', fill: true, tension: .3 }] },
        options: { plugins: { tooltip: moneyTip }, scales: { x: { title: { display: true, text: 'Income band' } }, y: { ticks: { callback: (v) => num(v) } } } } });
    } catch (e) { showEmpty(e.message); }
  }

  /* ---------------- Model performance ---------------- */
  function loadPerformance() {
    const perf = window.__PERF; if (!perf) return;
    const names = perf.metrics.map((m) => m.model);
    draw('p-r2', { type: 'bar', data: { labels: names, datasets: [{ label: 'R² (test)', data: perf.metrics.map((m) => m.R2), backgroundColor: perf.metrics.map((m) => m.model === perf.best_model ? palette[1] : palette[0]), borderRadius: 8 }] },
      options: { plugins: { legend: { display: false } }, scales: { y: { suggestedMax: 0.1, title: { display: true, text: 'Higher is better; 0 = same as guessing the average' } } } } });
    draw('p-err', { type: 'bar', data: { labels: names, datasets: [
      { label: 'MAE', data: perf.metrics.map((m) => m.MAE), backgroundColor: palette[0], borderRadius: 6 },
      { label: 'RMSE', data: perf.metrics.map((m) => m.RMSE), backgroundColor: palette[2], borderRadius: 6 }] }, options: { scales: { y: { beginAtZero: true } } } });
    const sel = $('#imp-model');
    const showImp = () => {
      const rows = perf.importance[sel.value].slice(0, 10);
      draw('p-imp', { type: 'bar', data: { labels: rows.map((r) => r.feature), datasets: [{ label: 'Permutation importance', data: rows.map((r) => r.importance), backgroundColor: palette[4], borderRadius: 6 }] },
        options: { indexAxis: 'y', plugins: { legend: { display: false } } } });
    };
    sel?.addEventListener('change', showImp); showImp();
  }

  $$('[data-filter],#group-by').forEach((s) => s.addEventListener('change', () => (page === 'analytics' ? loadAnalytics() : loadDashboard())));
  $('#reset-filters')?.addEventListener('click', () => { $$('[data-filter]').forEach((s) => (s.value = '')); (page === 'analytics' ? loadAnalytics() : loadDashboard()); });
  document.addEventListener('sw:themechange', () => { if (page === 'dashboard') loadDashboard(); else if (page === 'analytics') loadAnalytics(); else if (page === 'performance') loadPerformance(); });

  if (page === 'dashboard') loadDashboard();
  else if (page === 'analytics') loadAnalytics();
  else if (page === 'performance') loadPerformance();
})();
