// Admin page: sessions, traces (LangSmith-style waterfall), documents & agents.
// Every value from the server is inserted with textContent, never innerHTML.
const API = window.location.origin + '/api';
let tab = 'sessions';
let agents = [];

// ---------- helpers ----------
const $ = (id) => document.getElementById(id);
function el(tag, attrs = {}, ...children) {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
        if (k === 'class') node.className = v;
        else if (k.startsWith('on')) node.addEventListener(k.slice(2), v);
        else node.setAttribute(k, v);
    }
    for (const c of children.flat()) {
        if (c == null || c === false) continue;
        node.appendChild(typeof c === 'string' || typeof c === 'number' ? document.createTextNode(String(c)) : c);
    }
    return node;
}
// replaceChildren() would print "null" for skipped parts: drop them first.
const fill = (node, ...children) => node.replaceChildren(...children.flat().filter(c => c != null && c !== false));
const key = () => sessionStorage.getItem('adminKey') || '';   // this tab only, gone when closed
const when = (ts) => ts ? new Date(ts * 1000).toLocaleString() : '';
const ms = (v) => v == null ? '' : v >= 1000 ? `${(v / 1000).toFixed(2)} s` : `${Math.round(v)} ms`;
const json = (v) => JSON.stringify(v, null, 2);

// Keep the selected session/trace highlighted in the left list, also after a refresh.
function markActive() {
    const id = (location.hash.slice(1).split('=')[1] || '');
    document.querySelectorAll('#list li[data-id]').forEach(li => li.classList.toggle('active', li.dataset.id === id));
}

async function api(path, options = {}) {
    const res = await fetch(API + path, { ...options, headers: { 'X-Admin-Key': key(), ...(options.headers || {}) } });
    if (!res.ok) {
        let detail = res.statusText;
        try { detail = (await res.json()).detail || detail; } catch (e) { /* not json */ }
        throw new Error(`${res.status}: ${detail}`);
    }
    return res;
}
function showError(err) {
    $('error').hidden = !err;
    $('error').textContent = err ? `⚠️ ${err.message || err}` : '';
}

// ---------- stats ----------
async function loadStats() {
    const s = await (await api('/admin/stats')).json();
    const cards = [['sessions', s.sessions], ['answers traced', s.traces], ['errors', s.errors],
                   ['avg latency', ms(s.avg_ms)], ['👍', s.thumbs_up], ['👎', s.thumbs_down],
                   ['documents', s.documents], ['agents', s.agents.length]];
    $('stats').replaceChildren(...cards.map(([label, v]) => el('div', { class: 'stat' }, el('b', {}, v ?? 0), el('span', {}, label))));
}

// ---------- lists ----------
async function loadList() {
    const list = $('list');
    list.replaceChildren();
    $('search').hidden = tab !== 'sessions';
    $('errorsOnlyWrap').hidden = tab !== 'traces';
    if (tab === 'sessions') {
        const q = encodeURIComponent($('search').value.trim());
        const sessions = await (await api(`/admin/sessions?limit=200&search=${q}`)).json();
        if (!sessions.length) list.appendChild(el('li', {}, 'No sessions yet.'));
        sessions.forEach(s => list.appendChild(el('li', { 'data-id': s.id, onclick: () => { location.hash = `session=${s.id}`; } },
            el('div', { class: 'title' }, s.title || '(untitled)'),
            el('div', { class: 'sub' }, el('span', {}, when(s.updated_at)), el('span', {}, `${s.messages} msgs`),
               s.agent ? el('span', { class: 'pill agent' }, s.agent) : null))));
    } else if (tab === 'traces') {
        const status = $('errorsOnly').checked ? '&status=error' : '';
        const traces = await (await api(`/admin/traces?limit=200${status}`)).json();
        if (!traces.length) list.appendChild(el('li', {}, 'No traces.'));
        traces.forEach(t => list.appendChild(el('li', { 'data-id': t.id, onclick: () => { location.hash = `trace=${t.id}`; } },
            el('div', { class: 'title' }, t.input?.query || t.name),
            el('div', { class: 'sub' },
               el('span', { class: `pill ${t.status}` }, t.status), el('span', {}, ms(t.duration_ms)),
               t.output?.agent ? el('span', { class: 'pill agent' }, t.output.agent) : null,
               t.rating ? el('span', {}, t.rating > 0 ? '👍' : '👎') : null,
               el('span', {}, when(t.started_at))))));
    } else if (tab === 'eval') {
        list.appendChild(el('li', {}, 'Run the RAGAS evaluation on the right.'));
        await showEval();
    } else {
        list.appendChild(el('li', {}, 'Documents are listed on the right.'));
        await showDocuments();
    }
    markActive();
}

// ---------- session detail ----------
async function showSession(id) {
    const s = await (await api(`/admin/sessions/${encodeURIComponent(id)}`)).json();
    const detail = $('detail');
    fill(detail, 
        el('h2', {}, s.title || '(untitled)'),
        el('dl', { class: 'kv' },
            el('dt', {}, 'Session'), el('dd', {}, s.id),
            el('dt', {}, 'Created'), el('dd', {}, when(s.created_at)),
            el('dt', {}, 'Last activity'), el('dd', {}, when(s.updated_at)),
            el('dt', {}, 'Agent'), el('dd', {}, s.agent || '-')),
        el('div', { class: 'toolbar' },
            el('button', { onclick: () => exportSession(s.id) }, '⬇ Export JSON'),
            el('button', { class: 'danger', onclick: () => deleteSession(s.id) }, '🗑 Delete session')),
        ...s.messages.map(m => el('div', { class: `msg ${m.role}` }, m.content,
            el('div', { class: 'meta' }, when(m.created_at),
                m.trace_id ? el('span', {}, ' · ', el('button', { onclick: () => { location.hash = `trace=${m.trace_id}`; } }, 'open trace')) : null))));
}

async function exportSession(id) {
    const blob = await (await api(`/admin/sessions/${encodeURIComponent(id)}/export`)).blob();
    const a = el('a', { href: URL.createObjectURL(blob), download: `session-${id}.json` });
    a.click();
    URL.revokeObjectURL(a.href);
}

async function deleteSession(id) {
    if (!confirm('Delete this session, its messages and traces? This cannot be undone.')) return;
    await api(`/admin/sessions/${encodeURIComponent(id)}`, { method: 'DELETE' });
    location.hash = '';
    fill($('detail'), el('p', { class: 'hint' }, 'Session deleted.'));
    refresh();
}

// ---------- trace detail (waterfall) ----------
// Colour families: routing, retrieval, generation, cache and setup read differently
// at a glance, so a slow step is easy to find.
const SPAN_KIND = {
    route: 'route',
    retrieve: 'retrieval', vector_search: 'retrieval', keyword_search: 'retrieval',
    rrf_merge: 'retrieval', rerank: 'retrieval',
    build_prompt: 'llm', llm: 'llm', library_answer: 'llm', overview_answer: 'llm',
    rewrite_query: 'llm', web_search: 'retrieval',
    cache_lookup: 'cache', cache_save: 'cache',
};
const KIND_LABEL = { route: 'Routing', retrieval: 'Retrieval', llm: 'Generation', cache: 'Cache', setup: 'Setup' };
const spanKind = (name) => SPAN_KIND[name] || 'setup';

async function showTrace(id) {
    const t = await (await api(`/admin/traces/${encodeURIComponent(id)}`)).json();
    const total = Math.max(t.duration_ms, 1);
    const depth = {};
    t.spans.forEach(s => { depth[s.id] = s.parent_id == null ? 0 : (depth[s.parent_id] ?? 0) + 1; });

    const slowest = t.spans.reduce((a, s) => (s.duration_ms > a.duration_ms ? s : a), t.spans[0] || { duration_ms: 0 });
    const failed = t.spans.filter(s => s.status === 'error').length;
    const kinds = [...new Set(t.spans.map(s => spanKind(s.name)))];
    const legend = el('div', { class: 'wf-legend' },
        ...kinds.map(k => el('span', { class: `wf-key kind-${k}` }, el('i'), KIND_LABEL[k])));

    const scale = el('div', { class: 'wf-scale' },
        el('span', { style: 'left:0' }, '0'),
        el('span', { style: 'left:25%' }, '25%'),
        el('span', { style: 'left:50%' }, '50%'),
        el('span', { style: 'left:75%' }, '75%'),
        el('span', { class: 'end', style: 'right:0' }, ms(total)));
    const waterfall = el('div', { class: 'waterfall' },
        el('div', { class: 'wf-head' },
            el('span', { class: 'wf-title' }, '⏱ Timeline'),
            el('span', { class: 'wf-meta' },
                `${t.spans.length} steps · total ${ms(t.duration_ms)}` +
                (slowest.name ? ` · slowest ${slowest.name} (${ms(slowest.duration_ms)})` : '') +
                (failed ? ` · ${failed} failed` : '')),
            legend),
        el('div', { class: 'wf-axis' },
            el('span', {}), el('span', { class: 'wf-axis-name' }, 'Step'), scale, el('span', {})));

    let open = null;
    t.spans.forEach(s => {
        const offset = Math.max(0, (s.started_at - t.started_at) * 1000);
        const bar = el('div', { class: 'bar' });
        bar.style.left = `${Math.min(99, (offset / total) * 100)}%`;
        bar.style.width = `${Math.max(0.4, (s.duration_ms / total) * 100)}%`;
        const kind = spanKind(s.name);
        const name = el('div', { class: 'name' }, el('i', { class: 'dot' }), `${depth[s.id] ? '└ ' : ''}${s.name}`,
            s === slowest ? el('span', { class: 'wf-slow' }, 'slowest') : null);
        name.style.paddingLeft = `${depth[s.id] * 16}px`;
        const row = el('div', { class: `span-row kind-${kind}${s.status === 'error' ? ' err' : ''}`,
                                title: `${s.name} · ${ms(s.duration_ms)}` },
            el('span', { class: 'chev' }, '▸'), name, el('div', { class: 'track' }, bar),
            el('div', { class: 'ms' }, ms(s.duration_ms)));
        const panel = el('div', { class: 'span-detail' },
            s.error ? el('div', { class: 'error' }, s.error) : null,
            el('h4', {}, 'Input'), el('pre', {}, json(s.input)),
            el('h4', {}, 'Output'), el('pre', {}, json(s.output)));
        panel.hidden = true;
        row.addEventListener('click', () => {
            if (open && open !== panel) { open.hidden = true; open.previousSibling.classList.remove('active'); }
            panel.hidden = !panel.hidden;
            row.classList.toggle('active', !panel.hidden);
            if (!panel.hidden && panel.animate) {
                panel.animate([{ opacity: 0, transform: 'translateY(-4px)' }, { opacity: 1, transform: 'none' }],
                              { duration: 150, easing: 'ease-out' });
            }
            open = panel.hidden ? null : panel;
        });
        waterfall.append(row, panel);
    });

    const out = t.output || {};
    fill($('detail'), 
        el('h2', {}, t.input?.query || t.name),
        el('div', { class: 'toolbar' },
            el('span', { class: `pill ${t.status}` }, t.status),
            el('span', { class: 'pill' }, ms(t.duration_ms)),
            out.agent ? el('span', { class: 'pill agent' }, `agent: ${out.agent}`) : null,
            out.mode ? el('span', { class: 'pill' }, `mode: ${out.mode}`) : null,
            out.cached ? el('span', { class: 'pill' }, '⚡ cached') : null,
            t.meta?.llm_provider ? el('span', { class: 'pill' }, `llm: ${t.meta.llm_provider}`) : null,
            t.session_id ? el('button', { onclick: () => { location.hash = `session=${t.session_id}`; } }, '↩ session') : null),
        t.error ? el('div', { class: 'error' }, t.error) : null,
        out.answer ? el('div', {}, el('h3', {}, 'Answer'), el('pre', {}, out.answer)) : null,
        (out.sources || []).length ? el('div', {}, el('h3', {}, 'Sources'),
            el('ol', {}, ...out.sources.map(s => el('li', {},
                `${s.file || s.doc_id}${s.page_start != null ? `, p. ${s.page_start}${s.page_end && s.page_end !== s.page_start ? '-' + s.page_end : ''}` : ''}` +
                `${s.section ? ' - ' + s.section : ''}${s.score != null ? ` (relevance ${s.score})` : ''}` +
                `${s.url ? ` — ${s.url}` : ''}`)))) : null,
        (t.feedback || []).length ? el('div', {}, el('h3', {}, 'Feedback'),
            ...t.feedback.map(f => el('div', {}, `${f.rating > 0 ? '👍' : '👎'} ${f.comment || ''} · ${when(f.created_at)}`))) : null,
        el('h3', {}, `Steps (${t.spans.length}) - click a step for its input and output`),
        waterfall,
        el('h3', {}, 'Request'), el('pre', {}, json({ input: t.input, meta: t.meta })));
}

// ---------- documents & agents ----------
async function showDocuments() {
    agents = await (await fetch(`${API}/agents`)).json();
    const docs = await (await api('/admin/documents')).json();
    const rows = docs.map(d => {
        const select = el('select', {},
            el('option', { value: '' }, '(by filename rules)'),
            ...agents.filter(a => a.id !== 'general').map(a => el('option', { value: a.id }, a.name)));
        select.value = d.assigned ? d.agent : '';
        select.addEventListener('change', async () => {
            try {
                await api(`/admin/documents/${encodeURIComponent(d.document_id)}/agent`, {
                    method: 'PUT', headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ agent: select.value || null })
                });
                showDocuments();
            } catch (err) { showError(err); }
        });
        return el('tr', {}, el('td', {}, d.filename), el('td', {}, d.total_chunks ?? ''),
                  el('td', {}, el('span', { class: 'pill agent' }, d.agent)), el('td', {}, select));
    });
    fill($('detail'), 
        el('h2', {}, 'Documents & Agents'),
        el('p', { class: 'hint' }, 'Each specialist agent searches only its own documents. Documents are assigned by filename rules in agents.json, or here by hand.'),
        el('ul', {}, ...agents.map(a => el('li', {}, el('b', {}, a.name), ` (${a.id}, ${a.documents} docs): ${a.description}`))),
        el('table', { class: 'docs' }, el('tr', {}, el('th', {}, 'File'), el('th', {}, 'Chunks'), el('th', {}, 'Agent'), el('th', {}, 'Assign')), ...rows));
}

// ---------- evaluation (RAGAS) ----------
const EVAL_METRICS = ['faithfulness', 'answer_relevancy', 'context_precision', 'context_recall', 'factual_correctness'];
let evalTimer = null;

function stopEvalPolling() {
    if (evalTimer) { clearTimeout(evalTimer); evalTimer = null; }
}

async function evalModels() {
    try {
        const data = await (await api('/admin/eval/models')).json();
        if (Array.isArray(data.models) && data.models.length) return data;
    } catch (e) { /* fall back to the static list below */ }
    return { models: ['gemini-flash-lite-latest', 'gemini-flash-latest', 'gemini-pro-latest'],
             default: 'gemini-flash-lite-latest' };
}

async function showEval() {
    stopEvalPolling();
    const backendInput = el('input', { type: 'text', class: 'eval-input', value: `${window.location.origin}/api` });
    const { models, default: defaultModel } = await evalModels();
    const modelInput = el('select', { class: 'eval-input' },
        ...models.map(m => el('option', { value: m }, m)));
    modelInput.value = models.includes(sessionStorage.getItem('evalModel'))
        ? sessionStorage.getItem('evalModel') : (defaultModel || models[0]);
    modelInput.addEventListener('change', () => sessionStorage.setItem('evalModel', modelInput.value));
    const boxes = EVAL_METRICS.map(name => {
        const box = el('input', { type: 'checkbox', value: name });
        box.checked = true;
        return el('label', { class: 'eval-metric' }, box, ` ${name}`);
    });
    const runBtn = el('button', { id: 'evalRun', onclick: () => runEval(backendInput, modelInput, boxes) }, '▶ Run evaluation');
    const stopBtn = el('button', { id: 'evalStop', onclick: stopEval, disabled: '' }, '■ Stop');

    fill($('detail'),
        el('h2', {}, 'RAGAS evaluation'),
        el('p', { class: 'hint' }, 'Sends every question in scripts/eval_dataset.jsonl to the chat endpoint with the cache disabled, then scores the answers with a Gemini judge. Context metrics are skipped per sample when no sources were retrieved. Results are also saved to eval_results.json on the server.'),
        el('div', { class: 'eval-controls' },
            el('label', {}, 'Chat backend ', backendInput),
            el('label', {}, 'Judge model ', modelInput)),
        el('div', { class: 'eval-controls' }, ...boxes),
        el('div', { class: 'eval-controls' }, runBtn, stopBtn),
        el('div', { id: 'evalStatus', class: 'toolbar' }),
        el('div', { id: 'evalError', hidden: '' }),
        el('div', { id: 'evalResults' }),
        el('h3', {}, 'Live log'),
        el('pre', { id: 'evalLog', class: 'eval-log' }, ''));

    await loadEvalStatus();
}

async function runEval(backendInput, modelInput, boxes) {
    const metrics = boxes.map(label => label.querySelector('input')).filter(b => b.checked).map(b => b.value);
    if (!metrics.length) { showError(new Error('Pick at least one metric.')); return; }
    try {
        await api('/admin/eval/run', {
            method: 'POST', headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ backend: backendInput.value.trim(), model: modelInput.value.trim(), metrics })
        });
        sessionStorage.setItem('evalModel', modelInput.value);
        showError(null);
        await loadEvalStatus();
    } catch (err) { showError(err); }
}

async function stopEval() {
    try { await api('/admin/eval/stop', { method: 'POST' }); } catch (err) { showError(err); }
    await loadEvalStatus();
}

async function loadEvalStatus() {
    const data = await (await api('/admin/eval/status')).json();
    if (!document.getElementById('evalStatus')) return;   // left the tab while waiting
    applyEvalState(data);
    stopEvalPolling();
    if (data.status === 'running') evalTimer = setTimeout(loadEvalStatus, 2000);
}

function applyEvalState(s) {
    const status = $('evalStatus');
    if (!status) return;
    const pills = [el('span', { class: `pill ${s.status === 'done' ? 'ok' : s.status === 'error' ? 'error' : ''}` }, s.status)];
    if (s.elapsed_s != null) pills.push(el('span', { class: 'pill' }, `${s.elapsed_s.toFixed(1)} s`));
    if (s.status === 'running') {
        pills.push(el('span', { class: 'pill' }, s.progress.total ? `scoring ${s.progress.done}/${s.progress.total}` : 'starting…'));
    }
    if (s.model) pills.push(el('span', { class: 'pill' }, `judge: ${s.model}`));
    if (s.backend) pills.push(el('span', { class: 'pill' }, s.backend));
    fill(status, ...pills);

    const error = $('evalError');
    if (error) {
        error.hidden = !s.error;
        error.className = s.error ? 'error' : '';
        error.textContent = s.error || '';
    }
    if ($('evalRun')) $('evalRun').disabled = s.status === 'running';
    if ($('evalStop')) $('evalStop').disabled = s.status !== 'running';

    fill($('evalResults'), ...renderEvalResults(s));
    const log = $('evalLog');
    if (log) {
        log.textContent = (s.lines || []).slice(-160).join('\n');
        log.scrollTop = log.scrollHeight;
    }
}

function renderEvalResults(s) {
    const out = [];
    const r = s.results;
    if (!r) return out;
    out.push(el('p', { class: 'hint' }, `Last run ${r.timestamp ? new Date(r.timestamp).toLocaleString() : ''}` +
        ` · judge ${r.judge_model || s.model || '-'} · ${r.dataset || ''}`));
    const counts = {};
    (r.results || []).forEach(sample => Object.entries(sample.scores || {}).forEach(([name, value]) => {
        counts[name] = (counts[name] || 0) + (value == null ? 0 : 1);
    }));
    out.push(el('table', { class: 'docs' },
        el('tr', {}, el('th', {}, 'Metric'), el('th', { class: 'num' }, 'Score'), el('th', { class: 'num' }, 'n')),
        ...Object.entries(r.averages || {}).map(([name, value]) => el('tr', {},
            el('td', {}, name),
            el('td', { class: 'num' }, value == null ? 'n/a' : value.toFixed(3)),
            el('td', { class: 'num' }, counts[name] ?? 0)))));
    out.push(el('h3', {}, 'Samples'));
    (r.results || []).forEach((sample, i) => {
        const scores = Object.entries(sample.scores || {})
            .map(([name, value]) => `${name}=${value == null ? 'n/a' : Number(value).toFixed(3)}`).join(' · ');
        out.push(el('details', { class: 'eval-sample' },
            el('summary', {}, `#${i + 1} ${sample.question}`),
            el('div', { class: 'sub' },
                el('span', { class: `pill ${sample.mode === 'error' ? 'error' : ''}` }, sample.mode || '?'),
                el('span', { class: 'pill' }, `${sample.n_sources ?? 0} sources`)),
            el('div', { class: 'sub' }, scores),
            el('div', { class: 'eval-answer' }, sample.answer || ''),
            sample.error ? el('div', { class: 'error' }, sample.error) : null,
            el('details', { class: 'eval-reasons' }, el('summary', {}, 'Judge reasons'),
                el('pre', {}, json(sample.reasons || {})))));
    });
    return out;
}

// ---------- routing ----------
async function route() {
    const [kind, id] = location.hash.slice(1).split('=');
    markActive();
    try {
        if (kind === 'trace' && id) await showTrace(id);
        else if (kind === 'session' && id) await showSession(id);
        showError(null);
    } catch (err) { showError(err); }
}

// The admin API is protected by ADMIN_API_KEY. The page asks for the key and
// keeps it in sessionStorage only: closing the tab forgets it, and a tunnel to
// this port cannot hand out sessions and traces without someone typing it.
function showKeyForm(msg) {
    $('keyForm').hidden = false;
    $('adminKey').placeholder = 'Admin key (ADMIN_API_KEY)';
    showError(msg ? new Error(msg) : null);
}

let refreshing = false;   // an auto-refresh must not pile up requests
let refreshAgain = false; // ...but a tab switch during one must still repaint

async function refresh() {
    if (refreshing) { refreshAgain = true; return; }
    if (!key()) {
        showKeyForm('Enter the admin key (ADMIN_API_KEY from the backend .env).');
        return;
    }
    refreshing = true;
    try {
        await Promise.all([loadStats(), loadList()]);
        showError(null);
        $('keyForm').hidden = true;
        const hint = $('detailHint');
        if (hint && !location.hash) hint.textContent = 'Pick a session or a trace on the left.';
    }
    catch (err) {
        if (String(err.message || err).startsWith('401')) {
            // Wrong or stale key: drop it and ask for a fresh one.
            sessionStorage.removeItem('adminKey');
            showKeyForm('The admin key was rejected — type the ADMIN_API_KEY from the backend .env and press Unlock.');
            return;
        }
        showError(err);
    }
    finally {
        refreshing = false;
        if (refreshAgain) { refreshAgain = false; refresh(); }
    }
}

document.querySelectorAll('.tab').forEach(btn => btn.addEventListener('click', () => {
    document.querySelectorAll('.tab').forEach(b => b.classList.toggle('active', b === btn));
    tab = btn.dataset.tab;
    refresh();
}));
$('keyForm').addEventListener('submit', (e) => {
    e.preventDefault();
    sessionStorage.setItem('adminKey', $('adminKey').value.trim());   // this tab only, cleared by Lock
    $('adminKey').value = '';
    refresh().then(route);
});
$('lockBtn').addEventListener('click', () => { sessionStorage.removeItem('adminKey'); location.reload(); });
$('refreshBtn').addEventListener('click', refresh);
$('search').addEventListener('input', () => { clearTimeout(window._t); window._t = setTimeout(refresh, 300); });
$('errorsOnly').addEventListener('change', refresh);
window.addEventListener('hashchange', route);

// New chats should appear without pressing Refresh. Only the list tabs poll:
// the Evaluation tab polls its own (slower) status.
setInterval(() => {
    if (document.visibilityState !== 'visible' || !$('keyForm').hidden) return;
    if (tab === 'sessions' || tab === 'traces') refresh();
}, 10000);

refresh().then(route);
