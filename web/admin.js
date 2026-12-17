// Admin page: sessions, traces (LangSmith-style waterfall), documents & agents,
// users & workspaces. Values from the server are inserted with textContent, never innerHTML.
const API = window.location.origin + '/api';
let tab = 'sessions';
let agents = [];
let session = null;        // signed-in platform admin (cookie session), or null
let needsSetup = false;    // no accounts exist yet: show "create owner account"
let usingKey = false;      // legacy ADMIN_API_KEY mode instead of a login session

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
    const headers = { ...(options.headers || {}) };
    if (key()) headers['X-Admin-Key'] = key();
    const res = await fetch(API + path, { ...options, headers, credentials: 'same-origin' });
    if (!res.ok) {
        let detail = res.statusText;
        try { detail = (await res.json()).detail || detail; } catch (e) { /* not json */ }
        throw new Error(`${res.status}: ${detail}`);
    }
    return res;
}

async function postJson(path, method, body) {
    return (await api(path, { method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })).json();
}
function showError(err) {
    $('error').hidden = !err;
    $('error').textContent = err ? `⚠️ ${err.message || err}` : '';
}

// ---------- stats ----------
async function loadStats() {
    const s = await (await api('/admin/stats')).json();
    const cards = [['sessions', s.sessions], ['users', s.users], ['answers traced', s.traces],
                   ['errors', s.errors], ['avg latency', ms(s.avg_ms)], ['👍', s.thumbs_up], ['👎', s.thumbs_down],
                   ['documents', s.documents], ['workspaces', s.workspaces], ['agents', s.agents.length],
                   ['ingest queue', (s.ingest_queue?.queued || 0) + (s.ingest_queue?.processing || 0)]];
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
               s.agent ? el('span', { class: 'pill agent' }, s.agent) : null,
               s.workspace_id ? el('span', { class: 'pill' }, `ws: ${s.workspace_id}`) : null))));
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
    } else if (tab === 'users') {
        list.appendChild(el('li', {}, 'Users & workspaces are managed on the right.'));
        await showUsers();
    } else if (tab === 'usage') {
        list.appendChild(el('li', {}, 'Usage & limits are shown on the right.'));
        await showUsage();
    } else if (tab === 'audit') {
        list.appendChild(el('li', {}, 'Audit events are listed on the right.'));
        await showAudit();
    } else if (tab === 'connectors') {
        list.appendChild(el('li', {}, 'Connectors are managed on the right.'));
        await showConnectors();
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
            el('dt', {}, 'Agent'), el('dd', {}, s.agent || '-'),
            el('dt', {}, 'Workspace'), el('dd', {}, s.workspace_id || 'default'),
            el('dt', {}, 'User'), el('dd', {}, s.user_id || 'legacy')),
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
    rewrite_query: 'llm', web_search: 'retrieval', tool_calculator: 'route', tool_weather: 'route',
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
            t.workspace_id ? el('span', { class: 'pill' }, `ws: ${t.workspace_id}`) : null,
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
    agents = await (await api('/agents')).json();
    const [docs, jobs] = await Promise.all([
        api('/admin/documents').then(r => r.json()),
        api('/admin/jobs?limit=40').then(r => r.json()),
    ]);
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
    const jobRows = jobs.map(j => {
        const actions = el('div', { class: 'row-actions' });
        const act = async (path) => {
            try { await api(path, { method: 'POST' }); showError(null); await showDocuments(); }
            catch (err) { showError(err); }
        };
        if (j.status === 'failed' || j.status === 'cancelled') {
            actions.appendChild(el('button', {
                onclick: () => act(`/upload/jobs/${encodeURIComponent(j.id)}/retry`) }, 'Retry'));
        }
        if (j.status === 'queued' || j.status === 'processing') {
            actions.appendChild(el('button', {
                onclick: () => act(`/upload/jobs/${encodeURIComponent(j.id)}/cancel`) }, 'Cancel'));
        }
        const pillClass = j.status === 'ready' ? 'ok'
            : (j.status === 'failed' || j.status === 'cancelled') ? 'error' : '';
        return el('tr', {},
            el('td', {}, when(j.created_at)),
            el('td', {}, j.filename || '-'),
            el('td', {}, j.workspace_id || '-'),
            el('td', {}, el('span', { class: `pill ${pillClass}` }, j.status)),
            el('td', { class: 'num' }, `${Math.round(j.progress || 0)}%`),
            el('td', { class: 'audit-detail' }, j.error ? j.error.slice(0, 90) : (j.stage || '')),
            el('td', {}, actions));
    });
    fill($('detail'),
        el('h2', {}, 'Documents & Agents'),
        el('p', { class: 'hint' }, 'Each specialist agent searches only its own documents. Documents are assigned by filename rules in agents.json, or here by hand. Uploads are extracted, chunked and embedded in the background; failed jobs keep their file and can be retried.'),
        el('ul', {}, ...agents.map(a => el('li', {}, el('b', {}, a.name), ` (${a.id}, ${a.documents} docs): ${a.description}`))),
        el('h3', {}, `Documents (${docs.length})`),
        el('table', { class: 'docs' }, el('tr', {}, el('th', {}, 'File'), el('th', {}, 'Chunks'), el('th', {}, 'Agent'), el('th', {}, 'Assign')), ...rows),
        el('h3', {}, `Ingestion jobs (${jobs.length})`),
        jobs.length ? el('table', { class: 'docs' },
            el('tr', {}, el('th', {}, 'When'), el('th', {}, 'File'), el('th', {}, 'Workspace'), el('th', {}, 'Status'),
                el('th', { class: 'num' }, 'Progress'), el('th', {}, 'Stage / error'), el('th', {}, 'Actions')),
            ...jobRows) : el('p', { class: 'hint' }, 'No ingestion jobs yet.'));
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

// ---------- connectors: URL crawl sources with scheduled sync (Phase 1) ----------
async function showConnectors() {
    const [connectors, workspaces] = await Promise.all([
        api('/admin/connectors').then(r => r.json()),
        api('/admin/workspaces').then(r => r.json()),
    ]);
    const fmtSchedule = (c) => c.schedule_minutes > 0 ? `every ${c.schedule_minutes} min` : 'manual';

    // add connector form
    const cName = el('input', { type: 'text', class: 'eval-input', placeholder: 'Name (optional)' });
    const cUrl = el('input', { type: 'url', class: 'eval-input', placeholder: 'https://docs.example.com/guide' });
    const cWs = el('select', { class: 'eval-input' }, ...workspaces.map(w => el('option', { value: w.id }, w.name)));
    const cMax = el('input', { type: 'number', min: '1', max: '100', class: 'eval-input', value: '10', title: 'Max pages per sync' });
    const cSched = el('input', { type: 'number', min: '0', max: '10080', class: 'eval-input', value: '0', title: 'Schedule in minutes (0 = manual only)' });
    const cVis = el('select', { class: 'eval-input' },
        el('option', { value: 'workspace' }, 'Visible to workspace'), el('option', { value: 'private' }, 'Private to me'));
    const addBtn = el('button', { onclick: async () => {
        try {
            await postJson('/admin/connectors', 'POST', {
                name: cName.value.trim(), url: cUrl.value.trim(), workspace_id: cWs.value,
                max_pages: Number(cMax.value || 10), schedule_minutes: Number(cSched.value || 0),
                visibility: cVis.value,
            });
            showError(null);
            await showConnectors();
        } catch (err) { showError(err); }
    } }, 'Add connector');

    const rows = connectors.map(c => {
        const act = async (fn) => {
            try { await fn(); showError(null); await showConnectors(); } catch (err) { showError(err); }
        };
        const busy = c.status === 'queued' || c.status === 'running';
        const actions = el('div', { class: 'row-actions' },
            el('button', { onclick: () => act(() => api(`/admin/connectors/${encodeURIComponent(c.id)}/sync`, { method: 'POST' })) },
                busy ? 'Syncing…' : 'Sync now'),
            el('button', { onclick: () => act(() => postJson(`/admin/connectors/${encodeURIComponent(c.id)}`, 'PUT',
                { enabled: !c.enabled })) }, c.enabled ? 'Pause' : 'Enable'),
            el('button', { onclick: async () => {
                if (!confirm(`Delete connector "${c.name}" and the documents it synced?`)) return;
                await act(() => api(`/admin/connectors/${encodeURIComponent(c.id)}`, { method: 'DELETE' }));
            } }, 'Delete'));
        const s = c.last_summary || {};
        const summary = c.last_sync_at
            ? `${s.added || 0} added · ${s.updated || 0} updated · ${s.removed || 0} removed · ${s.errors ? s.errors.length : 0} error(s)`
            : 'never synced';
        const pillClass = c.status === 'error' ? 'error' : c.status === 'running' || c.status === 'queued' ? '' : 'ok';
        return el('tr', {},
            el('td', {}, c.name, c.enabled ? null : el('span', { class: 'pill' }, 'paused')),
            el('td', { class: 'audit-detail' }, c.url.slice(0, 70)),
            el('td', {}, c.workspace_name || c.workspace_id),
            el('td', {}, fmtSchedule(c)),
            el('td', { class: 'num' }, `${c.page_count} / ${c.max_pages}`),
            el('td', {}, el('span', { class: `pill ${pillClass}` }, c.status), c.last_error ? el('div', { class: 'audit-detail' }, c.last_error.slice(0, 90)) : null),
            el('td', {}, when(c.last_sync_at)),
            el('td', {}, c.next_sync_at ? when(c.next_sync_at) : '-'),
            el('td', { class: 'audit-detail' }, summary),
            el('td', {}, actions));
    });

    fill($('detail'),
        el('h2', {}, 'Connectors'),
        el('p', { class: 'hint' }, 'URL connectors crawl a site (same domain, up to max pages) and index each page as a document in the chosen workspace through the normal background ingestion pipeline. Unchanged pages are skipped, changed pages are re-indexed, removed pages are deleted. Scheduled connectors sync automatically in the background. Only public http(s) addresses are fetched.'),
        el('h3', {}, `Add URL connector`),
        el('div', { class: 'user-form' }, cName, cUrl, el('label', {}, 'Workspace ', cWs),
            el('label', {}, 'Max pages ', cMax), el('label', {}, 'Every N min ', cSched), cVis, addBtn),
        el('h3', {}, `Connectors (${connectors.length})`),
        connectors.length ? el('table', { class: 'docs' },
            el('tr', {}, el('th', {}, 'Name'), el('th', {}, 'Start URL'), el('th', {}, 'Workspace'),
                el('th', {}, 'Schedule'), el('th', { class: 'num' }, 'Pages'), el('th', {}, 'Status'),
                el('th', {}, 'Last sync'), el('th', {}, 'Next sync'), el('th', {}, 'Last result'), el('th', {}, 'Actions')),
            ...rows) : el('p', { class: 'hint' }, 'No connectors yet.'));
}

// ---------- users & workspaces (Phase 0) ----------
async function showUsers() {
    const [users, workspaces] = await Promise.all([
        api('/admin/users').then(r => r.json()),
        api('/admin/workspaces').then(r => r.json()),
    ]);
    const roles = ['viewer', 'editor', 'admin', 'owner'];

    // add user
    const uName = el('input', { type: 'text', class: 'eval-input', placeholder: 'Name' });
    const uEmail = el('input', { type: 'email', class: 'eval-input', placeholder: 'user@example.com' });
    const uPass = el('input', { type: 'password', class: 'eval-input', placeholder: 'Password (8+ chars)' });
    const uRole = el('select', { class: 'eval-input' }, ...roles.slice(0, 3).map(r => el('option', { value: r }, r)));
    const uWs = el('select', { class: 'eval-input' }, ...workspaces.map(w => el('option', { value: w.id }, w.name)));
    const uAdmin = el('input', { type: 'checkbox' });
    const createUser = el('button', { onclick: async () => {
        try {
            await postJson('/admin/users', 'POST', {
                name: uName.value.trim(), email: uEmail.value.trim(), password: uPass.value,
                role: uRole.value, workspace_id: uWs.value, is_platform_admin: uAdmin.checked
            });
            showError(null);
            await showUsers();
        } catch (err) { showError(err); }
    } }, 'Add user');

    const userRows = users.map(u => {
        const act = async (fn) => {
            try { await fn(); showError(null); await showUsers(); } catch (err) { showError(err); }
        };
        const actions = el('div', { class: 'row-actions' },
            el('button', { onclick: () => act(() => postJson(`/admin/users/${u.id}`, 'PUT',
                { is_platform_admin: !u.is_platform_admin })) }, u.is_platform_admin ? 'Remove admin' : 'Make admin'),
            el('button', { onclick: () => act(() => postJson(`/admin/users/${u.id}`, 'PUT',
                { disabled: !u.disabled })) }, u.disabled ? 'Enable' : 'Disable'),
            el('button', { onclick: async () => {
                const pw = prompt(`New password for ${u.email} (8+ characters):`);
                if (!pw) return;
                try { await postJson(`/admin/users/${u.id}/password`, 'POST', { password: pw }); showError(null); }
                catch (err) { showError(err); }
            } }, 'Reset password'));
        return el('tr', {},
            el('td', {}, u.name || '-'),
            el('td', {}, u.email),
            el('td', {},
                u.is_platform_admin ? el('span', { class: 'pill agent' }, 'platform admin') : null,
                u.disabled ? ' ' : null,
                u.disabled ? el('span', { class: 'pill error' }, 'disabled') : null),
            el('td', {}, (u.workspaces || []).map(w => `${w.name} · ${w.role}`).join(', ') || '-'),
            el('td', {}, actions));
    });

    // workspaces
    const wsName = el('input', { type: 'text', class: 'eval-input', placeholder: 'New workspace name' });
    const createWs = el('button', { onclick: async () => {
        try {
            await postJson('/admin/workspaces', 'POST', { name: wsName.value.trim() });
            showError(null);
            await showUsers();
        } catch (err) { showError(err); }
    } }, 'Create workspace');

    const wsCards = workspaces.map(w => {
        const memberRows = (w.members || []).map(m => {
            const roleSel = el('select', { class: 'eval-input' }, ...roles.map(r => el('option', { value: r }, r)));
            roleSel.value = m.role;
            roleSel.addEventListener('change', async () => {
                try {
                    await postJson(`/admin/workspaces/${w.id}/members/${m.user_id}`, 'PUT', { role: roleSel.value });
                    showError(null);
                    await showUsers();
                } catch (err) { showError(err); }
            });
            return el('div', { class: 'member-row' },
                el('span', {}, `${m.name || '-'} `), el('span', { class: 'hint' }, m.email),
                m.disabled ? el('span', { class: 'pill error' }, 'disabled') : null,
                roleSel,
                el('button', { onclick: async () => {
                    try {
                        await api(`/admin/workspaces/${w.id}/members/${m.user_id}`, { method: 'DELETE' });
                        showError(null);
                        await showUsers();
                    } catch (err) { showError(err); }
                } }, 'Remove'));
        });
        const candidates = users.filter(u => !(w.members || []).some(m => m.user_id === u.id));
        const addSel = el('select', { class: 'eval-input' }, el('option', { value: '' }, 'Add user…'),
            ...candidates.map(u => el('option', { value: u.id }, `${u.name || u.email} (${u.email})`)));
        const addRole = el('select', { class: 'eval-input' }, ...roles.map(r => el('option', { value: r }, r)));
        addRole.value = 'viewer';
        const addBtn = el('button', { onclick: async () => {
            if (!addSel.value) return;
            try {
                await postJson(`/admin/workspaces/${w.id}/members/${addSel.value}`, 'PUT', { role: addRole.value });
                showError(null);
                await showUsers();
            } catch (err) { showError(err); }
        } }, 'Add to workspace');
        return el('div', { class: 'ws-card' },
            el('h4', {}, `${w.name} (${w.member_count ?? (w.members || []).length} member(s))`),
            ...memberRows,
            el('div', { class: 'user-form' }, addSel, addRole, addBtn));
    });

    fill($('detail'),
        el('h2', {}, 'Users & Workspaces'),
        el('p', { class: 'hint' }, 'Local accounts with a role per workspace: owner, admin, editor, viewer. Platform admins can open this admin page. The first account owns the default workspace.'),
        el('h3', {}, `Users (${users.length})`),
        el('div', { class: 'user-form' }, uName, uEmail, uPass, uRole, uWs,
            el('label', {}, uAdmin, ' platform admin'), createUser),
        el('table', { class: 'docs' },
            el('tr', {}, el('th', {}, 'Name'), el('th', {}, 'Email'), el('th', {}, 'Status'),
                el('th', {}, 'Workspaces'), el('th', {}, 'Actions')),
            ...userRows),
        el('h3', {}, `Workspaces (${workspaces.length})`),
        el('div', { class: 'user-form' }, wsName, createWs),
        ...wsCards);
}

// ---------- usage, costs & limits (Phase 0 · PR 3) ----------
async function showUsage() {
    const [report, workspaces] = await Promise.all([
        api('/admin/usage?days=14').then(r => r.json()),
        api('/admin/workspaces').then(r => r.json()),
    ]);
    const money = (v) => `$${Number(v ?? 0).toFixed(4)}`;
    const num = (v) => Number(v ?? 0).toLocaleString();
    const today = report.totals_today || {};
    const windowTotals = report.totals_window || {};
    const defaults = report.defaults || {};

    const cards = el('div', { class: 'stats compact' },
        el('div', { class: 'stat' }, el('b', {}, num(today.requests)), el('span', {}, 'requests today')),
        el('div', { class: 'stat' }, el('b', {}, num((today.input_tokens || 0) + (today.output_tokens || 0))),
           el('span', {}, 'tokens today')),
        el('div', { class: 'stat' }, el('b', {}, money(today.cost_usd)), el('span', {}, 'est. cost today')),
        el('div', { class: 'stat' }, el('b', {}, num(windowTotals.requests)), el('span', {}, 'requests (14 days)')),
        el('div', { class: 'stat' }, el('b', {}, money(windowTotals.cost_usd)), el('span', {}, 'est. cost (14 days)')));

    const userTable = el('table', { class: 'docs' },
        el('tr', {}, el('th', {}, 'User'), el('th', { class: 'num' }, 'Requests'), el('th', { class: 'num' }, 'Input tokens'),
            el('th', { class: 'num' }, 'Output tokens'), el('th', { class: 'num' }, 'Est. cost')),
        ...(report.by_user || []).map(u => el('tr', {},
            el('td', {}, u.email), el('td', { class: 'num' }, num(u.requests)),
            el('td', { class: 'num' }, num(u.input_tokens)), el('td', { class: 'num' }, num(u.output_tokens)),
            el('td', { class: 'num' }, money(u.cost_usd)))));

    const modelTable = el('table', { class: 'docs' },
        el('tr', {}, el('th', {}, 'Model'), el('th', {}, 'Provider'), el('th', { class: 'num' }, 'Requests'),
            el('th', { class: 'num' }, 'Tokens'), el('th', { class: 'num' }, 'Est. cost')),
        ...(report.by_model || []).map(m => el('tr', {},
            el('td', {}, m.model || '(none / cached)'), el('td', {}, m.provider || '-'),
            el('td', { class: 'num' }, num(m.requests)),
            el('td', { class: 'num' }, num((m.input_tokens || 0) + (m.output_tokens || 0))),
            el('td', { class: 'num' }, money(m.cost_usd)))));

    const dayTable = el('table', { class: 'docs' },
        el('tr', {}, el('th', {}, 'Day (UTC)'), el('th', { class: 'num' }, 'Requests'),
            el('th', { class: 'num' }, 'Tokens'), el('th', { class: 'num' }, 'Est. cost')),
        ...(report.by_day || []).map(d => el('tr', {},
            el('td', {}, d.day), el('td', { class: 'num' }, num(d.requests)),
            el('td', { class: 'num' }, num(d.tokens)), el('td', { class: 'num' }, money(d.cost_usd)))));

    // per-workspace daily limits: blank = env default, 0 = unlimited
    const wsSelect = el('select', { class: 'eval-input' },
        ...workspaces.map(w => el('option', { value: w.id }, w.name)));
    const quotaInput = el('input', { type: 'number', min: '0', class: 'eval-input', placeholder: `default ${defaults.daily_request_quota}` });
    const budgetInput = el('input', { type: 'number', min: '0', step: '0.01', class: 'eval-input', placeholder: `default ${defaults.daily_cost_budget_usd}` });
    const fillLimits = () => {
        const w = workspaces.find(x => x.id === wsSelect.value) || {};
        quotaInput.value = w.daily_request_quota == null ? '' : w.daily_request_quota;
        budgetInput.value = w.daily_cost_budget_usd == null ? '' : w.daily_cost_budget_usd;
    };
    wsSelect.addEventListener('change', fillLimits);
    fillLimits();
    const saveLimits = el('button', { onclick: async () => {
        try {
            const toNum = (v) => v === '' ? null : Number(v);
            await postJson(`/admin/workspaces/${encodeURIComponent(wsSelect.value)}/limits`, 'PUT', {
                daily_request_quota: toNum(quotaInput.value.trim()),
                daily_cost_budget_usd: toNum(budgetInput.value.trim()),
            });
            showError(null);
            await showUsage();
        } catch (err) { showError(err); }
    } }, 'Save limits');

    fill($('detail'),
        el('h2', {}, 'Usage, Cost & Limits'),
        el('p', { class: 'hint' }, `Tokens come from the provider when reported (estimated for local models); cost is an estimate from the built-in price table. Env defaults: ${defaults.daily_request_quota} requests per user per day and $${defaults.daily_cost_budget_usd} per workspace per day, both resetting at 00:00 UTC. Set 0 for unlimited.`),
        cards,
        el('h3', {}, 'Today by user'),
        (report.by_user || []).length ? userTable : el('p', { class: 'hint' }, 'No usage yet.'),
        el('h3', {}, 'Last 14 days by model'),
        (report.by_model || []).length ? modelTable : el('p', { class: 'hint' }, 'No usage yet.'),
        el('h3', {}, 'Last 14 days by day'),
        (report.by_day || []).length ? dayTable : el('p', { class: 'hint' }, 'No usage yet.'),
        el('h3', {}, 'Workspace daily limits'),
        el('p', { class: 'hint' }, 'Leave a field empty to use the env default; 0 means unlimited. The request quota applies per user, the cost budget per workspace.'),
        el('div', { class: 'user-form' },
            el('label', {}, 'Workspace ', wsSelect),
            el('label', {}, 'Requests / user / day ', quotaInput),
            el('label', {}, 'Cost budget $ / workspace / day ', budgetInput),
            saveLimits));
}

// ---------- audit log (Phase 0 · PR 3) ----------
let auditNotice = '';

async function showAudit() {
    const data = await (await api('/admin/audit?limit=200')).json();
    const entries = data.entries || [];
    const actionSel = el('select', { class: 'eval-input' }, el('option', { value: '' }, 'All actions'),
        ...(data.actions || []).map(a => el('option', { value: a }, a)));
    const searchInput = el('input', { type: 'search', class: 'eval-input', placeholder: 'Filter actor, action or target…' });
    const tableWrap = el('div');
    const render = () => {
        const q = searchInput.value.trim().toLowerCase();
        const rows = entries.filter(e => (!actionSel.value || e.action === actionSel.value) &&
            (!q || `${e.actor || ''} ${e.action || ''} ${e.target || ''}`.toLowerCase().includes(q)));
        fill(tableWrap, rows.length
            ? el('table', { class: 'docs' },
                el('tr', {}, el('th', {}, 'When'), el('th', {}, 'Actor'), el('th', {}, 'Workspace'),
                    el('th', {}, 'Action'), el('th', {}, 'Target'), el('th', {}, 'Detail')),
                ...rows.map(e => el('tr', {},
                    el('td', {}, when(e.ts)),
                    el('td', {}, e.actor || '-'),
                    el('td', {}, e.workspace_id || '-'),
                    el('td', {}, el('span', { class: 'pill' }, e.action)),
                    el('td', {}, (e.target || '').slice(0, 28)),
                    el('td', { class: 'audit-detail' }, e.detail ? JSON.stringify(e.detail).slice(0, 140) : ''))))
            : el('p', { class: 'hint' }, 'No matching audit events.'));
    };
    actionSel.addEventListener('change', render);
    searchInput.addEventListener('input', render);
    render();

    const pruneBtn = el('button', { onclick: async () => {
        try {
            const res = await postJson('/admin/retention/prune', 'POST');
            auditNotice = `Retention cleanup removed ${res.traces} trace(s), ${res.feedback} feedback row(s), ` +
                `${res.audit} audit row(s) and ${res.usage} usage row(s).`;
            showError(null);
            await showAudit();
        } catch (err) { showError(err); }
    } }, 'Run retention cleanup now');

    fill($('detail'),
        el('h2', {}, 'Audit Log'),
        el('p', { class: 'hint' }, 'Who did what, where and when: sign-ins, document uploads/deletes, chat questions, admin and workspace changes. Trace retention is TRACE_RETENTION_DAYS (default 30), audit/usage retention is AUDIT_RETENTION_DAYS (default 365); pruning also runs at startup.'),
        auditNotice ? el('p', { class: 'hint' }, auditNotice) : null,
        el('div', { class: 'toolbar' }, actionSel, searchInput, pruneBtn),
        tableWrap);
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

// ---------- authentication ----------
// Primary: local accounts (email + password) with an HttpOnly session cookie.
// Fallback: the legacy ADMIN_API_KEY, kept in sessionStorage only (forgotten
// when the tab closes, never in localStorage).
function errorFrom(data, fallback) {
    const detail = data && data.detail;
    return new Error(typeof detail === 'string' ? detail : (fallback || 'Request failed'));
}

async function authMe() {
    const res = await fetch(`${API}/auth/me`, { credentials: 'same-origin' });
    if (!res.ok) throw new Error('Could not read login state');
    return res.json();
}

function applyAuthUI() {
    const signedIn = !!session;
    $('accountBar').hidden = !signedIn;
    if (signedIn) $('accountWho').textContent = `${session.name || session.email} · ${session.email}`;
    $('loginForm').hidden = signedIn || usingKey;
    $('keyForm').hidden = signedIn || !usingKey;
    $('setupName').hidden = !needsSetup;
    $('loginSubmit').textContent = needsSetup ? 'Create owner account' : 'Sign in';
    $('showKeyBtn').hidden = needsSetup;      // first run: create the owner account
    $('loginPassword').autocomplete = needsSetup ? 'new-password' : 'current-password';
}

function showAuthGate(msg) {
    if (!key()) usingKey = false;
    applyAuthUI();
    if (msg) showError(new Error(msg));
}

async function loginOrRegister(e) {
    e.preventDefault();
    const body = {
        email: $('loginEmail').value.trim(),
        password: $('loginPassword').value,
    };
    if (needsSetup) body.name = $('setupName').value.trim();
    try {
        const res = await fetch(`${API}${needsSetup ? '/auth/register' : '/auth/login'}`, {
            method: 'POST', credentials: 'same-origin',
            headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body)
        });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) throw errorFrom(data, 'Sign in failed');
        session = data.user || null;
        needsSetup = false;
        usingKey = false;
        sessionStorage.removeItem('adminKey');
        $('loginPassword').value = '';
        applyAuthUI();
        if (session && !session.is_platform_admin) {
            showError(new Error('Signed in, but this account is not a platform admin. Ask an owner to grant platform-admin access.'));
            return;
        }
        showError(null);
        await refresh();
        await route();
    } catch (err) { showError(err); }
}

async function logout() {
    try {
        await fetch(`${API}/auth/logout`, { method: 'POST', credentials: 'same-origin' });
    } catch (e) { /* offline: the cookie simply expires later */ }
    session = null;
    sessionStorage.removeItem('adminKey');
    usingKey = false;
    $('detail').replaceChildren();
    applyAuthUI();
}

let refreshing = false;   // an auto-refresh must not pile up requests
let refreshAgain = false; // ...but a tab switch during one must still repaint

async function refresh() {
    if (refreshing) { refreshAgain = true; return; }
    if (!session && !key()) {
        showAuthGate(null);
        return;
    }
    if (session && !session.is_platform_admin && !key()) {
        showError(new Error('This account is not a platform admin. Sign out and use an owner account, or enter the admin key.'));
        return;
    }
    refreshing = true;
    try {
        await Promise.all([loadStats(), loadList()]);
        showError(null);
        const hint = $('detailHint');
        if (hint && !location.hash) hint.textContent = 'Pick a session or a trace on the left.';
    }
    catch (err) {
        const msg = String(err.message || err);
        if (msg.startsWith('401')) {
            // Wrong or stale key / expired session: ask for a fresh login.
            session = null;
            sessionStorage.removeItem('adminKey');
            showAuthGate('Your session or admin key was rejected — sign in again.');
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
$('loginForm').addEventListener('submit', loginOrRegister);
$('showKeyBtn').addEventListener('click', () => { usingKey = true; showError(null); applyAuthUI(); });
$('showLoginBtn').addEventListener('click', () => { usingKey = false; showError(null); applyAuthUI(); });
$('logoutBtn').addEventListener('click', async () => { await logout(); showAuthGate(null); });
$('keyForm').addEventListener('submit', (e) => {
    e.preventDefault();
    sessionStorage.setItem('adminKey', $('adminKey').value.trim());   // this tab only, cleared by Lock
    $('adminKey').value = '';
    usingKey = true;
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
    if (document.visibilityState !== 'visible') return;
    if (!session && !key()) return;
    if (tab === 'sessions' || tab === 'traces' || tab === 'connectors') refresh();
}, 10000);

async function boot() {
    try {
        const me = await authMe();
        session = me.user || null;
        needsSetup = me.needs_setup;
    } catch (e) { session = null; }
    usingKey = !session && !!key();
    applyAuthUI();
    if (session) {
        if (!session.is_platform_admin) {
            showError(new Error('Signed in, but this account is not a platform admin. Ask an owner to grant platform-admin access.'));
            return;
        }
        await refresh();
        await route();
    } else if (usingKey) {
        await refresh();
        await route();
    } else if (needsSetup) {
        showError(new Error('First run: create the owner account to unlock the admin page.'));
    } else {
        showError(new Error('Sign in with your platform-admin account to view sessions and traces.'));
    }
}
boot();
