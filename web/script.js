const API_BASE = window.location.origin + '/api';
let uploadQueue = [];
let isUploading = false;
// Conversation memory lives on the server; the browser only keeps the session id
// (per user account, so switching accounts never resumes someone else's chat).
let currentSessionId = null;
let responseTimes = [];
let chatLog = [];   // every message shown, for Export Chat
let me = null;              // signed-in user, or null
let myWorkspaces = [];      // [{id, name, role}]
let currentWorkspaceId = localStorage.getItem('ragWorkspaceId') || null;
let needsSetup = false;     // no accounts exist yet
let registrationOpen = true;
let creatingAccount = false;
let currentAbort = null;     // AbortController of the answer stream (Stop button)
let isGenerating = false;

// ========== INITIALIZATION ==========
document.addEventListener('DOMContentLoaded', () => {
    setupDragAndDrop();
    setupFileInputs();
    setupEventListeners();
    checkBackendConnection();
    loadAuth();
    // Buttons declare data-action="functionName" (and data-arg) instead of inline
    // onclick, so the Content-Security-Policy can forbid inline scripts.
    document.addEventListener('click', (e) => {
        const target = e.target.closest('[data-action]');
        if (!target) return;
        const fn = ACTIONS[target.dataset.action];
        if (fn) fn(target.dataset.arg !== undefined ? target.dataset.arg : e);
    });
});

const ACTIONS = {
    checkUploadStatus: () => checkUploadStatus(), clearChat: () => clearChat(),
    clearUploadQueue: () => clearUploadQueue(), exportConversation: () => exportConversation(),
    healthCheck: () => healthCheck(), quickQuestion: (q) => quickQuestion(q),
    selectFiles: (e) => selectFiles(e), selectFolder: (e) => selectFolder(e),
    toggleDebug: () => toggleDebug(), uploadTestDocument: () => uploadTestDocument(),
    closeDocModal: () => closeDocModal(), closeCiteModal: () => closeCiteModal(),
    toggleHistory: () => toggleHistory(), newChat: () => newChat(), shareChat: () => shareChat(),
};

// ========== AGENTS ==========
let agentsMap = {};    // agent id -> display name, for the library badges
let lastDocs = [];     // last loaded document list, re-rendered when agents arrive

function workspaceQuery() {
    return currentWorkspaceId ? `?workspace_id=${encodeURIComponent(currentWorkspaceId)}` : '';
}

async function loadAgents() {
    const select = document.getElementById('agentSelect');
    if (!select) return;
    try {
        const res = await fetch(`${API_BASE}/agents${workspaceQuery()}`, { credentials: 'same-origin' });
        if (!res.ok) return;
        const agents = await res.json();
        // keep the "Auto" option and rebuild the specialist list for this workspace
        while (select.options.length > 1) select.remove(1);
        agentsMap = Object.fromEntries(agents.map(a => [a.id, a.name]));
        if (lastDocs.length) renderDocumentList(lastDocs, document.getElementById('docList'));
        if (!select) return;
        agents.filter(a => a.id !== 'general').forEach(a => {
            const opt = document.createElement('option');
            opt.value = a.id;
            opt.textContent = `${a.name} (${a.documents} docs)`;
            opt.title = a.description;
            select.appendChild(opt);
        });
    } catch (err) { /* router still works without the list */ }
}

function setupEventListeners() {
    const chatInput = document.getElementById('chatInput');
    const sendButton = document.getElementById('sendButton');

    if (chatInput) {
        chatInput.focus();
        // Use 'keydown' for better reliability with modifier keys
        chatInput.addEventListener('keydown', (e) => {
            if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault(); // Stop newline from being added
                sendMessage();
            }
        });
    }

    if (sendButton) {
        sendButton.addEventListener('click', sendMessage);
    }
    const stopButton = document.getElementById('stopButton');
    if (stopButton) stopButton.addEventListener('click', stopGeneration);

    // ---- accounts: sign in / register / sign out / switch workspace ----
    const authForm = document.getElementById('authForm');
    if (authForm) authForm.addEventListener('submit', submitAuth);
    const createBtn = document.getElementById('authCreateBtn');
    if (createBtn) createBtn.addEventListener('click', () => {
        creatingAccount = !creatingAccount;
        document.getElementById('authError').hidden = true;
        applyAuthUI();
    });
    const signOutBtn = document.getElementById('signOutBtn');
    if (signOutBtn) signOutBtn.addEventListener('click', signOut);
    const wsSelect = document.getElementById('workspaceSelect');
    if (wsSelect) wsSelect.addEventListener('change', async () => {
        currentWorkspaceId = wsSelect.value;
        localStorage.setItem('ragWorkspaceId', currentWorkspaceId);
        currentSessionId = null;             // start a fresh conversation in the new workspace
        await Promise.all([loadAgents(), loadDocumentLibrary()]);
    });
}

// ========== ACCOUNTS & WORKSPACES ==========
function showAuthError(message) {
    const el = document.getElementById('authError');
    if (!el) return;
    el.hidden = !message;
    el.textContent = message || '';
}

function applyAuthUI() {
    const signedIn = !!me;
    document.body.classList.toggle('logged-out', !signedIn);
    document.getElementById('accountBar').hidden = !signedIn;
    document.getElementById('authGate').hidden = signedIn;
    const chatInput = document.getElementById('chatInput');
    const sendBtn = document.getElementById('sendButton');
    if (chatInput) {
        chatInput.disabled = !signedIn;
        chatInput.placeholder = signedIn ? 'Ask anything... (Press Enter to send)' : 'Sign in to ask questions';
    }
    if (sendBtn) sendBtn.disabled = !signedIn;
    if (signedIn) {
        document.getElementById('accountWho').textContent = `${me.name || me.email} · ${me.email}`;
        const sel = document.getElementById('workspaceSelect');
        sel.replaceChildren(...myWorkspaces.map(w => {
            const opt = document.createElement('option');
            opt.value = w.id;
            opt.textContent = `${w.name} (${w.role})`;
            return opt;
        }));
        sel.value = currentWorkspaceId || (myWorkspaces[0] && myWorkspaces[0].id) || '';
        sel.hidden = myWorkspaces.length < 2;
        return;
    }
    const registerMode = needsSetup || creatingAccount;
    const nameInput = document.getElementById('authName');
    nameInput.hidden = !registerMode;
    document.getElementById('authGateTitle').textContent = needsSetup ? 'Create the owner account' : 'Sign in';
    document.getElementById('authGateSub').textContent = needsSetup
        ? 'First run: the first account becomes platform admin and owns the default workspace.'
        : 'to ask questions and manage your workspace documents.';
    document.getElementById('authSubmit').textContent = needsSetup
        ? 'Create owner account' : (registerMode ? 'Create account' : 'Sign in');
    const createBtn = document.getElementById('authCreateBtn');
    createBtn.hidden = needsSetup || !registrationOpen;
    createBtn.textContent = creatingAccount ? 'Back to sign in' : 'Create account';
    document.getElementById('authPassword').autocomplete = registerMode ? 'new-password' : 'current-password';
}

async function loadAuth() {
    try {
        const res = await fetch(`${API_BASE}/auth/me`, { credentials: 'same-origin' });
        const data = await res.json();
        me = data.user || null;
        myWorkspaces = data.workspaces || [];
        needsSetup = !!data.needs_setup;
        registrationOpen = data.registration_open !== false;
        const ids = myWorkspaces.map(w => w.id);
        if (me && (!currentWorkspaceId || !ids.includes(currentWorkspaceId))) {
            currentWorkspaceId = ids[0] || null;
        }
        if (currentWorkspaceId) localStorage.setItem('ragWorkspaceId', currentWorkspaceId);
        currentSessionId = me ? localStorage.getItem(`ragSessionId:${me.id}`) : null;
    } catch (e) {
        me = null;
        myWorkspaces = [];
    }
    applyAuthUI();
    if (me) {
        await Promise.all([loadAgents(), loadDocumentLibrary()]);
        await restoreCurrentSession();
        await loadHistory();
    }
}

async function submitAuth(e) {
    e.preventDefault();
    const registerMode = needsSetup || creatingAccount;
    const body = {
        email: document.getElementById('authEmail').value.trim(),
        password: document.getElementById('authPassword').value,
    };
    if (registerMode) body.name = document.getElementById('authName').value.trim();
    try {
        const res = await fetch(`${API_BASE}${registerMode ? '/auth/register' : '/auth/login'}`, {
            method: 'POST', credentials: 'same-origin',
            headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body)
        });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) {
            showAuthError(typeof data.detail === 'string' ? data.detail : 'Sign in failed.');
            return;
        }
        location.reload();
    } catch (err) {
        showAuthError('Backend unreachable.');
    }
}

async function signOut() {
    try { await fetch(`${API_BASE}/auth/logout`, { method: 'POST', credentials: 'same-origin' }); } catch (e) { /* ignore */ }
    localStorage.removeItem('ragWorkspaceId');
    location.reload();
}

// ========== BACKEND CONNECTION ==========
async function checkBackendConnection() {
    try {
        const response = await fetch(`${API_BASE}/health`);
        const statusEl = document.getElementById('connectionStatus');
        if (response.ok) {
            statusEl.style.background = '#d4edda';
            statusEl.textContent = '● Connected';
            const data = await response.json();
            if (data.chroma_count !== undefined) {
                document.getElementById('totalChunks').textContent = data.chroma_count;
            }
        }
    } catch (error) {
        const statusEl = document.getElementById('connectionStatus');
        statusEl.style.background = '#fff3cd';
        statusEl.textContent = '● Disconnected';
    }
}

// ========== FILE UPLOAD (CONCURRENT) ==========
function handleFiles(files) {
    const fileArray = Array.from(files);
    if (!fileArray.length) return;

    uploadQueue = [...uploadQueue, ...fileArray];
    displayFileList();
    processUploadQueue();
}

async function processUploadQueue() {
    if (isUploading || !uploadQueue.length) return;
    isUploading = true;

    const activeBatch = [...uploadQueue];
    uploadQueue = []; // Clear for next potential drops

    // Process up to 3 files at a time
    const batchSize = 3;
    for (let i = 0; i < activeBatch.length; i += batchSize) {
        const currentBatch = activeBatch.slice(i, i + batchSize);
        await Promise.all(currentBatch.map((file, index) => uploadSingleFile(file, i + index)));
    }

    isUploading = false;
    loadDocumentLibrary();
}

async function uploadSingleFile(file, index) {
    const statusEl = document.getElementById(`status-${index}`);
    if (statusEl) {
        statusEl.className = 'file-status status-uploading';
        statusEl.textContent = 'Uploading...';
    }

    try {
        const formData = new FormData();
        formData.append('file', file);
        if (currentWorkspaceId) formData.append('workspace_id', currentWorkspaceId);
        formData.append('visibility', document.getElementById('uploadVisibility')?.value || 'workspace');

        const res = await fetch(`${API_BASE}/upload/`, { method: 'POST', body: formData, credentials: 'same-origin' });
        if (res.status === 401) {
            if (statusEl) {
                statusEl.className = 'file-status status-error';
                statusEl.textContent = 'Please sign in first';
            }
            loadAuth();
            return;
        }
        if (res.status === 409) {
            const data = await res.json();
            if (statusEl) {
                statusEl.className = 'file-status status-error';
                statusEl.textContent = data.detail?.message || 'Already uploaded';
            }
            return;
        }
        if (!res.ok) {
            let detail = 'Upload failed';
            try { detail = (await res.json()).detail || detail; } catch (e) { /* not json */ }
            if (statusEl) {
                statusEl.className = 'file-status status-error';
                statusEl.textContent = typeof detail === 'string' ? detail : 'Upload failed';
            }
            return;
        }

        const submitted = await res.json().catch(() => ({}));
        if (submitted.job_id) {
            // Indexing runs in the background: poll the job and show its stage/progress.
            for (;;) {
                const jobRes = await fetch(
                    `${API_BASE}/upload/jobs/${encodeURIComponent(submitted.job_id)}`,
                    { credentials: 'same-origin' });
                if (!jobRes.ok) break;
                const job = await jobRes.json();
                if (job.status === 'ready') {
                    if (statusEl) {
                        const chunks = job.result ? job.result.total_chunks : '';
                        statusEl.className = 'file-status status-success';
                        statusEl.textContent = chunks ? `Success (${chunks} chunks)` : 'Success';
                    }
                    break;
                }
                if (job.status === 'failed' || job.status === 'cancelled') {
                    if (statusEl) {
                        statusEl.className = 'file-status status-error';
                        statusEl.textContent = job.status === 'cancelled' ? 'Cancelled' : (job.error || 'Indexing failed');
                    }
                    break;
                }
                if (statusEl) {
                    statusEl.className = 'file-status status-uploading';
                    statusEl.textContent = `${job.stage || 'queued'} ${Math.round(job.progress || 0)}%`;
                }
                await new Promise(resolve => setTimeout(resolve, 600));
            }
        } else if (statusEl) {
            statusEl.className = 'file-status status-success';
            statusEl.textContent = 'Success';
        }
    } catch (err) {
        if (statusEl) {
            statusEl.className = 'file-status status-error';
            statusEl.textContent = 'Error';
        }
    }
}

// ========== CHAT LOGIC ==========
async function sendMessage() {
    const input = document.getElementById('chatInput');
    if (!input || input.disabled) return;
    const query = input.value.trim();
    if (!query || isGenerating) return;
    input.value = '';
    await runChat(query, {});
}

async function runChat(query, opts = {}) {
    const input = document.getElementById('chatInput');
    const sendBtn = document.getElementById('sendButton');
    const stopBtn = document.getElementById('stopButton');
    if (!query || isGenerating) return;
    isGenerating = true;
    input.disabled = true;
    if (sendBtn) sendBtn.disabled = true;
    if (stopBtn) { stopBtn.hidden = false; stopBtn.disabled = false; }
    if (opts.addUserBubble !== false) addChatMessage(query, 'user');
    showThinkingIndicator();

    const startTime = Date.now();
    const controller = new AbortController();
    currentAbort = controller;
    try {
        const res = await fetch(`${API_BASE}/chat/stream`, {
            method: 'POST',
            credentials: 'same-origin',
            signal: controller.signal,
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                query,
                session_id: currentSessionId,
                agent: document.getElementById('agentSelect')?.value || null,
                workspace_id: currentWorkspaceId || null,
                regenerate: Boolean(opts.regenerate),
            })
        });

        if (res.status === 401) {
            addChatMessage('⚠️ Your session expired. Please sign in again.', 'bot', 'system');
            loadAuth();
            return;
        }
        if (res.status === 429) {
            const wait = res.headers.get('Retry-After') || '60';
            addChatMessage(`⚠️ Too many requests. Please wait ${wait} seconds.`, 'bot', 'system');
            return;
        }
        if (!res.ok) {
            let detail = 'Request failed';
            try { detail = (await res.json()).detail || detail; } catch (e) { /* not json */ }
            addChatMessage(`⚠️ ${detail}`, 'bot', 'system');
            return;
        }
        const data = await readAnswerStream(res);
        if (!data) {
            addChatMessage('❌ The answer stream ended early.', 'bot', 'system');
            return;
        }
        if (data.session_id) {
            currentSessionId = data.session_id;
            if (me) localStorage.setItem(`ragSessionId:${me.id}`, currentSessionId);
        }
        recordResponseTime(Date.now() - startTime);
        if (opts.reloadAfter || opts.regenerate) {
            // Regenerate/edit: the server replaced the last exchange -> repaint from the server truth.
            await loadSessionMessages(currentSessionId);
        } else {
            addChatMessage(
                data.answer || "No response received.",
                'bot',
                data.mode || 'general',
                Date.now() - startTime,
                data.sources || [],
                Boolean(data.cached),
                data
            );
            refreshMessageActions();
        }
        loadHistory();
    } catch (err) {
        if (err && err.name === 'AbortError') {
            hideThinkingIndicator();
            addChatMessage('⏹ Generation stopped.', 'bot', 'system');
            // The server saves the partial answer with a "(generation stopped)" note;
            // re-sync the conversation once it has had a moment to finish.
            setTimeout(() => { if (currentSessionId) loadSessionMessages(currentSessionId); loadHistory(); }, 1500);
        } else {
            addChatMessage("❌ Backend connection error.", 'bot', 'system');
        }
    } finally {
        hideThinkingIndicator();
        isGenerating = false;
        currentAbort = null;
        input.disabled = false;
        if (sendBtn) sendBtn.disabled = false;
        if (stopBtn) stopBtn.hidden = true;
        input.focus();
    }
}

function stopGeneration() {
    if (currentAbort) {
        const stopBtn = document.getElementById('stopButton');
        if (stopBtn) stopBtn.disabled = true;
        currentAbort.abort();
    }
}

async function regenerateLast() {
    if (isGenerating) return;
    const users = [...document.querySelectorAll('#chatMessages .message-user')];
    const last = users[users.length - 1];
    const text = last && last.dataset.raw ? last.dataset.raw : '';
    if (!text || !currentSessionId) return;
    await runChat(text, { regenerate: true, addUserBubble: false, reloadAfter: true });
}

function editLastUser() {
    if (isGenerating || !currentSessionId) return;
    const users = [...document.querySelectorAll('#chatMessages .message-user')];
    const el = users[users.length - 1];
    if (!el || el.querySelector('.msg-edit')) return;
    const raw = el.dataset.raw || '';
    const content = el.querySelector('.message-content') || el;
    const original = [...content.childNodes];
    const box = document.createElement('div');
    box.className = 'msg-edit';
    const ta = document.createElement('textarea');
    ta.value = raw;
    ta.rows = Math.min(6, Math.max(2, Math.ceil(raw.length / 60)));
    const save = document.createElement('button');
    save.className = 'btn btn-primary';
    save.textContent = 'Save & regenerate';
    const cancel = document.createElement('button');
    cancel.className = 'btn btn-secondary';
    cancel.textContent = 'Cancel';
    const restore = () => { box.remove(); original.forEach(n => content.appendChild(n)); refreshMessageActions(); };
    cancel.addEventListener('click', restore);
    save.addEventListener('click', async () => {
        const text = ta.value.trim();
        if (!text) return;
        box.remove();
        original.forEach(n => n.remove());
        await runChat(text, { regenerate: true, addUserBubble: false, reloadAfter: true });
    });
    box.append(ta, save, cancel);
    original.forEach(n => n.remove());
    content.appendChild(box);
    document.querySelectorAll('#chatMessages .msg-actions').forEach(n => n.remove());
    ta.focus();
}

// Edit / Regenerate buttons live on the newest user + assistant messages only.
function refreshMessageActions() {
    document.querySelectorAll('#chatMessages .msg-actions').forEach(n => n.remove());
    if (!me) return;
    const users = [...document.querySelectorAll('#chatMessages .message-user')];
    const bots = [...document.querySelectorAll('#chatMessages .message-bot')].filter(b => !b.classList.contains('welcome'));
    const lastUser = users[users.length - 1];
    const lastBot = bots[bots.length - 1];
    if (lastUser) {
        const bar = document.createElement('div');
        bar.className = 'msg-actions';
        const btn = document.createElement('button');
        btn.textContent = '✏️ Edit';
        btn.title = 'Edit this prompt and regenerate the answer';
        btn.addEventListener('click', editLastUser);
        bar.appendChild(btn);
        (lastUser.querySelector('.message-content') || lastUser).appendChild(bar);
    }
    if (lastBot && !lastBot.querySelector('.message-system')) {
        const bar = document.createElement('div');
        bar.className = 'msg-actions';
        const btn = document.createElement('button');
        btn.textContent = '🔄 Regenerate';
        btn.title = 'Generate a fresh answer to the last prompt';
        btn.addEventListener('click', regenerateLast);
        bar.appendChild(btn);
        (lastBot.querySelector('.message-content') || lastBot).appendChild(bar);
    }
}

// Read Server-Sent Events from /chat/stream: show tokens as they arrive in a
// temporary bubble, then return the final reply (sources, agent, trace id).
async function readAnswerStream(res) {
    const container = document.getElementById('chatMessages');
    let bubble = null, textNode = null, final = null, buffer = '';
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    try {
        for (;;) {
            const { value, done } = await reader.read();
            if (done) break;
            buffer += decoder.decode(value, { stream: true });
            let cut;
            while ((cut = buffer.indexOf('\n\n')) >= 0) {
                const block = buffer.slice(0, cut);
                buffer = buffer.slice(cut + 2);
                const event = (block.match(/^event: (.*)$/m) || [])[1];
                const dataLine = (block.match(/^data: (.*)$/m) || [])[1];
                if (!event || dataLine === undefined) continue;
                const data = JSON.parse(dataLine);
                if (event === 'token') {
                    if (!bubble) {
                        hideThinkingIndicator();
                        bubble = document.createElement('div');
                        bubble.className = 'message message-bot streaming';
                        const content = document.createElement('div');
                        content.className = 'message-content';
                        textNode = document.createTextNode('');
                        content.appendChild(textNode);
                        bubble.appendChild(content);
                        container.appendChild(bubble);
                    }
                    textNode.data += data;            // text only: safe from XSS
                    container.scrollTop = container.scrollHeight;
                } else if (event === 'done') {
                    final = data;
                }
            }
        }
    } catch (err) {
        if (bubble) bubble.remove();               // aborted/stream broke: drop the temp bubble
        throw err;
    }
    if (bubble) bubble.remove();               // replaced by the full message with citations
    return final;
}

// ========== CONVERSATION HISTORY (server-loaded) ==========
function clearMessagesExceptWelcome() {
    const container = document.getElementById('chatMessages');
    while (container.children.length > 1) container.lastElementChild.remove();
}

async function loadHistory() {
    const listEl = document.getElementById('historyList');
    if (!listEl || !me) return;
    try {
        const res = await fetch(`${API_BASE}/sessions${workspaceQuery()}`, { credentials: 'same-origin' });
        if (!res.ok) return;
        const sessions = await res.json();
        listEl.replaceChildren();
        if (!sessions.length) {
            const empty = document.createElement('div');
            empty.className = 'history-empty';
            empty.textContent = 'No conversations yet.';
            listEl.appendChild(empty);
            return;
        }
        sessions.forEach(s => {
            const item = document.createElement('div');
            item.className = `history-item${s.id === currentSessionId ? ' active' : ''}`;
            const title = document.createElement('span');
            title.className = 'h-title';
            title.textContent = s.title || '(untitled)';
            title.title = s.title || '';
            const meta = document.createElement('span');
            meta.className = 'h-meta';
            const when = s.updated_at ? new Date(s.updated_at * 1000).toLocaleString() : '';
            meta.textContent = `${s.messages || 0} msgs · ${when}`;
            const del = document.createElement('button');
            del.className = 'history-del';
            del.textContent = '🗑';
            del.title = 'Delete conversation';
            del.addEventListener('click', async (ev) => {
                ev.stopPropagation();
                if (!confirm('Delete this conversation?')) return;
                const r = await fetch(`${API_BASE}/sessions/${encodeURIComponent(s.id)}`, {
                    method: 'DELETE', credentials: 'same-origin'
                });
                if (r.ok && s.id === currentSessionId) {
                    newChat();
                } else {
                    loadHistory();
                }
            });
            item.addEventListener('click', () => openSession(s.id));
            item.append(title, meta, del);
            listEl.appendChild(item);
        });
    } catch (e) { /* history is best-effort */ }
}

async function loadSessionMessages(sessionId) {
    if (!sessionId) return false;
    try {
        const res = await fetch(`${API_BASE}/sessions/${encodeURIComponent(sessionId)}`, { credentials: 'same-origin' });
        if (!res.ok) return false;
        const data = await res.json();
        clearMessagesExceptWelcome();
        chatLog = [];
        for (const m of data.messages || []) {
            if (m.role === 'user') {
                addChatMessage(m.content, 'user');
            } else {
                addChatMessage(m.content, 'bot', m.mode || 'general', null, m.sources || [],
                               Boolean(m.cached), { agent: m.agent, trace_id: m.trace_id });
            }
        }
        if (data.title) {
            const firstUser = (data.messages || []).find(m => m.role === 'user');
            if (firstUser) document.getElementById('chatInput').placeholder = 'Ask anything... (Press Enter to send)';
        }
        refreshMessageActions();
        return true;
    } catch (e) {
        return false;
    }
}

async function openSession(sessionId) {
    if (isGenerating) return;
    const ok = await loadSessionMessages(sessionId);
    if (!ok) {
        showSystemOutput('Could not load that conversation.');
        loadHistory();
        return;
    }
    currentSessionId = sessionId;
    if (me) localStorage.setItem(`ragSessionId:${me.id}`, sessionId);
    loadHistory();
}

async function restoreCurrentSession() {
    if (!currentSessionId) return;
    const ok = await loadSessionMessages(currentSessionId);
    if (!ok) {
        currentSessionId = null;
        if (me) localStorage.removeItem(`ragSessionId:${me.id}`);
    }
}

function toggleHistory() {
    const panel = document.getElementById('historyPanel');
    if (!panel) return;
    panel.hidden = !panel.hidden;
    if (!panel.hidden) loadHistory();
}

function newChat() {
    if (isGenerating) return;
    clearChat();
    loadHistory();
    document.getElementById('chatInput')?.focus();
}

async function shareChat() {
    if (!currentSessionId) {
        showSystemOutput('Ask a question first — then you can share the conversation.');
        return;
    }
    try {
        const res = await fetch(`${API_BASE}/sessions/${encodeURIComponent(currentSessionId)}/share`, {
            method: 'POST', credentials: 'same-origin'
        });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        const url = window.location.origin + data.path;
        let copied = false;
        try {
            if (navigator.clipboard && navigator.clipboard.writeText) {
                await navigator.clipboard.writeText(url);
                copied = true;
            }
        } catch (e) { /* clipboard may be unavailable */ }
        showSystemOutput(`${copied ? 'Read-only link copied: ' : 'Read-only link: '}${url}`);
        alert(`${copied ? 'Read-only link copied to clipboard:\n' : 'Read-only link:\n'}${url}`);
    } catch (e) {
        showSystemOutput(`Could not create a share link (${e.message}).`);
    }
}

// ========== CITATION / SOURCE PREVIEW ==========
function openSourcePreview(source) {
    const modal = document.getElementById('citeModal');
    if (!modal) return;
    const title = document.getElementById('citeTitle');
    const meta = document.getElementById('citeMeta');
    const body = document.getElementById('citeBody');
    const actions = document.getElementById('citeActions');
    title.textContent = source.file || source.url || 'Source';
    const parts = [];
    if (source.n) parts.push(`[${source.n}]`);
    if (source.page_start != null) parts.push(pageLabel(source).replace(/^,\s*/, ''));
    if (source.section) parts.push(source.section);
    if (typeof source.score === 'number') parts.push(`relevance ${source.score.toFixed(2)}`);
    if (typeof source.distance === 'number') parts.push(`distance ${source.distance}`);
    meta.textContent = parts.join(' · ') || (source.doc_id || '');
    actions.replaceChildren();
    if (source.url && /^https?:\/\//i.test(source.url)) {
        const link = document.createElement('a');
        link.className = 'btn btn-secondary';
        link.href = source.url;
        link.target = '_blank';
        link.rel = 'noopener';
        link.textContent = 'Open page ↗';
        actions.appendChild(link);
    }
    if (source.doc_id && source.doc_id !== 'web') {
        const btn = document.createElement('button');
        btn.className = 'btn btn-secondary';
        btn.textContent = 'View in document';
        btn.addEventListener('click', async () => {
            body.textContent = 'Loading document…';
            try {
                const res = await fetch(`${API_BASE}/upload/documents/${encodeURIComponent(source.doc_id)}/text`,
                                        { credentials: 'same-origin' });
                if (!res.ok) throw new Error(`HTTP ${res.status}`);
                const data = await res.json();
                const text = data.text || '';
                body.textContent = text.length > 50000
                    ? text.slice(0, 50000) + `\n\n… truncated at 50000 characters (${text.length} total)`
                    : text;
            } catch (e) {
                body.textContent = `Could not load the document text (${e.message}).`;
            }
        });
        actions.appendChild(btn);
    }
    body.textContent = source.chunk || (source.url
        ? 'Web result — open the page for the full content.'
        : 'Excerpt not stored for this message — use "View in document" to read the source.');
    modal.hidden = false;
}

function closeCiteModal() {
    const modal = document.getElementById('citeModal');
    if (modal) modal.hidden = true;
}

// ========== UI RENDERING ==========
function addChatMessage(text, sender, mode = 'general', responseTime = null, sources = [], cached = false, meta = {}) {
    const container = document.getElementById('chatMessages');
    const msgDiv = document.createElement('div');
    msgDiv.className = `message message-${sender}`;
    if (sender === 'user') msgDiv.dataset.raw = text.trim();

    const contentDiv = document.createElement('div');
    contentDiv.className = 'message-content';

    const cleanText = text.trim();
    chatLog.push({ time: new Date().toISOString(), sender, mode, text: cleanText, cached, sources });

    if (sender === 'bot') {
        updateChatModeIndicator(mode);
        const icon = document.createElement('span');
        icon.className = `mode-indicator mode-${mode === 'rag' || mode === 'library' ? 'doc' : 'gen'}`;
        icon.textContent = { rag: '📄', library: '📚', web: '🌐', tool: '🧮' }[mode] || '💬';
        // The groundedness disclaimer lives here, not in the answer text:
        // a tooltip on a small icon instead of a sentence in every message.
        icon.title = {
            rag: 'Answered from your documents',
            library: 'From your document library',
            web: 'Answered from web search results — not from your documents',
            tool: 'Computed deterministically by a built-in tool (calculator / weather data)',
        }[mode] || 'General knowledge — not from your documents';
        contentDiv.appendChild(icon);
    }

    if (sender === 'bot' && meta.agent && meta.agent !== 'general') {
        const badge = document.createElement('span');
        badge.className = 'agent-badge';
        badge.textContent = `🤖 ${meta.agent}`;
        contentDiv.appendChild(badge);
    }

    const textSpan = document.createElement('span');
    textSpan.className = 'unicode-safe';
    renderWithCitations(textSpan, cleanText, sources); // text nodes only: safe from XSS
    contentDiv.appendChild(textSpan);

    if (sender === 'bot' && meta.rewritten_query) {
        const note = document.createElement('div');
        note.className = 'rewrite-note';
        note.textContent = `🔁 Searched as: "${meta.rewritten_query}"`;
        contentDiv.appendChild(note);
    }

    if (sender === 'bot' && (sources.length || cached)) {
        contentDiv.appendChild(buildSources(sources, cached));
    }

    if (sender === 'bot' && meta.trace_id) {
        contentDiv.appendChild(buildFeedback(meta.trace_id));
    }

    if (responseTime) {
        const timeDiv = document.createElement('div');
        timeDiv.className = 'response-time';
        timeDiv.textContent = `${responseTime}ms`;
        contentDiv.appendChild(timeDiv);
    }

    msgDiv.appendChild(contentDiv);
    container.appendChild(msgDiv);
    container.scrollTop = container.scrollHeight;
}

function buildSources(sources, cached) {
    const wrap = document.createElement('div');
    wrap.className = 'message-sources';

    if (sources.length) {
        const label = document.createElement('span');
        label.className = 'sources-label';
        label.textContent = 'Sources:';
        wrap.appendChild(label);

        sources.forEach((source) => {
            const chip = document.createElement('span');
            chip.className = 'source-chip';
            const name = source.file || source.url || source.doc_id || 'document';
            const num = source.n ? `[${source.n}] ` : '';
            chip.textContent = `${num}${name}${pageLabel(source)}`;
            if (source.n) chip.id = `cite-${source.n}-${chatLog.length}`;
            const score = typeof source.score === 'number' ? `relevance ${source.score.toFixed(2)}\n` : '';
            const url = source.url ? `${source.url}\n` : '';
            chip.title = `${url}${source.section ? source.section + '\n' : ''}${score}${source.chunk || ''}`;
            chip.addEventListener('click', () => openSourcePreview(source));
            wrap.appendChild(chip);
        });
    }

    if (cached) {
        const badge = document.createElement('span');
        badge.className = 'cache-badge';
        badge.textContent = '⚡ cached';
        wrap.appendChild(badge);
    }

    return wrap;
}

function updateChatModeIndicator(mode) {
    const el = document.getElementById('chatModeIndicator');
    if (!el) return;
    const labels = { rag: '📄 Document Mode', library: '📚 Library', web: '🌐 Web Mode',
                     tool: '🧮 Tool Mode', general: '💬 General Mode' };
    const tips = {
        rag: 'The last answer used excerpts from your documents',
        library: 'The last answer came from your document library',
        web: 'The last answer used live web search results, not your documents',
        tool: 'The last answer was computed by a built-in tool (calculator / weather data), not your documents',
        general: 'The last answer came from general knowledge, not your documents',
    };
    el.className = `mode-indicator ${mode === 'rag' || mode === 'library' ? 'mode-doc' : 'mode-gen'}`;
    el.textContent = labels[mode] || labels.general;
    el.title = tips[mode] || tips.general;
}

function recordResponseTime(ms) {
    responseTimes.push(ms);
    if (responseTimes.length > 10) responseTimes.shift();
    const avg = Math.round(responseTimes.reduce((a, b) => a + b, 0) / responseTimes.length);
    const label = document.getElementById('avgResponse');
    if (label) label.textContent = `${avg}ms`;
}

// ========== HELPER UI FUNCTIONS ==========
function displayFileList() {
    const fileList = document.getElementById('fileList');
    fileList.innerHTML = '';
    uploadQueue.forEach((file, index) => {
        const item = document.createElement('div');
        item.className = 'file-item';
        item.innerHTML = `
            <div class="file-info">
                <div class="file-name">${file.name}</div>
            </div>
            <div class="file-status status-pending" id="status-${index}">Pending</div>
        `;
        fileList.appendChild(item);
    });
}

async function loadDocumentLibrary() {
    const listEl = document.getElementById('docList');
    const docCount = document.getElementById('docCount');
    try {
        const res = await fetch(`${API_BASE}/upload/documents${workspaceQuery()}`, { credentials: 'same-origin' });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        const docs = data.documents || [];
        lastDocs = docs;
        if (docCount) docCount.textContent = docs.length;
        renderDocumentList(docs, listEl);
        loadActiveJobs();
    } catch (e) {
        console.error("Library load failed", e);
        if (listEl) {
            listEl.textContent = '';
            const row = document.createElement('div');
            row.className = 'doc-row';
            const icon = document.createElement('div');
            icon.className = 'doc-icon';
            icon.textContent = '⚠️';
            const body = document.createElement('div');
            body.className = 'doc-body';
            const title = document.createElement('h3');
            title.textContent = 'Could not load documents';
            const hint = document.createElement('div');
            hint.className = 'doc-meta';
            hint.textContent = 'Check that the backend is running, then refresh the page.';
            body.append(title, hint);
            row.append(icon, body);
            listEl.appendChild(row);
        }
    } finally {
        updateTotalChunks();
    }
}

const DOC_ICONS = { pdf: '📕', docx: '📘', txt: '📄', md: '📝', csv: '📊', xlsx: '📗', pptx: '📙', html: '🌐', htm: '🌐' };

// Background ingestion jobs still queued/processing in this workspace: show
// them at the top of the library and refresh until they finish.
let activeJobsTimer = null;
async function loadActiveJobs() {
    const listEl = document.getElementById('docList');
    if (!listEl) return;
    clearTimeout(activeJobsTimer);
    try {
        const res = await fetch(`${API_BASE}/upload/jobs?active=1${currentWorkspaceId ? `&workspace_id=${encodeURIComponent(currentWorkspaceId)}` : ''}`,
                                { credentials: 'same-origin' });
        if (!res.ok) return;
        const jobs = await res.json();
        listEl.querySelectorAll('.job-row').forEach(row => row.remove());
        if (!jobs.length) return;
        const rows = jobs.map(job => {
            const row = document.createElement('div');
            row.className = 'doc-row job-row';
            const icon = document.createElement('div');
            icon.className = 'doc-icon';
            icon.textContent = '⏳';
            const body = document.createElement('div');
            body.className = 'doc-body';
            const title = document.createElement('h3');
            title.textContent = job.filename || job.document_id;
            const meta = document.createElement('div');
            meta.className = 'doc-meta';
            meta.textContent = `Indexing · ${job.stage || job.status} ${Math.round(job.progress || 0)}%`;
            body.append(title, meta);
            row.append(icon, body);
            return row;
        });
        listEl.prepend(...rows);
        activeJobsTimer = setTimeout(loadDocumentLibrary, 2000);
    } catch (e) { /* the library load already reports outages */ }
}

function renderDocumentList(docs, container) {
    if (!container) return;
    container.innerHTML = '';

    if (!docs.length) {
        const empty = document.createElement('div');
        empty.className = 'doc-row';
        const icon = document.createElement('div');
        icon.className = 'doc-icon';
        icon.textContent = '📂';
        const body = document.createElement('div');
        body.className = 'doc-body';
        const title = document.createElement('h3');
        title.textContent = 'No documents yet';
        const hint = document.createElement('div');
        hint.className = 'doc-meta';
        hint.textContent = 'Upload a file above to get started';
        body.append(title, hint);
        empty.append(icon, body);
        container.appendChild(empty);
        return;
    }

    for (const doc of docs) {
        const row = document.createElement('div');
        row.className = 'doc-row';

        const icon = document.createElement('div');
        icon.className = 'doc-icon';
        icon.textContent = DOC_ICONS[doc.file_type] || '📄';

        const body = document.createElement('div');
        body.className = 'doc-body';

        // Real title when we could extract one; filename is the small fallback.
        const title = document.createElement('h3');
        title.textContent = doc.title || doc.filename || doc.document_id;
        if (doc.title) title.title = doc.filename || '';
        body.appendChild(title);

        if (doc.title && doc.filename) {
            const fname = document.createElement('div');
            fname.className = 'doc-fname';
            fname.textContent = doc.filename;
            body.appendChild(fname);
        }

        const meta = document.createElement('div');
        meta.className = 'doc-meta';
        const chunks = doc.total_chunks ?? 0;
        const parts = [`${chunks} chunk${chunks === 1 ? '' : 's'}`];
        if (doc.file_size) parts.push(formatBytes(doc.file_size));
        if (doc.page_count) parts.push(`${doc.page_count} page${doc.page_count === 1 ? '' : 's'}`);
        if (doc.upload_time) {
            const d = new Date(doc.upload_time);
            if (!isNaN(d)) parts.push(d.toLocaleDateString());
        }
        meta.textContent = parts.join(' · ');
        body.appendChild(meta);

        if (doc.preview) {
            const snippet = document.createElement('div');
            snippet.className = 'doc-snippet';
            snippet.textContent = doc.preview;
            body.appendChild(snippet);
        }

        const tags = document.createElement('div');
        tags.className = 'doc-tags';
        const typeBadge = document.createElement('span');
        typeBadge.className = 'doc-badge type';
        typeBadge.textContent = (doc.file_type || '?').toUpperCase();
        tags.appendChild(typeBadge);
        if (doc.section) {
            const secBadge = document.createElement('span');
            secBadge.className = 'doc-badge section';
            secBadge.textContent = `📑 ${doc.section}`;
            secBadge.title = doc.section;
            tags.appendChild(secBadge);
        }
        if (doc.agent && doc.agent !== 'general') {
            const agentBadge = document.createElement('span');
            agentBadge.className = 'doc-badge agent';
            agentBadge.textContent = `🤖 ${agentsMap[doc.agent] || doc.agent}`;
            tags.appendChild(agentBadge);
        }
        if (doc.source_url && /^https?:\/\//i.test(doc.source_url)) {
            const sourceBadge = document.createElement('a');
            sourceBadge.className = 'doc-badge section';
            sourceBadge.href = doc.source_url;
            sourceBadge.target = '_blank';
            sourceBadge.rel = 'noopener';
            sourceBadge.textContent = '🌐 source';
            sourceBadge.title = doc.source_url;
            tags.appendChild(sourceBadge);
        }
        body.appendChild(tags);

        const actions = document.createElement('div');
        actions.className = 'doc-row-actions';
        const viewBtn = document.createElement('button');
        viewBtn.className = 'doc-btn-view';
        viewBtn.textContent = 'View';
        viewBtn.addEventListener('click', () => openDocPreview(doc));
        const deleteBtn = document.createElement('button');
        deleteBtn.className = 'doc-btn-del';
        deleteBtn.textContent = 'Delete';
        deleteBtn.addEventListener('click', () => deleteDocument(doc.document_id));
        actions.append(viewBtn, deleteBtn);

        row.append(icon, body, actions);
        container.appendChild(row);
    }
}

// ========== DOCUMENT PREVIEW MODAL ==========
const PREVIEW_LIMIT = 50000;   // chars shown in the modal before truncating

async function openDocPreview(doc) {
    const modal = document.getElementById('docModal');
    const titleEl = document.getElementById('docModalTitle');
    const fileEl = document.getElementById('docModalFile');
    const textEl = document.getElementById('docModalText');
    if (!modal || !textEl) return;

    titleEl.textContent = doc.title || doc.filename || doc.document_id;
    fileEl.textContent = doc.filename || '';
    textEl.textContent = 'Loading…';
    modal.hidden = false;

    try {
        const res = await fetch(`${API_BASE}/upload/documents/${encodeURIComponent(doc.document_id)}/text`, { credentials: 'same-origin' });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        const text = data.text || '';
        textEl.textContent = text.length > PREVIEW_LIMIT
            ? text.slice(0, PREVIEW_LIMIT) + `\n\n… truncated at ${PREVIEW_LIMIT} characters (${text.length} total)`
            : text;
    } catch (e) {
        textEl.textContent = `Could not load the document text (${e.message}).`;
    }
}

function closeDocModal() {
    const modal = document.getElementById('docModal');
    if (modal) modal.hidden = true;
}

async function deleteDocument(documentId) {
    if (!documentId || !confirm('Delete this document and its indexed chunks?')) return;
    try {
        const del = (key) => fetch(`${API_BASE}/upload/documents/${encodeURIComponent(documentId)}`, {
            method: 'DELETE', credentials: 'same-origin', headers: key ? { 'X-Admin-Key': key } : {}
        });
        let res = await del(sessionStorage.getItem('adminKey'));
        if (res.status === 401) {
            // Deleting needs the admin key once ADMIN_API_KEY is set on the backend.
            const key = prompt('Admin key needed to delete documents:');
            if (!key) return;
            res = await del(key);
            if (res.ok) sessionStorage.setItem('adminKey', key);
        }
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        await loadDocumentLibrary();
    } catch (e) {
        console.error("Delete failed", e);
        alert(`Could not delete the document (${e.message}).`);
    }
}

async function updateTotalChunks() {
    try {
        const res = await fetch(`${API_BASE}/health`);
        if (!res.ok) return;
        const data = await res.json();
        const el = document.getElementById('totalChunks');
        if (el && data.chroma_count !== undefined) el.textContent = data.chroma_count;
    } catch (e) { /* the connection badge already reports outages */ }
}

function formatBytes(bytes) {
    if (!bytes) return '';
    const units = ['B', 'KB', 'MB', 'GB'];
    let value = bytes;
    let unit = 0;
    while (value >= 1024 && unit < units.length - 1) {
        value /= 1024;
        unit++;
    }
    return `${value.toFixed(unit === 0 ? 0 : 1)} ${units[unit]}`;
}

function showThinkingIndicator() { document.getElementById('statusIndicator').style.display = 'flex'; }
function hideThinkingIndicator() { document.getElementById('statusIndicator').style.display = 'none'; }

// Placeholders for Drag & Drop setup (as per previous logic)
function setupDragAndDrop() {
    const zone = document.getElementById('uploadZone');
    if (!zone) return;
    zone.addEventListener('dragover', (e) => { e.preventDefault(); zone.classList.add('dragover'); });
    zone.addEventListener('dragleave', () => zone.classList.remove('dragover'));
    zone.addEventListener('drop', (e) => {
        e.preventDefault();
        zone.classList.remove('dragover');
        handleFiles(e.dataTransfer.files);
    });
    zone.addEventListener('click', (e) => {
        if (e.target.closest('button')) return;   // the buttons inside handle themselves
        document.getElementById('fileInput').click();
    });
}

function setupFileInputs() {
    ['fileInput', 'folderInput'].forEach(id => {
        const input = document.getElementById(id);
        if (input) input.addEventListener('change', (e) => { handleFiles(e.target.files); e.target.value = ''; });
    });
}

// ========== UPLOAD BUTTONS ==========
function selectFiles(e) { e?.stopPropagation?.(); document.getElementById('fileInput')?.click(); }
function selectFolder(e) { e?.stopPropagation?.(); document.getElementById('folderInput')?.click(); }

function clearUploadQueue() {
    uploadQueue = [];
    displayFileList();
    showSystemOutput('Upload queue cleared.');
}

function uploadTestDocument() {
    const text = 'Test document. Ibuprofen typical adult dose is 200-400 mg every 4 to 6 hours.';
    handleFiles([new File([text], `test-${Date.now()}.txt`, { type: 'text/plain' })]);
}

async function checkUploadStatus() {
    await loadDocumentLibrary();
    try {
        const data = await (await fetch(`${API_BASE}/upload/documents${workspaceQuery()}`, { credentials: 'same-origin' })).json();
        showSystemOutput(`${data.total_documents} document(s) indexed.`);
    } catch (e) {
        showSystemOutput('Could not reach the backend.');
    }
}

function quickQuestion(question) {
    const input = document.getElementById('chatInput');
    if (!input || input.disabled) return;
    input.value = question;
    sendMessage();
}
// ========== SYSTEM PANEL ==========
function showSystemOutput(text) {
    const out = document.getElementById('systemOutput');
    out.style.display = 'block';
    out.textContent = text;
}

// Health Check: ask the backend for its status and show the reply.
async function healthCheck() {
    showSystemOutput('Checking backend...');
    try {
        const res = await fetch(`${API_BASE}/health`);
        const data = await res.json();
        const uptime = Math.round(data.uptime || 0);
        showSystemOutput(
            `Status: ${data.status} (HTTP ${res.status})
` +
            `Stored chunks: ${data.chroma_count}
` +
            `Uptime: ${Math.floor(uptime / 3600)}h ${Math.floor(uptime / 60) % 60}m ${uptime % 60}s`
        );
        checkBackendConnection();
    } catch (err) {
        showSystemOutput(`Backend unreachable: ${err.message}`);
    }
}

function pageLabel(source) {
    if (source.page_start == null) return '';
    return source.page_end && source.page_end !== source.page_start
        ? `, pp. ${source.page_start}-${source.page_end}` : `, p. ${source.page_start}`;
}

// Turn "[1]" in the answer into a small marker that shows its source on hover.
function renderWithCitations(target, text, sources) {
    const byNumber = Object.fromEntries((sources || []).filter(s => s.n).map(s => [s.n, s]));
    text.split(/(\[\d+\])/g).forEach(part => {
        const m = part.match(/^\[(\d+)\]$/);
        if (m && byNumber[m[1]]) {
            const s = byNumber[m[1]];
            const sup = document.createElement('sup');
            sup.className = 'citation';
            sup.textContent = `[${m[1]}]`;
            sup.title = `${s.file || s.url || 'document'}${pageLabel(s)}${s.section ? ' - ' + s.section : ''}${s.url ? ' · ' + s.url : ''}`;
            sup.addEventListener('click', () => openSourcePreview(s));
            target.appendChild(sup);
        } else {
            target.appendChild(document.createTextNode(part));
        }
    });
}

function buildFeedback(traceId) {
    const bar = document.createElement('div');
    bar.className = 'feedback-bar';
    [['👍', 1], ['👎', -1]].forEach(([icon, rating]) => {
        const btn = document.createElement('button');
        btn.className = 'feedback-btn';
        btn.textContent = icon;
        btn.title = rating > 0 ? 'Good answer' : 'Bad answer';
        btn.addEventListener('click', async () => {
            const comment = rating < 0 ? (prompt('What was wrong? (optional)') || '') : '';
            await fetch(`${API_BASE}/feedback`, {
                method: 'POST', credentials: 'same-origin', headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ trace_id: traceId, rating, comment })
            });
            bar.querySelectorAll('button').forEach(b => b.disabled = true);
            btn.classList.add('chosen');
        });
        bar.appendChild(btn);
    });
    const link = document.createElement('a');
    link.className = 'trace-link';
    link.href = `admin.html#trace=${traceId}`;
    link.target = '_blank';
    link.rel = 'noopener';
    link.textContent = 'trace';
    bar.appendChild(link);
    return bar;
}

// Clear Chat: remove all messages except the welcome message.
function clearChat() {
    const container = document.getElementById('chatMessages');
    while (container.children.length > 1) container.lastElementChild.remove();
    chatLog = [];
    currentSessionId = null;                     // the next message starts a new session
    if (me) localStorage.removeItem(`ragSessionId:${me.id}`);
    updateChatModeIndicator('general');
    refreshMessageActions();
    showSystemOutput('Chat cleared.');
}

// Export Chat: download the conversation as a JSON file.
function exportConversation() {
    if (!chatLog.length) {
        showSystemOutput('Nothing to export yet.');
        return;
    }
    const blob = new Blob([JSON.stringify(chatLog, null, 2)], { type: 'application/json' });
    const link = document.createElement('a');
    link.href = URL.createObjectURL(blob);
    link.download = `chat-${new Date().toISOString().slice(0, 19).replace(/:/g, '-')}.json`;
    link.click();
    URL.revokeObjectURL(link.href);
    showSystemOutput(`Exported ${chatLog.length} message(s).`);
}

// Toggle Debug: show or hide the full details of the last answer.
function toggleDebug() {
    const out = document.getElementById('systemOutput');
    if (out.style.display === 'block') {
        out.style.display = 'none';
        return;
    }
    const lastBot = [...chatLog].reverse().find(m => m.sender === 'bot');
    showSystemOutput(lastBot
        ? `Last answer (debug):
${JSON.stringify(lastBot, null, 2)}`
        : 'Debug: no answers yet.');
}
