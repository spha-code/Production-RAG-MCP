// Read-only shared conversation page. Fetches /api/shared/<token> and renders
// it CSP-safely (textContent only, no innerHTML with server data).
const API_BASE = window.location.origin + '/api';

function showMessage(text) {
    const root = document.getElementById('sharedMessages');
    const msg = document.createElement('div');
    msg.className = 'message message-bot';
    const content = document.createElement('div');
    content.className = 'message-content system-note';
    content.textContent = text;
    msg.appendChild(content);
    root.replaceChildren(msg);
}

function renderCitations(target, text, sources) {
    const byNumber = Object.fromEntries((sources || []).filter(s => s.n).map(s => [s.n, s]));
    (text || '').split(/(\[\d+\])/g).forEach(part => {
        const m = part.match(/^\[(\d+)\]$/);
        if (m && byNumber[m[1]]) {
            const s = byNumber[m[1]];
            const sup = document.createElement('sup');
            sup.className = 'citation';
            sup.textContent = `[${m[1]}]`;
            sup.title = `${s.file || s.url || 'source'}${s.page_start != null ? ', p. ' + s.page_start : ''}`;
            target.appendChild(sup);
        } else {
            target.appendChild(document.createTextNode(part));
        }
    });
}

async function loadShared() {
    const root = document.getElementById('sharedMessages');
    const titleEl = document.getElementById('sharedTitle');
    const metaEl = document.getElementById('sharedMeta');
    const token = new URLSearchParams(window.location.search).get('t') || '';
    if (!token) {
        metaEl.textContent = 'Read-only conversation';
        showMessage('This link is missing its token.');
        return;
    }
    try {
        const res = await fetch(`${API_BASE}/shared/${encodeURIComponent(token)}`);
        if (!res.ok) {
            metaEl.textContent = 'Read-only conversation';
            showMessage(res.status === 404
                ? 'This shared conversation does not exist or the link was revoked.'
                : 'Could not load the shared conversation.');
            return;
        }
        const data = await res.json();
        titleEl.textContent = data.title || 'Shared conversation';
        metaEl.textContent = data.updated_at
            ? `Read-only conversation · last activity ${new Date(data.updated_at * 1000).toLocaleString()}`
            : 'Read-only conversation';
        root.replaceChildren();
        for (const m of data.messages || []) {
            const msg = document.createElement('div');
            msg.className = `message message-${m.role === 'user' ? 'user' : 'bot'}`;
            const content = document.createElement('div');
            content.className = 'message-content';
            if (m.role !== 'user') {
                const icon = document.createElement('span');
                icon.className = `mode-indicator mode-${m.mode === 'rag' || m.mode === 'library' ? 'doc' : 'gen'}`;
                icon.textContent = { rag: '📄', library: '📚', web: '🌐', tool: '🧮' }[m.mode] || '💬';
                icon.title = { rag: 'Answered from documents', library: 'From the document library',
                               web: 'Answered from web search results',
                               tool: 'Computed by a built-in tool (calculator / weather data)' }[m.mode]
                    || 'General knowledge — not from the documents';
                content.appendChild(icon);
            }
            const textSpan = document.createElement('span');
            textSpan.className = 'unicode-safe';
            renderCitations(textSpan, m.content, m.sources || []);
            content.appendChild(textSpan);
            const sources = m.sources || [];
            if (m.role !== 'user' && sources.length) {
                const wrap = document.createElement('div');
                wrap.className = 'message-sources';
                const label = document.createElement('span');
                label.className = 'sources-label';
                label.textContent = 'Sources:';
                wrap.appendChild(label);
                sources.forEach(s => {
                    if (s.url && /^https?:\/\//i.test(s.url)) {
                        const a = document.createElement('a');
                        a.className = 'source-chip';
                        a.href = s.url;
                        a.target = '_blank';
                        a.rel = 'noopener';
                        a.textContent = `${s.n ? `[${s.n}] ` : ''}${s.file || s.url}`;
                        wrap.appendChild(a);
                    } else {
                        const chip = document.createElement('span');
                        chip.className = 'source-chip';
                        chip.textContent = `${s.n ? `[${s.n}] ` : ''}${s.file || s.doc_id || 'document'}`;
                        wrap.appendChild(chip);
                    }
                });
                content.appendChild(wrap);
            }
            msg.appendChild(content);
            root.appendChild(msg);
        }
    } catch (e) {
        metaEl.textContent = 'Read-only conversation';
        showMessage('Could not load the shared conversation.');
    }
}

document.addEventListener('DOMContentLoaded', loadShared);
