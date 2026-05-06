// Local Agentic Search AI — frontend.
// Speaks the same JSON event protocol that orchestrator.py emits.

const $ = (sel) => document.querySelector(sel);
const chat = $("#chat");
const form = $("#form");
const input = $("#input");
const sendBtn = $("#send");
const phaseEl = $("#phase");
const planEl = $("#plan");
const sourcesEl = $("#sources");
const findingsEl = $("#findings");
const wsStatus = $("#ws-status");
const modelStatus = $("#model-status");

let ws = null;
let currentAssistantBubble = null;

// ---------------- Health ----------------
fetch("/health")
  .then((r) => r.json())
  .then((j) => {
    modelStatus.textContent = j.model_loaded
      ? "model: 学習済み"
      : "model: 未学習 (抽出モード)";
    modelStatus.classList.add(
      j.model_loaded ? "text-emerald-300" : "text-amber-300"
    );
  })
  .catch(() => {
    modelStatus.textContent = "model: 不明";
  });

// ---------------- WebSocket ----------------
function connect() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${proto}://${location.host}/ws/chat`);
  ws.onopen = () => {
    wsStatus.textContent = "ws: 接続済";
    wsStatus.classList.add("text-emerald-300");
  };
  ws.onclose = () => {
    wsStatus.textContent = "ws: 切断";
    wsStatus.classList.remove("text-emerald-300");
    wsStatus.classList.add("text-rose-300");
    setTimeout(connect, 1500);
  };
  ws.onerror = () => {
    wsStatus.textContent = "ws: エラー";
  };
  ws.onmessage = (ev) => {
    let msg;
    try {
      msg = JSON.parse(ev.data);
    } catch {
      return;
    }
    handleEvent(msg);
  };
}
connect();

// ---------------- UI ----------------
function appendUser(text) {
  const wrap = document.createElement("div");
  wrap.className = "flex justify-end";
  const b = document.createElement("div");
  b.className = "bubble bubble-user";
  b.textContent = text;
  wrap.appendChild(b);
  chat.appendChild(wrap);
  chat.scrollTop = chat.scrollHeight;
}

function startAssistant() {
  const wrap = document.createElement("div");
  wrap.className = "flex justify-start";
  const b = document.createElement("div");
  b.className = "bubble bubble-assistant";
  b.innerHTML = '<span class="spinner"></span><span class="text-slate-400 text-sm">思考中...</span>';
  wrap.appendChild(b);
  chat.appendChild(wrap);
  chat.scrollTop = chat.scrollHeight;
  currentAssistantBubble = b;
  currentAssistantBubble.dataset.text = "";
}

function appendAssistantToken(text) {
  if (!currentAssistantBubble) return;
  if (currentAssistantBubble.dataset.text === "") {
    currentAssistantBubble.innerHTML = "";
  }
  currentAssistantBubble.dataset.text += text;
  currentAssistantBubble.innerHTML = renderMarkdown(currentAssistantBubble.dataset.text);
  chat.scrollTop = chat.scrollHeight;
}

// Plain markdown renderer — Claude-chat style. We support headings,
// bold, lists, blockquotes, fenced code blocks, and inline code.
// No color-coded sections — the answer reads as one flowing bubble.
function renderMarkdown(src) {
  const lines = src.split("\n");
  const out = [];
  let listOpen = false;
  let listKind = null;     // 'ul' or 'ol'
  let inCode = false;
  let codeLang = "";
  let codeBuf = [];

  const closeList = () => {
    if (listOpen) {
      out.push(`</${listKind}>`);
      listOpen = false;
      listKind = null;
    }
  };
  const openList = (kind) => {
    if (!listOpen || listKind !== kind) {
      closeList();
      out.push(`<${kind}>`);
      listOpen = true;
      listKind = kind;
    }
  };

  for (const raw of lines) {
    const line = raw.replace(/\s+$/, "");

    // Fenced code blocks ``` lang
    const fenceMatch = line.match(/^```\s*(\w+)?\s*$/);
    if (fenceMatch) {
      if (inCode) {
        out.push(
          `<pre><code class="lang-${escapeHtml(codeLang)}">` +
          escapeHtml(codeBuf.join("\n")) +
          "</code></pre>"
        );
        inCode = false;
        codeLang = "";
        codeBuf = [];
      } else {
        closeList();
        inCode = true;
        codeLang = fenceMatch[1] || "";
      }
      continue;
    }
    if (inCode) {
      codeBuf.push(line);
      continue;
    }

    // Bullet / numbered list
    const bulletMatch = line.match(/^\s*[-*]\s+(.*)$/);
    if (bulletMatch) {
      openList("ul");
      out.push(`<li>${inline(bulletMatch[1])}</li>`);
      continue;
    }
    const numberedMatch = line.match(/^\s*\d+\.\s+(.*)$/);
    if (numberedMatch) {
      openList("ol");
      out.push(`<li>${inline(numberedMatch[1])}</li>`);
      continue;
    }

    // Headings
    if (line.startsWith("### ")) {
      closeList();
      out.push(`<h3>${inline(line.slice(4))}</h3>`);
      continue;
    }
    if (line.startsWith("## ")) {
      closeList();
      out.push(`<h2>${inline(line.slice(3))}</h2>`);
      continue;
    }
    if (line.startsWith("#### ")) {
      closeList();
      out.push(`<h4>${inline(line.slice(5))}</h4>`);
      continue;
    }

    // Blockquote
    if (line.startsWith("> ")) {
      closeList();
      out.push(`<blockquote>${inline(line.slice(2))}</blockquote>`);
      continue;
    }

    // Standalone bold-only line — render as a sub-heading so the
    // synthesizer's "**セ・リーグ**" labels visually pop without being
    // wrapped in a section card.
    const boldOnlyMatch = line.match(/^\s*\*\*([^*]+)\*\*\s*$/);
    if (boldOnlyMatch) {
      closeList();
      out.push(`<h4>${escapeHtml(boldOnlyMatch[1])}</h4>`);
      continue;
    }

    if (line === "") {
      closeList();
      continue;
    }

    closeList();
    out.push(`<p>${inline(line)}</p>`);
  }

  // Close any dangling list / code block on stream end (covers
  // mid-stream rendering).
  closeList();
  if (inCode && codeBuf.length) {
    out.push(
      `<pre><code class="lang-${escapeHtml(codeLang)}">` +
      escapeHtml(codeBuf.join("\n")) +
      "</code></pre>"
    );
  }
  return out.join("");
}

function inline(text) {
  let s = escapeHtml(text);
  // Bold
  s = s.replace(/\*\*(.+?)\*\*/g, '<b>$1</b>');
  // Italic (avoid matching **bold**)
  s = s.replace(/(^|[^*])\*([^*\n]+)\*/g, '$1<i>$2</i>');
  // Inline code: `xyz`
  s = s.replace(/`([^`]+)`/g, (_m, code) => `<code>${code}</code>`);
  // Citation chips kept tiny + non-intrusive.
  s = s.replace(/\[(#[0-9,#\s]+)\]/g,
    (_m, body) => `<span class="cite-chip">${body.replace(/\s/g, "")}</span>`);
  return s;
}

function setPhase(label, message) {
  phaseEl.innerHTML =
    `<span class="spinner"></span><b>${escapeHtml(label)}</b> — ${escapeHtml(message)}`;
}
function clearPhase() {
  phaseEl.innerHTML = "<span class='text-emerald-300'>完了</span>";
}

function renderPlan(subqueries) {
  planEl.innerHTML = "";
  subqueries.forEach((s, i) => {
    const li = document.createElement("li");
    li.className = "border border-slate-800 rounded-md p-2";
    li.innerHTML = `
      <div class="text-slate-200">${i + 1}. ${escapeHtml(s.text)}</div>
      <div class="text-slate-500 text-xs mt-0.5">${escapeHtml(s.rationale)}</div>`;
    planEl.appendChild(li);
  });
}

function renderSources(sources) {
  sourcesEl.innerHTML = "";
  sources.forEach((s) => {
    const li = document.createElement("li");
    li.className = "border border-slate-800 rounded-md p-2";
    const status = s.fetched
      ? '<span class="text-emerald-300 text-xs">取得済</span>'
      : s.error
      ? `<span class="text-rose-300 text-xs">${escapeHtml(s.error)}</span>`
      : '<span class="text-slate-400 text-xs">取得待ち</span>';
    li.innerHTML = `
      <div class="flex justify-between gap-2">
        <a href="${encodeURI(s.url)}" target="_blank" rel="noopener noreferrer"
           class="text-indigo-300 hover:underline text-sm">[#${s.id}] ${escapeHtml(s.title || s.url)}</a>
        ${status}
      </div>
      <div class="text-slate-500 text-xs mt-0.5">via「${escapeHtml(s.query)}」</div>
      <div class="text-slate-400 text-xs mt-1">${escapeHtml(s.content_preview || s.snippet || "")}</div>`;
    sourcesEl.appendChild(li);
  });
}

function renderFindings(findings) {
  findingsEl.innerHTML = "";
  if (!findings.length) {
    findingsEl.innerHTML =
      '<li class="text-slate-500 text-xs">複数ソースで一致する情報はありません。</li>';
    return;
  }
  findings.forEach((f) => {
    const li = document.createElement("li");
    li.className = "border border-slate-800 rounded-md p-2";
    const cites = f.source_ids.map((i) => `<span class="cite-chip">#${i}</span>`).join("");
    li.innerHTML = `
      <div class="flex items-center gap-2 mb-1">
        <span class="text-[0.65rem] px-2 py-0.5 rounded confidence-${f.confidence}">${f.confidence}</span>
        <span class="text-slate-500 text-xs">score ${f.score}</span>
      </div>
      <div class="text-slate-200 text-sm">${escapeHtml(f.sentence)}</div>
      <div class="mt-1">${cites}</div>`;
    findingsEl.appendChild(li);
  });
}

function escapeHtml(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

// ---------------- Event router ----------------
function handleEvent(msg) {
  const { type, data } = msg;
  switch (type) {
    case "status":
      setPhase(data.phase, data.message);
      break;
    case "plan":
      renderPlan(data.subqueries);
      break;
    case "sources":
    case "sources_updated":
      renderSources(data.sources);
      break;
    case "findings":
      renderFindings(data.findings);
      break;
    case "token":
      appendAssistantToken(data.text);
      break;
    case "error":
      if (currentAssistantBubble) {
        currentAssistantBubble.innerHTML =
          `<span class="text-rose-300">エラー: ${escapeHtml(data.message)}</span>`;
      }
      enableInput();
      break;
    case "done":
      clearPhase();
      enableInput();
      break;
  }
}

// ---------------- Form ----------------
function disableInput() {
  input.disabled = true;
  sendBtn.disabled = true;
}
function enableInput() {
  input.disabled = false;
  sendBtn.disabled = false;
  input.focus();
}

form.addEventListener("submit", (e) => {
  e.preventDefault();
  const q = input.value.trim();
  if (!q || !ws || ws.readyState !== WebSocket.OPEN) return;
  appendUser(q);
  input.value = "";
  startAssistant();
  planEl.innerHTML = "";
  sourcesEl.innerHTML = "";
  findingsEl.innerHTML = "";
  disableInput();
  ws.send(JSON.stringify({ question: q }));
});
