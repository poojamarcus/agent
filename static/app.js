// Pomfret Assist front end: sends messages, reads the streamed answer (SSE over
// fetch), renders Markdown safely and shows the cited help-centre articles.
"use strict";

const SUPPORT_URL = "https://help.pomfret.cloud/en/pomfret/support-plans";
const $ = (id) => document.getElementById(id);
const log = $("log"), form = $("form"), input = $("input"), sendBtn = $("send");

let sessionId = sessionStorage.getItem("pomfret-session") || newId();
sessionStorage.setItem("pomfret-session", sessionId);
let busy = false;

function newId() {
  return (crypto.randomUUID ? crypto.randomUUID() : String(Math.random()).slice(2)).replace(/-/g, "");
}

// ---------------------------------------------------------------- markdown
// Everything is HTML-escaped first; only the formatting we generate is markup.
const esc = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");

function inline(s, sources) {
  s = esc(s);
  s = s.replace(/`([^`]+)`/g, "<code>$1</code>");
  s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  s = s.replace(/(^|[^*])\*([^*\s][^*]*)\*/g, "$1<em>$2</em>");
  s = s.replace(/(^|\W)_([^_]+)_(?=\W|$)/g, "$1<em>$2</em>");
  s = s.replace(/\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>');
  s = s.replace(/(^|[\s(])(https?:\/\/[^\s<)]+[^\s<).,;:])/g, '$1<a href="$2" target="_blank" rel="noopener">$2</a>');
  // citations [n] -> superscript link to that source
  s = s.replace(/\[(\d{1,3})\](?!\()/g, (m, n) => {
    const src = sources && sources.find((x) => x.n === Number(n));
    return src ? `<sup class="cite"><a href="${esc(src.url)}" target="_blank" rel="noopener" title="${esc(src.title)}">[${n}]</a></sup>` : m;
  });
  return s;
}

function markdown(md, sources) {
  const lines = md.replace(/\r/g, "").split("\n");
  let html = "", list = null, para = [];
  const flushPara = () => { if (para.length) { html += `<p>${para.map((l) => inline(l, sources)).join("<br>")}</p>`; para = []; } };
  const closeList = () => { if (list) { html += `</${list}>`; list = null; } };

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    let m;
    if (/^\s*$/.test(line)) { flushPara(); closeList(); continue; }
    if ((m = line.match(/^(#{1,6})\s+(.*)/))) {
      flushPara(); closeList();
      html += `<h4>${inline(m[2], sources)}</h4>`; continue;
    }
    if (/^\s*\|.*\|\s*$/.test(line)) {               // table
      flushPara(); closeList();
      const rows = [];
      while (i < lines.length && /^\s*\|.*\|\s*$/.test(lines[i])) rows.push(lines[i++]);
      i--;
      const cells = (r) => r.trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim());
      const body = rows.filter((r) => !/^\s*\|[\s:|-]+\|\s*$/.test(r));
      html += "<table>" + body.map((r, k) => "<tr>" + cells(r).map((c) =>
        k === 0 ? `<th>${inline(c, sources)}</th>` : `<td>${inline(c, sources)}</td>`).join("") + "</tr>").join("") + "</table>";
      continue;
    }
    if ((m = line.match(/^\s*(?:[-*•]|(\d+)[.)])\s+(.*)/))) { // lists
      flushPara();
      const type = m[1] ? "ol" : "ul";
      if (list !== type) { closeList(); html += `<${type}>`; list = type; }
      html += `<li>${inline(m[2], sources)}</li>`; continue;
    }
    closeList();
    para.push(line);
  }
  flushPara(); closeList();
  return html;
}

// ------------------------------------------------------------------- UI

function addMessage(role, html) {
  const wrap = document.createElement("div");
  wrap.className = `msg ${role}`;
  const bubble = document.createElement("div");
  bubble.className = "bubble";
  if (html !== undefined) bubble.innerHTML = html;
  wrap.appendChild(bubble);
  log.appendChild(wrap);
  scroll();
  return { wrap, bubble };
}

const scroll = () => { log.scrollTop = log.scrollHeight; };
const typing = '<div class="typing" aria-label="Assistant is typing"><span></span><span></span><span></span></div>';

function renderSources(wrap, sources) {
  if (!sources || !sources.length) return;
  const d = document.createElement("details");
  d.className = "sources";
  d.innerHTML = `<summary>Sources (${sources.length})</summary><ol>` + sources.map((s) =>
    `<li value="${s.n}"><a href="${esc(s.url)}" target="_blank" rel="noopener">${esc(s.title)}</a>` +
    (s.heading ? ` <span class="sec">· ${esc(s.heading)}</span>` : "") + "</li>").join("") + "</ol>";
  wrap.appendChild(d);
}

function renderHandoff(wrap) {
  const d = document.createElement("div");
  d.className = "handoff";
  d.innerHTML = `Need a person? Subscribed customers can raise a ticket in the Pomfret Support Ticket Portal. ` +
    `<a href="${SUPPORT_URL}" target="_blank" rel="noopener">See support plans &amp; response times →</a>`;
  wrap.appendChild(d);
}

async function ask(question) {
  if (busy || !question.trim()) return;
  busy = true; sendBtn.disabled = true;
  document.getElementById("chips")?.remove();
  addMessage("user").bubble.textContent = question;
  const { wrap, bubble } = addMessage("bot", typing);

  let text = "", sources = [], gotText = false;
  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: sessionId, message: question }),
    });
    if (!res.ok || !res.body) throw new Error(`Server error ${res.status}`);
    const reader = res.body.getReader();
    const dec = new TextDecoder();
    let buf = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let idx;
      while ((idx = buf.indexOf("\n\n")) >= 0) {
        const raw = buf.slice(0, idx); buf = buf.slice(idx + 2);
        if (!raw.startsWith("data: ")) continue;
        const ev = JSON.parse(raw.slice(6));
        if (ev.type === "sources") sources = ev.sources;
        else if (ev.type === "text") {
          text += ev.text; gotText = true;
          bubble.innerHTML = markdown(text, sources); scroll();
        } else if (ev.type === "error") {
          wrap.classList.add("error");
          bubble.textContent = ev.text;
        } else if (ev.type === "done") {
          if (gotText) bubble.innerHTML = markdown(text, sources);
          renderSources(wrap, ev.sources);
          if (ev.escalate) renderHandoff(wrap);
          scroll();
        }
      }
    }
    if (!gotText && !wrap.classList.contains("error")) bubble.textContent = "(no answer)";
  } catch (err) {
    wrap.classList.add("error");
    bubble.textContent = `Sorry, something went wrong: ${err.message}`;
  } finally {
    busy = false; sendBtn.disabled = false; input.focus();
  }
}

// --------------------------------------------------------------- wiring

form.addEventListener("submit", (e) => {
  e.preventDefault();
  const q = input.value;
  input.value = ""; input.style.height = "";
  ask(q);
});
input.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); form.requestSubmit(); }
});
input.addEventListener("input", () => { input.style.height = ""; input.style.height = input.scrollHeight + "px"; });
$("chips").addEventListener("click", (e) => { if (e.target.tagName === "BUTTON") ask(e.target.textContent); });
$("resetBtn").addEventListener("click", async () => {
  await fetch("/api/reset", { method: "POST", headers: { "Content-Type": "application/json" },
                              body: JSON.stringify({ session_id: sessionId }) }).catch(() => {});
  sessionId = newId(); sessionStorage.setItem("pomfret-session", sessionId);
  log.querySelectorAll(".msg:not(.intro)").forEach((n) => n.remove());
  input.focus();
});

fetch("/api/health").then((r) => r.json()).then((h) => {
  const on = h.llm === "online";
  $("statusDot").className = "dot " + (on ? "on" : "off");
  $("status").textContent = on
    ? `Online · ${h.knowledge_base.pages} help articles`
    : `Offline mode (no API key) · showing matching articles`;
}).catch(() => { $("status").textContent = "Server unreachable"; });
