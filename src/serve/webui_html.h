#pragma once
// Modern Zero-CDN Bilingual (KO / EN) Browser WebUI for AmpereXceed Server (`vx serve`).
// Served on `GET /` (when `Accept` includes `text/html`) and unconditionally on `GET /ui` / `GET /index.html`.
// Split into <8 KB chunks to stay well under MSVC C2026 (16,380-byte raw string literal limit).
#include <string>
#include <string_view>

namespace vx::serve {

inline const std::string& webui_playground_html() {
  static const std::string html = []() {
    static constexpr std::string_view kPart1 = R"HTML(<!doctype html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover"/>
<title>AmpereXceed WebUI</title>
<style>
:root{
  --bg:#0b0f17;--bg2:#101623;--panel:#131b2b;--panel2:#192338;--border:#24324c;
  --txt:#e6edf7;--muted:#8fa2bf;--acc:#38bdf8;--acc2:#2563eb;--ok:#22c55e;--warn:#f59e0b;--err:#ef4444;
  --code-bg:#0a0f19;--user-bg:#172554;--user-bd:#1e3a8a;--shadow:0 6px 24px rgba(0,0,0,.35);
}
[data-theme="light"]{
  --bg:#f4f7fb;--bg2:#eaf0f8;--panel:#ffffff;--panel2:#f1f5f9;--border:#d5dfed;
  --txt:#0f172a;--muted:#52637d;--acc:#0284c7;--acc2:#2563eb;--ok:#16a34a;--warn:#d97706;--err:#dc2626;
  --code-bg:#f8fafc;--user-bg:#dbeafe;--user-bd:#93c5fd;--shadow:0 4px 18px rgba(15,23,42,.08);
}
*{box-sizing:border-box}
html,body{margin:0;padding:0;height:100dvh;background:var(--bg);color:var(--txt);font:14px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"Noto Sans KR",sans-serif;overflow:hidden}
.app{display:flex;height:100dvh;width:100%}
.sidebar{width:260px;background:var(--panel);border-right:1px solid var(--border);display:flex;flex-direction:column;flex-shrink:0;transition:transform .2s ease}
.side-top{padding:12px;border-bottom:1px solid var(--border);display:flex;gap:8px;align-items:center}
.chat-list{flex:1;overflow-y:auto;padding:8px;display:flex;flex-direction:column;gap:4px}
.chat-item{display:flex;align-items:center;justify-content:space-between;gap:6px;padding:8px 10px;border-radius:8px;cursor:pointer;border:1px solid transparent;font-size:13px;color:var(--txt)}
.chat-item:hover{background:var(--panel2)}
.chat-item.active{background:var(--panel2);border-color:var(--acc)}
.chat-title{flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.chat-del{background:none;border:none;color:var(--muted);padding:2px 5px;border-radius:4px;font-size:13px;cursor:pointer}
.chat-del:hover{color:var(--err);background:rgba(239,68,68,.12)}
.side-foot{padding:10px 12px;border-top:1px solid var(--border);display:flex;gap:6px;flex-wrap:wrap}
.main{flex:1;display:flex;flex-direction:column;min-width:0;height:100dvh}
header{padding:10px 16px;background:var(--panel);border-bottom:1px solid var(--border);display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}
.hdr-left,.hdr-right{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.brand{font-weight:700;font-size:15px;letter-spacing:-.2px}
.pill{font-size:11.5px;padding:2px 9px;border-radius:999px;background:var(--panel2);border:1px solid var(--border);color:var(--acc);font-family:ui-monospace,Consolas,monospace;display:inline-flex;align-items:center;gap:5px}
.pill.ok{color:var(--ok)}
.pill.warn{color:var(--warn)}
.pill.err{color:var(--err)}
.dot{width:7px;height:7px;border-radius:50%;background:currentColor;display:inline-block}
.kv-bar{width:64px;height:6px;background:var(--bg);border-radius:999px;overflow:hidden;border:1px solid var(--border);display:inline-block;vertical-align:middle}
.kv-fill{height:100%;background:var(--acc);width:0%;transition:width .3s}
button{background:var(--acc2);color:#fff;border:none;border-radius:8px;padding:7px 12px;font-weight:600;cursor:pointer;font-size:12.5px;display:inline-flex;align-items:center;gap:5px}
button:hover{filter:brightness(1.08)}
button:disabled{opacity:.5;cursor:not-allowed}
button.sec{background:var(--panel2);color:var(--txt);border:1px solid var(--border)}
button.danger{background:var(--err);color:#fff}
button.icon-btn{padding:6px 9px;background:var(--panel2);color:var(--txt);border:1px solid var(--border)}
select,input[type=number],input[type=password],input[type=text]{background:var(--bg2);color:var(--txt);border:1px solid var(--border);border-radius:7px;padding:5px 8px;font-size:12.5px}
.body-wrap{flex:1;display:flex;min-height:0;position:relative}
#chat{flex:1;overflow-y:auto;padding:18px 20px;display:flex;flex-direction:column;gap:14px;max-width:960px;width:100%;margin:0 auto}
.empty{margin:auto;text-align:center;color:var(--muted);max-width:520px;padding:24px}
.empty h2{margin:0 0 8px;color:var(--txt);font-size:19px}
.msg{padding:13px 16px;border-radius:12px;border:1px solid var(--border);background:var(--panel);word-break:break-word;box-shadow:var(--shadow)}
.msg.user{align-self:flex-end;background:var(--user-bg);border-color:var(--user-bd);max-width:86%}
.msg.assistant{align-self:flex-start;width:100%}
.msg-head{display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:6px;font-size:11.5px;color:var(--muted)}
.msg-actions{display:flex;gap:4px;opacity:.75}
.msg:hover .msg-actions{opacity:1}
.msg-act{background:none;border:1px solid var(--border);color:var(--muted);padding:2px 7px;border-radius:5px;font-size:11px;cursor:pointer}
.msg-act:hover{color:var(--txt);border-color:var(--acc)}
.md p{margin:0 0 8px}.md p:last-child{margin-bottom:0}
.md h1,.md h2,.md h3{margin:10px 0 6px;line-height:1.3}.md h1{font-size:18px}.md h2{font-size:16px}.md h3{font-size:14.5px}
.md ul,.md ol{margin:4px 0 8px;padding-left:22px}
.md blockquote{margin:6px 0;padding:4px 12px;border-left:3px solid var(--acc);color:var(--muted);background:var(--bg2);border-radius:0 6px 6px 0}
.md code{background:var(--code-bg);border:1px solid var(--border);padding:1px 5px;border-radius:4px;font-family:ui-monospace,Consolas,monospace;font-size:12.5px}
.code-wrap{margin:8px 0;border:1px solid var(--border);border-radius:8px;overflow:hidden;background:var(--code-bg)}
.code-bar{display:flex;justify-content:space-between;align-items:center;padding:5px 10px;background:var(--panel2);border-bottom:1px solid var(--border);font-size:11.5px;color:var(--muted);font-family:ui-monospace,Consolas,monospace}
.code-wrap pre{margin:0;padding:10px 12px;overflow-x:auto;font:12.5px/1.5 ui-monospace,Consolas,monospace}
.code-wrap pre code{background:none;border:none;padding:0}
.md table{border-collapse:collapse;width:100%;margin:8px 0;font-size:12.5px}
.md th,.md td{border:1px solid var(--border);padding:5px 8px;text-align:left}
.md th{background:var(--panel2)}
details.think{margin-bottom:10px;border:1px solid var(--border);border-radius:8px;background:var(--bg2);padding:6px 10px}
details.think summary{cursor:pointer;font-size:12px;color:var(--muted);font-weight:600;user-select:none}
.think-body{margin-top:6px;font-size:12.5px;color:var(--muted);white-space:pre-wrap;border-top:1px dashed var(--border);padding-top:6px}
.toolcall{font-size:12px;color:var(--acc);background:var(--code-bg);border:1px solid var(--border);border-radius:7px;padding:8px 10px;margin-top:8px;font-family:ui-monospace,Consolas,monospace;white-space:pre-wrap}
.meta{margin-top:9px;padding-top:7px;border-top:1px dashed var(--border);font-size:11.5px;color:var(--muted);font-family:ui-monospace,Consolas,monospace;display:flex;gap:12px;flex-wrap:wrap}
.meta .hit{color:var(--ok);font-weight:600}
.img-strip{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:6px}
.img-thumb{position:relative;border:1px solid var(--border);border-radius:8px;overflow:hidden;width:64px;height:64px;background:var(--bg2)}
.img-thumb img{width:100%;height:100%;object-fit:cover;display:block}
.img-thumb button{position:absolute;top:2px;right:2px;padding:0 5px;font-size:11px;border-radius:999px;background:rgba(0,0,0,.75);color:#fff}
.msg-imgs{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:8px}
.msg-imgs img{max-height:160px;max-width:240px;border-radius:8px;border:1px solid var(--border)}
.settings{width:300px;background:var(--panel);border-left:1px solid var(--border);padding:14px;overflow-y:auto;display:none;flex-direction:column;gap:11px;flex-shrink:0}
.settings.open{display:flex}
.field{display:flex;flex-direction:column;gap:4px;font-size:12px;color:var(--muted)}
.field label{display:flex;justify-content:space-between;align-items:center}
.field textarea{background:var(--bg2);color:var(--txt);border:1px solid var(--border);border-radius:7px;padding:7px 9px;font:12px/1.45 ui-monospace,Consolas,monospace;min-height:66px;resize:vertical}
.field-grid{display:grid;grid-template-columns:1fr 1fr;gap:8px}
footer{background:var(--panel);border-top:1px solid var(--border);padding:10px 16px}
.composer{max-width:960px;margin:0 auto;display:flex;flex-direction:column;gap:7px}
.comp-row{display:flex;gap:8px;align-items:flex-end}
#promptBox{flex:1;background:var(--bg2);color:var(--txt);border:1px solid var(--border);border-radius:10px;padding:10px 12px;font:inherit;resize:none;min-height:46px;max-height:200px}
#promptBox.dragover{border-color:var(--acc);box-shadow:0 0 0 2px rgba(56,189,248,.25)}
.banner{background:rgba(245,158,11,.15);border-bottom:1px solid var(--warn);color:var(--warn);padding:7px 16px;font-size:12.5px;display:none;text-align:center}
.banner.show{display:block}
.mobile-only{display:none}
@media(max-width:860px){
  .mobile-only{display:inline-flex}
  .sidebar{position:fixed;left:0;top:0;bottom:0;z-index:30;transform:translateX(-100%);box-shadow:var(--shadow)}
  .sidebar.open{transform:translateX(0)}
  .settings{position:fixed;right:0;top:0;bottom:0;z-index:30;box-shadow:var(--shadow)}
}
</style>
</head>
<body>
<div class="app">
  <aside class="sidebar" id="sidebar">
    <div class="side-top">
      <button id="newChatBtn" style="flex:1">+ New Chat</button>
      <button class="icon-btn mobile-only" id="closeSideBtn">&times;</button>
    </div>
    <div class="chat-list" id="chatList"></div>
    <div class="side-foot">
      <button class="sec" id="exportMdBtn" style="flex:1">Export .md</button>
      <button class="sec" id="exportJsonBtn" style="flex:1">Export .json</button>
    </div>
  </aside>
  <div class="main">
    <header>
      <div class="hdr-left">
        <button class="icon-btn mobile-only" id="menuBtn">&#9776;</button>
        <span class="brand">AmpereXceed WebUI</span>
        <select id="modelSelect" title="Model"></select>
        <span class="pill" id="statusPill"><span class="dot"></span><span id="statusTxt">connecting...</span></span>
      </div>
      <div class="hdr-right">
        <span class="pill" id="kvPill" title="KV Pool"><span id="kvTxt">KV --</span> <span class="kv-bar"><span class="kv-fill" id="kvFill"></span></span></span>
        <button class="icon-btn" id="langBtn">KO/EN</button>
        <button class="icon-btn" id="themeBtn">Theme</button>
        <button class="icon-btn" id="settingsBtn">Settings</button>
      </div>
    </header>
    <div class="banner" id="loadBanner"></div>
    <div class="body-wrap">
      <main id="chat"></main>
      <aside class="settings" id="settingsPane">
        <div style="display:flex;justify-content:space-between;align-items:center">
          <strong data-i18n="settings">Settings</strong>
          <button class="icon-btn" id="closeSettingsBtn">&times;</button>
        </div>
        <div class="field"><label data-i18n="systemPrompt">System Prompt</label><textarea id="sysPrompt" placeholder="You are a helpful assistant."></textarea></div>
        <div class="field-grid">
          <div class="field"><label>Temp</label><input id="temp" type="number" step="0.05" min="0" max="2" value="0.0"/></div>
          <div class="field"><label>Max Tokens</label><input id="maxTok" type="number" step="64" min="16" max="131072" value="4096"/></div>
          <div class="field"><label>Top-P</label><input id="topP" type="number" step="0.05" min="0.01" max="1" value="1.0"/></div>
          <div class="field"><label>Top-K</label><input id="topK" type="number" step="1" min="0" max="1000" value="0"/></div>
          <div class="field"><label>Min-P</label><input id="minP" type="number" step="0.01" min="0" max="0.99" value="0.0"/></div>
          <div class="field"><label>Repeat Pen.</label><input id="repPen" type="number" step="0.05" min="0.5" max="2.5" value="1.0"/></div>
          <div class="field"><label>Seed</label><input id="seedBox" type="number" placeholder="auto"/></div>
          <div class="field"><label>Reasoning</label>
            <select id="reasonSel">
              <option value="auto" selected>auto</option><option value="low">low</option>
              <option value="medium">medium</option><option value="high">high</option>
              <option value="xhigh">xhigh</option><option value="none">none</option>
            </select>
          </div>
        </div>
        <div class="field"><label>API Key (Bearer / x-api-key)</label><input id="apiKey" type="password" placeholder="optional"/></div>
        <div class="field"><label data-i18n="jsonSchema">JSON Schema (Structured Outputs)</label>
          <textarea id="schemaBox" placeholder='{"type":"object","properties":{"answer":{"type":"string"}},"required":["answer"]}'></textarea>
        </div>
      </aside>
    </div>
    <footer>
      <div class="composer">
        <div class="img-strip" id="imgStrip"></div>
        <div class="comp-row">
          <input id="imgFile" type="file" accept="image/*" multiple style="display:none"/>
          <button class="sec" id="attachBtn" title="Attach image">Img</button>
          <textarea id="promptBox" rows="1" placeholder="Send a message... (Enter to send, Shift+Enter newline, Ctrl+V paste image)"></textarea>
          <button id="sendBtn">Send</button>
        </div>
      </div>
    </footer>
  </div>
</div>
)HTML";

    static constexpr std::string_view kPart2 = R"HTML(<script>
const I18N = {
  en: {
    newChat: "+ New Chat", settings: "Settings", systemPrompt: "System Prompt",
    jsonSchema: "JSON Schema (Structured Outputs)", send: "Send", stop: "Stop",
    placeholder: "Message... (Enter to send, Shift+Enter newline, Ctrl+V paste image)",
    emptyTitle: "AmpereXceed Playground",
    emptyDesc: "Zero-dependency Ampere CUDA inference UI with OpenAI / Responses / Anthropic / Ollama APIs, Radix KV prefix cache, Vision paste/drop, and Router Mode.",
    thinking: "Thinking", copy: "Copy", copied: "Copied", regen: "Regenerate", edit: "Edit",
    loadingModel: "Loading model weights into GPU VRAM...", ready: "ready", offline: "offline"
  },
  ko: {
    newChat: "+ 새 대화", settings: "설정", systemPrompt: "시스템 프롬프트",
    jsonSchema: "JSON Schema (구조화 출력)", send: "전송", stop: "중단",
    placeholder: "메시지 입력... (Enter 전송, Shift+Enter 줄바꿈, Ctrl+V 이미지 붙여넣기)",
    emptyTitle: "AmpereXceed 플레이그라운드",
    emptyDesc: "OpenAI / Responses / Anthropic / Ollama API, Radix KV 프리픽스 캐시, 비전 이미지 드래그·붙여넣기, 라우터 핫스왑을 지원하는 오프라인 WebUI입니다.",
    thinking: "추론 과정", copy: "복사", copied: "복사됨", regen: "재생성", edit: "편집",
    loadingModel: "GPU VRAM에 모델 가중치를 불러오는 중입니다...", ready: "준비됨", offline: "오프라인"
  }
};

let lang = localStorage.getItem("ax_lang") || ((navigator.language || "").toLowerCase().startsWith("ko") ? "ko" : "en");
let theme = localStorage.getItem("ax_theme") || "dark";
function makeChatId(){ return "c_" + Date.now() + "_" + Math.random().toString(36).slice(2, 7); }
function makeMsgId(){ return "m_" + Date.now() + "_" + Math.random().toString(36).slice(2, 7); }
function normalizeChat(c){
  if (!c || typeof c !== "object") return null;
  const id = (typeof c.id === "string" && c.id) ? c.id : makeChatId();
  const msgs = Array.isArray(c.messages)
    ? c.messages.map(m => (m && typeof m === "object")
        ? Object.assign({}, m, { id: (typeof m.id === "string" && m.id) ? m.id : makeMsgId() })
        : null).filter(Boolean)
    : [];
  return {
    id,
    title: typeof c.title === "string" ? c.title : "",
    messages: msgs,
    rev: Number.isFinite(c.rev) ? c.rev : 1,
    updatedAt: Number.isFinite(c.updatedAt) ? c.updatedAt : Date.now()
  };
}
function readStoredChats(){
  try {
    const raw = JSON.parse(localStorage.getItem("ax_chats") || "[]");
    if (!Array.isArray(raw)) return [];
    return raw.map(normalizeChat).filter(Boolean);
  } catch { return []; }
}
function readStoredDeleted(){
  try {
    const raw = JSON.parse(localStorage.getItem("ax_deleted_chats") || "{}");
    return (raw && typeof raw === "object" && !Array.isArray(raw)) ? raw : {};
  } catch { return {}; }
}
function pruneTombstones(map){
  const entries = Object.entries(map).filter(([, ts]) => Number.isFinite(ts));
  entries.sort((a, b) => b[1] - a[1]);
  const out = {};
  for (const [k, ts] of entries.slice(0, 512)) out[k] = ts;
  return out;
}
function chatContentLen(c){
  let n = 0;
  for (const m of (c && Array.isArray(c.messages) ? c.messages : [])){
    if (m && typeof m.text === "string") n += m.text.length;
    if (m && typeof m.reasoning === "string") n += m.reasoning.length;
  }
  return n;
}
function pickNewerChat(a, b){
  if (!a) return b;
  if (!b) return a;
  if ((b.rev || 0) !== (a.rev || 0)) return (b.rev || 0) > (a.rev || 0) ? b : a;
  if ((b.updatedAt || 0) !== (a.updatedAt || 0)) return (b.updatedAt || 0) > (a.updatedAt || 0) ? b : a;
  if (b.messages.length !== a.messages.length) return (b.messages.length > a.messages.length) ? b : a;
  return chatContentLen(b) >= chatContentLen(a) ? b : a;
}
function isChatDeleted(chatId){
  if (!chatId) return false;
  if (deletedChats && deletedChats[chatId]) return true;
  const sd = readStoredDeleted();
  return Boolean(sd && sd[chatId]);
}
function mergeChatsWithStorage(localChats, localDeleted){
  const storedChats = readStoredChats();
  const storedDeleted = readStoredDeleted();
  const mergedDeleted = Object.assign({}, storedDeleted);
  for (const [id, ts] of Object.entries(localDeleted || {})){
    if (Number.isFinite(ts)) mergedDeleted[id] = Math.max(mergedDeleted[id] || 0, ts);
  }
  const byId = new Map();
  for (const c of storedChats){
    if (mergedDeleted[c.id]) continue;
    byId.set(c.id, c);
  }
  for (const c of localChats){
    const nc = normalizeChat(c);
    if (!nc || mergedDeleted[nc.id]) continue;
    byId.set(nc.id, pickNewerChat(byId.get(nc.id), nc));
  }
  const mergedChats = Array.from(byId.values()).sort((a, b) => (b.updatedAt || 0) - (a.updatedAt || 0));
  return { mergedChats, mergedDeleted: pruneTombstones(mergedDeleted) };
}
function touchChat(c){
  if (!c) return;
  c.rev = (Number.isFinite(c.rev) ? c.rev : 0) + 1;
  c.updatedAt = Date.now();
}
let _storeLockTail = Promise.resolve();
function withChatStoreLock(fn){
  const run = () => {
    if (typeof navigator !== "undefined" && navigator.locks && typeof navigator.locks.request === "function"){
      return navigator.locks.request("ax_chat_store", () => fn());
    }
    return Promise.resolve().then(fn);
  };
  const p = _storeLockTail.then(run, run);
  _storeLockTail = p.catch(() => {});
  return p;
}
function refreshChatsFromStorage(){
  const merged = mergeChatsWithStorage(chats, deletedChats);
  chats = merged.mergedChats;
  deletedChats = merged.mergedDeleted;
  if (!chats.length) chats = [{ id: makeChatId(), title: "", messages: [], rev: 1, updatedAt: Date.now() }];
  if (!chats.some(c => c.id === activeChatId)) activeChatId = chats[0].id;
}
function writeChatsToStorage(){
  try {
    localStorage.setItem("ax_chats", JSON.stringify(chats));
    localStorage.setItem("ax_deleted_chats", JSON.stringify(deletedChats));
  } catch (e) {
    const b = $("loadBanner");
    if (b) {
      b.textContent = lang === "ko"
        ? "브라우저 저장 공간이 가득 찼습니다 — 오래된 대화를 내보내거나 삭제해 주세요."
        : "Browser storage is full — export or delete old chats to continue saving.";
      b.classList.add("show");
    }
  }
}
function isTurnStillValid(turn, liveChat){
  if (!turn || turn.dropped || isChatDeleted(turn.chatId)) return false;
  const c = liveChat || chats.find(x => x.id === turn.chatId);
  if (!c) return false;
  if (Number.isFinite(turn.baseRev) && c.rev !== turn.baseRev) return false;
  const msgs = Array.isArray(c.messages) ? c.messages : [];
  if (turn.replaceMsgId){
    if (!msgs.length || msgs[msgs.length - 1].id !== turn.replaceMsgId) return false;
    if (turn.parentUserMsgId && (msgs.length < 2 || msgs[msgs.length - 2].id !== turn.parentUserMsgId)) return false;
    return true;
  }
  if (turn.parentUserMsgId){
    if (!msgs.length || msgs[msgs.length - 1].id !== turn.parentUserMsgId) return false;
  } else if (msgs.length > 0){
    return false;
  }
  return true;
}
function commitTurnToLiveChat(turn, snapshotMsg){
  if (!turn) return null;
  const liveChat = chats.find(x => x.id === turn.chatId);
  if (!liveChat || !isTurnStillValid(turn, liveChat)) return null;
  const finalMsg = Object.assign({}, snapshotMsg, {
    id: turn.msgId,
    tool_calls: Array.isArray(snapshotMsg.tool_calls) ? snapshotMsg.tool_calls.slice() : []
  });
  if (turn.replaceMsgId){
    const idx = liveChat.messages.findIndex(m => m.id === turn.replaceMsgId);
    if (idx < 0 || idx !== liveChat.messages.length - 1) return null;
    liveChat.messages[idx] = finalMsg;
  } else {
    liveChat.messages.push(finalMsg);
  }
  touchChat(liveChat);
  return liveChat;
}
function showErrorBanner(msg){
  const b = $("loadBanner");
  if (!b) return;
  b.textContent = msg;
  b.dataset.error = "1";
  b.classList.add("show");
}
function clearErrorBanner(){
  const b = $("loadBanner");
  if (!b || b.dataset.error !== "1") return;
  delete b.dataset.error;
  b.classList.remove("show");
}
let deletedChats = readStoredDeleted();
let chats = readStoredChats().filter(c => !deletedChats[c.id]);
if (!chats.length) chats = [{ id: makeChatId(), title: "", messages: [], rev: 1, updatedAt: Date.now() }];
let activeChatId = chats[0].id;
let composerAttachments = []; // Ordered live attachment slots: { id, name, owner, status: "reading"|"ready"|"error", dataUrl, cancelled, promise }
let editingState = null;      // { chatId, msgId, baseRev, displayIdx, savedPlain }
let chatDrafts = {};          // Single source of truth for per-chat drafts: { [chatId]: { text, attachments, edit, savedPlain } }
let chatDraftVersions = {};   // Per-chat draft mutation counter bumped on input, attach, remove, or edit change
let chatTextInputVersions = {}; // Per-chat counter bumped ONLY on explicit user text input in #promptBox
let submitSeq = 0;
let activeSubmitId = null;
let pendingSubmits = [];      // Active in-flight submit records: { id, chatId, isEdit, msgId, editSnap, draftVersion, snapshotText, snapshotAttachments, snapshotAttIds, attachedToDraft, stage, invalidated, invalidateReason, invalidatedPromise, resolveInvalidated }
let deferredDraftChatId = null; // Non-null after automatic remote-delete/edit-conflict switch when destination chat holds a deferred draft
let recoveredDrafts = [];     // Multi-item non-destructive recovery queue: [{ id, text, attachments, fromChatId, reason, edit }]
let activeTurn = null;        // { chatId, msgId, parentUserMsgId, replaceMsgId, baseRev, draft, dropped, wrap, bodyEl, thinkDetails, thinkBody, thinkSum }
let sendingTurn = false;
let abortCtrl = null;
let serverInfo = { model: "default", vision: false, max_context: 4096, loaded: true };
let modelLoadedMap = {};

const $ = id => document.getElementById(id);
const chatEl = $("chat"), promptEl = $("promptBox"), sendBtn = $("sendBtn");

function t(k){ return (I18N[lang] || I18N.en)[k] || k; }
function activeChat(){ return chats.find(c => c.id === activeChatId) || chats[0]; }
function saveChats(){
  refreshChatsFromStorage();
  writeChatsToStorage();
}
function bumpDraftVersion(cid){
  if (!cid) return;
  chatDraftVersions[cid] = (chatDraftVersions[cid] || 0) + 1;
}
function bumpTextInputVersion(cid){
  if (!cid) return;
  chatTextInputVersions[cid] = (chatTextInputVersions[cid] || 0) + 1;
}
function makeReadyAttachment(dataUrl, name = "", owner = null){
  return {
    id: makeMsgId(),
    name,
    owner: owner !== null ? owner : activeChatId,
    status: "ready",
    dataUrl,
    cancelled: false,
    promise: Promise.resolve({ status: "ready", dataUrl })
  };
}
function reownAttachments(atts, newOwner){
  for (const a of (atts || [])){
    if (a && !a.cancelled) a.owner = newOwner;
  }
}
function cancelAttachmentsOwnedBy(atts, ownerId = null){
  for (const a of (atts || [])){
    if (!a) continue;
    if (!ownerId || a.owner === ownerId) a.cancelled = true;
  }
}
function liveAttachmentsOf(atts){
  // Codex R8 P1-1: Preserve ALL non-cancelled attachments (reading, ready, AND error) across recovery & restore!
  return (atts || []).filter(a => a && !a.cancelled);
}
function hasDraftContent(text, atts){
  return Boolean((typeof text === "string" && text.trim().length > 0) || liveAttachmentsOf(atts).length > 0);
}
function detachEditBannerOnly(){
  editingState = null;
  const eb = $("editBanner");
  if (eb) eb.remove();
}

function applyI18n(){
  $("newChatBtn").textContent = t("newChat");
  $("settingsBtn").textContent = t("settings");
  $("promptBox").placeholder = t("placeholder");
  $("langBtn").textContent = lang === "ko" ? "EN" : "KO";
  $("themeBtn").textContent = theme === "dark" ? "Light" : "Dark";
  sendBtn.textContent = abortCtrl ? t("stop") : t("send");
  document.querySelectorAll("[data-i18n]").forEach(el => { el.textContent = t(el.dataset.i18n); });
  if (editingState) showEditMode(editingState.chatId, editingState.msgId, editingState.baseRev, editingState.displayIdx, editingState.savedPlain || null);
  renderChat();
}

function applyTheme(){
  document.documentElement.setAttribute("data-theme", theme);
  localStorage.setItem("ax_theme", theme);
  $("themeBtn").textContent = theme === "dark" ? "Light" : "Dark";
}

function escHtml(s){
  return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;");
}

function renderMarkdown(src){
  if (!src) return { html: "", blocks: [] };
  const blocks = [];
  let text = String(src).replace(/\r\n/g, "\n");
  text = text.replace(/```([a-zA-Z0-9_+#.-]*)\n([\s\S]*?)```/g, (_, langTag, code) => {
    const idx = blocks.length;
    blocks.push({ lang: langTag || "code", code });
    return "\x00CODEBLOCK_" + idx + "\x00";
  });
  const lines = text.split("\n");
  let out = "", inUl = false, inOl = false, inTbl = false;
  const closeLists = () => {
    if (inUl) { out += "</ul>"; inUl = false; }
    if (inOl) { out += "</ol>"; inOl = false; }
    if (inTbl) { out += "</tbody></table>"; inTbl = false; }
  };
  const inlineFmt = s => {
    let h = escHtml(s);
    h = h.replace(/`([^`\n]+)`/g, "<code>$1</code>");
    h = h.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
    h = h.replace(/\*([^*\n]+)\*/g, "<em>$1</em>");
    return h;
  };
  for (let i = 0; i < lines.length; i++){
    const ln = lines[i];
    const cbM = ln.match(/^\x00CODEBLOCK_(\d+)\x00$/);
    if (cbM){
      closeLists();
      const b = blocks[Number(cbM[1])];
      out += `<div class="code-wrap"><div class="code-bar"><span>${escHtml(b.lang)}</span><button class="msg-act copy-code" data-idx="${cbM[1]}">${t("copy")}</button></div><pre><code>${escHtml(b.code)}</code></pre></div>`;
      continue;
    }
    if (/^\s*\|.*\|\s*$/.test(ln)){
      const cells = ln.trim().slice(1, -1).split("|").map(c => c.trim());
      if (!inTbl){
        closeLists();
        const nextLn = lines[i + 1] || "";
        const isHdr = /^\s*\|[\s:|-]+\|\s*$/.test(nextLn);
        out += "<table><thead><tr>" + cells.map(c => `<th>${inlineFmt(c)}</th>`).join("") + "</tr></thead><tbody>";
        inTbl = true;
        if (isHdr) i++;
        continue;
      }
      out += "<tr>" + cells.map(c => `<td>${inlineFmt(c)}</td>`).join("") + "</tr>";
      continue;
    }
    if (inTbl) closeLists();
    const hM = ln.match(/^(#{1,3})\s+(.*)$/);
    if (hM){ closeLists(); out += `<h${hM[1].length}>${inlineFmt(hM[2])}</h${hM[1].length}>`; continue; }
    const bqM = ln.match(/^>\s?(.*)$/);
    if (bqM){ closeLists(); out += `<blockquote>${inlineFmt(bqM[1])}</blockquote>`; continue; }
    const ulM = ln.match(/^\s*[-*]\s+(.*)$/);
    if (ulM){
      if (inOl){ out += "</ol>"; inOl = false; }
      if (!inUl){ out += "<ul>"; inUl = true; }
      out += `<li>${inlineFmt(ulM[1])}</li>`;
      continue;
    }
    const olM = ln.match(/^\s*\d+\.\s+(.*)$/);
    if (olM){
      if (inUl){ out += "</ul>"; inUl = false; }
      if (!inOl){ out += "<ol>"; inOl = true; }
      out += `<li>${inlineFmt(olM[1])}</li>`;
      continue;
    }
    if (!ln.trim()){ closeLists(); continue; }
    closeLists();
    out += `<p>${inlineFmt(ln)}</p>`;
  }
  closeLists();
  out = out.replace(/\x00CODEBLOCK_(\d+)\x00/g, (_, idx) => {
    const b = blocks[Number(idx)];
    return `<div class="code-wrap"><div class="code-bar"><span>${escHtml(b.lang)}</span><button class="msg-act copy-code" data-idx="${idx}">${t("copy")}</button></div><pre><code>${escHtml(b.code)}</code></pre></div>`;
  });
  return { html: out, blocks };
}

function wireCopyButtons(container, blocks){
  container.querySelectorAll(".copy-code").forEach(btn => {
    btn.onclick = () => {
      const b = blocks[Number(btn.dataset.idx)];
      if (!b) return;
      navigator.clipboard?.writeText(b.code).then(() => {
        btn.textContent = t("copied");
        setTimeout(() => btn.textContent = t("copy"), 1200);
      });
    };
  });
}
)HTML";

    static constexpr std::string_view kPart3 = R"HTML(function showEditMode(chatId, msgId, baseRev, idx, savedPlain = null){
  // Codex R10 P1-2: Rendering the edit banner is view state, NOT a user draft mutation (do NOT bump draftVersion here!).
  editingState = { chatId, msgId, baseRev, displayIdx: idx, savedPlain: savedPlain || null };
  let eb = $("editBanner");
  if (!eb) {
    eb = document.createElement("div");
    eb.id = "editBanner";
    eb.style.cssText = "display:flex;align-items:center;justify-content:space-between;padding:4px 10px;margin-bottom:6px;border-radius:8px;background:rgba(59,130,246,.14);font-size:12px;";
    promptEl.parentNode.insertBefore(eb, promptEl);
  }
  const label = lang === "ko" ? `메시지 #${idx + 1} 편집 중 (전송 시 반영)` : `Editing message #${idx + 1} (applied on send)`;
  eb.innerHTML = `<span>${label}</span>`;
  const cb = document.createElement("button");
  cb.className = "msg-act";
  cb.textContent = lang === "ko" ? "취소" : "Cancel";
  cb.onclick = () => {
    const cid = editingState ? editingState.chatId : activeChatId;
    const restored = editingState ? editingState.savedPlain : null;
    // Codex R9 P0-1 / R11: Preserve any follow-up draft typed while awaiting edit read before cancelling edit!
    const attachedSub = pendingSubmits.find(s => s.chatId === cid && s.attachedToDraft && !s.invalidated && s.isEdit) || null;
    if (attachedSub){
      const parts = splitPendingSubmitDraft(attachedSub, promptEl.value, composerAttachments);
      if (parts.hasFollowUp){
        const fuReason = lang === "ko"
          ? "편집 취소 전 입력한 후속 초안을 복구 목록에 보존했습니다."
          : "Follow-up draft typed during edit preserved in recovery before cancel.";
        reownAttachments(parts.followUp.attachments, "recovery");
        pushRecoveredDraft(parts.followUp.text, parts.followUp.attachments, cid, fuReason, null);
      }
      invalidateSubmit(attachedSub, "cancel");
    }
    invalidatePendingSubmitsForChat(cid, "cancel", true);
    cancelAttachmentsOwnedBy(composerAttachments, cid);
    detachEditBannerOnly();
    if (restored && hasDraftContent(restored.text, restored.attachments)){
      reownAttachments(restored.attachments, cid);
      chatDrafts[cid] = { text: restored.text, attachments: liveAttachmentsOf(restored.attachments), edit: null, savedPlain: null };
    } else {
      delete chatDrafts[cid];
    }
    bumpDraftVersion(cid);
    loadComposerForChat(activeChatId);
  };
  eb.appendChild(cb);
}
function hasComposerDraft(){
  return hasDraftContent(promptEl ? promptEl.value : "", composerAttachments);
}
function evacuateChatDraftsToRecovery(cid, reason, opts = {}){
  // Codex R8/R9/R10: Single authoritative ownership-transfer helper for ALL drafts owned by `cid`
  // (active composer, `chatDrafts[cid]`, nested `savedPlain`, `deferredDraftChatId`).
  // Splits any still-attached pending edit submit BEFORE invalidating so original submitted text+imgs
  // and follow-up text+imgs are preserved as two cleanly separated recovery entries (Codex R10 P0-1)!
  if (!cid) return;
  const includeActive = Boolean(opts.includeActiveComposer);
  const keepPlainDeferred = Boolean(opts.keepPlainInDeferred);

  const attachedEditSub = pendingSubmits.find(s =>
    s.chatId === cid && s.attachedToDraft && !s.invalidated && s.isEdit
  ) || null;
  const detachedPreCommitSubs = opts.evacuateDetachedPreCommit
    ? pendingSubmits.filter(s => s.chatId === cid && !s.attachedToDraft && !s.invalidated && (s.stage === "reading" || s.stage === "locking"))
    : [];

  const stored = chatDrafts[cid] || null;
  let editDraft = null;
  let followUpDraft = null;
  let plainDraft = null;

  if (includeActive && editingState && editingState.chatId === cid){
    editDraft = {
      text: promptEl.value,
      attachments: liveAttachmentsOf(composerAttachments),
      edit: { chatId: editingState.chatId, msgId: editingState.msgId, baseRev: editingState.baseRev, displayIdx: editingState.displayIdx }
    };
    plainDraft = editingState.savedPlain || (stored && stored.savedPlain) || null;
  } else if (includeActive && !editingState && deferredDraftChatId !== cid && hasDraftContent(promptEl.value, composerAttachments)){
    plainDraft = { text: promptEl.value, attachments: liveAttachmentsOf(composerAttachments) };
  } else if (stored){
    if (stored.edit){
      editDraft = { text: stored.text, attachments: liveAttachmentsOf(stored.attachments), edit: stored.edit };
      plainDraft = stored.savedPlain || null;
    } else {
      plainDraft = { text: stored.text, attachments: liveAttachmentsOf(stored.attachments) };
    }
  }

  if (attachedEditSub){
    if (editDraft && editDraft.edit && editDraft.edit.msgId === attachedEditSub.msgId){
      const parts = splitPendingSubmitDraft(attachedEditSub, editDraft.text, editDraft.attachments);
      editDraft = parts.original;
      if (parts.hasFollowUp) followUpDraft = parts.followUp;
    } else if (!editDraft){
      editDraft = {
        text: attachedEditSub.snapshotText,
        attachments: liveAttachmentsOf(attachedEditSub.snapshotAttachments),
        edit: attachedEditSub.editSnap
      };
    }
    invalidateSubmit(attachedEditSub, "evacuated");
  }
  for (const ds of detachedPreCommitSubs){
    if (hasDraftContent(ds.snapshotText, ds.snapshotAttachments)){
      const dsAtts = liveAttachmentsOf(ds.snapshotAttachments);
      reownAttachments(dsAtts, "recovery");
      pushRecoveredDraft(ds.snapshotText, dsAtts, cid, reason, ds.editSnap);
    }
    invalidateSubmit(ds, "remote_deleted");
  }
  invalidatePendingSubmitsForChat(cid, "evacuated", true);

  delete chatDrafts[cid];
  if (deferredDraftChatId === cid) deferredDraftChatId = null;
  if (editingState && editingState.chatId === cid) detachEditBannerOnly();

  if (editDraft && hasDraftContent(editDraft.text, editDraft.attachments)){
    reownAttachments(editDraft.attachments, "recovery");
    pushRecoveredDraft(editDraft.text, editDraft.attachments, cid, reason, editDraft.edit);
  }
  if (followUpDraft && hasDraftContent(followUpDraft.text, followUpDraft.attachments)){
    const fuReason = lang === "ko"
      ? "제출 중 입력한 후속 초안을 별도로 복구 목록에 보존했습니다."
      : "Follow-up draft typed during submission preserved separately in recovery.";
    reownAttachments(followUpDraft.attachments, "recovery");
    pushRecoveredDraft(followUpDraft.text, followUpDraft.attachments, cid, fuReason, null);
  }
  if (plainDraft && hasDraftContent(plainDraft.text, plainDraft.attachments)){
    const plainAtts = liveAttachmentsOf(plainDraft.attachments);
    if (keepPlainDeferred && !isChatDeleted(cid) && chats.some(c => c.id === cid)){
      reownAttachments(plainAtts, cid);
      chatDrafts[cid] = { text: plainDraft.text, attachments: plainAtts, edit: null, savedPlain: null };
      if (cid === activeChatId) deferredDraftChatId = cid;
    } else {
      reownAttachments(plainAtts, "recovery");
      pushRecoveredDraft(plainDraft.text, plainAtts, cid, reason, null);
    }
  }
  renderRecoveredBanner();
}
function flushDeferredDraftToRecovery(){
  if (!deferredDraftChatId || deferredDraftChatId !== activeChatId) return;
  const reason = lang === "ko"
    ? "현재 대화의 기존 저장 초안을 복구 목록에 보존했습니다."
    : "Saved draft for this chat moved to recovery before new input.";
  evacuateChatDraftsToRecovery(activeChatId, reason, { includeActiveComposer: false });
}
function saveActiveComposerToDrafts(){
  if (!activeChatId) return;
  if (deferredDraftChatId === activeChatId) flushDeferredDraftToRecovery();
  const txt = promptEl ? promptEl.value : "";
  const atts = liveAttachmentsOf(composerAttachments);
  if (editingState){
    const cid = editingState.chatId;
    reownAttachments(atts, cid);
    chatDrafts[cid] = {
      text: txt,
      attachments: atts,
      edit: { chatId: editingState.chatId, msgId: editingState.msgId, baseRev: editingState.baseRev, displayIdx: editingState.displayIdx },
      savedPlain: editingState.savedPlain || null
    };
    return;
  }
  if (txt.length > 0 || atts.length > 0){
    reownAttachments(atts, activeChatId);
    chatDrafts[activeChatId] = { text: txt, attachments: atts, edit: null, savedPlain: null };
  } else {
    delete chatDrafts[activeChatId];
  }
}
function loadComposerForChat(chatId){
  deferredDraftChatId = null;
  detachEditBannerOnly();
  const d = chatId ? chatDrafts[chatId] : null;
  promptEl.value = d ? (d.text || "") : "";
  promptEl.style.height = "auto";
  if (promptEl.value) promptEl.style.height = Math.min(200, promptEl.scrollHeight) + "px";
  composerAttachments = d ? liveAttachmentsOf(d.attachments) : [];
  reownAttachments(composerAttachments, chatId);
  if (d && d.edit){
    showEditMode(d.edit.chatId, d.edit.msgId, d.edit.baseRev, d.edit.displayIdx, d.savedPlain || null);
  }
  renderImageStrip();
  renderRecoveredBanner();
}
function clearEditMode(resetDraft = false){
  if (resetDraft){
    invalidatePendingSubmitsForChat(activeChatId, "clear", true);
    cancelAttachmentsOwnedBy(composerAttachments, activeChatId);
  }
  detachEditBannerOnly();
  if (resetDraft){
    if (activeChatId){
      const d = chatDrafts[activeChatId];
      if (d){
        cancelAttachmentsOwnedBy(d.attachments, activeChatId);
        if (d.savedPlain) cancelAttachmentsOwnedBy(d.savedPlain.attachments, activeChatId);
      }
      delete chatDrafts[activeChatId];
      if (deferredDraftChatId === activeChatId) deferredDraftChatId = null;
      bumpDraftVersion(activeChatId);
    }
    promptEl.value = "";
    promptEl.style.height = "auto";
    composerAttachments = [];
    renderImageStrip();
    renderRecoveredBanner();
  }
}
function pushRecoveredDraft(text, attachments, fromChatId, reason, editSnap = null){
  const txt = typeof text === "string" ? text : "";
  const atts = liveAttachmentsOf(attachments);
  if (!txt.trim().length && !atts.length) return;
  reownAttachments(atts, "recovery");
  const normEdit = editSnap
    ? { chatId: editSnap.chatId, msgId: editSnap.msgId, baseRev: editSnap.baseRev, displayIdx: editSnap.displayIdx }
    : null;
  const dup = recoveredDrafts.some(d =>
    d.fromChatId === fromChatId && d.text === txt &&
    Boolean(d.edit) === Boolean(normEdit) &&
    (!d.edit || (d.edit.msgId === normEdit.msgId && d.edit.baseRev === normEdit.baseRev)) &&
    d.attachments.length === atts.length &&
    d.attachments.every((a, i) => a === atts[i] || (a.status === "ready" && atts[i].status === "ready" && a.dataUrl === atts[i].dataUrl))
  );
  if (dup) return;
  recoveredDrafts.push({
    id: makeMsgId(),
    text: txt,
    attachments: atts,
    fromChatId: fromChatId || "",
    edit: normEdit,
    reason: reason || (lang === "ko" ? "원본 대화가 변경 또는 삭제되어 초안을 보존했습니다." : "Original chat changed or deleted — draft preserved.")
  });
  renderRecoveredBanner();
}
function restoreRecoveredDraft(itemId){
  const idx = recoveredDrafts.findIndex(d => d.id === itemId);
  if (idx < 0) return;
  const item = recoveredDrafts.splice(idx, 1)[0];
  const displacedReason = lang === "ko" ? "복구 시 기존 입력 초안을 보존했습니다." : "Previous composer draft preserved during restore.";
  // Evacuate ALL current/deferred/nested drafts of activeChatId via unified helper (atomic reference release + re-own)!
  evacuateChatDraftsToRecovery(activeChatId, displacedReason, { includeActiveComposer: true });

  promptEl.value = item.text || "";
  promptEl.style.height = "auto";
  if (promptEl.value) promptEl.style.height = Math.min(200, promptEl.scrollHeight) + "px";
  // Codex R8 P1-1: Keep ALL non-cancelled attachments (including `error` slots!) and re-own strictly to activeChatId!
  composerAttachments = liveAttachmentsOf(item.attachments);
  reownAttachments(composerAttachments, activeChatId);
  // Codex R8 P1-2: If restored draft carries valid editSnap for activeChatId, re-enter edit mode cleanly!
  if (item.edit && item.edit.chatId === activeChatId){
    const c = activeChat();
    const liveIdx = c ? c.messages.findIndex(m => m.id === item.edit.msgId && m.role === "user") : -1;
    if (c && c.rev === item.edit.baseRev && liveIdx >= 0){
      showEditMode(item.edit.chatId, item.edit.msgId, item.edit.baseRev, liveIdx, null);
    }
  }
  saveActiveComposerToDrafts();
  bumpDraftVersion(activeChatId);
  renderImageStrip();
  renderRecoveredBanner();
  clearErrorBanner();
  promptEl.focus();
}
function discardRecoveredDraft(itemId){
  const victim = recoveredDrafts.find(d => d.id === itemId);
  if (victim) cancelAttachmentsOwnedBy(victim.attachments, "recovery");
  recoveredDrafts = recoveredDrafts.filter(d => d.id !== itemId);
  renderRecoveredBanner();
  if (!recoveredDrafts.length) clearErrorBanner();
}
function invalidateSubmit(s, reason = ""){
  // Codex R10 P1-3: Wake any awaiting Promise.race immediately and release sendingTurn if this submit owns it!
  if (!s || s.invalidated) return;
  s.invalidated = true;
  s.invalidateReason = reason;
  s.attachedToDraft = false;
  if (typeof s.resolveInvalidated === "function") s.resolveInvalidated(reason);
  if (activeSubmitId === s.id){
    activeSubmitId = null;
    sendingTurn = false;
  }
}
function invalidatePendingSubmitsForChat(cid, reason = "", onlyAttached = true){
  for (const s of pendingSubmits){
    if (cid && s.chatId !== cid) continue;
    if (onlyAttached && !s.attachedToDraft) continue;
    invalidateSubmit(s, reason);
  }
}
function splitPendingSubmitDraft(submit, liveText, liveAtts){
  // Codex R10/R11: Unified split separating the original submitted edit (A + [imgA])
  // from follow-up user input (B + [imgB]). Uses chatTextInputVersions to preserve explicitly
  // re-typed identical instructions while still stripping untouched text on attachment-only adds!
  const curText = typeof liveText === "string" ? liveText : "";
  const curAtts = liveAttachmentsOf(liveAtts);
  const origAtts = liveAttachmentsOf(submit.snapshotAttachments);
  const extraAtts = curAtts.filter(a => !submit.snapshotAttIds.has(a.id));
  const textExplicitlyEdited = ((chatTextInputVersions[submit.chatId] || 0) !== submit.snapshotTextInputVersion);
  const extraText = (curText !== submit.snapshotText || (textExplicitlyEdited && curText.trim().length > 0)) ? curText : "";
  const hasFollowUp = hasDraftContent(extraText, extraAtts);
  return {
    original: { text: submit.snapshotText, attachments: origAtts, edit: submit.editSnap },
    followUp: { text: extraText, attachments: extraAtts },
    hasFollowUp
  };
}
function markDraftTouched(){
  bumpDraftVersion(editingState ? editingState.chatId : activeChatId);
  saveActiveComposerToDrafts();
}
)HTML";

    static constexpr std::string_view kPart4 = R"HTML(function handlePostSyncDrafts(prevActiveChatId){
  const delReason = lang === "ko"
    ? "원본 대화가 다른 탭에서 삭제되어 초안을 보존했습니다."
    : "Original chat was deleted in another tab — draft preserved.";
  const editReason = lang === "ko"
    ? "원본 대화가 다른 탭에서 변경되어 편집 초안을 보존했습니다."
    : "Original chat changed in another tab — edit draft preserved.";
  const autoSwitchedByDelete = Boolean(prevActiveChatId && prevActiveChatId !== activeChatId);
  let clearActiveWithoutAutoLoad = false;

  // 1. Check active editingState (cross-tab delete/edit OR single-tab Regenerate bumping rev!)
  if (editingState){
    const ec = chats.find(x => x.id === editingState.chatId);
    const deleted = isChatDeleted(editingState.chatId) || !ec;
    const broken = !deleted && (ec.rev !== editingState.baseRev || !ec.messages.some(m => m.id === editingState.msgId && m.role === "user"));
    if (deleted || broken){
      const fromId = editingState.chatId;
      // Codex R8 P0-1: On edit conflict (not deleted), preserve underlying savedPlain as a DEFERRED draft
      // so empty composer NEVER wipes chatDrafts[fromId] on subsequent chat switches!
      evacuateChatDraftsToRecovery(fromId, deleted ? delReason : editReason, {
        includeActiveComposer: true,
        keepPlainInDeferred: !deleted,
        evacuateDetachedPreCommit: deleted
      });
      clearActiveWithoutAutoLoad = true;
    }
  } else if (autoSwitchedByDelete){
    // Codex R8 P0-2: NEVER pre-delete chatDrafts[prevActiveChatId]! Evacuate via unified helper so
    // consecutive remote deletions (C then D) ALWAYS recover D's deferred draft + nested savedPlain!
    evacuateChatDraftsToRecovery(prevActiveChatId, delReason, { includeActiveComposer: true, evacuateDetachedPreCommit: true });
    clearActiveWithoutAutoLoad = true;
  }

  // 2. Sweep ALL remaining chatDrafts for remote deletion or edit conflict
  for (const cid of Object.keys(chatDrafts)){
    const d = chatDrafts[cid];
    if (!d){ delete chatDrafts[cid]; continue; }
    const liveC = chats.find(c => c.id === cid);
    if (isChatDeleted(cid) || !liveC){
      evacuateChatDraftsToRecovery(cid, delReason, { includeActiveComposer: false, evacuateDetachedPreCommit: true });
      if (cid === prevActiveChatId || cid === activeChatId) clearActiveWithoutAutoLoad = true;
    } else if (d.edit){
      const broken = (liveC.rev !== d.edit.baseRev || !liveC.messages.some(m => m.id === d.edit.msgId && m.role === "user"));
      if (broken){
        evacuateChatDraftsToRecovery(cid, editReason, { includeActiveComposer: false, keepPlainInDeferred: true });
      }
    }
  }

  // 2b. Codex R11 P1-3: Sweep ALL detached pre-commit submits (reading OR locking!) whose target chat was deleted or edit rev broke!
  for (const s of pendingSubmits.slice()){
    if (!s.invalidated && !s.attachedToDraft && (s.stage === "reading" || s.stage === "locking")){
      const liveC = chats.find(c => c.id === s.chatId);
      const deleted = isChatDeleted(s.chatId) || !liveC;
      const editBroken = !deleted && s.isEdit && s.editSnap &&
        (liveC.rev !== s.editSnap.baseRev || !liveC.messages.some(m => m.id === s.editSnap.msgId && m.role === "user"));
      if (deleted || editBroken){
        if (hasDraftContent(s.snapshotText, s.snapshotAttachments)){
          const dsAtts = liveAttachmentsOf(s.snapshotAttachments);
          reownAttachments(dsAtts, "recovery");
          pushRecoveredDraft(s.snapshotText, dsAtts, s.chatId, deleted ? delReason : editReason, s.editSnap);
        }
        invalidateSubmit(s, deleted ? "remote_deleted" : "remote_conflict");
      }
    }
  }

  // 3. On automatic remote-delete or edit-conflict switch, leave active composer empty & defer destination draft!
  if (clearActiveWithoutAutoLoad && !editingState){
    promptEl.value = "";
    promptEl.style.height = "auto";
    composerAttachments = [];
    renderImageStrip();
    const destDraft = chatDrafts[activeChatId];
    deferredDraftChatId = (destDraft && (hasDraftContent(destDraft.text, destDraft.attachments) ||
      (destDraft.savedPlain && hasDraftContent(destDraft.savedPlain.text, destDraft.savedPlain.attachments))))
      ? activeChatId : null;
    renderRecoveredBanner();
  }
}
function renderSidebar(){
  const list = $("chatList");
  list.innerHTML = "";
  for (const c of chats){
    const item = document.createElement("div");
    item.className = "chat-item" + (c.id === activeChatId ? " active" : "");
    const title = document.createElement("span");
    title.className = "chat-title";
    title.textContent = c.title || (lang === "ko" ? "새 대화" : "New Chat");
    const del = document.createElement("button");
    del.className = "chat-del";
    del.innerHTML = "&times;";
    del.onclick = e => {
      e.stopPropagation();
      const targetId = c.id;
      const wasActive = (targetId === activeChatId);
      for (const s of pendingSubmits){
        if (s.chatId === targetId && !s.invalidated && (s.stage === "reading" || s.stage === "locking")){
          cancelAttachmentsOwnedBy(s.snapshotAttachments, "submit");
        }
      }
      invalidatePendingSubmitsForChat(targetId, "delete", false);
      // Codex R8 P0-4: ONLY cancel attachments still actively owned by targetId (NEVER recovered/restored ones!)
      if (editingState && editingState.chatId === targetId){
        cancelAttachmentsOwnedBy(composerAttachments, targetId);
        if (editingState.savedPlain) cancelAttachmentsOwnedBy(editingState.savedPlain.attachments, targetId);
        detachEditBannerOnly();
      }
      const d = chatDrafts[targetId];
      if (d){
        cancelAttachmentsOwnedBy(d.attachments, targetId);
        if (d.savedPlain) cancelAttachmentsOwnedBy(d.savedPlain.attachments, targetId);
      }
      delete chatDrafts[targetId];
      if (deferredDraftChatId === targetId) deferredDraftChatId = null;
      deletedChats[targetId] = Date.now();
      if (activeTurn && activeTurn.chatId === targetId){
        activeTurn.dropped = true;
        if (abortCtrl) abortCtrl.abort();
      }
      chats = chats.filter(x => x.id !== targetId);
      if (!chats.length) chats.push({ id: makeChatId(), title: "", messages: [], rev: 1, updatedAt: Date.now() });
      if (wasActive){
        activeChatId = chats[0].id;
        loadComposerForChat(activeChatId);
      }
      renderSidebar(); renderChat();
      withChatStoreLock(() => {
        const prevActive = activeChatId;
        deletedChats[targetId] = Math.max(deletedChats[targetId] || 0, Date.now());
        refreshChatsFromStorage();
        writeChatsToStorage();
        handlePostSyncDrafts(prevActive);
        renderSidebar(); renderChat();
      });
    };
    item.onclick = () => {
      if (c.id === activeChatId && deferredDraftChatId !== c.id && (!editingState || editingState.chatId === c.id)){
        $("sidebar").classList.remove("open");
        return;
      }
      if (c.id !== activeChatId){
        if (editingState || deferredDraftChatId !== activeChatId){
          saveActiveComposerToDrafts();
        }
        detachEditBannerOnly();
      }
      activeChatId = c.id;
      loadComposerForChat(activeChatId);
      $("sidebar").classList.remove("open");
      renderSidebar(); renderChat();
    };
    item.appendChild(title);
    item.appendChild(del);
    list.appendChild(item);
  }
}

function buildMsgNode(msg, idx, isLiveDraft = false){
  const d = document.createElement("div");
  d.className = "msg " + msg.role;
  const head = document.createElement("div");
  head.className = "msg-head";
  head.innerHTML = `<span>${msg.role === "user" ? (lang==="ko"?"사용자":"User") : (msg.model || serverInfo.model)}</span>`;
  const acts = document.createElement("div");
  acts.className = "msg-actions";
  const cpBtn = document.createElement("button");
  cpBtn.className = "msg-act";
  cpBtn.textContent = t("copy");
  cpBtn.onclick = () => {
    navigator.clipboard?.writeText(msg.text || "").then(() => {
      cpBtn.textContent = t("copied");
      setTimeout(() => cpBtn.textContent = t("copy"), 1200);
    });
  };
  acts.appendChild(cpBtn);
  if (msg.role === "user"){
    const edBtn = document.createElement("button");
    edBtn.className = "msg-act";
    edBtn.textContent = t("edit");
    edBtn.onclick = () => {
      if (abortCtrl || sendingTurn) return;
      const ac = activeChat();
      let nextSavedPlain = null;
      const displacedReason = lang === "ko"
        ? "새 편집을 시작하기 전에 기존 초안을 복구 목록에 보존했습니다."
        : "Existing draft preserved in recovery before starting a new edit.";
      if (editingState){
        // Preserve previous edit draft in recovery while keeping underlying savedPlain intact!
        nextSavedPlain = editingState.savedPlain || null;
        if (hasDraftContent(promptEl.value, composerAttachments)){
          const prevAtts = liveAttachmentsOf(composerAttachments);
          pushRecoveredDraft(promptEl.value, prevAtts, editingState.chatId, displacedReason, {
            chatId: editingState.chatId, msgId: editingState.msgId, baseRev: editingState.baseRev, displayIdx: editingState.displayIdx
          });
        }
        detachEditBannerOnly();
      } else if (deferredDraftChatId === ac.id && chatDrafts[ac.id]){
        // Codex R8 P0-3: If deferred draft is an EDIT draft (which may contain nested savedPlain P),
        // evacuate BOTH E and P cleanly into recovery so P is NEVER lost!
        const def = chatDrafts[ac.id];
        if (def.edit){
          evacuateChatDraftsToRecovery(ac.id, displacedReason, { includeActiveComposer: false });
        } else {
          nextSavedPlain = { text: def.text, attachments: liveAttachmentsOf(def.attachments) };
          deferredDraftChatId = null;
        }
      } else if (hasDraftContent(promptEl.value, composerAttachments)){
        nextSavedPlain = { text: promptEl.value, attachments: liveAttachmentsOf(composerAttachments) };
      }
      promptEl.value = msg.text || "";
      composerAttachments = (msg.images || []).map(u => makeReadyAttachment(u, "", ac.id));
      renderImageStrip();
      showEditMode(ac.id, msg.id, ac.rev, idx, nextSavedPlain);
      bumpDraftVersion(ac.id);
      saveActiveComposerToDrafts();
      renderRecoveredBanner();
      promptEl.focus();
    };
    acts.appendChild(edBtn);
  } else if (!isLiveDraft && idx === activeChat().messages.length - 1){
    const rgBtn = document.createElement("button");
    rgBtn.className = "msg-act";
    rgBtn.textContent = t("regen");
    rgBtn.onclick = () => {
      if (abortCtrl || sendingTurn) return;
      clearErrorBanner();
      const ac = activeChat();
      const last = ac && ac.messages.length ? ac.messages[ac.messages.length - 1] : null;
      if (!last || last.role !== "assistant") return;
      const prevUser = (ac.messages.length >= 2 && ac.messages[ac.messages.length - 2].role === "user")
        ? ac.messages[ac.messages.length - 2]
        : null;
      const params = captureTurnParams();
      if (params.schemaError){ showErrorBanner(params.schemaError); return; }
      // Keep the previous good assistant answer intact in memory & localStorage until regeneration succeeds!
      runAssistantTurn({
        chatId: ac.id,
        parentUserMsgId: prevUser ? prevUser.id : null,
        baseRev: ac.rev,
        replaceMsgId: last.id,
        params
      });
    };
    acts.appendChild(rgBtn);
  }
  head.appendChild(acts);
  d.appendChild(head);

  if (msg.images && msg.images.length){
    const imRow = document.createElement("div");
    imRow.className = "msg-imgs";
    for (const src of msg.images){
      const img = document.createElement("img");
      img.src = src;
      imRow.appendChild(img);
    }
    d.appendChild(imRow);
  }

  let thinkDetails = null, thinkBody = null, thinkSum = null;
  if (msg.reasoning){
    thinkDetails = document.createElement("details");
    thinkDetails.className = "think";
    thinkSum = document.createElement("summary");
    thinkSum.textContent = t("thinking") + (msg.thinkSec ? ` (${msg.thinkSec.toFixed(1)}s)` : "");
    thinkBody = document.createElement("div");
    thinkBody.className = "think-body";
    thinkBody.textContent = msg.reasoning;
    thinkDetails.appendChild(thinkSum);
    thinkDetails.appendChild(thinkBody);
    d.appendChild(thinkDetails);
  }

  const body = document.createElement("div");
  body.className = "md";
  if (msg.role === "assistant"){
    const r = renderMarkdown(msg.text || "");
    body.innerHTML = r.html;
    wireCopyButtons(body, r.blocks);
  } else {
    body.style.whiteSpace = "pre-wrap";
    body.textContent = msg.text || "";
  }
  d.appendChild(body);

  if (msg.tool_calls && msg.tool_calls.length){
    for (const tc of msg.tool_calls){
      const tcEl = document.createElement("div");
      tcEl.className = "toolcall";
      tcEl.textContent = "tool_call: " + (tc.function ? tc.function.name + "(" + tc.function.arguments + ")" : JSON.stringify(tc));
      d.appendChild(tcEl);
    }
  }

  if (msg.meta){
    const m = document.createElement("div");
    m.className = "meta";
    m.innerHTML =
      `<span><b>${msg.meta.toks.toFixed(1)} tok/s</b></span>` +
      `<span>E[&tau;] = <b>${msg.meta.tau.toFixed(2)}</b></span>` +
      `<span>TTFT = <b>${msg.meta.ttft.toFixed(0)} ms</b></span>` +
      `<span class="${msg.meta.cached>0?'hit':''}">KV: <b>${msg.meta.cached}/${msg.meta.prompt}</b></span>`;
    d.appendChild(m);
  }
  return { wrap: d, body, thinkDetails, thinkBody, thinkSum };
}

)HTML";

    static constexpr std::string_view kPart5 = R"HTML(function renderRecoveredBanner(){
  let rb = $("recoveredDraftBanner");
  const defD = (deferredDraftChatId && deferredDraftChatId === activeChatId) ? chatDrafts[activeChatId] : null;
  const hasDeferred = Boolean(defD && (hasDraftContent(defD.text, defD.attachments) || (defD.savedPlain && hasDraftContent(defD.savedPlain.text, defD.savedPlain.attachments))));
  if (!recoveredDrafts.length && !hasDeferred){
    if (rb) rb.remove();
    return;
  }
  if (!rb){
    rb = document.createElement("div");
    rb.id = "recoveredDraftBanner";
    rb.style.cssText = "display:flex;flex-direction:column;gap:6px;padding:6px 10px;margin-bottom:6px;border-radius:8px;background:rgba(245,158,11,.16);border:1px solid var(--warn);font-size:12px;";
    promptEl.parentNode.insertBefore(rb, promptEl);
  }
  rb.innerHTML = "";
  if (hasDeferred){
    const row = document.createElement("div");
    row.style.cssText = "display:flex;align-items:center;justify-content:space-between;gap:8px;";
    const info = document.createElement("span");
    info.textContent = lang === "ko"
      ? "이 대화에 저장된 미전송 초안이 있습니다 (자동 전송 방지를 위해 대기 중)."
      : "This chat has an unsent saved draft (held back to prevent accidental send).";
    const loadBtn = document.createElement("button");
    loadBtn.id = "loadSavedDraftBtn";
    loadBtn.className = "msg-act";
    loadBtn.textContent = lang === "ko" ? "저장된 초안 불러오기" : "Load Saved Draft";
    loadBtn.onclick = () => { loadComposerForChat(activeChatId); promptEl.focus(); };
    row.appendChild(info);
    row.appendChild(loadBtn);
    rb.appendChild(row);
  }
  recoveredDrafts.forEach((item, i) => {
    const row = document.createElement("div");
    row.style.cssText = "display:flex;align-items:center;justify-content:space-between;gap:8px;";
    const readyCnt = item.attachments.filter(a => !a.cancelled && a.status === "ready").length;
    const readCnt = item.attachments.filter(a => !a.cancelled && a.status === "reading").length;
    const errCnt = item.attachments.filter(a => !a.cancelled && a.status === "error").length;
    const parts = [];
    if (readyCnt + readCnt > 0) parts.push(`+${readyCnt + readCnt} img${readCnt ? " loading" : ""}`);
    if (errCnt > 0) parts.push(`${errCnt} failed`);
    const imgTag = parts.length ? ` [${parts.join(", ")}]` : "";
    const preview = (item.text || "").trim().slice(0, 60) + imgTag;
    const info = document.createElement("span");
    info.textContent = `${item.reason}${preview ? " — " + preview : ""}`;
    const btnWrap = document.createElement("div");
    btnWrap.style.cssText = "display:flex;gap:6px;flex-shrink:0;";
    const mvBtn = document.createElement("button");
    if (i === 0) mvBtn.id = "moveDraftBtn";
    mvBtn.className = "msg-act recover-restore-btn";
    mvBtn.dataset.recoverId = item.id;
    mvBtn.textContent = lang === "ko" ? "현재 대화로 복구" : "Restore to Current Chat";
    mvBtn.onclick = () => restoreRecoveredDraft(item.id);
    const dsBtn = document.createElement("button");
    if (i === 0) dsBtn.id = "discardDraftBtn";
    dsBtn.className = "msg-act recover-discard-btn";
    dsBtn.dataset.recoverId = item.id;
    dsBtn.textContent = lang === "ko" ? "초안 폐기" : "Discard";
    dsBtn.onclick = () => discardRecoveredDraft(item.id);
    btnWrap.appendChild(mvBtn);
    btnWrap.appendChild(dsBtn);
    row.appendChild(info);
    row.appendChild(btnWrap);
    rb.appendChild(row);
  });
}
function renderChat(){
  chatEl.innerHTML = "";
  const c = activeChat();
  const showLiveTurn = Boolean(activeTurn && activeTurn.chatId === c.id && !activeTurn.dropped);
  if (!c.messages.length && !showLiveTurn){
    chatEl.innerHTML = `<div class="empty"><h2>${t("emptyTitle")}</h2><p>${t("emptyDesc")}</p></div>`;
    return;
  }
  c.messages.forEach((m, i) => {
    if (showLiveTurn && activeTurn.replaceMsgId && m.id === activeTurn.replaceMsgId){
      const built = buildMsgNode(activeTurn.draft, i, true);
      activeTurn.wrap = built.wrap;
      activeTurn.bodyEl = built.body;
      activeTurn.thinkDetails = built.thinkDetails;
      activeTurn.thinkBody = built.thinkBody;
      activeTurn.thinkSum = built.thinkSum;
      chatEl.appendChild(built.wrap);
    } else {
      chatEl.appendChild(buildMsgNode(m, i, false).wrap);
    }
  });
  if (showLiveTurn && !activeTurn.replaceMsgId){
    const built = buildMsgNode(activeTurn.draft, c.messages.length, true);
    activeTurn.wrap = built.wrap;
    activeTurn.bodyEl = built.body;
    activeTurn.thinkDetails = built.thinkDetails;
    activeTurn.thinkBody = built.thinkBody;
    activeTurn.thinkSum = built.thinkSum;
    chatEl.appendChild(built.wrap);
  }
  chatEl.scrollTop = chatEl.scrollHeight;
}

function renderImageStrip(){
  const strip = $("imgStrip");
  strip.innerHTML = "";
  composerAttachments.forEach((att, i) => {
    if (!att || att.cancelled) return;
    const box = document.createElement("div");
    box.className = "img-thumb";
    if (att.status === "ready" && att.dataUrl){
      const img = document.createElement("img");
      img.src = att.dataUrl;
      box.appendChild(img);
    } else {
      const tag = document.createElement("span");
      tag.style.cssText = "display:flex;align-items:center;justify-content:center;width:100%;height:100%;font-size:10px;padding:4px;text-align:center;";
      tag.textContent = att.status === "error" ? "ERR" : "...";
      box.appendChild(tag);
    }
    const rm = document.createElement("button");
    rm.innerHTML = "&times;";
    rm.onclick = () => {
      att.cancelled = true;
      const claimedSub = pendingSubmits.find(s => s.attachedToDraft && !s.invalidated && s.snapshotAttIds.has(att.id)) || null;
      if (claimedSub){
        // Codex R11 P0-1: Split original edit vs follow-up BEFORE invalidating so removing a claimed
        // attachment restores original text & remaining snapshot attachments onto Q1 and saves follow-up separately!
        const curText = promptEl.value;
        const parts = splitPendingSubmitDraft(claimedSub, curText, composerAttachments);
        if (parts.hasFollowUp || curText !== claimedSub.snapshotText){
          promptEl.value = parts.original.text;
          promptEl.style.height = "auto";
          if (promptEl.value) promptEl.style.height = Math.min(200, promptEl.scrollHeight) + "px";
          composerAttachments = parts.original.attachments;
          reownAttachments(composerAttachments, claimedSub.chatId);
          if (parts.hasFollowUp){
            const fuReason = lang === "ko"
              ? "첨부 제거로 제출이 취소되어 입력 중이던 후속 초안을 복구 목록에 분리 보존했습니다."
              : "Submission cancelled by attachment removal — follow-up draft preserved separately in recovery.";
            reownAttachments(parts.followUp.attachments, "recovery");
            pushRecoveredDraft(parts.followUp.text, parts.followUp.attachments, claimedSub.chatId, fuReason, null);
          }
        } else {
          composerAttachments.splice(i, 1);
        }
        invalidateSubmit(claimedSub, "att_removed");
        for (const s of pendingSubmits){
          if (s.attachedToDraft && s.snapshotAttIds.has(att.id)) invalidateSubmit(s, "att_removed");
        }
        saveActiveComposerToDrafts();
        bumpDraftVersion(claimedSub.chatId);
        renderImageStrip();
        renderRecoveredBanner();
        return;
      }
      composerAttachments.splice(i, 1);
      markDraftTouched();
      renderImageStrip();
    };
    box.appendChild(rm);
    strip.appendChild(box);
  });
}

function startAttachmentRead(file, owner = null){
  // Codex R7/R8: Single live attachment object with explicit owner, preserving exact selection order,
  // transferring cleanly across chatDrafts/recoveredDrafts without invalidation, and surfacing read errors!
  const slot = {
    id: makeMsgId(),
    name: file.name || "image",
    owner: owner !== null ? owner : (editingState ? editingState.chatId : activeChatId),
    status: "reading",
    dataUrl: null,
    cancelled: false,
    promise: null
  };
  slot.promise = new Promise(resolve => {
    const r = new FileReader();
    const finish = (status, dataUrl) => {
      if (slot.cancelled){
        resolve({ status: "cancelled", dataUrl: null });
        return;
      }
      slot.status = status;
      slot.dataUrl = (status === "ready") ? dataUrl : null;
      if (composerAttachments.includes(slot)) renderImageStrip();
      if (recoveredDrafts.some(d => d.attachments.includes(slot))) renderRecoveredBanner();
      resolve({ status: slot.status, dataUrl: slot.dataUrl });
    };
    r.onload = () => finish(r.result ? "ready" : "error", r.result || null);
    r.onerror = () => finish("error", null);
    r.onabort = () => finish("error", null);
    try { r.readAsDataURL(file); } catch { finish("error", null); }
  });
  return slot;
}

function addImageFiles(files){
  const imgFiles = Array.from(files || []).filter(f => f && f.type && f.type.startsWith("image/"));
  if (!imgFiles.length) return;
  if (deferredDraftChatId === activeChatId) flushDeferredDraftToRecovery();
  const ownerId = editingState ? editingState.chatId : activeChatId;
  for (const f of imgFiles){
    composerAttachments.push(startAttachmentRead(f, ownerId));
  }
  bumpDraftVersion(ownerId);
  saveActiveComposerToDrafts();
  renderImageStrip();
}

function captureTurnParams(){
  // Codex R7 P1-3: Synchronously capture all inference settings BEFORE first await so switching chats or
  // changing model/system prompt/max_tokens during image read or Web Lock wait NEVER leaks into an already-submitted turn!
  const rawSchema = ($("schemaBox").value || "").trim();
  let responseFormat = null;
  let schemaError = null;
  if (rawSchema){
    try {
      responseFormat = { type: "json_schema", json_schema: { name: "custom", strict: true, schema: JSON.parse(rawSchema) } };
    } catch (e) {
      schemaError = "Invalid JSON schema: " + (e.message || String(e));
    }
  }
  const parsedMaxTok = parseInt($("maxTok").value || "", 10);
  const seedStr = ($("seedBox").value || "").trim();
  const parsedSeed = seedStr !== "" ? parseInt(seedStr, 10) : null;
  return {
    model: $("modelSelect").value || serverInfo.model || "default",
    sysPrompt: ($("sysPrompt").value || "").trim(),
    temperature: parseFloat($("temp").value || "0"),
    top_p: parseFloat($("topP").value || "1"),
    top_k: parseInt($("topK").value || "0", 10),
    min_p: parseFloat($("minP").value || "0"),
    repeat_penalty: parseFloat($("repPen").value || "1"),
    reasoning_effort: $("reasonSel").value || "auto",
    max_tokens: (Number.isFinite(parsedMaxTok) && parsedMaxTok >= 1) ? parsedMaxTok : null,
    seed: (parsedSeed !== null && Number.isFinite(parsedSeed)) ? parsedSeed : null,
    response_format: responseFormat,
    schemaError
  };
}

function authHeaders(){
  const h = { "Content-Type": "application/json" };
  const k = ($("apiKey").value || "").trim();
  if (k) h["Authorization"] = "Bearer " + k;
  return h;
}
async function pollStatus(){
  try {
    const r = await fetch("/health");
    const d = await r.json();
    const pill = $("statusPill"), txt = $("statusTxt"), banner = $("loadBanner");
    if (r.status === 503 || d.status === "loading" || d.status === "swapping"){
      pill.className = "pill warn";
      txt.textContent = d.status === "swapping" ? "swapping..." : "loading...";
      banner.textContent = t("loadingModel") + (d.model ? " (" + d.model + ")" : "");
      banner.classList.add("show");
      return;
    }
    if (banner.dataset.error !== "1") banner.classList.remove("show");
    serverInfo = d;
    pill.className = "pill ok";
    txt.textContent = d.loaded === false ? "idle" : ((d.drafter ? "Spec " : "") + (d.kv_mode || t("ready")));
    if (d.max_context) $("maxTok").max = String(d.max_context);
    if (Number.isFinite(d.default_max_tokens) && d.default_max_tokens > 0 && !$("maxTok").dataset.touched){
      const cap = d.max_context ? Math.min(d.default_max_tokens, Math.max(16, d.max_context - 64)) : d.default_max_tokens;
      $("maxTok").value = String(cap);
    }
    $("attachBtn").style.display = (d.vision === false) ? "none" : "inline-flex";
    const ms = $("modelSelect");
    const mr = await fetch("/v1/models", { headers: authHeaders() });
    if (mr.ok){
      const md = await mr.json();
      const curVal = ms.value || d.model;
      ms.innerHTML = "";
      const nextLoadedMap = {};
      for (const m of (md.data || [])){
        const isLoaded = (typeof m.loaded === "boolean") ? m.loaded : (d.loaded !== false);
        nextLoadedMap[m.id] = isLoaded;
        const opt = document.createElement("option");
        opt.value = m.id;
        opt.textContent = (isLoaded ? "* " : "") + m.id;
        if (m.id === curVal || (!curVal && isLoaded)) opt.selected = true;
        ms.appendChild(opt);
      }
      if (!ms.options.length && d.model){
        nextLoadedMap[d.model] = (d.loaded !== false);
        const opt = document.createElement("option");
        opt.value = d.model; opt.textContent = d.model; ms.appendChild(opt);
      }
      modelLoadedMap = nextLoadedMap;
    }
    const sr = await fetch("/slots", { headers: authHeaders() });
    if (sr.ok){
      const sd = await sr.json();
      const kp = sd.kv_pool || {};
      const tot = kp.total_pages || 0;
      const used = (kp.active_pinned_pages || 0) + (kp.cached_evictable_pages || 0);
      const pct = tot > 0 ? Math.min(100, Math.round(used * 100 / tot)) : 0;
      const act = Array.isArray(sd) ? sd.filter(s => s.is_processing).length : ((sd.telemetry && sd.telemetry.active_slots) || 0);
      const mx = Array.isArray(sd) ? sd.length : (sd.max_slots || 1);
      $("kvTxt").textContent = `S:${act}/${mx} KV:${pct}%`;
      $("kvFill").style.width = pct + "%";
    }
  } catch {
    $("statusPill").className = "pill err";
    $("statusTxt").textContent = t("offline");
  }
}

function isModelCurrentlyLoaded(modelId){
  if (!modelId || modelId === "default") return serverInfo.loaded !== false;
  if (serverInfo.loaded === false) return false;
  if (Object.prototype.hasOwnProperty.call(modelLoadedMap, modelId)) return Boolean(modelLoadedMap[modelId]);
  if (serverInfo.model && serverInfo.model !== "default") return modelId === serverInfo.model;
  return true;
}

async function ensureModelLoaded(modelId, signal){
  if (!modelId || modelId === "default" || isModelCurrentlyLoaded(modelId)) return true;
  const banner = $("loadBanner");
  if (banner){
    banner.textContent = t("loadingModel") + " (" + modelId + ")";
    banner.classList.add("show");
  }
  const lr = await fetch("/v1/models/load", {
    method: "POST",
    headers: authHeaders(),
    body: JSON.stringify({ model: modelId }),
    signal
  });
  if (!lr.ok){
    const errTxt = await lr.text();
    throw new Error(`Model load failed (HTTP ${lr.status}): ${errTxt}`);
  }
  modelLoadedMap[modelId] = true;
  serverInfo.loaded = true;
  serverInfo.model = modelId;
  await pollStatus();
  return true;
}
)HTML";

    static constexpr std::string_view kPart6 = R"HTML(async function runAssistantTurn(opts = {}){
  const turnChatId = opts.chatId || activeChatId;
  const c0 = chats.find(x => x.id === turnChatId);
  if (!c0 || isChatDeleted(turnChatId)) return;
  const replaceMsgId = opts.replaceMsgId || null;
  const parentUserMsgId = (opts.parentUserMsgId !== undefined)
    ? opts.parentUserMsgId
    : (c0.messages.length ? c0.messages[c0.messages.length - 1].id : null);
  const baseRev = Number.isFinite(opts.baseRev) ? opts.baseRev : c0.rev;
  const params = opts.params || captureTurnParams();
  const apiMessages = [];
  if (params.sysPrompt) apiMessages.push({ role: "system", content: params.sysPrompt });
  for (const m of c0.messages){
    if (replaceMsgId && m.id === replaceMsgId) continue;
    if (m.role === "user" && m.images && m.images.length){
      const parts = m.images.map(u => ({ type: "image_url", image_url: { url: u } }));
      if (m.text) parts.push({ type: "text", text: m.text });
      apiMessages.push({ role: "user", content: parts });
    } else {
      const o = { role: m.role, content: m.text || "" };
      if (m.reasoning) o.reasoning_content = m.reasoning;
      if (m.tool_calls && m.tool_calls.length) o.tool_calls = m.tool_calls;
      apiMessages.push(o);
    }
  }

  const chosenModel = params.model || serverInfo.model || "default";
  const msgId = makeMsgId();
  const draftMsg = { id: msgId, role: "assistant", model: chosenModel, text: "", reasoning: "", tool_calls: [], thinkSec: 0, meta: null };
  const turn = {
    chatId: turnChatId,
    msgId,
    parentUserMsgId,
    replaceMsgId,
    baseRev,
    draft: draftMsg,
    dropped: false,
    wrap: null,
    bodyEl: null,
    thinkDetails: null,
    thinkBody: null,
    thinkSum: null
  };
  let thinkT0 = 0;
  let turnError = null;
  let aborted = false;
  let sawDone = false;
  let finishReason = "";

  activeTurn = turn;
  const turnAbortCtrl = new AbortController();
  abortCtrl = turnAbortCtrl;
  sendBtn.textContent = t("stop");
  sendBtn.className = "danger";
  renderChat();

  try {
    await ensureModelLoaded(chosenModel, turnAbortCtrl.signal);
    const reqBody = {
      model: chosenModel,
      messages: apiMessages,
      stream: true,
      stream_options: { include_usage: true },
      temperature: params.temperature,
      top_p: params.top_p,
      top_k: params.top_k,
      min_p: params.min_p,
      repeat_penalty: params.repeat_penalty,
      reasoning_effort: params.reasoning_effort
    };
    const parsedMaxTok = params.max_tokens;
    if (Number.isFinite(parsedMaxTok) && parsedMaxTok >= 1) reqBody.max_tokens = parsedMaxTok;
    if (params.seed !== null && Number.isFinite(params.seed)) reqBody.seed = params.seed;
    if (params.response_format) reqBody.response_format = params.response_format;

    const resp = await fetch("/v1/chat/completions", {
      method: "POST", headers: authHeaders(), body: JSON.stringify(reqBody), signal: turnAbortCtrl.signal
    });
    if (!resp.ok){
      turnError = `HTTP ${resp.status}: ` + await resp.text();
      return;
    }
    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    let buf = "", finalMeta = null, finalUsage = null, renderTick = 0;
    const isDomAttached = () => !turn.dropped && activeChatId === turnChatId && turn.bodyEl && turn.bodyEl.isConnected;
    const paintMd = () => {
      if (!isDomAttached()) return;
      const r = renderMarkdown(draftMsg.text);
      turn.bodyEl.innerHTML = r.html;
      wireCopyButtons(turn.bodyEl, r.blocks);
      chatEl.scrollTop = chatEl.scrollHeight;
    };
    let sseErr = false;
    while (!sseErr && !turn.dropped){
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let idx;
      while ((idx = buf.indexOf("\n\n")) !== -1){
        const frame = buf.slice(0, idx).trim();
        buf = buf.slice(idx + 2);
        for (const line of frame.split("\n")){
          if (!line.startsWith("data:")) continue;
          const payload = line.slice(5).trim();
          if (payload === "[DONE]"){ sawDone = true; continue; }
          const ev = JSON.parse(payload);
          if (ev && ev.error){
            turnError = (typeof ev.error === "string") ? ev.error : (ev.error.message || JSON.stringify(ev.error));
            sseErr = true;
            try { reader.cancel(); } catch {}
            break;
          }
          if (ev.choices && ev.choices.length){
            if (typeof ev.choices[0].finish_reason === "string" && ev.choices[0].finish_reason.length > 0){
              finishReason = ev.choices[0].finish_reason;
            }
            const delta = ev.choices[0].delta || {};
            if (delta.reasoning_content){
              draftMsg.reasoning += delta.reasoning_content;
              if (!thinkT0) thinkT0 = performance.now();
              draftMsg.thinkSec = (performance.now() - thinkT0) / 1000;
              if (isDomAttached()){
                if (!turn.thinkDetails){
                  turn.thinkDetails = document.createElement("details");
                  turn.thinkDetails.className = "think";
                  turn.thinkDetails.open = true;
                  turn.thinkSum = document.createElement("summary");
                  turn.thinkBody = document.createElement("div");
                  turn.thinkBody.className = "think-body";
                  turn.thinkDetails.appendChild(turn.thinkSum);
                  turn.thinkDetails.appendChild(turn.thinkBody);
                  turn.wrap.insertBefore(turn.thinkDetails, turn.bodyEl);
                }
                turn.thinkSum.textContent = `${t("thinking")} (${draftMsg.thinkSec.toFixed(1)}s)`;
                turn.thinkBody.textContent = draftMsg.reasoning;
              }
            }
            if (delta.content){
              if (turn.thinkDetails && turn.thinkDetails.open && !draftMsg.text) turn.thinkDetails.open = false;
              draftMsg.text += delta.content;
              const now = performance.now();
              if (now - renderTick > 45){ renderTick = now; paintMd(); }
            }
            if (delta.tool_calls && delta.tool_calls.length){
              for (const tc of delta.tool_calls) draftMsg.tool_calls.push(tc);
            }
          }
          if (ev.meta_info) finalMeta = ev.meta_info;
          if (ev.usage) finalUsage = ev.usage;
        }
        if (sseErr || turn.dropped) break;
      }
    }
    paintMd();
    if (finalMeta && finalUsage){
      const cached = (finalUsage.prompt_tokens_details && finalUsage.prompt_tokens_details.cached_tokens) || 0;
      draftMsg.meta = { toks: finalMeta.decode_tok_per_s || 0, tau: finalMeta.spec_accept_length || 1, ttft: finalMeta.prefill_ms || 0, cached, prompt: finalUsage.prompt_tokens || 0 };
    }
  } catch (e){
    if (e && e.name === "AbortError") aborted = true;
    else turnError = e.message || String(e);
  } finally {
    if (turnAbortCtrl.signal.aborted) aborted = true;
    abortCtrl = null;
    activeTurn = null;
    sendBtn.textContent = t("send");
    sendBtn.className = "";
    const hasFinalTextOrTool = Boolean((draftMsg.text && draftMsg.text.trim().length > 0) || draftMsg.tool_calls.length > 0);
    const hasPayload = Boolean(draftMsg.text || draftMsg.reasoning || draftMsg.tool_calls.length);
    if (turnError) showErrorBanner("Error: " + turnError);
    // R3-P0-3 + R4 + CX-R4 P0-1: Never persist empty assistant messages; on Regenerate strictly require
    // !turnError && !aborted && sawDone && validFinish && hasFinalTextOrTool (never replace good answer with reasoning-only output!).
    const validFinish = Boolean(finishReason) && finishReason !== "cancelled" && finishReason !== "error" && finishReason !== "content_filter";
    const regenContentOk = hasFinalTextOrTool;
    const regenComplete = !turnError && !aborted && sawDone && validFinish && regenContentOk;
    const shouldCommit = !turn.dropped && (turn.replaceMsgId ? regenComplete : hasPayload);
    await withChatStoreLock(() => {
      const prevActive = activeChatId;
      refreshChatsFromStorage();
      if (shouldCommit){
        const liveChat = chats.find(x => x.id === turnChatId);
        if (liveChat && isTurnStillValid(turn, liveChat)){
          commitTurnToLiveChat(turn, draftMsg);
          writeChatsToStorage();
        }
      }
      handlePostSyncDrafts(prevActive);
    });
    renderSidebar(); renderChat(); pollStatus();
    promptEl.focus();
  }
}

function detachEditComposerAfterRead(submit, editSnap, targetChatId, claimedAttachments){
  const savedPlain = editSnap ? editSnap.savedPlain : null;
  const isViewingThisEdit = Boolean(editingState && editingState.chatId === targetChatId && editingState.msgId === editSnap.msgId);
  const stored = chatDrafts[targetChatId];
  const hasStoredThisEdit = Boolean(stored && stored.edit && stored.edit.msgId === editSnap.msgId);
  let curText = submit.snapshotText;
  let curAtts = claimedAttachments;
  if (isViewingThisEdit){
    curText = promptEl.value;
    curAtts = liveAttachmentsOf(composerAttachments);
  } else if (hasStoredThisEdit){
    curText = stored.text;
    curAtts = liveAttachmentsOf(stored.attachments);
  }
  const parts = splitPendingSubmitDraft(submit, curText, curAtts);

  if (!parts.hasFollowUp){
    if (isViewingThisEdit){
      detachEditBannerOnly();
      promptEl.value = "";
      promptEl.style.height = "auto";
      composerAttachments = [];
      renderImageStrip();
    }
    if (savedPlain && hasDraftContent(savedPlain.text, savedPlain.attachments)){
      const plainAtts = liveAttachmentsOf(savedPlain.attachments);
      reownAttachments(plainAtts, targetChatId);
      chatDrafts[targetChatId] = { text: savedPlain.text, attachments: plainAtts, edit: null, savedPlain: null };
      if (activeChatId === targetChatId) deferredDraftChatId = targetChatId;
    } else {
      delete chatDrafts[targetChatId];
      if (deferredDraftChatId === targetChatId) deferredDraftChatId = null;
    }
    renderRecoveredBanner();
    return;
  }

  // Codex R10 P0-1 / P1-2: Preserve ONLY the follow-up delta (extraText + extraAtts; never duplicating
  // already-sent text when only attachments were added!) and move any underlying savedPlain safely to recovery.
  const extraText = parts.followUp.text;
  const extraAtts = parts.followUp.attachments;
  if (isViewingThisEdit){
    detachEditBannerOnly();
    promptEl.value = extraText;
    promptEl.style.height = "auto";
    if (promptEl.value) promptEl.style.height = Math.min(200, promptEl.scrollHeight) + "px";
    composerAttachments = extraAtts;
    reownAttachments(composerAttachments, targetChatId);
    saveActiveComposerToDrafts();
    renderImageStrip();
  } else if (hasStoredThisEdit){
    reownAttachments(extraAtts, targetChatId);
    if (hasDraftContent(extraText, extraAtts)){
      chatDrafts[targetChatId] = { text: extraText, attachments: extraAtts, edit: null, savedPlain: null };
    } else {
      delete chatDrafts[targetChatId];
    }
  }
  if (savedPlain && hasDraftContent(savedPlain.text, savedPlain.attachments)){
    const spReason = lang === "ko"
      ? "편집 전송 중 추가 입력이 있어 기존 일반 초안을 복구 목록에 보존했습니다."
      : "Original plain draft preserved in recovery because new text/attachments were entered during edit submission.";
    pushRecoveredDraft(savedPlain.text, savedPlain.attachments, targetChatId, spReason, null);
  }
  renderRecoveredBanner();
}

function preserveEditReadFailure(submit, editSnap, targetChatId, rawPrompt, preservedAttsOnErr, readErrMsg){
  const fuReason = lang === "ko"
    ? "편집 첨부 읽기 실패로 제출 중 입력한 후속 초안을 복구 목록에 분리 보존했습니다."
    : "Edit attachment read failed — follow-up draft typed during submission preserved separately in recovery.";
  if (editSnap && editingState && editingState.chatId === targetChatId && editingState.msgId === editSnap.msgId){
    const curText = promptEl.value;
    const parts = splitPendingSubmitDraft(submit, curText, composerAttachments);
    if (parts.hasFollowUp || curText !== submit.snapshotText){
      promptEl.value = parts.original.text;
      promptEl.style.height = "auto";
      if (promptEl.value) promptEl.style.height = Math.min(200, promptEl.scrollHeight) + "px";
      composerAttachments = parts.original.attachments;
      reownAttachments(composerAttachments, targetChatId);
      if (parts.hasFollowUp){
        reownAttachments(parts.followUp.attachments, "recovery");
        pushRecoveredDraft(parts.followUp.text, parts.followUp.attachments, targetChatId, fuReason, null);
      }
    }
    saveActiveComposerToDrafts();
    renderImageStrip();
    renderRecoveredBanner();
  } else if (editSnap && chatDrafts[targetChatId] && chatDrafts[targetChatId].edit && chatDrafts[targetChatId].edit.msgId === editSnap.msgId){
    // Codex R9 P1-4 + R10 P0-1: Keep original submitted edit (A + [imgA(error)] + editSnap + savedPlain) in
    // chatDrafts[targetChatId] AND separate any follow-up (B + [imgB]) cleanly into recoveredDrafts!
    const storedEdit = chatDrafts[targetChatId];
    const parts = splitPendingSubmitDraft(submit, storedEdit.text, storedEdit.attachments);
    if (parts.hasFollowUp || storedEdit.text !== submit.snapshotText){
      reownAttachments(parts.original.attachments, targetChatId);
      chatDrafts[targetChatId] = {
        text: parts.original.text,
        attachments: parts.original.attachments,
        edit: storedEdit.edit,
        savedPlain: storedEdit.savedPlain || null
      };
      if (parts.hasFollowUp){
        reownAttachments(parts.followUp.attachments, "recovery");
        pushRecoveredDraft(parts.followUp.text, parts.followUp.attachments, targetChatId, fuReason, null);
      }
    }
    renderRecoveredBanner();
  } else if (!editSnap && activeChatId === targetChatId && !editingState && !hasComposerDraft() && !isChatDeleted(targetChatId)){
    promptEl.value = rawPrompt;
    promptEl.style.height = "auto";
    if (promptEl.value) promptEl.style.height = Math.min(200, promptEl.scrollHeight) + "px";
    composerAttachments = preservedAttsOnErr;
    reownAttachments(composerAttachments, targetChatId);
    saveActiveComposerToDrafts();
    renderImageStrip();
  } else {
    pushRecoveredDraft(rawPrompt, preservedAttsOnErr, targetChatId, readErrMsg, editSnap);
  }
}
)HTML";

    static constexpr std::string_view kPart7 = R"HTML(async function sendOrStop(){
  if (abortCtrl){ abortCtrl.abort(); return; }
  if (sendingTurn) return;
  const targetChatId = editingState ? editingState.chatId : activeChatId;
  const editSnap = editingState
    ? { chatId: editingState.chatId, msgId: editingState.msgId, baseRev: editingState.baseRev, displayIdx: editingState.displayIdx, savedPlain: editingState.savedPlain || null }
    : null;
  const rawPrompt = promptEl.value;
  const claimedAttachments = liveAttachmentsOf(composerAttachments);
  if (!rawPrompt.trim() && !claimedAttachments.length) return;

  // Codex R8 P1-1 / P1-2: Immediately block if ANY non-cancelled attachment already failed (0 API calls, keep edit mode intact!)
  const preFailed = claimedAttachments.filter(a => a.status === "error").length;
  if (preFailed > 0){
    const errMsg = lang === "ko"
      ? `실패한 첨부 이미지 ${preFailed}개가 있어 전송을 중단했습니다 — 실패한 첨부를 제거(×)하거나 다시 첨부해 주세요.`
      : `Send blocked: ${preFailed} attached image(s) failed to read — remove (×) or re-attach before sending.`;
    showErrorBanner(errMsg);
    return;
  }

  // Codex R7 P1-3: Capture ALL inference parameters synchronously BEFORE any await!
  const turnParams = captureTurnParams();
  if (turnParams.schemaError){
    showErrorBanner(turnParams.schemaError);
    return;
  }

  clearErrorBanner();

  const hasReading = claimedAttachments.some(a => a.status === "reading");
  // Codex R9/R10: Unified submit record owning sendingTurn (via activeSubmitId) + immediate invalidation wakeup!
  let resolveInvalidated = null;
  const invalidatedPromise = new Promise(resolve => { resolveInvalidated = resolve; });
  const submit = {
    id: ++submitSeq,
    chatId: targetChatId,
    isEdit: Boolean(editSnap),
    msgId: editSnap ? editSnap.msgId : null,
    editSnap: editSnap ? { chatId: editSnap.chatId, msgId: editSnap.msgId, baseRev: editSnap.baseRev, displayIdx: editSnap.displayIdx } : null,
    draftVersion: chatDraftVersions[targetChatId] || 0,
    snapshotTextInputVersion: chatTextInputVersions[targetChatId] || 0,
    snapshotText: rawPrompt,
    snapshotAttachments: claimedAttachments.slice(),
    snapshotAttIds: new Set(claimedAttachments.map(a => a.id)),
    attachedToDraft: Boolean(editSnap && hasReading),
    stage: hasReading ? "reading" : "locking",
    invalidated: false,
    invalidateReason: "",
    invalidatedPromise,
    resolveInvalidated
  };
  pendingSubmits.push(submit);
  activeSubmitId = submit.id;
  sendingTurn = true;

  if (!editSnap){
    reownAttachments(claimedAttachments, "submit");
    delete chatDrafts[targetChatId];
    promptEl.value = "";
    promptEl.style.height = "auto";
    composerAttachments = [];
    renderImageStrip();
  } else if (!hasReading){
    reownAttachments(claimedAttachments, "submit");
    detachEditComposerAfterRead(submit, editSnap, targetChatId, claimedAttachments);
  }

  let submitted = null;
  let turnInit = null;
  let conflictMsg = null;
  let readErrMsg = null;
  let preservedAttsOnErr = [];
  try {
    if (hasReading){
      // Codex R10 P1-3: Wake immediately on invalidation instead of stalling until slow FileReader settles!
      await Promise.race([Promise.all(claimedAttachments.map(a => a.promise)), submit.invalidatedPromise]);
    }
    // Codex R9 P0-1 / P0-3: Abort immediately if cancelled, deleted, or evacuated during attachment read!
    if (submit.invalidated) return;
    submit.stage = "locking";
    const nonCancelledAtts = liveAttachmentsOf(claimedAttachments);
    const failedCount = nonCancelledAtts.filter(a => a.status === "error").length;
    const readyAtts = nonCancelledAtts.filter(a => a.status === "ready" && a.dataUrl);
    if (failedCount > 0){
      preservedAttsOnErr = nonCancelledAtts;
      readErrMsg = lang === "ko"
        ? `첨부 이미지 ${failedCount}개를 읽지 못해 전송을 중단했습니다 — 실패한 첨부를 제거(×)하거나 다시 첨부해 주세요.`
        : `Failed to read ${failedCount} attached image(s) — send aborted; remove (×) or re-attach before sending.`;
    } else {
      if (editSnap && hasReading){
        submit.attachedToDraft = false;
        reownAttachments(readyAtts, "submit");
        detachEditComposerAfterRead(submit, editSnap, targetChatId, claimedAttachments);
      }
      const orderedUrls = readyAtts.map(a => a.dataUrl);
      const text = rawPrompt.trim();
      if (!text && !orderedUrls.length) return;
      submitted = { text: rawPrompt, trimmed: text, images: orderedUrls, attachments: readyAtts, chatId: targetChatId, editSnap };

      await withChatStoreLock(() => {
        if (submit.invalidated) return;
        submit.stage = "committing";
        const prevActive = activeChatId;
        refreshChatsFromStorage();
        if (isChatDeleted(targetChatId)){
          conflictMsg = lang === "ko"
            ? "대상 대화가 다른 탭에서 삭제되어 전송을 중단했습니다 — 초안을 복구 목록에 보존했습니다."
            : "Target chat was deleted in another tab — send aborted and draft saved to recovery.";
          handlePostSyncDrafts(prevActive);
          return;
        }
        const c = chats.find(x => x.id === targetChatId);
        if (!c){
          conflictMsg = lang === "ko"
            ? "대상 대화를 찾을 수 없어 전송을 중단했습니다 — 초안을 복구 목록에 보존했습니다."
            : "Target chat is no longer available — send aborted and draft saved to recovery.";
          handlePostSyncDrafts(prevActive);
          return;
        }
        if (editSnap){
          const editIdx = c.messages.findIndex(m => m.id === editSnap.msgId && m.role === "user");
          if (c.rev !== editSnap.baseRev || editIdx < 0){
            conflictMsg = lang === "ko"
              ? "이 대화가 다른 탭에서 변경되어 편집 적용을 중단했습니다 — 초안을 복구 목록에 보존했습니다."
              : "Chat changed in another tab — edit aborted and draft saved to recovery.";
            handlePostSyncDrafts(prevActive);
            return;
          }
          c.messages = c.messages.slice(0, editIdx);
        }
        if (!c.title) c.title = (submitted.trimmed || "Image chat").slice(0, 34);
        const userMsg = { id: makeMsgId(), role: "user", text: submitted.trimmed, images: submitted.images };
        c.messages.push(userMsg);
        touchChat(c);
        writeChatsToStorage();
        turnInit = { chatId: c.id, parentUserMsgId: userMsg.id, baseRev: c.rev, replaceMsgId: null, params: turnParams };
        handlePostSyncDrafts(prevActive);
      });
    }
  } finally {
    submit.stage = "done";
    const si = pendingSubmits.indexOf(submit);
    if (si >= 0) pendingSubmits.splice(si, 1);
    // Codex R10 P1-3: Only release sendingTurn if THIS submit still owns activeSubmitId!
    if (activeSubmitId === submit.id){
      activeSubmitId = null;
      sendingTurn = false;
    }
  }
  if (submit.invalidated) return;
  if (readErrMsg){
    preserveEditReadFailure(submit, editSnap, targetChatId, rawPrompt, preservedAttsOnErr, readErrMsg);
    showErrorBanner(readErrMsg);
    renderSidebar(); renderChat();
    return;
  }
  if (conflictMsg){
    if (submitted){
      pushRecoveredDraft(submitted.text, submitted.attachments, submitted.chatId, conflictMsg, submitted.editSnap);
    }
    showErrorBanner(conflictMsg);
    renderSidebar(); renderChat();
    return;
  }
  renderSidebar(); renderChat();
  if (turnInit) await runAssistantTurn(turnInit);
}

sendBtn.onclick = sendOrStop;
promptEl.addEventListener("keydown", e => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing && e.keyCode !== 229){
    e.preventDefault();
    sendOrStop();
  }
});
promptEl.addEventListener("input", () => {
  bumpTextInputVersion(editingState ? editingState.chatId : activeChatId);
  markDraftTouched();
  promptEl.style.height = "auto";
  promptEl.style.height = Math.min(200, promptEl.scrollHeight) + "px";
});
promptEl.addEventListener("paste", e => {
  const items = (e.clipboardData && e.clipboardData.items) || [];
  const files = [];
  for (const it of items) if (it.type && it.type.startsWith("image/")) files.push(it.getAsFile());
  if (files.length){ addImageFiles(files); e.preventDefault(); }
});
promptEl.addEventListener("dragover", e => { e.preventDefault(); promptEl.classList.add("dragover"); });
promptEl.addEventListener("dragleave", () => promptEl.classList.remove("dragover"));
promptEl.addEventListener("drop", e => {
  e.preventDefault(); promptEl.classList.remove("dragover");
  if (e.dataTransfer && e.dataTransfer.files) addImageFiles(e.dataTransfer.files);
});
$("attachBtn").onclick = () => $("imgFile").click();
$("imgFile").onchange = e => { addImageFiles(e.target.files || []); e.target.value = ""; };
$("maxTok").onchange = () => { $("maxTok").dataset.touched = "1"; };
$("newChatBtn").onclick = () => {
  // Codex R7 P0-2: Preserve unsent edit drafts AND plain drafts in chatDrafts before creating a new chat!
  if (editingState || deferredDraftChatId !== activeChatId){
    saveActiveComposerToDrafts();
  }
  detachEditBannerOnly();
  const nc = { id: makeChatId(), title: "", messages: [], rev: 1, updatedAt: Date.now() };
  chats.unshift(nc); activeChatId = nc.id;
  loadComposerForChat(activeChatId);
  renderSidebar(); renderChat();
  $("sidebar").classList.remove("open");
  withChatStoreLock(() => {
    const prevActive = activeChatId;
    refreshChatsFromStorage();
    if (!chats.some(x => x.id === nc.id)) chats.unshift(nc);
    writeChatsToStorage();
    handlePostSyncDrafts(prevActive);
    renderSidebar();
  });
};
$("exportMdBtn").onclick = () => {
  const c = activeChat();
  const md = c.messages.map(m => `### ${m.role.toUpperCase()}\n\n${m.reasoning ? "<details><summary>Thinking</summary>\n\n"+m.reasoning+"\n</details>\n\n" : ""}${m.text}\n`).join("\n---\n\n");
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([md], { type: "text/markdown" }));
  a.download = (c.title || "chat").replace(/[^\w.-]+/g, "_") + ".md";
  a.click();
};
$("exportJsonBtn").onclick = () => {
  const c = activeChat();
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(c, null, 2)], { type: "application/json" }));
  a.download = (c.title || "chat").replace(/[^\w.-]+/g, "_") + ".json";
  a.click();
};
$("langBtn").onclick = () => { lang = lang === "ko" ? "en" : "ko"; localStorage.setItem("ax_lang", lang); applyI18n(); renderSidebar(); };
$("themeBtn").onclick = () => { theme = theme === "dark" ? "light" : "dark"; applyTheme(); };
$("settingsBtn").onclick = () => $("settingsPane").classList.toggle("open");
$("closeSettingsBtn").onclick = () => $("settingsPane").classList.remove("open");
$("menuBtn").onclick = () => $("sidebar").classList.add("open");
$("closeSideBtn").onclick = () => $("sidebar").classList.remove("open");
$("modelSelect").onchange = async () => {
  const id = $("modelSelect").value;
  if (!id || isModelCurrentlyLoaded(id)) return;
  try {
    await ensureModelLoaded(id);
  } catch (e) {
    const b = $("loadBanner");
    if (b) { b.textContent = e.message || String(e); b.classList.add("show"); }
  }
};

window.addEventListener("storage", e => {
  if (!e) return;
  if (e.key === "ax_lang" && e.newValue){ lang = e.newValue; applyI18n(); renderSidebar(); return; }
  if (e.key === "ax_theme" && e.newValue){ theme = e.newValue; applyTheme(); return; }
  if (e.key === "ax_chats" || e.key === "ax_deleted_chats"){
    const prevActiveChatId = activeChatId;
    refreshChatsFromStorage();
    handlePostSyncDrafts(prevActiveChatId);
    if (activeTurn && !isTurnStillValid(activeTurn)){
      activeTurn.dropped = true;
      if (abortCtrl) abortCtrl.abort();
    }
    renderSidebar();
    if (!abortCtrl || !activeTurn || activeTurn.dropped || activeChatId !== activeTurn.chatId) renderChat();
  }
});

applyTheme();
applyI18n();
renderSidebar();
pollStatus();
setInterval(pollStatus, 4000);
</script>
</body>
</html>
)HTML";

    std::string combined;
    combined.reserve(kPart1.size() + kPart2.size() + kPart3.size() + kPart4.size() + kPart5.size() + kPart6.size() + kPart7.size());
    combined.append(kPart1);
    combined.append(kPart2);
    combined.append(kPart3);
    combined.append(kPart4);
    combined.append(kPart5);
    combined.append(kPart6);
    combined.append(kPart7);
    return combined;
  }();
  return html;
}

}  // namespace vx::serve
