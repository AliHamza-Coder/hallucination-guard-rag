(() => {
  "use strict";

  const state = {
    conversations: [],
    currentId: null,
    messages: [],
    capabilities: { file_types: ["pdf", "docx", "txt", "md"], max_upload_mb: 25 },
    documents: [],
    settings: null,
    sending: false,
    streaming: true,
  };

  const $ = (id) => document.getElementById(id);

  function el(tag, props = {}, children = []) {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(props)) {
      if (value === undefined || value === null) continue;
      if (key === "class") node.className = value;
      else if (key === "text") node.textContent = value;
      else if (key === "dataset") Object.assign(node.dataset, value);
      else if (key.startsWith("on")) {
        node.addEventListener(key.slice(2).toLowerCase(), value);
      } else node.setAttribute(key, value);
    }
    for (const child of [].concat(children)) {
      if (child === undefined || child === null) continue;
      node.append(child.nodeType ? child : document.createTextNode(String(child)));
    }
    return node;
  }

  async function api(path, options = {}) {
    const response = await fetch(path, { credentials: "same-origin", ...options });
    if (response.status === 401) {
      window.location.assign("/ui/login");
      throw new Error("Unauthorized");
    }
    if (response.status === 204) return null;
    const data = await response.json().catch(() => null);
    if (!response.ok) {
      throw new Error((data && data.message) || `Request failed (${response.status})`);
    }
    return data;
  }

  function jsonApi(path, method, body) {
    return api(path, {
      method,
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
  }

  function toast(message, kind = "") {
    const node = el("div", { class: `toast ${kind}`, text: message });
    $("toasts").append(node);
    window.setTimeout(() => node.remove(), kind === "error" ? 6000 : 3500);
  }

  function relativeTime(value) {
    const date = new Date(value);
    if (Number.isNaN(date.getTime())) return "";
    const seconds = Math.round((Date.now() - date.getTime()) / 1000);
    if (seconds < 60) return "just now";
    const minutes = Math.round(seconds / 60);
    if (minutes < 60) return `${minutes}m ago`;
    const hours = Math.round(minutes / 60);
    if (hours < 24) return `${hours}h ago`;
    const days = Math.round(hours / 24);
    if (days < 7) return `${days}d ago`;
    return date.toLocaleDateString();
  }

  function formatBytes(bytes) {
    if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  }

  function typingDots() {
    return el("span", { class: "typing", "aria-label": "Assistant is typing" }, [
      el("span"),
      el("span"),
      el("span"),
    ]);
  }

  function emptyState() {
    const suggestions = [
      "How long do refunds take?",
      "What is the warranty period?",
      "Who approves expenses above 500 EUR?",
    ];
    return el("div", { class: "empty" }, [
      el("h2", { text: "Ask your documents" }),
      el("p", {
        text: "Answers are cited, and the assistant refuses when the corpus does not contain the answer.",
      }),
      el(
        "div",
        { class: "suggestions" },
        suggestions.map((question) =>
          el("button", {
            type: "button",
            text: question,
            onclick: () => submitQuestion(question),
          })
        )
      ),
    ]);
  }

  function messageEl(message) {
    const isUser = message.role === "user";
    const meta = el("div", { class: "msg-meta" }, [
      el("span", { class: "who", text: isUser ? "You" : "Assistant" }),
    ]);
    if (!isUser && message.grounded === true) {
      meta.append(el("span", { class: "badge grounded", text: "Grounded" }));
    }
    if (!isUser && message.grounded === false) {
      meta.append(el("span", { class: "badge refused", text: "Not in knowledge base" }));
    }

    const body = el("div", { class: "msg-body" });
    if (message.pending) {
      body.append(typingDots());
      if (message.stage) {
        body.append(el("span", { class: "stage", text: message.stage }));
      }
    } else body.textContent = message.content || "";

    const article = el(
      "article",
      { class: `msg ${isUser ? "user" : "assistant"}` },
      [meta, body]
    );

    if (message.citations && message.citations.length) {
      article.append(
        el(
          "div",
          { class: "cites" },
          message.citations.map((citation) =>
            el("details", { class: "cite" }, [
              el("summary", {
                text: `[${citation.citation_id}] ${citation.filename}`,
              }),
              el("p", { text: citation.snippet || "" }),
            ])
          )
        )
      );
    }
    return article;
  }

  function renderMessages() {
    const box = $("messages");
    box.replaceChildren();
    if (!state.messages.length) {
      box.append(emptyState());
      return;
    }
    for (const message of state.messages) box.append(messageEl(message));
    box.scrollTop = box.scrollHeight;
  }

  function renderConversations() {
    const list = $("conversations");
    list.replaceChildren();
    if (!state.conversations.length) {
      list.append(el("p", { class: "empty-list", text: "No conversations yet." }));
      return;
    }
    for (const conversation of state.conversations) {
      const main = el(
        "button",
        {
          class: "conv-main",
          type: "button",
          onclick: () => selectConversation(conversation.id),
        },
        [
          el("span", {
            class: "conv-title",
            text: conversation.title || "Untitled",
          }),
          el("span", {
            class: "conv-time",
            text: relativeTime(conversation.updated_at),
          }),
        ]
      );
      const actions = el("div", { class: "conv-actions" }, [
        el("button", {
          type: "button",
          title: "Rename",
          "aria-label": "Rename conversation",
          text: "✎",
          onclick: (event) => {
            event.stopPropagation();
            renameConversation(conversation);
          },
        }),
        el("button", {
          type: "button",
          title: "Delete",
          "aria-label": "Delete conversation",
          text: "🗑",
          onclick: (event) => {
            event.stopPropagation();
            deleteConversation(conversation);
          },
        }),
      ]);
      list.append(
        el(
          "div",
          {
            class: `conv${conversation.id === state.currentId ? " active" : ""}`,
          },
          [main, actions]
        )
      );
    }
  }

  async function refreshConversations() {
    state.conversations = await api("/conversations");
    renderConversations();
  }

  function newChat() {
    state.currentId = null;
    state.messages = [];
    $("chat-title").textContent = "New conversation";
    $("chat-meta").textContent = "Ask about your company documents";
    renderMessages();
    renderConversations();
    closeSidebar();
    $("question").focus();
  }

  async function selectConversation(conversationId) {
    state.currentId = conversationId;
    renderConversations();
    closeSidebar();
    try {
      const detail = await api(
        `/conversations/${encodeURIComponent(conversationId)}/messages`
      );
      state.messages = detail.messages.map((message) => ({
        role: message.role,
        content: message.content,
        citations: message.citations,
        grounded: message.grounded,
      }));
      $("chat-title").textContent = detail.conversation.title || "Conversation";
      $("chat-meta").textContent = `${detail.conversation.message_count} messages`;
      renderMessages();
    } catch (error) {
      toast(error.message, "error");
    }
  }

  async function renameConversation(conversation) {
    const title = window.prompt("Rename conversation", conversation.title || "Untitled");
    if (!title || !title.trim()) return;
    try {
      await jsonApi(`/conversations/${encodeURIComponent(conversation.id)}`, "PATCH", {
        title: title.trim(),
      });
      if (state.currentId === conversation.id) {
        $("chat-title").textContent = title.trim();
      }
      await refreshConversations();
    } catch (error) {
      toast(error.message, "error");
    }
  }

  async function deleteConversation(conversation) {
    const label = conversation.title || "this conversation";
    if (!window.confirm(`Delete "${label}"? This cannot be undone.`)) return;
    try {
      await api(`/conversations/${encodeURIComponent(conversation.id)}`, {
        method: "DELETE",
      });
      if (state.currentId === conversation.id) newChat();
      await refreshConversations();
      toast("Conversation deleted", "ok");
    } catch (error) {
      toast(error.message, "error");
    }
  }

  function setPendingStage(label) {
    const pending = [...state.messages].reverse().find((message) => message.pending);
    if (!pending || pending.stage === label) return;
    pending.stage = label;
    renderMessages();
  }

  const STAGE_LABELS = {
    rewriting: "Rewriting question…",
    retrieving: "Retrieving sources…",
    answering: "Drafting answer…",
    verifying: "Verifying citations…",
    refusing: "Checking the corpus…",
  };

  async function streamQuestion(question) {
    const response = await fetch("/chat/stream", {
      method: "POST",
      credentials: "same-origin",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, conversation_id: state.currentId }),
    });
    if (response.status === 401) {
      window.location.assign("/ui/login");
      throw new Error("Unauthorized");
    }
    if (!response.ok || !response.body) {
      throw new Error(`Streaming unavailable (${response.status})`);
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let final = null;
    let started = false;

    try {
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        started = true;
        buffer += decoder.decode(value, { stream: true });

        let boundary = buffer.indexOf("\n\n");
        while (boundary >= 0) {
          const chunk = buffer.slice(0, boundary);
          buffer = buffer.slice(boundary + 2);
          const line = chunk
            .split("\n")
            .find((part) => part.startsWith("data: "));
          if (line) {
            const event = JSON.parse(line.slice(6));
            if (event.type === "stage") {
              setPendingStage(STAGE_LABELS[event.stage] || "Working…");
            } else if (event.type === "error") {
              const failure = new Error(event.message || "Streaming failed");
              failure.streamStarted = true;
              throw failure;
            } else if (event.type === "final") {
              final = event.data;
            }
          }
          boundary = buffer.indexOf("\n\n");
        }
      }
    } catch (error) {
      error.streamStarted = started;
      throw error;
    } finally {
      reader.releaseLock();
    }

    if (!final) {
      const failure = new Error("Stream ended without a final answer");
      failure.streamStarted = true;
      throw failure;
    }
    return final;
  }

  async function askQuestion(question) {
    if (state.streaming) {
      try {
        return await streamQuestion(question);
      } catch (error) {
        if (error.streamStarted || error.message === "Unauthorized") throw error;
      }
    }
    return jsonApi("/chat", "POST", {
      question,
      conversation_id: state.currentId,
    });
  }

  async function submitQuestion(text) {
    const question = (text === undefined ? $("question").value : text).trim();
    if (!question || state.sending) return;

    state.sending = true;
    $("send").disabled = true;
    $("question").value = "";
    resizeComposer();
    state.messages.push({ role: "user", content: question });
    state.messages.push({ role: "assistant", pending: true });
    renderMessages();

    try {
      const data = await askQuestion(question);
      state.messages.pop();
      state.messages.push({
        role: "assistant",
        content: data.answer,
        citations: data.citations,
        grounded: data.grounded,
      });
      state.currentId = data.conversation_id;
      await refreshConversations();
      const conversation = state.conversations.find(
        (item) => item.id === state.currentId
      );
      $("chat-title").textContent = conversation?.title || question.slice(0, 80);
      $("chat-meta").textContent = data.grounded
        ? `Grounded · ${data.latency_ms} ms`
        : `Refused · ${data.latency_ms} ms`;
      renderMessages();
    } catch (error) {
      state.messages.pop();
      state.messages.pop();
      renderMessages();
      toast(error.message, "error");
    } finally {
      state.sending = false;
      $("send").disabled = false;
      $("question").focus();
    }
  }

  function resizeComposer() {
    const textarea = $("question");
    textarea.style.height = "auto";
    textarea.style.height = `${Math.min(textarea.scrollHeight, 180)}px`;
  }

  function applyCapabilities() {
    const types = state.capabilities.file_types || [];
    const hint = types.map((type) => type.toUpperCase()).join(", ");
    const accept = types.map((type) => `.${type}`).join(",");
    $("accept-hint").textContent = hint;
    $("file-input").setAttribute("accept", accept);
    $("settings-accept-hint").textContent = hint;
    $("settings-file-input").setAttribute("accept", accept);
  }

  function settingsRow(label, value) {
    return [el("dt", { text: label }), el("dd", { text: String(value) })];
  }

  function renderSettings() {
    const settings = state.settings;
    if (!settings) return;
    $("settings-source").textContent = settings.data_source;

    const knowledgeBase = settings.knowledge_base || {};
    $("kb-stats").replaceChildren(
      ...[
        ["Documents", knowledgeBase.documents ?? 0],
        ["Chunks", knowledgeBase.chunks ?? 0],
        ["Ready", knowledgeBase.ready ?? 0],
        ["Processing", knowledgeBase.processing ?? 0],
        ["Failed", knowledgeBase.failed ?? 0],
        ["Stored", formatBytes(knowledgeBase.total_bytes || 0)],
        ["Upload limit", `${settings.max_upload_mb} MB`],
        ["File types", (settings.file_types || []).join(", ").toUpperCase()],
      ].flatMap(([label, value]) => settingsRow(label, value))
    );

    $("runtime-settings").replaceChildren(
      ...[
        ["Tenant", settings.tenant_id],
        [
          "Embeddings",
          `${settings.embedding_backend} · ${settings.embedding_model} (${settings.embedding_dim}d)`,
        ],
        ["OCR", settings.ocr_enabled ? "On" : "Off"],
        [
          "Reranker",
          settings.rerank_enabled ? `On · ${settings.rerank_model}` : "Off",
        ],
        ["Claim verification", settings.claim_verify_enabled ? "On" : "Off"],
        ["Multi-tenancy", settings.multi_tenancy_enabled ? "On" : "Off"],
        ["Index worker", settings.worker_enabled ? "On" : "Off"],
      ].flatMap(([label, value]) => settingsRow(label, value))
    );
  }

  async function refreshSettings() {
    state.settings = await api("/settings");
    renderSettings();
  }

  async function refreshDocuments() {
    state.documents = await api("/documents");
    renderDocuments();
    if (state.settings) await refreshSettings();
  }

  function renderDocuments() {
    const list = $("doc-list");
    list.replaceChildren();
    if (!state.documents.length) {
      list.append(el("p", { class: "muted", text: "No documents yet." }));
      return;
    }
    for (const document of state.documents) {
      const meta = el("div", { class: "doc-meta" }, [
        el("span", { class: `status ${document.status}`, text: document.status }),
        el("span", { text: `${document.chunk_count} chunks` }),
        el("span", { text: formatBytes(document.size_bytes) }),
      ]);
      if (document.error) {
        meta.append(
          el("span", {
            class: "status failed",
            text: "error",
            title: document.error,
          })
        );
      }
      list.append(
        el("div", { class: "doc" }, [
          el("div", {}, [
            el("div", { class: "doc-name", text: document.filename }),
            meta,
          ]),
          el("button", {
            class: "doc-delete",
            type: "button",
            "aria-label": `Delete ${document.filename}`,
            text: "✕",
            onclick: () => deleteDocument(document),
          }),
        ])
      );
    }
  }

  async function deleteDocument(document) {
    if (!window.confirm(`Delete "${document.filename}" from the knowledge base?`)) {
      return;
    }
    try {
      await api(`/documents/${encodeURIComponent(document.id)}`, {
        method: "DELETE",
      });
      await refreshDocuments();
      toast("Document deleted", "ok");
    } catch (error) {
      toast(error.message, "error");
    }
  }

  async function uploadFiles(files) {
    const allowed = new Set(state.capabilities.file_types || []);
    for (const file of files) {
      const extension = file.name.includes(".")
        ? file.name.split(".").pop().toLowerCase()
        : "";
      if (!allowed.has(extension)) {
        toast(`${file.name}: unsupported file type`, "error");
        continue;
      }
      const form = new FormData();
      form.append("file", file);
      try {
        const data = await api("/ingest", { method: "POST", body: form });
        if (data.job_id) {
          toast(`${file.name} queued for indexing`, "ok");
          pollJob(data.job_id);
        } else {
          toast(`${file.name} was already ingested`, "ok");
        }
        await refreshDocuments();
      } catch (error) {
        toast(`${file.name}: ${error.message}`, "error");
      }
    }
  }

  function pollJob(jobId) {
    const tick = async () => {
      try {
        const job = await api(`/jobs/${encodeURIComponent(jobId)}`);
        if (job.status === "succeeded") {
          toast("Indexing complete", "ok");
          await refreshDocuments();
          return;
        }
        if (job.status === "failed") {
          toast(`Indexing failed: ${job.error || "unknown error"}`, "error");
          await refreshDocuments();
          return;
        }
        await refreshDocuments();
        window.setTimeout(tick, 1500);
      } catch (error) {
        toast(error.message, "error");
      }
    };
    window.setTimeout(tick, 800);
  }

  function closeSidebar() {
    $("sidebar").classList.remove("open");
    $("scrim").hidden = true;
  }

  function toggleSidebar() {
    const open = $("sidebar").classList.toggle("open");
    $("scrim").hidden = !open;
  }

  function bind() {
    $("new-chat").addEventListener("click", newChat);

    $("composer").addEventListener("submit", (event) => {
      event.preventDefault();
      submitQuestion();
    });

    const textarea = $("question");
    textarea.addEventListener("input", resizeComposer);
    textarea.addEventListener("keydown", (event) => {
      if (event.key === "Enter" && !event.shiftKey) {
        event.preventDefault();
        submitQuestion();
      }
    });

    $("menu").addEventListener("click", toggleSidebar);

    $("scrim").addEventListener("click", closeSidebar);
    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape") closeSidebar();
    });

    $("toggle-docs").addEventListener("click", () => {
      const panel = $("docs-panel");
      panel.hidden = !panel.hidden;
      if (!panel.hidden) $("settings-panel").hidden = true;
    });
    $("close-docs").addEventListener("click", () => {
      $("docs-panel").hidden = true;
    });

    $("toggle-settings").addEventListener("click", () => {
      const panel = $("settings-panel");
      panel.hidden = !panel.hidden;
      if (!panel.hidden) $("docs-panel").hidden = true;
    });
    $("close-settings").addEventListener("click", () => {
      $("settings-panel").hidden = true;
    });

    function wireUpload(dropzoneId, inputId) {
      const dropzone = $(dropzoneId);
      const fileInput = $(inputId);
      fileInput.addEventListener("change", () => {
        if (fileInput.files.length) uploadFiles([...fileInput.files]);
        fileInput.value = "";
      });
      dropzone.addEventListener("dragover", (event) => {
        event.preventDefault();
        dropzone.classList.add("dragover");
      });
      dropzone.addEventListener("dragleave", () => {
        dropzone.classList.remove("dragover");
      });
      dropzone.addEventListener("drop", (event) => {
        event.preventDefault();
        dropzone.classList.remove("dragover");
        if (event.dataTransfer.files.length) {
          uploadFiles([...event.dataTransfer.files]);
        }
      });
    }

    wireUpload("dropzone", "file-input");
    wireUpload("settings-dropzone", "settings-file-input");

    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape") {
        $("docs-panel").hidden = true;
        $("settings-panel").hidden = true;
      }
    });
  }

  async function boot() {
    bind();
    try {
      const [capabilities, conversations, documents, settings] = await Promise.all([
        api("/capabilities"),
        api("/conversations"),
        api("/documents"),
        api("/settings"),
      ]);
      state.capabilities = capabilities;
      state.conversations = conversations;
      state.documents = documents;
      state.settings = settings;
      applyCapabilities();
      renderConversations();
      renderDocuments();
      renderSettings();
      renderMessages();
    } catch (error) {
      toast(error.message, "error");
    }
  }

  boot();
})();
