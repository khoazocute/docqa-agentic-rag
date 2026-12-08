(() => {
  const $ = id => document.getElementById(id);
  const chapterSelect = $("filter-chuong");
  const articleSelect = $("filter-dieu");
  const topK = $("filter-topk");
  const badge = $("active-filter-badge");
  const messages = $("chat-messages");
  const welcome = $("welcome-card");
  const input = $("chat-input");
  const send = $("btn-send");
  const newChat = $("btn-new-chat");
  const dialog = $("article-modal");
  const [modalTitle, modalBody] = [$("modal-title"), $("modal-body")];
  let chapters = [];
  let sessionId = null;
  let sessionNumber = 1;
  let asking = false;
  let articleRequest;

  async function request(path, options) {
    const response = await fetch(path, options);
    if (!response.ok) throw new Error(String(response.status));
    return response.json();
  }

  function node(tag, text, className) {
    const element = document.createElement(tag);
    if (text) element.textContent = text;
    if (className) element.className = className;
    return element;
  }

  function chapterNumber(label) {
    const part = label.match(/^Chương\s+([IVXLC]+|\d+)\b/i)?.[1];
    if (!part || /^\d+$/.test(part)) return Number(part) || null;
    const values = { I: 1, V: 5, X: 10, L: 50, C: 100 };
    const digits = Array.from(part.toUpperCase(), letter => values[letter]);
    return digits.reduce((sum, value, index) => sum + (value < digits[index + 1] ? -value : value), 0);
  }

  function updateBadge() {
    const chapter = chapters.find(entry => String(entry.number) === chapterSelect.value);
    const parts = [chapter?.chapter, articleSelect.value && "Điều " + articleSelect.value].filter(Boolean);
    badge.textContent = parts.length ? "Đang lọc: " + parts.join(" · ") : "";
    badge.hidden = !parts.length;
  }

  function updateArticles() {
    const selected = articleSelect.value;
    const chapter = chapters.find(entry => String(entry.number) === chapterSelect.value);
    const entries = chapter?.articles ?? chapters.flatMap(entry => entry.articles);
    articleSelect.replaceChildren(new Option(entries.length ? "Tất cả " + entries.length + " Điều" : "Tất cả điều", ""));
    for (const article of entries) articleSelect.add(new Option("Điều " + article.number + ". " + article.title, article.number));
    if (entries.some(article => String(article.number) === selected)) articleSelect.value = selected;
    updateBadge();
  }

  async function loadCatalog() {
    const status = $("health-text");
    try {
      const stats = await request("./stats");
      const outline = await request("./legal/outline");
      chapters = outline.map(entry => ({ ...entry, number: chapterNumber(entry.chapter) }));
      const namedChapters = chapters.filter(chapter => chapter.number !== null);
      chapterSelect.replaceChildren(new Option(namedChapters.length ? "Tất cả " + namedChapters.length + " Chương" : "Tất cả chương", ""));
      for (const chapter of namedChapters) chapterSelect.add(new Option(chapter.chapter, chapter.number));
      updateArticles();
      const count = chapters.reduce((total, chapter) => total + chapter.articles.length, 0);
      $("health-pill").className = "health-pill " + (count ? "ok" : "error");
      status.textContent = count ? count + " điều đã lập chỉ mục · " + stats.retrieval_mode : "Chưa có điều luật trong chỉ mục";
    } catch {
      $("health-pill").className = "health-pill error";
      status.textContent = "Không kết nối được chỉ mục";
    }
  }

  function articleButton(label, number, className) {
    const button = node("button", label, className);
    button.type = "button";
    button.addEventListener("click", () => openArticle(number));
    return button;
  }

  function appendAnswerLine(container, text) {
    const pattern = /(\[Điều\s+(\d+)[^\]\n]*\]|\*\*([^*\n]+)\*\*)/gi;
    let start = 0;
    for (const match of text.matchAll(pattern)) {
      container.append(text.slice(start, match.index));
      container.append(match[2] ? articleButton(match[1], Number(match[2]), "cite-link") : node("strong", match[3]));
      start = match.index + match[0].length;
    }
    container.append(text.slice(start));
  }

  function renderAnswer(bubble, text) {
    bubble.replaceChildren();
    for (const line of text.split(/\r?\n/)) {
      if (!line.trim()) continue;
      const heading = /^#{1,4}\s/.test(line);
      const element = node(heading ? "h4" : "p");
      appendAnswerLine(element, heading ? line.replace(/^#{1,4}\s+/, "") : line);
      bubble.append(element);
    }
  }

  function renderSources(row, sources) {
    const cited = sources.filter(source => source.cited);
    if (!cited.length) return;
    const details = node("details", "", "sources-box");
    details.open = true;
    details.append(node("summary", "Nguồn trích dẫn (" + cited.length + ")"));
    const grid = node("div", "", "sources-grid");
    for (const source of cited) {
      const card = node("div", "", "source-card");
      card.append(node("strong", source.citation || source.section || source.file, "source-title"));
      if (source.article_title) card.append(node("div", source.article_title, "source-loc"));
      if (source.snippet) card.append(node("p", source.snippet, "source-snippet"));
      if (source.article != null) card.append(articleButton("Xem toàn văn Điều " + source.article, source.article, "btn-view-article"));
      grid.append(card);
    }
    details.append(grid);
    row.append(details);
  }

  async function openArticle(number) {
    articleRequest?.abort();
    const controller = new AbortController();
    articleRequest = controller;
    modalTitle.textContent = "Điều " + number;
    modalBody.textContent = "Đang tải toàn văn…";
    $("modal-breadcrumb").textContent = "";
    if (!dialog.open) dialog.showModal();
    try {
      const article = await request("./legal/articles/" + number, { signal: controller.signal });
      modalTitle.textContent = "Điều " + article.number + ". " + article.title;
      $("modal-breadcrumb").textContent = [article.chapter, article.group, article.file].filter(Boolean).join(" · ");
      modalBody.textContent = article.text;
    } catch {
      if (!controller.signal.aborted) modalBody.textContent = "Không tải được toàn văn điều luật.";
    }
  }

  function addMessage(kind, text) {
    const row = node("div", "", "msg-row " + kind);
    const bubble = node("div", text, "bubble");
    row.append(bubble);
    messages.append(row);
    return { row, bubble };
  }

  function scrollToLatest() {
    messages.scrollTop = messages.scrollHeight;
  }

  async function ask(question) {
    question = question.trim();
    if (!question || asking) return;
    asking = true;
    send.disabled = newChat.disabled = true;
    input.value = "";
    welcome.hidden = true;
    addMessage("user", question);
    const { row, bubble } = addMessage("assistant", "Đang tra cứu văn bản…");
    row.setAttribute("aria-busy", "true");
    scrollToLatest();

    try {
      const result = await request("./conversation?legal_citations=true", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question,
          session_id: sessionId,
          chapter: Number(chapterSelect.value) || null,
          article: Number(articleSelect.value) || null,
          top_k: Number(topK.value),
        }),
      });
      sessionId = result.session_id;
      if (result.rewrite !== "none" && result.standalone_question) {
        row.prepend(node("div", "Hiểu câu hỏi là: " + result.standalone_question, "source-loc"));
      }
      renderAnswer(bubble, result.answer || "Không có nội dung trả lời.");
      renderSources(row, result.sources);
    } catch {
      bubble.textContent = "Không thể tạo phản hồi. Vui lòng thử lại.";
    } finally {
      row.removeAttribute("aria-busy");
      asking = false;
      send.disabled = newChat.disabled = false;
      scrollToLatest();
      input.focus();
    }
  }

  chapterSelect.addEventListener("change", updateArticles);
  articleSelect.addEventListener("change", updateBadge);
  $("btn-reset-filters").addEventListener("click", () => {
    chapterSelect.value = articleSelect.value = "";
    topK.value = "6";
    updateArticles();
  });

  newChat.addEventListener("click", () => {
    if (asking) return;
    const previous = sessionId;
    sessionId = null;
    $("session-label").textContent = "Phiên: #" + ++sessionNumber;
    messages.replaceChildren(welcome);
    welcome.hidden = false;
    if (previous) fetch("./conversation/" + encodeURIComponent(previous), { method: "DELETE" }).catch(() => {});
    input.focus();
  });

  $("preset-list").addEventListener("click", event => {
    const button = event.target.closest("button[data-query]");
    if (button) ask(button.dataset.query);
  });
  $("chat-form").addEventListener("submit", event => {
    event.preventDefault();
    ask(input.value);
  });
  input.addEventListener("keydown", event => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      ask(input.value);
    }
  });
  $("modal-close").addEventListener("click", () => dialog.close());
  dialog.addEventListener("close", () => articleRequest?.abort());
  loadCatalog();
})();
