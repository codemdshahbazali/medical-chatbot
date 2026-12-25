// Model and document text is only ever inserted as text nodes, never parsed as HTML
(() => {
  const STORAGE_KEY = "chat-history";
  const byId = (id) => document.getElementById(id);
  const form = byId("composer");
  const input = byId("question");
  const sendButton = byId("send");
  const messages = byId("messages");
  const scroller = byId("scroller");
  const reingestButton = byId("reingest");
  const dialog = byId("reingest-dialog");

  let turns = loadTurns();
  let request = null; // AbortController of the answer in progress
  let ingesting = false;

  function element(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  // ---- Minimal Markdown: headings, lists, code, bold ----

  function appendInline(parent, text) {
    for (const part of text.split(/(\*\*[^*]+\*\*|`[^`]+`)/)) {
      if (part.startsWith("**") && part.endsWith("**") && part.length > 4) {
        parent.append(element("strong", "", part.slice(2, -2)));
      } else if (part.startsWith("`") && part.endsWith("`") && part.length > 2) {
        parent.append(element("code", "", part.slice(1, -1)));
      } else if (part) {
        parent.append(part);
      }
    }
  }

  function renderMarkdown(container, text) {
    container.replaceChildren();
    let list = null;
    let paragraph = null;
    let code = null;

    for (const line of text.split("\n")) {
      if (line.trim().startsWith("```")) {
        if (code) {
          code = null;
        } else {
          const block = element("pre");
          code = block.appendChild(element("code"));
          container.append(block);
          list = paragraph = null;
        }
        continue;
      }
      if (code) {
        code.append(line + "\n");
        continue;
      }

      const heading = line.match(/^#{1,6}\s+(.*)/);
      const item = line.match(/^(\s*)(?:([-*+])|(\d+)[.)])\s+(.*)/);

      if (!line.trim()) {
        list = paragraph = null;
      } else if (heading) {
        const node = element("h3");
        appendInline(node, heading[1]);
        container.append(node);
        list = paragraph = null;
      } else if (item) {
        const tag = item[2] ? "ul" : "ol";
        if (!list || list.tagName.toLowerCase() !== tag) {
          list = element(tag);
          // Keeps numbering when nested bullets split a numbered list
          if (item[3]) list.start = Number(item[3]);
          container.append(list);
        }
        const node = element("li", item[1].length >= 2 ? "nested" : "");
        appendInline(node, item[4]);
        list.append(node);
        paragraph = null;
      } else {
        if (paragraph) {
          paragraph.append(element("br"));
        } else {
          paragraph = element("p");
          container.append(paragraph);
          list = null;
        }
        appendInline(paragraph, line);
      }
    }
  }

  // ---- Rendering ----

  function atBottom() {
    return scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight < 80;
  }

  function scrollToBottom() {
    scroller.scrollTop = scroller.scrollHeight;
  }

  function announce(text) {
    byId("announcer").textContent = text;
  }

  function addTurn(question) {
    byId("empty").hidden = true;
    const userItem = element("li", "message user", question);
    const botItem = element("li", "message assistant");
    const body = element("div", "body");
    botItem.append(body);
    messages.append(userItem, botItem);
    return { userItem, botItem, body };
  }

  function showSources(botItem, sources, passages) {
    if (sources.length) {
      const chips = element("ul", "sources");
      chips.setAttribute("aria-label", "Source pages");
      for (const source of sources) {
        chips.append(element("li", "", `${source.file}, page ${source.page}`));
      }
      botItem.append(chips);
    }
    if (passages.length) {
      const details = element("details", "passages");
      details.append(element("summary", "", `Retrieved passages (${passages.length})`));
      for (const passage of passages) {
        const block = element("article");
        block.append(
          element("h4", "", `${passage.file}, page ${passage.page ?? "unknown"}`),
          element("p", "", passage.text),
        );
        details.append(block);
      }
      botItem.append(details);
    }
  }

  // ---- History (this tab only) ----

  function loadTurns() {
    try {
      return JSON.parse(sessionStorage.getItem(STORAGE_KEY)) || [];
    } catch {
      return [];
    }
  }

  function saveTurns() {
    try {
      sessionStorage.setItem(STORAGE_KEY, JSON.stringify(turns));
    } catch {
      // Full or blocked storage only loses history on reload
    }
  }

  // ---- Asking ----

  function updateControls() {
    const busy = request !== null || ingesting;
    sendButton.disabled = busy;
    reingestButton.disabled = busy;
    reingestButton.textContent = ingesting ? "Ingesting..." : "Re-ingest";
  }

  async function readEvents(response, onEvent) {
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) return;
      buffer += decoder.decode(value, { stream: true });
      const blocks = buffer.split(/\r?\n\r?\n/);
      buffer = blocks.pop();
      for (const block of blocks) {
        let name = "message";
        const data = [];
        for (const line of block.split(/\r?\n/)) {
          if (line.startsWith("event:")) name = line.slice(6).trim();
          else if (line.startsWith("data:")) data.push(line.slice(5).trimStart());
        }
        // Keep-alive comments carry no data
        if (data.length) onEvent(name, JSON.parse(data.join("\n")));
      }
    }
  }

  async function ask(question) {
    if (request || ingesting) return;
    const controller = new AbortController();
    request = controller;
    updateControls();

    const view = addTurn(question);
    const typing = element("div", "typing");
    typing.append(element("span"), element("span"), element("span"));
    view.body.append(typing);
    scrollToBottom();
    announce("Searching the document");

    let text = "";
    let passages = [];
    let result = null;
    let frame = 0;

    const paint = () => {
      frame = 0;
      const follow = atBottom();
      renderMarkdown(view.body, text);
      if (follow) scrollToBottom();
    };

    try {
      const response = await fetch("/api/ask/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question }),
        signal: controller.signal,
      });
      if (!response.ok) {
        throw new Error(response.status === 422
          ? "The question must be 1 to 1000 characters."
          : "The answer service is currently unavailable.");
      }
      await readEvents(response, (name, data) => {
        if (name === "passages") {
          passages = data;
        } else if (name === "token") {
          text += data;
          frame ||= requestAnimationFrame(paint);
        } else if (name === "done") {
          result = data;
        } else if (name === "error") {
          throw new Error(data.detail);
        }
      });
      if (!result) throw new Error("The connection closed before the answer finished.");

      cancelAnimationFrame(frame);
      const follow = atBottom();
      renderMarkdown(view.body, result.answer);
      showSources(view.botItem, result.source_pages, passages);
      if (follow) scrollToBottom();
      turns.push({ question, answer: result.answer, sources: result.source_pages, passages });
      saveTurns();
      announce("Answer ready");
    } catch (error) {
      cancelAnimationFrame(frame);
      if (controller.signal.aborted) return;
      // fetch and reader failures are TypeErrors with browser-specific wording
      const message = error instanceof TypeError || error instanceof SyntaxError
        ? "The connection to the server failed."
        : error.message;
      showFailure(view, question, message);
    } finally {
      if (request === controller) {
        request = null;
        updateControls();
      }
    }
  }

  // A partial answer is discarded because it could be missing a warning
  function showFailure(view, question, message) {
    const retry = element("button", "button", "Retry");
    retry.type = "button";
    retry.addEventListener("click", () => {
      if (request || ingesting) return;
      view.userItem.remove();
      view.botItem.remove();
      ask(question);
    });
    view.botItem.classList.add("failed");
    view.body.replaceChildren(element("p", "", `No complete answer. ${message}`), retry);
    announce(message);
  }

  // ---- Re-ingest ----

  function showNotice(text, isError) {
    const notice = byId("notice");
    notice.textContent = text;
    notice.classList.toggle("error", isError);
    notice.hidden = false;
  }

  async function reingest() {
    ingesting = true;
    updateControls();
    showNotice("Ingesting documents. This can take several minutes.", false);
    try {
      const response = await fetch("/api/ingest", { method: "POST" });
      const data = await response.json();
      if (!response.ok) {
        showNotice(data.detail, true);
        return;
      }
      showNotice(data.message, false);
    } catch {
      showNotice("Ingestion failed. Check the server logs.", true);
    } finally {
      ingesting = false;
      updateControls();
    }
  }

  // ---- Events ----

  function updateCounter() {
    byId("counter").textContent = `${input.value.length} / ${input.maxLength}`;
  }

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    const question = input.value.trim();
    if (!question || request || ingesting) return;
    input.value = "";
    updateCounter();
    ask(question);
  });

  input.addEventListener("input", updateCounter);
  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      form.requestSubmit();
    }
  });

  for (const example of document.querySelectorAll(".example")) {
    example.addEventListener("click", () => ask(example.textContent));
  }

  byId("new-chat").addEventListener("click", () => {
    request?.abort();
    request = null;
    turns = [];
    saveTurns();
    messages.replaceChildren();
    byId("empty").hidden = false;
    byId("notice").hidden = !ingesting;
    updateControls();
    input.focus();
  });

  reingestButton.addEventListener("click", () => {
    // Escape keeps the previous returnValue, so reset it
    dialog.returnValue = "";
    dialog.showModal();
  });
  dialog.addEventListener("close", () => {
    if (dialog.returnValue === "confirm") reingest();
  });

  for (const turn of turns) {
    const view = addTurn(turn.question);
    renderMarkdown(view.body, turn.answer);
    showSources(view.botItem, turn.sources, turn.passages);
  }
  scrollToBottom();
})();
