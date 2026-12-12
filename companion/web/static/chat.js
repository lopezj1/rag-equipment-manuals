// Streams chat answers: each [data-stream] placeholder that HTMX inserts opens an
// EventSource; "delta" events append text, "done" replaces it with the final HTML
// (rendered and escaped server-side, with source links), "failed" shows an error.
(function () {
  "use strict";

  function scrollToEnd() {
    window.scrollTo({ top: document.body.scrollHeight, behavior: "smooth" });
  }

  function start(el) {
    if (el.dataset.started) return;
    el.dataset.started = "1";
    var answer = el.querySelector(".answer");
    var text = "";
    var source = new EventSource(el.dataset.stream);
    source.addEventListener("delta", function (e) {
      text += JSON.parse(e.data);
      answer.textContent = text;
      scrollToEnd();
    });
    source.addEventListener("done", function (e) {
      el.dataset.done = "1";
      source.close();
      el.innerHTML = JSON.parse(e.data);
      scrollToEnd();
    });
    source.addEventListener("failed", function (e) {
      el.dataset.done = "1";
      source.close();
      el.classList.add("error");
      answer.textContent = JSON.parse(e.data);
    });
    source.onerror = function () {
      // EventSource would reconnect and re-ask; a turn is answered once, so stop here.
      source.close();
      if (!el.dataset.done && !text) {
        el.classList.add("error");
        answer.textContent = "Lost the connection while answering.";
      }
    };
  }

  function scan(root) {
    (root || document).querySelectorAll("[data-stream]").forEach(start);
  }

  document.addEventListener("htmx:afterSwap", function () { scan(); scrollToEnd(); });
  document.addEventListener("DOMContentLoaded", function () { scan(); });
})();
