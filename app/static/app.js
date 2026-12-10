(function () {
  "use strict";

  // Persian display names of the seven classes (the API returns the English class names).
  const LABELS_FA = { ANGRY: "خشم", FEAR: "ترس", HAPPY: "شادی", HATE: "نفرت", OTHER: "سایر", SAD: "غم", SURPRISE: "تعجب" };
  // Example sentences with their English translations (the translations are only shown for these examples)
  const EXAMPLES = [
    { fa: "امروز قبول شدم، خیلی خوشحالم!", en: "I passed today, I'm so happy!" },
    { fa: "دلم برای روزهای قدیم خیلی تنگ شده، حالم خوب نیست.", en: "I miss the old days so much; I'm not doing well." },
    { fa: "دیگه تحمل این رفتارها رو ندارم، خسته شدم!", en: "I can't stand this behaviour any more; I'm fed up!" },
    { fa: "تو تاریکی صدای عجیبی شنیدم و ترسیدم.", en: "I heard a strange sound in the dark and got scared." },
    { fa: "باورم نمیشه! واقعاً همچین چیزی اتفاق افتاد؟", en: "I can't believe it! Did something like that really happen?" },
  ];
  const MIN_CHARS = 2;
  const DEBOUNCE_MS = 450;

  // ---- small pure helpers (also exported for tests)
  function percent(p) { return (100 * p).toFixed(1) + "%"; }
  function sortedProbabilities(probabilities) {
    return Object.entries(probabilities).sort(function (a, b) { return b[1] - a[1]; });
  }
  function debounce(fn, ms) {
    let timer = null;
    return function () {
      const args = arguments;
      clearTimeout(timer);
      timer = setTimeout(function () { fn.apply(null, args); }, ms);
    };
  }
  function errorText(body, status) {
    if (body && typeof body.detail === "string") return body.detail;
    if (body && Array.isArray(body.detail) && body.detail.length) return body.detail.map(function (d) { return d.msg; }).join("; ");
    return "HTTP " + status;
  }

  if (typeof module !== "undefined" && module.exports) {
    module.exports = { EXAMPLES: EXAMPLES, percent: percent, sortedProbabilities: sortedProbabilities, debounce: debounce, errorText: errorText, LABELS_FA: LABELS_FA };
  }
  if (typeof document === "undefined") return;

  // ---- page logic
  const textEl = document.getElementById("text");
  const statusEl = document.getElementById("status");
  const resultEl = document.getElementById("result");
  const examplesEl = document.getElementById("examples");
  const metricsEl = document.getElementById("metrics");
  const noticeEl = document.getElementById("notice");
  const translationEl = document.getElementById("translation");
  let shownExample = null;
  const accurateEl = document.getElementById("mode-accurate");
  let controller = null;

  function currentMode() {
    const checked = document.querySelector('input[name="mode"]:checked');
    return checked ? checked.value : "fast";
  }
  function setStatus(message, isError) {
    statusEl.textContent = message || "";
    statusEl.className = isError ? "status error" : "status";
  }
  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;     // textContent only: server data is never inserted as HTML
    return node;
  }

  function render(data) {
    resultEl.textContent = "";
    const card = el("div", "card");
    const top = el("div", "top");
    const name = el("span", "name", LABELS_FA[data.label] || data.label);
    name.appendChild(el("small", "", data.label));
    top.appendChild(name);
    const conf = el("span", "conf", percent(data.confidence));
    conf.appendChild(el("small", "", "اطمینان / confidence"));
    top.appendChild(conf);
    card.appendChild(top);
    sortedProbabilities(data.probabilities).forEach(function (entry, index) {
      const row = el("div", index === 0 ? "row best" : "row");
      const label = el("span", "lbl");
      label.appendChild(el("span", "", LABELS_FA[entry[0]] || entry[0]));
      label.appendChild(el("small", "", entry[0]));
      row.appendChild(label);
      const bar = el("div", "bar");
      const fill = el("span");
      fill.style.width = (100 * entry[1]).toFixed(1) + "%";
      bar.appendChild(fill);
      row.appendChild(bar);
      row.appendChild(el("span", "pct", percent(entry[1])));
      card.appendChild(row);
    });
    card.appendChild(el("p", "meta", "mode: " + data.mode + " | " + data.latency_ms + " ms"));
    resultEl.appendChild(card);
  }

  async function classify() {
    const text = textEl.value.trim();
    if (text.length < MIN_CHARS) { resultEl.textContent = ""; setStatus(""); return; }
    if (controller) controller.abort();               // a newer request makes the older one irrelevant
    controller = new AbortController();
    setStatus("در حال تحلیل… / Analysing…");
    try {
      const response = await fetch("/predict", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: text, mode: currentMode() }), signal: controller.signal,
      });
      if (!response.ok) {
        let body = null;
        try { body = await response.json(); } catch (e) { /* no JSON body */ }
        throw new Error(errorText(body, response.status));
      }
      render(await response.json());
      setStatus("");
    } catch (error) {
      if (error && error.name === "AbortError") return;
      resultEl.textContent = "";
      setStatus("خطا / Error: " + (error && error.message ? error.message : error), true);
    }
  }
  const classifyLater = debounce(classify, DEBOUNCE_MS);

  function showTranslation(example) {
    shownExample = example;
    translationEl.textContent = example ? "English: " + example.en : "";
  }
  textEl.addEventListener("input", function () {
    if (shownExample && textEl.value !== shownExample.fa) showTranslation(null);     // the user changed the text: no translation any more
    classifyLater();
  });
  document.querySelectorAll('input[name="mode"]').forEach(function (radio) { radio.addEventListener("change", classify); });
  document.getElementById("clear").addEventListener("click", function () {
    textEl.value = ""; resultEl.textContent = ""; setStatus(""); showTranslation(null); textEl.focus();
  });
  EXAMPLES.forEach(function (example) {
    const button = el("button", "example");
    button.appendChild(el("span", "fa", example.fa));
    button.appendChild(el("span", "en", example.en));
    button.type = "button";
    button.addEventListener("click", function () { textEl.value = example.fa; showTranslation(example); classify(); });
    examplesEl.appendChild(button);
  });

  // model information: disable a mode whose model is not loaded, show the measured test results
  fetch("/model-info").then(function (r) { return r.json(); }).then(function (info) {
    if (info.modes && info.modes.accurate && !info.modes.accurate.available) {
      accurateEl.disabled = true;
      accurateEl.title = "this mode needs a model that is not loaded";
    }
    if (info.preprocessing_matches_training === false) {
      noticeEl.textContent = "هشدار: پیش‌پردازش این برنامه با پیش‌پردازش زمان آموزش یکسان نیست؛ نتیجه‌ها ممکن است نادرست باشند. / Warning: the preprocessing of this app differs from the preprocessing used in training; results may be wrong.";
    }
    const m = info.test_metrics;
    if (m && m.fast && m.accurate) {
      metricsEl.textContent = "Macro-F1 on the held-out test file: fast " + m.fast.test_macro_f1.toFixed(3) +
        ", accurate " + m.accurate.test_macro_f1.toFixed(3) + ".";
    }
  }).catch(function () { /* the page works without this information */ });
})();
