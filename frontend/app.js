// Customer Review Analyzer frontend: sends the review to the backend, shows the
// model output and lists what is stored in MySQL. No build step, no libraries.
"use strict";

const $ = (id) => document.getElementById(id);
const form = $("review-form");
const textBox = $("review-text");
const starsBox = $("stars");
const button = $("analyze-btn");
const statusLine = $("status");

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (key === "class") node.className = value;
    else if (key === "style") node.setAttribute("style", value);
    else node.setAttribute(key, value);
  }
  for (const child of children) {
    if (child === null || child === undefined) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

function setStatus(message, isError = false) {
  statusLine.textContent = message;
  statusLine.classList.toggle("error", isError);
}

function starString(n) {
  const wrap = el("span");
  for (let i = 1; i <= 5; i++) wrap.append(el("span", i <= n ? {} : { class: "off" }, "★"));
  return wrap;
}

function pct(p) {
  return `${Math.round((p || 0) * 100)}%`;
}

function showResult(data) {
  const a = data.analysis;
  $("result").classList.remove("hidden");

  const rating = a.rating || {};
  $("rating-stars").replaceChildren(starString(rating.predicted || 0));
  const expected = rating.expected != null ? rating.expected.toFixed(2) : "–";
  $("rating-detail").textContent =
    `${rating.predicted} / 5 (expected value ${expected})` +
    (rating.stars_given ? ` · customer gave ${rating.stars_given} ★` : "");
  const note = $("rating-note");
  note.textContent = rating.note || "";
  note.classList.toggle("hidden", !rating.discrepancy);

  const fb = a.feedback_type || {};
  const badge = $("feedback-badge");
  badge.textContent = fb.label || "–";
  badge.className = `badge ${fb.label || ""}`;
  const bars = Object.entries(fb.probabilities || {})
    .sort((x, y) => y[1] - x[1])
    .map(([label, p]) =>
      el("div", { class: "bar-row" }, el("span", {}, label), el("div", { class: "bar" }, el("span", { style: `width:${pct(p)}` })), el("span", { class: "muted" }, pct(p)))
    );
  $("feedback-bars").replaceChildren(...bars);

  $("primary-dept").textContent = a.primary_department || "–";
  const depts = (a.departments || []).map((d) =>
    el("li", {}, el("strong", {}, d.department), " ", el("span", { class: "muted" }, `p=${d.probability.toFixed(2)}`),
      d.issues && d.issues.length ? el("span", { class: "muted" }, ` · ${d.issues.length} issue${d.issues.length > 1 ? "s" : ""}`) : null)
  );
  $("dept-list").replaceChildren(...depts);

  const issues = (a.issues || []).map((i) =>
    el("li", {}, el("strong", {}, i.label), el("span", { class: "muted" }, ` (${i.department} · ${foundBy(i)})`),
      el("span", { class: "evidence" }, `“${i.evidence}”`))
  );
  $("issue-list").replaceChildren(...(issues.length ? issues : [el("li", { class: "muted" }, "No specific issue found.")]));

  $("saved-note").textContent = `Saved to MySQL as review #${data.id} (${data.created_at}).`;
}

// Rules give no probability of their own, so say how an issue was found instead of a bare score.
function foundBy(issue) {
  const src = issue.source || [];
  if (src.includes("rules") && src.includes("model")) return `rule + model ${pct(issue.confidence)}`;
  if (src.includes("rules")) return "rule match";
  return `model ${pct(issue.confidence)}`;
}

async function loadSaved() {
  try {
    const [recent, stats] = await Promise.all([
      fetch("/api/reviews?limit=15").then((r) => r.json()),
      fetch("/api/stats").then((r) => r.json()),
    ]);
    const fb = stats.by_feedback_type || {};
    $("stats").replaceChildren(
      el("span", {}, "Reviews stored: ", el("b", {}, stats.total_reviews)),
      el("span", {}, "Average predicted rating: ", el("b", {}, stats.average_predicted_rating ?? "–")),
      el("span", {}, "Positive / mixed / negative: ", el("b", {}, `${fb.positive || 0} / ${fb.mixed || 0} / ${fb.negative || 0}`)),
      el("span", {}, "Top issue: ", el("b", {}, stats.top_issues && stats.top_issues.length ? `${stats.top_issues[0].label} (${stats.top_issues[0].count})` : "–"))
    );
    const rows = recent.items.map((r) =>
      el("tr", {},
        el("td", {}, r.id),
        el("td", {}, r.created_at.replace("T", " ").replace("Z", "")),
        el("td", { class: "text" }, r.review_text.length > 140 ? r.review_text.slice(0, 140) + "…" : r.review_text),
        el("td", {}, r.stars_given ?? "–"),
        el("td", {}, r.predicted_rating),
        el("td", {}, r.feedback_type),
        el("td", {}, r.primary_department),
        el("td", {}, r.issues.map((i) => i.label).join(", ") || "–"))
    );
    $("recent-rows").replaceChildren(...(rows.length ? rows : [el("tr", {}, el("td", { colspan: "8", class: "muted" }, "Nothing saved yet."))]));
  } catch (err) {
    $("recent-rows").replaceChildren(el("tr", {}, el("td", { colspan: "8", class: "muted" }, "Could not load saved reviews.")));
  }
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const text = textBox.value.trim();
  if (!text) {
    setStatus("Please type a review first.", true);
    return;
  }
  button.disabled = true;
  setStatus("Analyzing…");
  try {
    const response = await fetch("/api/reviews", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, stars: starsBox.value ? Number(starsBox.value) : null }),
    });
    const data = await response.json();
    if (!response.ok) {
      const detail = Array.isArray(data.detail) ? data.detail.map((d) => d.msg).join("; ") : data.detail;
      throw new Error(detail || `HTTP ${response.status}`);
    }
    showResult(data);
    setStatus("");
    loadSaved();
  } catch (err) {
    setStatus(`Error: ${err.message}`, true);
  } finally {
    button.disabled = false;
  }
});

document.querySelectorAll(".chip").forEach((chip) =>
  chip.addEventListener("click", () => {
    textBox.value = chip.textContent;
    starsBox.value = chip.dataset.stars || "";
    textBox.focus();
  })
);
$("refresh-btn").addEventListener("click", loadSaved);
loadSaved();
