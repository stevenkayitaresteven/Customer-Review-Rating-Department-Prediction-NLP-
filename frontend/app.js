// Customer Review Analyzer frontend. The page starts as a single cursor button; a click grows it
// into a review bar, and each submitted review is analysed and saved by the backend
// (POST /api/reviews), then shown as a result table. No build step, no libraries.
"use strict";

const $ = (id) => document.getElementById(id);
const stage = $("stage");
const composer = $("composer");
const orb = $("orb");
const form = $("review-form");
const box = $("review-text");
const submitBtn = $("submit-btn");
const statusLine = $("status");
const result = $("result");
const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (key === "class") node.className = value;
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

// ---------- opening and closing the composer ----------
function openComposer() {
  if (composer.classList.contains("open")) return;
  composer.classList.add("open");
  orb.setAttribute("aria-expanded", "true");
  orb.tabIndex = -1;
  let done = false;
  const finish = () => {
    if (done) return;
    done = true;
    composer.classList.add("ready");
    autosize();
    box.focus();
  };
  if (reducedMotion.matches) return finish();
  composer.addEventListener("transitionend", function onEnd(event) {
    if (event.target === composer && event.propertyName === "width") {
      composer.removeEventListener("transitionend", onEnd);
      finish();
    }
  });
  setTimeout(finish, 800); // in case transitionend never fires
}

// Back to the single cursor, but only while there is nothing on the page to lose.
function closeComposer() {
  if (!composer.classList.contains("open") || !result.hidden || box.value.trim()) return;
  composer.style.height = `${composer.offsetHeight}px`;
  composer.classList.remove("ready");
  void composer.offsetWidth;
  composer.style.height = "";
  composer.classList.remove("open");
  orb.setAttribute("aria-expanded", "false");
  orb.tabIndex = 0;
  setStatus("");
  orb.focus();
}

function autosize() {
  box.style.height = "auto";
  box.style.height = `${Math.min(box.scrollHeight, 200)}px`;
}

function shake() {
  composer.classList.remove("shake");
  void composer.offsetWidth;
  composer.classList.add("shake");
}

// Moves the composer smoothly when the layout changes (first/last/invert/play).
function withGlide(change) {
  const before = composer.getBoundingClientRect().top;
  change();
  const after = composer.getBoundingClientRect().top;
  if (!reducedMotion.matches && Math.abs(before - after) > 1 && composer.animate) {
    composer.animate(
      [{ transform: `translateY(${before - after}px)` }, { transform: "translateY(0)" }],
      { duration: 520, easing: "cubic-bezier(0.2, 0.8, 0.2, 1)" }
    );
  }
}

// ---------- the result table ----------
const STAR_PATH = "M12 2.6l2.9 5.9 6.5.9-4.7 4.6 1.1 6.5L12 17.4l-5.8 3.1 1.1-6.5-4.7-4.6 6.5-.9z";

function stars(n) {
  const ns = "http://www.w3.org/2000/svg";
  const wrap = el("span", { class: "stars", role: "img", "aria-label": `${n} out of 5 stars` });
  for (let i = 1; i <= 5; i++) {
    const svg = document.createElementNS(ns, "svg");
    svg.setAttribute("viewBox", "0 0 24 24");
    svg.setAttribute("aria-hidden", "true");
    if (i <= n) {
      svg.setAttribute("class", "on");
      svg.style.animationDelay = `${0.18 + i * 0.07}s`;
    }
    const path = document.createElementNS(ns, "path");
    path.setAttribute("d", STAR_PATH);
    svg.append(path);
    wrap.append(svg);
  }
  return wrap;
}

function titleCase(label) {
  return label ? label.charAt(0).toUpperCase() + label.slice(1) : "–";
}

function render(text, data) {
  const a = data.analysis || {};
  const rating = a.rating || {};
  const predicted = rating.predicted || 0;
  $("rating-stars").replaceWith(Object.assign(stars(predicted), { id: "rating-stars" }));
  $("rating-value").textContent = `${predicted} / 5`;

  // Primary department first and filled; any other departments involved as quiet outlines.
  const primary = a.primary_department;
  const others = (a.departments || []).map((d) => d.department).filter((d) => d && d !== primary);
  const chips = el("div", { class: "chips" });
  if (primary) chips.append(el("span", { class: "chip dept" }, primary));
  others.forEach((d) => chips.append(el("span", { class: "chip also", title: "Also involved" }, d)));
  $("dept-cell").replaceChildren(primary || others.length ? chips : el("span", { class: "none" }, "–"));

  const fb = (a.feedback_type || {}).label;
  $("feedback-cell").replaceChildren(
    fb ? el("span", { class: `chip ${fb}` }, titleCase(fb)) : el("span", { class: "none" }, "–")
  );

  const issues = (a.issues || []).map((i) => i.label).filter(Boolean);
  $("issues-cell").replaceChildren(
    issues.length ? document.createTextNode(issues.join(", ")) : el("span", { class: "none" }, "None found")
  );

  $("review-echo").textContent = text;
  $("saved-note").textContent = data.id != null ? `Saved to MySQL · review #${data.id}` : "";

  withGlide(() => {
    stage.classList.add("has-result");
    result.hidden = false;
  });
  result.classList.remove("show");
  void result.offsetWidth; // restart the entrance animation for every new review
  result.classList.add("show");
}

// ---------- events ----------
orb.addEventListener("click", openComposer);

box.addEventListener("input", () => {
  autosize();
  if (statusLine.classList.contains("error")) setStatus("");
});

box.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    form.requestSubmit();
  } else if (event.key === "Escape") {
    closeComposer();
  }
});

document.addEventListener("pointerdown", (event) => {
  if (!composer.contains(event.target) && !result.contains(event.target)) closeComposer();
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const text = box.value.trim();
  if (!text) {
    shake();
    setStatus("Type a review first.", true);
    box.focus();
    return;
  }
  submitBtn.classList.add("busy");
  submitBtn.setAttribute("aria-busy", "true");
  setStatus("");
  try {
    const response = await fetch("/api/reviews", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
      const detail = Array.isArray(data.detail) ? data.detail.map((d) => d.msg).join("; ") : data.detail;
      throw new Error(detail || `The server answered ${response.status}.`);
    }
    render(text, data);
  } catch (err) {
    const offline = err instanceof TypeError;
    setStatus(offline ? "Could not reach the server. Is the backend running?" : err.message || "Something went wrong.", true);
  } finally {
    submitBtn.classList.remove("busy");
    submitBtn.removeAttribute("aria-busy");
  }
});
