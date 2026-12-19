// Antarmuka segmentasi objek: unggah gambar -> /api/segment -> tampilkan hasil dan ringkasan.
"use strict";

const ACCEPTED_TYPES = ["image/jpeg", "image/png", "image/bmp", "image/webp"];
const TOAST_MS = 10000;
const MOBILE_QUERY = window.matchMedia("(max-width: 760px)");
const REDUCED_MOTION = window.matchMedia("(prefers-reduced-motion: reduce)");
const $ = (id) => document.getElementById(id);
const fmt = (n, digits = 0) => n.toLocaleString("id-ID", { minimumFractionDigits: digits, maximumFractionDigits: digits });

const el = {
  status: $("status"), statusText: $("status-text"), dropzone: $("dropzone"), fileInput: $("file-input"),
  emptyPick: $("empty-pick"), samples: $("samples"), modelGroup: $("model-group"), conf: $("conf"),
  confValue: $("conf-value"), showBoxes: $("show-boxes"), tabs: $("view-tabs"), fileName: $("file-name"),
  clear: $("clear"), download: $("download"), stage: $("stage"), viewer: $("viewer"), frame: $("frame"),
  imgOriginal: $("img-original"), imgResult: $("img-result"), split: $("split"),
  summaryEmpty: $("summary-empty"), metrics: $("metrics"), mObjects: $("m-objects"), mTime: $("m-time"),
  mClasses: $("m-classes"), classesBlock: $("classes-block"), classList: $("class-list"),
  classEmpty: $("class-empty"), footnote: $("footnote"), toast: $("toast"), toastText: $("toast-text"),
  toastClose: $("toast-close"),
};

const state = {
  config: null, file: null, fileName: "", model: "", originalUrl: "", hasResult: false,
  controller: null, toastTimer: 0,
};

// ---------- Status dan pesan ----------
function setStatus(kind, text) {
  el.status.dataset.state = kind;
  el.statusText.textContent = text;
}

function hideError() {
  clearTimeout(state.toastTimer);
  el.toast.hidden = true;
}

function showError(message) {
  el.toastText.textContent = message;
  el.toast.hidden = false;
  clearTimeout(state.toastTimer);
  state.toastTimer = setTimeout(hideError, TOAST_MS);
}

function setStageState(value) {
  el.stage.dataset.state = value;
  el.stage.setAttribute("aria-busy", String(value === "busy"));
}

// ---------- Pengaturan ----------
function modelLabel(id) {
  const m = state.config.models.find((x) => x.id === id);
  return m ? m.label : id;
}

function renderModels() {
  for (const m of state.config.models) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.setAttribute("role", "radio");
    btn.dataset.model = m.id;
    const name = document.createElement("strong");
    name.textContent = m.label;
    const detail = document.createElement("span");
    detail.textContent = m.detail;
    btn.append(name, detail);
    btn.addEventListener("click", () => selectModel(m.id, true));
    el.modelGroup.append(btn);
  }
  el.modelGroup.addEventListener("keydown", (e) => {
    if (!["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"].includes(e.key)) return;
    e.preventDefault();
    const ids = state.config.models.map((m) => m.id);
    const step = e.key === "ArrowRight" || e.key === "ArrowDown" ? 1 : ids.length - 1;
    const next = ids[(ids.indexOf(state.model) + step) % ids.length];
    selectModel(next, true);
    el.modelGroup.querySelector(`[data-model="${next}"]`).focus();
  });
}

function selectModel(id, rerun) {
  if (id === state.model) return;
  state.model = id;
  for (const btn of el.modelGroup.children) {
    const on = btn.dataset.model === id;
    btn.setAttribute("aria-checked", String(on));
    btn.tabIndex = on ? 0 : -1;
  }
  if (rerun) run();
}

function renderSamples() {
  for (const name of state.config.samples) {
    const label = name.replace(/\.[^.]+$/, "").replace(/_/g, " ");
    const li = document.createElement("li");
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "sample";
    btn.setAttribute("aria-pressed", "false");
    btn.setAttribute("aria-label", `Pakai contoh: ${label}`);
    btn.dataset.name = name;
    const img = document.createElement("img");
    img.src = `/samples/${encodeURIComponent(name)}`;
    img.alt = "";
    img.loading = "lazy";
    btn.append(img);
    btn.addEventListener("click", () => loadSample(name));
    li.append(btn);
    el.samples.append(li);
  }
}

function markSample(name) {
  for (const btn of el.samples.querySelectorAll(".sample")) {
    btn.setAttribute("aria-pressed", String(btn.dataset.name === name));
  }
}

// ---------- Memuat dan mengosongkan gambar ----------
async function loadSample(name) {
  try {
    const res = await fetch(`/samples/${encodeURIComponent(name)}`);
    if (!res.ok) throw new Error();
    const blob = await res.blob();
    loadFile(new File([blob], name, { type: blob.type || "image/jpeg" }), name);
  } catch {
    showError(`Gambar contoh ${name} tidak bisa dimuat. Muat ulang halaman lalu coba lagi.`);
  }
}

function setHasImage(on) {
  document.body.dataset.hasImage = String(on);
  const main = el.dropzone.querySelector(".dz-main");
  main.textContent = on ? main.dataset.filled : main.dataset.empty;
}

function revealStageOnMobile() {
  if (!MOBILE_QUERY.matches) return;
  const top = el.stage.getBoundingClientRect().top;
  if (top < 0 || top > window.innerHeight * 0.5) {
    el.stage.parentElement.scrollIntoView({ behavior: REDUCED_MOTION.matches ? "auto" : "smooth", block: "start" });
  }
}

function loadFile(file, sampleName = "") {
  if (!ACCEPTED_TYPES.includes(file.type)) {
    showError("Format tidak didukung. Gunakan JPG, PNG, BMP, atau WEBP.");
    return;
  }
  if (file.size > state.config.max_upload_mb * 1024 * 1024) {
    showError(`Ukuran file melebihi ${state.config.max_upload_mb} MB. Perkecil gambar lalu coba lagi.`);
    return;
  }
  hideError();
  if (state.originalUrl) URL.revokeObjectURL(state.originalUrl);
  state.file = file;
  state.fileName = file.name || "gambar-tempel.png";
  state.originalUrl = URL.createObjectURL(file);
  state.hasResult = false;
  el.imgOriginal.src = state.originalUrl;
  el.imgResult.hidden = true;
  el.fileName.textContent = state.fileName;
  el.fileName.title = state.fileName;
  setHasImage(true);
  setTabsEnabled(false);
  setView("result");
  markSample(sampleName);
  revealStageOnMobile();
  run();
}

function clearImage() {
  hideError();
  state.controller?.abort();
  if (state.originalUrl) URL.revokeObjectURL(state.originalUrl);
  Object.assign(state, { file: null, fileName: "", originalUrl: "", hasResult: false, controller: null });
  el.imgOriginal.removeAttribute("src");
  el.imgResult.removeAttribute("src");
  el.download.hidden = true;
  markSample("");
  setHasImage(false);
  setStageState("empty");
  showSummary(null);
  setStatus("ready", "Siap");
  el.dropzone.focus();
}

// ---------- Inferensi ----------
async function run() {
  if (!state.file) return;
  state.controller?.abort();
  const controller = new AbortController();
  state.controller = controller;

  const body = new FormData();
  body.append("file", state.file, state.fileName);
  body.append("model", state.model);
  body.append("conf", el.conf.value);
  body.append("show_boxes", String(el.showBoxes.checked));

  setStageState("busy");
  setStatus("busy", `Memproses dengan model ${modelLabel(state.model)}…`);
  try {
    const res = await fetch("/api/segment", { method: "POST", body, signal: controller.signal });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(typeof data.detail === "string" ? data.detail : `Server menolak permintaan (kode ${res.status}).`);
    render(data);
    setStatus("ready", `Selesai dalam ${fmt(data.inference_ms)} ms`);
  } catch (err) {
    if (err.name === "AbortError") return;
    const message = err instanceof TypeError
      ? "Server tidak merespons. Pastikan jendela jalankan_demo.bat masih terbuka."
      : err.message;
    showError(message);
    setStatus("error", "Gagal memproses");
  } finally {
    if (state.controller === controller) {
      setStageState(state.hasResult ? "done" : (state.file ? "loaded" : "empty"));
    }
  }
}

function renderClasses(classes) {
  el.classList.replaceChildren();
  const max = Math.max(1, ...classes.map((c) => c.count));
  for (const c of classes) {
    const li = document.createElement("li");
    li.className = "class-item";
    const swatch = document.createElement("span");
    swatch.className = "swatch";
    swatch.style.background = c.color;
    swatch.setAttribute("aria-hidden", "true");
    const name = document.createElement("span");
    name.className = "class-name";
    name.textContent = c.name;
    const count = document.createElement("span");
    count.className = "class-count";
    count.textContent = fmt(c.count);
    const bar = document.createElement("span");
    bar.className = "bar";
    bar.setAttribute("aria-hidden", "true");
    const fill = document.createElement("span");
    fill.style.width = `${(c.count / max) * 100}%`;
    fill.style.background = c.color;
    bar.append(fill);
    li.append(swatch, name, count, bar);
    el.classList.append(li);
  }
  el.classEmpty.hidden = classes.length > 0;
}

function showSummary(data) {
  const has = Boolean(data);
  el.summaryEmpty.hidden = has;
  el.metrics.hidden = !has;
  el.classesBlock.hidden = !has;
  if (!has) {
    el.footnote.textContent = "";
    return;
  }
  el.mObjects.textContent = fmt(data.num_objects);
  el.mTime.textContent = fmt(data.inference_ms);
  el.mClasses.textContent = fmt(data.classes.length);
  renderClasses(data.classes);
  el.footnote.textContent =
    `Model ${modelLabel(data.model)}, ambang ${fmt(data.conf, 2)}, gambar ${data.width}×${data.height} px. ` +
    "Warna di daftar sama dengan warna mask.";
}

function render(data) {
  state.hasResult = true;
  el.imgResult.src = data.image;
  el.imgResult.hidden = false;
  setTabsEnabled(true);
  showSummary(data);
  const base = state.fileName.replace(/\.[^.]+$/, "");
  el.download.href = data.image;
  el.download.download = `${base}_segmentasi.jpg`;
  el.download.hidden = false;
}

// ---------- Mode tampilan ----------
function setTabsEnabled(on) {
  for (const btn of el.tabs.children) if (btn.dataset.view !== "result") btn.disabled = !on;
}

function setView(view) {
  el.stage.dataset.view = view;
  for (const btn of el.tabs.children) {
    const on = btn.dataset.view === view;
    btn.setAttribute("aria-selected", String(on));
    btn.tabIndex = on ? 0 : -1;
    if (on) el.viewer.setAttribute("aria-labelledby", btn.id);
  }
}

// ---------- Event ----------
function bindDrop(target) {
  target.addEventListener("dragover", (e) => { e.preventDefault(); target.classList.add("is-over"); });
  target.addEventListener("dragleave", () => target.classList.remove("is-over"));
  target.addEventListener("drop", (e) => {
    e.preventDefault();
    target.classList.remove("is-over");
    const file = e.dataTransfer.files[0];
    if (file) loadFile(file);
  });
}

function bindEvents() {
  const pick = () => el.fileInput.click();
  el.dropzone.addEventListener("click", pick);
  el.emptyPick.addEventListener("click", pick);
  el.fileInput.addEventListener("change", () => {
    if (el.fileInput.files[0]) loadFile(el.fileInput.files[0]);
    el.fileInput.value = "";
  });
  bindDrop(el.dropzone);
  bindDrop(el.stage);
  document.addEventListener("paste", (e) => {
    const item = [...e.clipboardData.items].find((i) => i.kind === "file" && i.type.startsWith("image/"));
    if (item) loadFile(item.getAsFile());
  });
  el.clear.addEventListener("click", clearImage);
  el.toastClose.addEventListener("click", hideError);
  document.addEventListener("keydown", (e) => { if (e.key === "Escape" && !el.toast.hidden) hideError(); });

  el.conf.addEventListener("input", () => { el.confValue.textContent = fmt(Number(el.conf.value), 2); });
  el.conf.addEventListener("change", run);
  el.showBoxes.addEventListener("change", run);

  el.tabs.addEventListener("click", (e) => {
    const btn = e.target.closest("button");
    if (btn && !btn.disabled) setView(btn.dataset.view);
  });
  el.tabs.addEventListener("keydown", (e) => {
    if (!["ArrowLeft", "ArrowRight"].includes(e.key)) return;
    const enabled = [...el.tabs.children].filter((b) => !b.disabled);
    const i = enabled.findIndex((b) => b.dataset.view === el.stage.dataset.view);
    const next = enabled[(i + (e.key === "ArrowRight" ? 1 : enabled.length - 1)) % enabled.length];
    setView(next.dataset.view);
    next.focus();
  });
  el.split.addEventListener("input", () => el.frame.style.setProperty("--split", `${el.split.value}%`));
}

// ---------- Mulai ----------
async function init() {
  setTabsEnabled(false);
  setView("result");
  bindEvents();
  try {
    const res = await fetch("/api/config");
    if (!res.ok) throw new Error();
    state.config = await res.json();
  } catch {
    setStatus("error", "Server tidak terhubung");
    showError("Server tidak merespons. Jalankan jalankan_demo.bat lalu muat ulang halaman.");
    return;
  }
  renderModels();
  selectModel(state.config.default_model, false);
  const [lo, hi] = state.config.conf_range;
  Object.assign(el.conf, { min: lo, max: hi, value: state.config.default_conf });
  el.confValue.textContent = fmt(state.config.default_conf, 2);
  renderSamples();
  setStatus("ready", "Siap");
}

init();
