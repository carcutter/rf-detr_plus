// ------------------------------------------------------------------------
// RF-DETR+
// Copyright (c) 2026 Roboflow, Inc. All Rights Reserved.
// Licensed under the Platform Model License 1.0 [see LICENSE for details]
// ------------------------------------------------------------------------
//
// Dataset-viewer client. Loads manifest.json, renders image tiles with COCO
// bounding-box overlays drawn on a <canvas>, and supports filtering,
// pagination, and a full-res modal. Vanilla JS, no framework, no build step.

"use strict";

const state = {
  manifest: null,
  categories: {},
  filtered: [],
  page: 0,
  pageSize: 24,
  imageCache: new Map(),
};

// Stable per-category colors derived from the category id (golden-angle hue).
function categoryColor(catId) {
  const hue = (Number(catId) * 137.508) % 360;
  return `hsl(${hue.toFixed(0)}, 80%, 55%)`;
}

// Resolve a manifest image path (repo-root relative) to a root-absolute URL so
// it works when served from the repo root by tools/serve.py.
function imageUrl(path) {
  return "/" + path.replace(/^\/+/, "");
}

function loadImage(url) {
  if (state.imageCache.has(url)) return state.imageCache.get(url);
  const p = new Promise((resolve, reject) => {
    const img = new Image();
    img.loading = "lazy";
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("failed to load " + url));
    img.src = url;
  });
  state.imageCache.set(url, p);
  return p;
}

// Draw an image scaled to maxW with its boxes overlaid.
async function drawSample(canvas, sample, maxW) {
  let img;
  try {
    img = await loadImage(imageUrl(sample.image));
  } catch (e) {
    canvas.width = maxW;
    canvas.height = Math.round(maxW * 0.66);
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#3a0d0d";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = "#e06c6c";
    ctx.font = "13px system-ui";
    ctx.fillText("image not found", 8, 20);
    return;
  }
  const scale = maxW / img.naturalWidth;
  canvas.width = maxW;
  canvas.height = Math.round(img.naturalHeight * scale);
  const ctx = canvas.getContext("2d");
  ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
  ctx.lineWidth = Math.max(1, maxW / 256);
  ctx.font = `${Math.max(9, maxW / 24)}px system-ui`;
  for (const [x, y, w, h, catId] of sample.boxes) {
    const color = categoryColor(catId);
    ctx.strokeStyle = color;
    ctx.strokeRect(x * scale, y * scale, w * scale, h * scale);
    const label = state.categories[String(catId)] || String(catId);
    ctx.fillStyle = color;
    ctx.fillText(label, x * scale + 2, y * scale + Math.max(10, maxW / 22));
  }
}

function applyFilters() {
  const ds = document.getElementById("f-dataset").value;
  const split = document.getElementById("f-split").value;
  const search = document.getElementById("f-search").value.toLowerCase();
  const onlyEmpty = document.getElementById("f-empty").checked;
  state.filtered = state.manifest.samples.filter((s) => {
    if (ds && s.dataset !== ds) return false;
    if (split && s.split !== split) return false;
    if (onlyEmpty && s.n_boxes !== 0) return false;
    if (search && !s.id.toLowerCase().includes(search)) return false;
    return true;
  });
  state.page = 0;
  render();
}

function render() {
  const grid = document.getElementById("grid");
  grid.innerHTML = "";
  const start = state.page * state.pageSize;
  const pageItems = state.filtered.slice(start, start + state.pageSize);
  pageItems.forEach((sample, i) => {
    const tile = document.createElement("div");
    tile.className = "tile";
    const canvas = document.createElement("canvas");
    const meta = document.createElement("div");
    meta.className = "meta";
    meta.innerHTML =
      `<span>${sample.dataset} · ${sample.split}</span>` +
      `<span class="${sample.n_boxes === 0 ? "empty" : ""}">${sample.n_boxes} box${sample.n_boxes === 1 ? "" : "es"}</span>`;
    tile.appendChild(canvas);
    tile.appendChild(meta);
    tile.onclick = () => openModal(start + i);
    grid.appendChild(tile);
    drawSample(canvas, sample, 256);
  });
  const pages = Math.max(1, Math.ceil(state.filtered.length / state.pageSize));
  document.getElementById("page-label").textContent = `Page ${state.page + 1} / ${pages}`;
  document.getElementById("stats").textContent = `${state.filtered.length} samples`;
  document.getElementById("prev").disabled = state.page === 0;
  document.getElementById("next").disabled = state.page >= pages - 1;
}

function openModal(index) {
  state.modalIndex = index;
  const sample = state.filtered[index];
  if (!sample) return;
  document.getElementById("modal").classList.add("open");
  drawSample(document.getElementById("m-canvas"), sample, Math.min(1100, sample.image_size[0] || 1100));
  const rows = [
    ["id", sample.id],
    ["dataset", sample.dataset],
    ["split", sample.split],
    ["size", sample.image_size.join(" × ")],
    ["boxes", sample.n_boxes],
    ["path", sample.image],
  ];
  document.getElementById("m-meta").innerHTML = rows.map(([k, v]) => `<tr><td>${k}</td><td>${v}</td></tr>`).join("");
}

function closeModal() {
  document.getElementById("modal").classList.remove("open");
}

function modalNav(delta) {
  const next = state.modalIndex + delta;
  if (next >= 0 && next < state.filtered.length) openModal(next);
}

function populateSelect(id, values) {
  const sel = document.getElementById(id);
  [...values].sort().forEach((v) => {
    const opt = document.createElement("option");
    opt.value = v;
    opt.textContent = v;
    sel.appendChild(opt);
  });
}

async function init() {
  const resp = await fetch("manifest.json");
  state.manifest = await resp.json();
  state.categories = state.manifest.categories || {};
  populateSelect("f-dataset", new Set(state.manifest.samples.map((s) => s.dataset)));
  populateSelect("f-split", new Set(state.manifest.samples.map((s) => s.split)));

  ["f-dataset", "f-split", "f-empty"].forEach((id) =>
    document.getElementById(id).addEventListener("change", applyFilters),
  );
  document.getElementById("f-search").addEventListener("input", applyFilters);
  document.getElementById("f-pagesize").addEventListener("change", (e) => {
    state.pageSize = Number(e.target.value);
    render();
  });
  document.getElementById("prev").onclick = () => { state.page--; render(); };
  document.getElementById("next").onclick = () => { state.page++; render(); };
  document.getElementById("m-close").onclick = closeModal;
  document.getElementById("m-prev").onclick = () => modalNav(-1);
  document.getElementById("m-next").onclick = () => modalNav(1);
  document.addEventListener("keydown", (e) => {
    if (!document.getElementById("modal").classList.contains("open")) return;
    if (e.key === "Escape") closeModal();
    if (e.key === "ArrowLeft") modalNav(-1);
    if (e.key === "ArrowRight") modalNav(1);
  });

  applyFilters();
}

init();
