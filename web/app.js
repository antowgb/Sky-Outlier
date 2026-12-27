const STATUS_COLORS = {
  catalogued: "#70e6bd",
  uncatalogued: "#e6b47b",
  abstained: "#c7c6d1",
};

const prefersReducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");

// coords_3d has the celestial north pole on z; the viewer's vertical axis is y.
function skyToView([x, y, z]) {
  return [x, z, -y];
}

function makeStarfield(count) {
  const stars = [];
  let seed = 20261226;
  const rand = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 4294967296;
  };
  for (let i = 0; i < count; i += 1) {
    stars.push({
      x: (rand() - 0.5) * 2.2,
      y: (rand() - 0.5) * 2.2,
      z: rand(),
      size: 0.6 + rand() * 1.2,
      alpha: 0.25 + rand() * 0.6,
    });
  }
  return stars;
}

const state = {
  catalog: null,
  bundleBaseUrl: "",
  items: [],
  filtered: [],
  selectedId: null,
  statusFilter: "all",
  searchQuery: "",
  minScore: 0,
  projectionMode: "sky",
  layerMode: "input",
  splitPct: 50,
  camera: { yaw: 0.65, pitch: 0.35, zoom: 1.28 },
  targetCamera: { yaw: 0.65, pitch: 0.35, zoom: 1.28 },
  blendT: 0,
  targetBlendT: 0,
  stars: makeStarfield(220),
  projectedPoints: [],
  hoveredId: null,
  rafId: 0,
  lastTick: 0,
  labels: new Map(),
};

const els = {
  bundleMeta: document.getElementById("bundle-meta"),
  modeSkyBtn: document.getElementById("mode-sky-btn"),
  modePcaBtn: document.getElementById("mode-pca-btn"),
  openDirBtn: document.getElementById("open-directory-btn"),
  openDirCardBtn: document.getElementById("open-directory-from-card"),
  closeDirBtn: document.getElementById("close-directory-btn"),
  dirModal: document.getElementById("directory-modal"),
  dirBackdrop: document.getElementById("directory-backdrop"),
  dirGrid: document.getElementById("directory-grid"),
  dirEmpty: document.getElementById("dir-empty"),
  dirVisibleCount: document.getElementById("dir-visible-count"),
  searchInput: document.getElementById("search-input"),
  minScoreInput: document.getElementById("min-score-input"),
  minScoreValue: document.getElementById("min-score-value"),
  clearFiltersBtn: document.getElementById("clear-filters-btn"),
  railFilters: Array.from(document.querySelectorAll(".rail-filter")),
  orbitalList: document.getElementById("orbital-list"),
  railEmpty: document.getElementById("rail-empty"),
  railResetBtn: document.getElementById("rail-reset-btn"),
  canvas: document.getElementById("cosmos-canvas"),
  hoverCard: document.getElementById("hover-card"),
  hoverThumb: document.getElementById("hover-thumb"),
  hoverId: document.getElementById("hover-id"),
  hoverScore: document.getElementById("hover-score"),
  loadingState: document.getElementById("loading-state"),
  errorState: document.getElementById("error-state"),
  errorMessage: document.getElementById("error-message"),
  targetCode: document.getElementById("target-code"),
  targetStatusPill: document.getElementById("target-status-pill"),
  coverageBadge: document.getElementById("coverage-badge"),
  comparerFrame: document.getElementById("comparer-frame"),
  cutoutBaseImg: document.getElementById("cutout-base-img"),
  cutoutHeatmapImg: document.getElementById("cutout-heatmap-img"),
  splitDivider: document.getElementById("split-divider"),
  layerInputBtn: document.getElementById("layer-input-btn"),
  layerHeatmapBtn: document.getElementById("layer-heatmap-btn"),
  layerSplitBtn: document.getElementById("layer-split-btn"),
  splitSliderRow: document.getElementById("split-slider-row"),
  splitSlider: document.getElementById("split-slider"),
  splitPctLabel: document.getElementById("split-pct"),
  heatmapNote: document.getElementById("heatmap-note"),
  detailId: document.getElementById("detail-id"),
  detailMatch: document.getElementById("detail-match"),
  detailRadec: document.getElementById("detail-radec"),
  detailPeak: document.getElementById("detail-peak"),
  peakMarker: document.getElementById("peak-marker"),
  labelArtifactBtn: document.getElementById("label-artifact-btn"),
  labelNormalBtn: document.getElementById("label-normal-btn"),
  downloadFeedbackBtn: document.getElementById("download-feedback-btn"),
  detailScore: document.getElementById("detail-score"),
  prevItemBtn: document.getElementById("prev-item-btn"),
  nextItemBtn: document.getElementById("next-item-btn"),
  hintModeBtn: document.getElementById("hint-mode-btn"),
  hintHeatmapBtn: document.getElementById("hint-heatmap-btn"),
  zoomInBtn: document.getElementById("zoom-in-btn"),
  zoomOutBtn: document.getElementById("zoom-out-btn"),
  resetViewBtn: document.getElementById("reset-view-btn"),
};

const ctx = els.canvas.getContext("2d");

function resolveAssetUrl(relativePath) {
  if (!relativePath) return "";
  return new URL(relativePath, state.bundleBaseUrl).toString();
}

async function loadCatalog() {
  const params = new URLSearchParams(window.location.search);
  const customPath = params.get("bundle");
  const candidates = customPath
    ? [customPath]
    : ["../artifacts/web_bundle/catalog.json", "./bundle/catalog.json"];

  for (const candidate of candidates) {
    try {
      const resolvedUrl = new URL(candidate, window.location.href);
      const response = await fetch(resolvedUrl.toString());
      if (!response.ok) continue;
      const data = await response.json();
      state.catalog = data;
      state.bundleBaseUrl = resolvedUrl.toString();
      return;
    } catch {
      // Try next fallback location.
    }
  }
  throw new Error(
    "Could not load catalog.json. Run scripts/phase5_export.py first or pass ?bundle=<url>."
  );
}

function updateCounts() {
  const counts = { all: state.items.length, catalogued: 0, uncatalogued: 0, abstained: 0 };
  for (const item of state.items) {
    if (item.status in counts) counts[item.status] += 1;
  }
  document.getElementById("count-all").textContent = String(counts.all);
  document.getElementById("count-catalogued").textContent = String(counts.catalogued);
  document.getElementById("count-uncatalogued").textContent = String(counts.uncatalogued);
  document.getElementById("count-abstained").textContent = String(counts.abstained);
}

function applyFilters() {
  const query = state.searchQuery.trim().toLowerCase();
  state.filtered = state.items.filter((item) => {
    if (state.statusFilter !== "all" && item.status !== state.statusFilter) return false;
    if (item.adjusted_score < state.minScore) return false;
    if (query) {
      const matchId = item.top_match?.identifier?.toLowerCase() ?? "";
      if (!item.object_id.toLowerCase().includes(query) && !matchId.includes(query)) {
        return false;
      }
    }
    return true;
  });

  if (!state.filtered.some((item) => item.object_id === state.selectedId)) {
    state.selectedId = state.filtered[0]?.object_id ?? null;
  }

  renderOrbitalRail();
  renderInspector();
  renderDirectoryGrid();
  flyToSelected();
}

function renderOrbitalRail() {
  els.orbitalList.innerHTML = "";
  const total = state.filtered.length;
  els.railEmpty.hidden = total > 0;
  if (total === 0) return;

  const selectedIdx = Math.max(
    0,
    state.filtered.findIndex((item) => item.object_id === state.selectedId)
  );
  let start = Math.max(0, selectedIdx - 2);
  const end = Math.min(total, start + 5);
  start = Math.max(0, end - 5);

  const fragment = document.createDocumentFragment();
  for (let idx = start; idx < end; idx += 1) {
    const item = state.filtered[idx];
    const dist = Math.min(2, Math.abs(idx - selectedIdx));
    const globalRank = state.items.findIndex((entry) => entry.object_id === item.object_id) + 1;

    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `orbital-item dist-${dist}`;
    btn.setAttribute("role", "option");
    btn.setAttribute("aria-selected", String(item.object_id === state.selectedId));

    const prefix = document.createElement("span");
    prefix.className = "orbital-prefix";
    prefix.textContent = `${String(globalRank).padStart(2, "0")} · ${item.adjusted_score.toFixed(4)}`;

    const name = document.createElement("span");
    name.className = "orbital-name";
    name.textContent = item.object_id;

    btn.append(prefix, name);
    btn.addEventListener("click", () => selectItem(item.object_id));
    fragment.appendChild(btn);
  }
  els.orbitalList.appendChild(fragment);
}

function updateSplitVisual() {
  const pct = Math.max(0, Math.min(100, state.splitPct));
  els.splitSlider.value = String(pct);
  els.splitPctLabel.textContent = `${Math.round(pct)}%`;
  els.cutoutHeatmapImg.style.clipPath = `inset(0 ${100 - pct}% 0 0)`;
  els.splitDivider.style.left = `${pct}%`;
}

// A peak was sent to SIMBAD/NED only when the outcome depends on the catalogue answer.
function peakWasQueried(item) {
  return (
    item.status !== "abstained" ||
    item.abstention_reason === "crowded_field" ||
    item.abstention_reason === "network_unavailable" ||
    item.abstention_reason === "partial_catalog_coverage"
  );
}

// Only one of SIMBAD/NED answered. No badge when neither did, or nothing was queried.
function partialCoverageLabel(item) {
  const sources = item.verified_sources ?? [];
  if (sources.length !== 1) return null;
  return `${sources[0].toUpperCase()} seul`;
}

function formatRadec(ra, dec) {
  return `${ra.toFixed(4)}°, ${dec >= 0 ? "+" : ""}${dec.toFixed(4)}°`;
}

function renderPeakAndLabels(item) {
  const hasPeak = Boolean(item?.peak_xy);
  els.peakMarker.hidden = !hasPeak;
  els.detailPeak.hidden = !hasPeak;
  if (hasPeak) {
    els.peakMarker.style.left = `${item.peak_xy[0] * 100}%`;
    els.peakMarker.style.top = `${item.peak_xy[1] * 100}%`;
    els.detailPeak.textContent = `Peak ${formatRadec(item.ra_peak, item.dec_peak)} · SNR ${item.peak_snr.toFixed(1)} · ${
      peakWasQueried(item) ? "queried" : "not queried"
    }`;
  }
  const label = item ? state.labels.get(item.object_id) : undefined;
  for (const [button, value] of [
    [els.labelArtifactBtn, "artifact"],
    [els.labelNormalBtn, "normal"],
  ]) {
    button.disabled = !item;
    button.classList.toggle("is-active", label === value);
    button.setAttribute("aria-pressed", String(label === value));
  }
  els.downloadFeedbackBtn.disabled = state.labels.size === 0;
}

function toggleLabel(label) {
  const id = state.selectedId;
  if (!id) return;
  if (state.labels.get(id) === label) state.labels.delete(id);
  else state.labels.set(id, label);
  renderInspector();
}

function downloadFeedback() {
  const entries = [...state.labels].map(([object_id, label]) => ({ object_id, label }));
  const link = document.createElement("a");
  link.href = URL.createObjectURL(
    new Blob([`${JSON.stringify(entries, null, 2)}\n`], { type: "application/json" })
  );
  link.download = "feedback.json";
  link.click();
  URL.revokeObjectURL(link.href);
}

function renderInspector() {
  const selectedIdx = state.filtered.findIndex((item) => item.object_id === state.selectedId);
  const item = selectedIdx >= 0 ? state.filtered[selectedIdx] : null;

  els.prevItemBtn.disabled = selectedIdx <= 0;
  els.nextItemBtn.disabled = selectedIdx < 0 || selectedIdx >= state.filtered.length - 1;

  if (!item) {
    document.documentElement.setAttribute("data-status", "abstained");
    els.targetCode.textContent = "OBJ-00";
    els.targetStatusPill.textContent = "NO TARGET";
    els.cutoutBaseImg.removeAttribute("src");
    els.cutoutHeatmapImg.hidden = true;
    els.splitDivider.hidden = true;
    els.splitSliderRow.hidden = true;
    els.layerHeatmapBtn.disabled = true;
    els.layerSplitBtn.disabled = true;
    els.detailId.textContent = "-";
    els.detailMatch.textContent = "No cutout selected";
    els.detailRadec.textContent = "-";
    els.detailScore.textContent = "-";
    renderPeakAndLabels(null);
    return;
  }

  document.documentElement.setAttribute("data-status", item.status);
  const globalRank = state.items.findIndex((entry) => entry.object_id === item.object_id) + 1;
  els.targetCode.textContent = `OBJ-${String(globalRank).padStart(2, "0")}`;
  els.targetStatusPill.textContent = item.abstention_reason
    ? `${item.status} · ${item.abstention_reason.replaceAll("_", " ")}`
    : item.status;
  const coverage = partialCoverageLabel(item);
  els.coverageBadge.textContent = coverage ?? "";
  els.coverageBadge.hidden = coverage === null;

  const hasHeatmap = Boolean(item.heatmap_webp);
  els.layerHeatmapBtn.disabled = !hasHeatmap;
  els.layerSplitBtn.disabled = !hasHeatmap;
  els.heatmapNote.hidden = hasHeatmap;

  if (!hasHeatmap && state.layerMode !== "input") {
    state.layerMode = "input";
  }

  const isInput = state.layerMode === "input";
  const isHeatmap = state.layerMode === "heatmap" && hasHeatmap;
  const isSplit = state.layerMode === "split" && hasHeatmap;

  els.layerInputBtn.classList.toggle("is-active", isInput);
  els.layerInputBtn.setAttribute("aria-pressed", String(isInput));
  els.layerHeatmapBtn.classList.toggle("is-active", isHeatmap);
  els.layerHeatmapBtn.setAttribute("aria-pressed", String(isHeatmap));
  els.layerSplitBtn.classList.toggle("is-active", isSplit);
  els.layerSplitBtn.setAttribute("aria-pressed", String(isSplit));

  els.cutoutBaseImg.src = resolveAssetUrl(item.thumbnail_webp);
  els.cutoutBaseImg.alt = `${item.object_id} asinh cutout`;

  if (hasHeatmap) {
    els.cutoutHeatmapImg.src = resolveAssetUrl(item.heatmap_webp);
  }
  els.cutoutHeatmapImg.hidden = isInput;
  els.splitDivider.hidden = !isSplit;
  els.splitSliderRow.hidden = !isSplit;

  if (isHeatmap) {
    els.cutoutHeatmapImg.style.clipPath = "none";
  } else if (isSplit) {
    updateSplitVisual();
  }

  els.detailId.textContent = item.object_id;
  els.detailMatch.textContent = item.top_match
    ? `${item.top_match.catalog}: ${item.top_match.identifier} (${item.top_match.separation_arcsec.toFixed(2)}")`
    : "No catalog counterpart";
  const decSign = item.dec_deg >= 0 ? "+" : "";
  els.detailRadec.textContent = `${item.ra_deg.toFixed(3)}°, ${decSign}${item.dec_deg.toFixed(3)}°`;
  els.detailScore.textContent = item.adjusted_score.toFixed(4);
  renderPeakAndLabels(item);
}

function renderDirectoryGrid() {
  els.dirGrid.innerHTML = "";
  els.dirVisibleCount.textContent = `${state.filtered.length} / ${state.items.length} items`;
  els.dirEmpty.hidden = state.filtered.length > 0;

  const fragment = document.createDocumentFragment();
  for (const item of state.filtered) {
    const card = document.createElement("button");
    card.type = "button";
    card.className = "dir-card";
    if (item.object_id === state.selectedId) {
      card.classList.add("is-selected");
    }

    const img = document.createElement("img");
    img.src = resolveAssetUrl(item.thumbnail_webp);
    img.alt = `${item.object_id} thumbnail`;
    img.loading = "lazy";

    const title = document.createElement("span");
    title.className = "dir-card-id mono";
    title.textContent = item.object_id;

    const meta = document.createElement("div");
    meta.className = "dir-card-meta mono";
    const score = document.createElement("span");
    score.textContent = item.adjusted_score.toFixed(4);
    const status = document.createElement("span");
    status.textContent = item.status;
    meta.append(score, status);
    const partial = partialCoverageLabel(item);
    card.append(img, title, meta);
    if (partial) {
      const badge = document.createElement("span");
      badge.className = "coverage-badge mono";
      badge.textContent = partial;
      card.append(badge);
    }
    card.addEventListener("click", () => {
      selectItem(item.object_id);
      closeDirectory();
    });
    fragment.appendChild(card);
  }
  els.dirGrid.appendChild(fragment);
}

function flyToSelected() {
  const item = state.filtered.find((entry) => entry.object_id === state.selectedId);
  if (!item) return;
  const vec =
    state.projectionMode === "embedding" && item.embedding_3d
      ? item.embedding_3d
      : skyToView(item.coords_3d);
  const [x, y, z] = vec;
  const horiz = Math.hypot(x, z);
  if (horiz > 1e-4) {
    state.targetCamera.yaw = Math.atan2(x, z);
    state.targetCamera.pitch = Math.max(-1.2, Math.min(1.2, Math.atan2(y, horiz)));
  }
  if (prefersReducedMotion.matches) {
    state.camera.yaw = state.targetCamera.yaw;
    state.camera.pitch = state.targetCamera.pitch;
  }
}

function selectItem(objectId) {
  state.selectedId = objectId;
  renderOrbitalRail();
  renderInspector();
  renderDirectoryGrid();
  flyToSelected();
}

function resetFilters() {
  state.statusFilter = "all";
  state.searchQuery = "";
  state.minScore = 0;
  els.searchInput.value = "";
  els.minScoreInput.value = "0";
  els.minScoreValue.textContent = "0.00";
  for (const btn of els.railFilters) {
    const active = btn.dataset.status === "all";
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-pressed", String(active));
  }
  applyFilters();
}

function openDirectory() {
  els.dirModal.hidden = false;
  els.searchInput.focus();
}

function closeDirectory() {
  els.dirModal.hidden = true;
  els.openDirBtn.focus();
}

function setProjectionMode(mode) {
  state.projectionMode = mode;
  state.targetBlendT = mode === "embedding" ? 1 : 0;
  if (prefersReducedMotion.matches) {
    state.blendT = state.targetBlendT;
  }
  els.modeSkyBtn.classList.toggle("is-active", mode === "sky");
  els.modeSkyBtn.setAttribute("aria-pressed", String(mode === "sky"));
  els.modePcaBtn.classList.toggle("is-active", mode === "embedding");
  els.modePcaBtn.setAttribute("aria-pressed", String(mode === "embedding"));
  flyToSelected();
}

function setLayerMode(mode) {
  state.layerMode = mode;
  renderInspector();
}

function projectPoint(point3d, width, height) {
  const cosY = Math.cos(state.camera.yaw);
  const sinY = Math.sin(state.camera.yaw);
  const cosP = Math.cos(state.camera.pitch);
  const sinP = Math.sin(state.camera.pitch);

  const [x, y, z] = point3d;
  const rx = cosY * x - sinY * z;
  const rz0 = sinY * x + cosY * z;
  const ry = cosP * y - sinP * rz0;
  const rz = sinP * y + cosP * rz0;

  const cameraDist = 3.25;
  const scale = (Math.min(width, height) * 0.4 * state.camera.zoom) / (cameraDist - rz);
  return {
    sx: width / 2 + rx * scale,
    sy: height / 2 - ry * scale,
    depth: rz,
    scale,
  };
}

function drawStarfield(width, height, dt) {
  for (const star of state.stars) {
    if (!prefersReducedMotion.matches) {
      star.z -= 0.012 * dt;
      if (star.z <= 0.04) star.z += 0.96;
    }
    const px = width / 2 + (star.x / star.z) * width * 0.46 + state.camera.yaw * 12 * (1 - star.z);
    const py =
      height / 2 + (star.y / star.z) * height * 0.46 - state.camera.pitch * 12 * (1 - star.z);
    if (px < 0 || px > width || py < 0 || py > height) continue;

    ctx.fillStyle = `rgba(245, 244, 240, ${star.alpha * (1 - star.z * 0.5)})`;
    ctx.beginPath();
    ctx.arc(px, py, star.size, 0, Math.PI * 2);
    ctx.fill();
  }
}

function drawSphereWireframe(width, height) {
  ctx.lineWidth = 1;
  for (const latDeg of [-60, -30, 0, 30, 60]) {
    const lat = (latDeg * Math.PI) / 180;
    const r = Math.cos(lat);
    const y = Math.sin(lat);
    ctx.strokeStyle = latDeg === 0 ? "rgba(255, 255, 255, 0.16)" : "rgba(255, 255, 255, 0.07)";
    ctx.beginPath();
    for (let step = 0; step <= 72; step += 1) {
      const lon = (step / 72) * Math.PI * 2;
      const p = projectPoint([r * Math.cos(lon), y, r * Math.sin(lon)], width, height);
      if (step === 0) ctx.moveTo(p.sx, p.sy);
      else ctx.lineTo(p.sx, p.sy);
    }
    ctx.stroke();
  }
  ctx.strokeStyle = "rgba(255, 255, 255, 0.07)";
  for (let m = 0; m < 6; m += 1) {
    const lon = (m / 6) * Math.PI;
    ctx.beginPath();
    for (let step = 0; step <= 72; step += 1) {
      const lat = (step / 72) * Math.PI * 2;
      const p = projectPoint(
        [Math.cos(lat) * Math.cos(lon), Math.sin(lat), Math.cos(lat) * Math.sin(lon)],
        width,
        height
      );
      if (step === 0) ctx.moveTo(p.sx, p.sy);
      else ctx.lineTo(p.sx, p.sy);
    }
    ctx.stroke();
  }
}

function drawCubeWireframe(width, height) {
  const corners = [
    [-1, -1, -1],
    [1, -1, -1],
    [1, 1, -1],
    [-1, 1, -1],
    [-1, -1, 1],
    [1, -1, 1],
    [1, 1, 1],
    [-1, 1, 1],
  ];
  const edges = [
    [0, 1],
    [1, 2],
    [2, 3],
    [3, 0],
    [4, 5],
    [5, 6],
    [6, 7],
    [7, 4],
    [0, 4],
    [1, 5],
    [2, 6],
    [3, 7],
  ];
  ctx.strokeStyle = "rgba(255, 255, 255, 0.14)";
  ctx.lineWidth = 1;
  for (const [a, b] of edges) {
    const pa = projectPoint(corners[a], width, height);
    const pb = projectPoint(corners[b], width, height);
    ctx.beginPath();
    ctx.moveTo(pa.sx, pa.sy);
    ctx.lineTo(pb.sx, pb.sy);
    ctx.stroke();
  }
}

function drawTargetReticle(sx, sy, radius, color) {
  const r = radius + 9;
  const arm = 6;
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.5;

  ctx.beginPath();
  ctx.arc(sx, sy, r + 4, 0, Math.PI * 2);
  ctx.globalAlpha = 0.35;
  ctx.stroke();
  ctx.globalAlpha = 1;

  const corners = [
    [-1, -1],
    [1, -1],
    [1, 1],
    [-1, 1],
  ];
  for (const [cx, cy] of corners) {
    const x0 = sx + cx * r;
    const y0 = sy + cy * r;
    ctx.beginPath();
    ctx.moveTo(x0, y0 - cy * arm);
    ctx.lineTo(x0, y0);
    ctx.lineTo(x0 - cx * arm, y0);
    ctx.stroke();
  }
}

function renderFrame(now) {
  const dt = state.lastTick ? Math.min(0.05, (now - state.lastTick) / 1000) : 0.016;
  state.lastTick = now;

  if (!prefersReducedMotion.matches) {
    state.camera.yaw += (state.targetCamera.yaw - state.camera.yaw) * 0.1;
    state.camera.pitch += (state.targetCamera.pitch - state.camera.pitch) * 0.1;
    state.camera.zoom += (state.targetCamera.zoom - state.camera.zoom) * 0.14;
    state.blendT += (state.targetBlendT - state.blendT) * 0.14;
  } else {
    state.camera.yaw = state.targetCamera.yaw;
    state.camera.pitch = state.targetCamera.pitch;
    state.camera.zoom = state.targetCamera.zoom;
    state.blendT = state.targetBlendT;
  }

  const rect = els.canvas.getBoundingClientRect();
  if (rect.width > 0 && rect.height > 0) {
    const dpr = window.devicePixelRatio || 1;
    const width = rect.width;
    const height = rect.height;
    if (
      els.canvas.width !== Math.round(width * dpr) ||
      els.canvas.height !== Math.round(height * dpr)
    ) {
      els.canvas.width = Math.round(width * dpr);
      els.canvas.height = Math.round(height * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#030305";
    ctx.fillRect(0, 0, width, height);

    drawStarfield(width, height, dt);
    if (state.blendT < 0.5) drawSphereWireframe(width, height);
    else drawCubeWireframe(width, height);

    const maxScore = Math.max(0.05, ...state.items.map((item) => item.adjusted_score));
    const projected = [];
    for (const item of state.filtered) {
      const sky = skyToView(item.coords_3d);
      const emb = item.embedding_3d ?? sky;
      const blended = [
        sky[0] * (1 - state.blendT) + emb[0] * state.blendT,
        sky[1] * (1 - state.blendT) + emb[1] * state.blendT,
        sky[2] * (1 - state.blendT) + emb[2] * state.blendT,
      ];
      const p = projectPoint(blended, width, height);
      const radius = 3.5 + (item.adjusted_score / maxScore) * 5.5;
      projected.push({ item, ...p, radius });
    }
    projected.sort((a, b) => a.depth - b.depth);
    state.projectedPoints = projected;

    for (const pt of projected) {
      const isSelected = pt.item.object_id === state.selectedId;
      const isHovered = pt.item.object_id === state.hoveredId;
      const color = STATUS_COLORS[pt.item.status] ?? "#c7c6d1";

      ctx.beginPath();
      ctx.arc(pt.sx, pt.sy, pt.radius, 0, Math.PI * 2);
      ctx.fillStyle = color;
      ctx.globalAlpha = pt.depth < -0.35 && !isSelected ? 0.45 : 0.95;
      ctx.fill();
      ctx.globalAlpha = 1;

      if (isSelected) {
        drawTargetReticle(pt.sx, pt.sy, pt.radius, color);
      } else if (isHovered) {
        ctx.beginPath();
        ctx.arc(pt.sx, pt.sy, pt.radius + 4, 0, Math.PI * 2);
        ctx.strokeStyle = "#f5f4f0";
        ctx.lineWidth = 1;
        ctx.stroke();
      }
    }
  }

  state.rafId = window.requestAnimationFrame(renderFrame);
}

function wireEvents() {
  els.modeSkyBtn.addEventListener("click", () => setProjectionMode("sky"));
  els.modePcaBtn.addEventListener("click", () => setProjectionMode("embedding"));
  els.hintModeBtn.addEventListener("click", () =>
    setProjectionMode(state.projectionMode === "sky" ? "embedding" : "sky")
  );

  els.openDirBtn.addEventListener("click", openDirectory);
  els.openDirCardBtn.addEventListener("click", openDirectory);
  els.closeDirBtn.addEventListener("click", closeDirectory);
  els.dirBackdrop.addEventListener("click", closeDirectory);

  for (const btn of els.railFilters) {
    btn.addEventListener("click", () => {
      state.statusFilter = btn.dataset.status;
      for (const other of els.railFilters) {
        const active = other === btn;
        other.classList.toggle("is-active", active);
        other.setAttribute("aria-pressed", String(active));
      }
      applyFilters();
    });
  }

  els.railResetBtn.addEventListener("click", resetFilters);
  els.clearFiltersBtn.addEventListener("click", resetFilters);

  els.searchInput.addEventListener("input", (event) => {
    state.searchQuery = event.target.value;
    applyFilters();
  });

  els.minScoreInput.addEventListener("input", (event) => {
    state.minScore = Number(event.target.value);
    els.minScoreValue.textContent = state.minScore.toFixed(2);
    applyFilters();
  });

  els.layerInputBtn.addEventListener("click", () => setLayerMode("input"));
  els.layerHeatmapBtn.addEventListener("click", () => setLayerMode("heatmap"));
  els.layerSplitBtn.addEventListener("click", () => setLayerMode("split"));
  els.hintHeatmapBtn.addEventListener("click", () => {
    if (els.layerHeatmapBtn.disabled) return;
    const order = ["input", "heatmap", "split"];
    const next = order[(order.indexOf(state.layerMode) + 1) % order.length];
    setLayerMode(next);
  });

  els.splitSlider.addEventListener("input", (event) => {
    state.splitPct = Number(event.target.value);
    updateSplitVisual();
  });

  let splitDragging = false;
  els.comparerFrame.addEventListener("pointerdown", (event) => {
    if (state.layerMode !== "split") return;
    splitDragging = true;
    const rect = els.comparerFrame.getBoundingClientRect();
    state.splitPct = ((event.clientX - rect.left) / rect.width) * 100;
    updateSplitVisual();
  });
  window.addEventListener("pointermove", (event) => {
    if (!splitDragging) return;
    const rect = els.comparerFrame.getBoundingClientRect();
    state.splitPct = ((event.clientX - rect.left) / rect.width) * 100;
    updateSplitVisual();
  });
  window.addEventListener("pointerup", () => {
    splitDragging = false;
  });

  els.prevItemBtn.addEventListener("click", () => {
    const idx = state.filtered.findIndex((item) => item.object_id === state.selectedId);
    if (idx > 0) selectItem(state.filtered[idx - 1].object_id);
  });
  els.nextItemBtn.addEventListener("click", () => {
    const idx = state.filtered.findIndex((item) => item.object_id === state.selectedId);
    if (idx >= 0 && idx < state.filtered.length - 1) {
      selectItem(state.filtered[idx + 1].object_id);
    }
  });

  els.labelArtifactBtn.addEventListener("click", () => toggleLabel("artifact"));
  els.labelNormalBtn.addEventListener("click", () => toggleLabel("normal"));
  els.downloadFeedbackBtn.addEventListener("click", downloadFeedback);

  els.zoomInBtn.addEventListener("click", () => {
    state.targetCamera.zoom = Math.min(3.5, state.targetCamera.zoom * 1.2);
  });
  els.zoomOutBtn.addEventListener("click", () => {
    state.targetCamera.zoom = Math.max(0.6, state.targetCamera.zoom / 1.2);
  });
  els.resetViewBtn.addEventListener("click", () => {
    state.targetCamera = { yaw: 0.65, pitch: 0.35, zoom: 1.28 };
    flyToSelected();
  });

  let dragging = false;
  let moved = false;
  let lastX = 0;
  let lastY = 0;

  els.canvas.addEventListener("pointerdown", (event) => {
    dragging = true;
    moved = false;
    lastX = event.clientX;
    lastY = event.clientY;
    els.canvas.setPointerCapture(event.pointerId);
  });

  els.canvas.addEventListener("pointermove", (event) => {
    const rect = els.canvas.getBoundingClientRect();
    const mx = event.clientX - rect.left;
    const my = event.clientY - rect.top;

    if (dragging) {
      const dx = event.clientX - lastX;
      const dy = event.clientY - lastY;
      if (Math.abs(dx) > 2 || Math.abs(dy) > 2) moved = true;
      state.targetCamera.yaw += dx * 0.008;
      state.targetCamera.pitch = Math.max(
        -1.45,
        Math.min(1.45, state.targetCamera.pitch + dy * 0.008)
      );
      lastX = event.clientX;
      lastY = event.clientY;
      els.hoverCard.hidden = true;
      return;
    }

    let closest = null;
    let minDist = 16;
    for (let idx = state.projectedPoints.length - 1; idx >= 0; idx -= 1) {
      const pt = state.projectedPoints[idx];
      const dist = Math.hypot(pt.sx - mx, pt.sy - my);
      if (dist <= pt.radius + 7 && dist < minDist) {
        minDist = dist;
        closest = pt;
      }
    }

    if (closest) {
      state.hoveredId = closest.item.object_id;
      els.hoverThumb.src = resolveAssetUrl(closest.item.thumbnail_webp);
      els.hoverId.textContent = closest.item.object_id;
      els.hoverScore.textContent = `score ${closest.item.adjusted_score.toFixed(4)}`;
      els.hoverCard.style.left = `${Math.min(rect.width - 200, mx + 14)}px`;
      els.hoverCard.style.top = `${Math.max(72, my - 32)}px`;
      els.hoverCard.hidden = false;
      els.canvas.style.cursor = "pointer";
    } else {
      state.hoveredId = null;
      els.hoverCard.hidden = true;
      els.canvas.style.cursor = "grab";
    }
  });

  els.canvas.addEventListener("pointerup", (event) => {
    if (!moved) {
      const rect = els.canvas.getBoundingClientRect();
      const mx = event.clientX - rect.left;
      const my = event.clientY - rect.top;
      for (let idx = state.projectedPoints.length - 1; idx >= 0; idx -= 1) {
        const pt = state.projectedPoints[idx];
        if (Math.hypot(pt.sx - mx, pt.sy - my) <= pt.radius + 8) {
          selectItem(pt.item.object_id);
          break;
        }
      }
    }
    dragging = false;
  });

  els.canvas.addEventListener(
    "wheel",
    (event) => {
      event.preventDefault();
      const factor = event.deltaY < 0 ? 1.1 : 0.9;
      state.targetCamera.zoom = Math.max(0.6, Math.min(3.5, state.targetCamera.zoom * factor));
    },
    { passive: false }
  );

  els.orbitalList.addEventListener(
    "wheel",
    (event) => {
      event.preventDefault();
      if (event.deltaY > 0) els.nextItemBtn.click();
      else if (event.deltaY < 0) els.prevItemBtn.click();
    },
    { passive: false }
  );

  window.addEventListener("keydown", (event) => {
    if (!els.dirModal.hidden) {
      if (event.key === "Escape") closeDirectory();
      return;
    }
    if (document.activeElement?.tagName === "INPUT") return;

    if (event.key === "ArrowDown" || event.key === "ArrowRight") {
      event.preventDefault();
      els.nextItemBtn.click();
    } else if (event.key === "ArrowUp" || event.key === "ArrowLeft") {
      event.preventDefault();
      els.prevItemBtn.click();
    } else if (event.key.toLowerCase() === "k") {
      event.preventDefault();
      openDirectory();
    } else if (event.key.toLowerCase() === "v") {
      els.hintModeBtn.click();
    } else if (event.key.toLowerCase() === "h") {
      els.hintHeatmapBtn.click();
    } else if (event.key.toLowerCase() === "r") {
      els.resetViewBtn.click();
    }
  });
}

async function init() {
  wireEvents();
  try {
    await loadCatalog();
    state.items = state.catalog.items ?? [];
    for (const item of state.items) {
      if (item.feedback_label) state.labels.set(item.object_id, item.feedback_label);
    }
    const hasEmbeddings = state.items.some((item) => Array.isArray(item.embedding_3d));
    els.modePcaBtn.disabled = !hasEmbeddings;

    const maxScore = Math.max(0.01, ...state.items.map((item) => item.adjusted_score));
    els.minScoreInput.max = maxScore.toFixed(2);
    els.bundleMeta.textContent = `${state.items.length} cutouts · ${state.catalog.survey}`;

    updateCounts();
    applyFilters();
    els.loadingState.hidden = true;
    state.rafId = window.requestAnimationFrame(renderFrame);
  } catch (err) {
    els.loadingState.hidden = true;
    els.errorState.hidden = false;
    els.errorMessage.textContent = err instanceof Error ? err.message : String(err);
  }
}

init();
