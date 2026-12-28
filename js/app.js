import { detectSocks, estimateBackgroundLab, extractFeatures, matchSocks, sortBoxesReadingOrder } from './cv.js';
import { detectSocksYolo, loadYoloSession } from './yolo-onnx.js';

const el = (id) => document.getElementById(id);

const cameraInput = el('cameraInput');
const galleryInput = el('galleryInput');
const cameraBtn = el('cameraBtn');
const galleryBtn = el('galleryBtn');
const sampleBtn = el('sampleBtn');
const themeLightBtn = el('themeLightBtn');
const themeDarkBtn = el('themeDarkBtn');
const themeColorMeta = document.querySelector('meta[name="theme-color"]');
const THEME_KEY = 'sockmatch-theme';
const workSection = el('workSection');
const resultsSection = el('resultsSection');
const canvas = el('canvas');
const ctx = canvas.getContext('2d', { willReadFrequently: true });
const statusBar = el('statusBar');
const statusText = el('statusText');
const uploadError = el('uploadError');
const modeColorBtn = el('modeColorBtn');
const modeYoloBtn = el('modeYoloBtn');
const onnxBar = el('onnxBar');
const onnxStatus = el('onnxStatus');
const removeSelectedBtn = el('removeSelectedBtn');
const undoBtn = el('undoBtn');
const clearBtn = el('clearBtn');
const redetectBtn = el('redetectBtn');

const sensitivityInput = el('sensitivity');
const minSizeInput = el('minSize');
const minSizeControl = el('minSizeControl');
const strictnessInput = el('strictness');
const sensitivityVal = el('sensitivityVal');
const minSizeVal = el('minSizeVal');
const strictnessVal = el('strictnessVal');
const sensitivityHint = el('sensitivityHint');

const statTotal = el('statTotal');
const statPairs = el('statPairs');
const statOdd = el('statOdd');
const pairsContainer = el('pairsContainer');
const oddContainer = el('oddContainer');

const sourceCanvas = document.createElement('canvas');
const sourceCtx = sourceCanvas.getContext('2d', { willReadFrequently: true });

const DEFAULT_YOLO_CONFIDENCE = 0.25;
const TAP_DIST = 12;

let imageLoaded = false;
let photoId = 0;
let boxes = [];
let bgLab = null;
let features = [];
let lastMatch = { pairs: [], unmatched: [] };
let pairTagByIndex = new Map();
let selectedIdx = -1;
let highlightSet = new Set();
let drag = null;
let gesture = null;
let detectorMode = 'yolo';
let yoloSession = null;
let modelLoadPromise = null;
let modelUnavailable = false;
let modelError = '';
let detectGeneration = 0;
let loadToken = 0;
let resultsPending = false;
let history = [];
let worker = null;
let workerFailed = false;
let workerSeq = 0;
const workerPending = new Map();

function currentTheme() {
  return document.documentElement.getAttribute('data-theme') === 'dark' ? 'dark' : 'light';
}

function applyTheme(theme) {
  const next = theme === 'dark' ? 'dark' : 'light';
  document.documentElement.setAttribute('data-theme', next);
  try {
    localStorage.setItem(THEME_KEY, next);
  } catch (err) {
    // Private browsing can block storage; the page still switches for this visit.
  }
  themeLightBtn.classList.toggle('is-active', next === 'light');
  themeDarkBtn.classList.toggle('is-active', next === 'dark');
  themeLightBtn.setAttribute('aria-pressed', String(next === 'light'));
  themeDarkBtn.setAttribute('aria-pressed', String(next === 'dark'));
  if (themeColorMeta) {
    themeColorMeta.setAttribute('content', next === 'dark' ? '#000000' : '#2d5a43');
  }
}

function setStatus(message, busy = false) {
  statusText.textContent = message;
  statusBar.classList.toggle('is-busy', busy);
}

function showUploadError(message) {
  uploadError.textContent = message;
  uploadError.classList.toggle('hidden', !message);
}

function yoloConfidence(sensitivity) {
  const adjusted = DEFAULT_YOLO_CONFIDENCE - (Number(sensitivity) - 55) * 0.004;
  return Math.max(0.1, Math.min(0.85, adjusted));
}

function boxIou(a, b) {
  const x1 = Math.max(a.x, b.x);
  const y1 = Math.max(a.y, b.y);
  const x2 = Math.min(a.x + a.w, b.x + b.w);
  const y2 = Math.min(a.y + a.h, b.y + b.h);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  if (inter <= 0) return 0;
  return inter / (a.w * a.h + b.w * b.h - inter);
}

function withManualBoxes(autoBoxes, manuals) {
  const kept = autoBoxes.filter((box) => !manuals.some((manual) => boxIou(box, manual) > 0.3));
  return [...kept, ...manuals];
}

function cloneBoxes(list) {
  return list.map((box) => ({ ...box }));
}

function pushHistory() {
  history.push(cloneBoxes(boxes));
  if (history.length > 40) history.shift();
}

function updateModeButtons() {
  modeColorBtn.classList.toggle('is-active', detectorMode === 'color');
  modeYoloBtn.classList.toggle('is-active', detectorMode === 'yolo');
  minSizeControl.classList.toggle('hidden', detectorMode === 'yolo');
  sensitivityHint.textContent = detectorMode === 'yolo'
    ? 'Raise to keep weaker detections; lower to ignore uncertain boxes.'
    : 'Raise if light socks are missed; lower if shadows appear.';
}

function clearResults() {
  boxes = [];
  features = [];
  lastMatch = { pairs: [], unmatched: [] };
  pairTagByIndex = new Map();
  selectedIdx = -1;
  highlightSet.clear();
  bgLab = null;
  resultsPending = imageLoaded;
  renderResults();
  updateToolbarState();
}

function ensureWorker() {
  if (workerFailed) return null;
  if (worker) return worker;
  try {
    worker = new Worker('./js/worker.js', { type: 'module' });
    worker.onmessage = (event) => {
      const msg = event.data || {};
      const pending = workerPending.get(msg.id);
      if (!pending) return;
      workerPending.delete(msg.id);
      if (msg.ok) pending.resolve(msg);
      else pending.reject(new Error(msg.error || 'Worker request failed.'));
    };
    worker.onerror = (event) => {
      workerFailed = true;
      const error = new Error(event.message || 'The background worker failed.');
      for (const pending of workerPending.values()) pending.reject(error);
      workerPending.clear();
    };
    return worker;
  } catch (err) {
    workerFailed = true;
    return null;
  }
}

function workerCall(payload) {
  const active = ensureWorker();
  if (!active) return Promise.reject(new Error('Worker unavailable'));
  const id = ++workerSeq;
  return new Promise((resolve, reject) => {
    workerPending.set(id, { resolve, reject });
    if (payload.buffer) {
      active.postMessage({ ...payload, id }, [payload.buffer]);
    } else {
      active.postMessage({ ...payload, id });
    }
  });
}

function currentImagePayload() {
  const image = sourceCtx.getImageData(0, 0, sourceCanvas.width, sourceCanvas.height);
  return {
    photoId,
    width: image.width,
    height: image.height,
    buffer: image.data.buffer,
  };
}

function makeThumb(box) {
  const bx = Math.max(0, Math.floor(box.x));
  const by = Math.max(0, Math.floor(box.y));
  const bw = Math.max(1, Math.min(sourceCanvas.width - bx, Math.floor(box.w)));
  const bh = Math.max(1, Math.min(sourceCanvas.height - by, Math.floor(box.h)));
  const thumbMax = 132;
  const tScale = Math.min(1, thumbMax / Math.max(bw, bh));
  const thumb = document.createElement('canvas');
  thumb.width = Math.max(1, Math.round(bw * tScale));
  thumb.height = Math.max(1, Math.round(bh * tScale));
  thumb.getContext('2d').drawImage(sourceCanvas, bx, by, bw, bh, 0, 0, thumb.width, thumb.height);
  return thumb.toDataURL('image/jpeg', 0.85);
}

function attachThumbs(rawFeatures) {
  return rawFeatures.map((feature, i) => ({
    ...feature,
    hist: feature.hist instanceof Float32Array ? feature.hist : Float32Array.from(feature.hist),
    thumbUrl: makeThumb(boxes[i]),
    box: boxes[i],
  }));
}

function isManualBox(box) {
  return box.source === 'manual' || box.source === 'adjusted';
}

function ensureModel() {
  if (yoloSession) return Promise.resolve(yoloSession);
  if (modelUnavailable) return Promise.reject(new Error(modelError || 'The trained detector is unavailable.'));
  if (!modelLoadPromise) {
    onnxStatus.textContent = 'Loading the trained sock detector…';
    modelLoadPromise = (async () => {
      if (!workerFailed) {
        try {
          await workerCall({ type: 'load-model' });
          yoloSession = { worker: true };
          modelUnavailable = false;
          onnxStatus.textContent = 'Trained detector ready.';
          return yoloSession;
        } catch (err) {
          if (!workerFailed) throw err;
        }
      }
      const session = await loadYoloSession();
      yoloSession = session;
      modelUnavailable = false;
      onnxStatus.textContent = 'Trained detector ready.';
      return session;
    })().catch((err) => {
      modelLoadPromise = null;
      modelUnavailable = true;
      modelError = err.message || 'The trained detector could not load.';
      onnxStatus.textContent = `Trained detector unavailable: ${modelError}`;
      throw err;
    });
  }
  return modelLoadPromise;
}

function fallBackToColor(reason) {
  detectorMode = 'color';
  updateModeButtons();
  onnxStatus.textContent = `Using the colour detector because the trained detector failed: ${reason}`;
}

function setDetectorMode(mode) {
  detectorMode = mode;
  updateModeButtons();
  onnxBar.classList.toggle('hidden', false);

  if (mode === 'yolo') {
    if (modelUnavailable && !yoloSession) {
      modelUnavailable = false;
      modelError = '';
    }
    ensureModel()
      .then(() => {
        if (imageLoaded && detectorMode === 'yolo') runAutoDetect();
      })
      .catch((err) => {
        fallBackToColor(err.message);
        if (imageLoaded) runAutoDetect();
      });
    return;
  }

  if (imageLoaded) runAutoDetect();
}

modeColorBtn.addEventListener('click', () => setDetectorMode('color'));
modeYoloBtn.addEventListener('click', () => setDetectorMode('yolo'));

function loadImageFromSrc(src, label = 'photo') {
  const token = ++loadToken;
  detectGeneration += 1;
  showUploadError('');
  setStatus(`Loading ${label}...`, true);
  if (imageLoaded) {
    clearResults();
    drawCanvas();
  }

  const img = new Image();
  img.crossOrigin = 'anonymous';
  img.onload = () => {
    if (token !== loadToken) return;
    const maxDim = 1100;
    const scale = Math.min(1, maxDim / Math.max(img.width, img.height));
    const w = Math.max(1, Math.round(img.width * scale));
    const h = Math.max(1, Math.round(img.height * scale));

    sourceCanvas.width = w;
    sourceCanvas.height = h;
    sourceCtx.clearRect(0, 0, w, h);
    sourceCtx.drawImage(img, 0, 0, w, h);

    canvas.width = w;
    canvas.height = h;
    imageLoaded = true;
    photoId += 1;
    history = [];
    clearResults();

    workSection.classList.remove('hidden');
    resultsSection.classList.remove('hidden');
    drawCanvas();

    runAutoDetect({ resetManual: true });
  };
  img.onerror = () => {
    if (token !== loadToken) return;
    const message = 'Could not load that image. Please try another photo.';
    showUploadError(message);
    if (imageLoaded) setStatus(message, false);
  };
  img.src = src;
}

function handleFileInput(input) {
  const file = input.files?.[0];
  if (!file) return;
  const url = URL.createObjectURL(file);
  loadImageFromSrc(url, file.name);
  input.value = '';
}

async function detectOnMain(manuals) {
  if (detectorMode === 'yolo') {
    const session = await ensureModel();
    const found = await detectSocksYolo(sourceCanvas, {
      session: session && session.worker ? undefined : session,
      confThreshold: yoloConfidence(sensitivityInput.value),
      cacheKey: photoId,
    });
    return {
      boxes: withManualBoxes(found, manuals),
      bgLab: estimatePhotoBackground(),
    };
  }
  const result = detectSocks(sourceCanvas, {
    sensitivity: Number(sensitivityInput.value),
    minSizePercent: Number(minSizeInput.value),
  });
  return {
    boxes: withManualBoxes(result.boxes, manuals),
    bgLab: result.bgLab,
  };
}

async function runAutoDetect(options = {}) {
  if (!imageLoaded) return;
  const generation = ++detectGeneration;
  const resetManual = options.resetManual === true;
  const manuals = resetManual ? [] : boxes.filter(isManualBox);

  resultsPending = true;
  if (resetManual) {
    boxes = [];
    history = [];
    clearSelectionOnly();
    renderResults();
    drawCanvas();
    updateToolbarState();
  }

  if (detectorMode === 'yolo') {
    setStatus(yoloSession ? 'Running the trained sock detector…' : 'Loading the trained sock detector…', true);
    try {
      await ensureModel();
      if (generation !== detectGeneration) return;
      setStatus('Running the trained sock detector…', true);
    } catch (err) {
      if (generation !== detectGeneration) return;
      fallBackToColor(err.message);
    }
  }

  if (generation !== detectGeneration) return;

  if (detectorMode === 'color') {
    setStatus(
      modelUnavailable
        ? 'Trained detector unavailable. Scanning with the colour detector…'
        : 'Scanning photo for socks...',
      true
    );
  }

  try {
    let found;
    let nextBg;
    if (!workerFailed) {
      try {
        const payload = currentImagePayload();
        const result = await workerCall({
          type: 'detect',
          ...payload,
          mode: detectorMode,
          sensitivity: Number(sensitivityInput.value),
          minSizePercent: Number(minSizeInput.value),
          confThreshold: yoloConfidence(sensitivityInput.value),
        });
        found = result.boxes;
        nextBg = result.bgLab;
      } catch (err) {
        if (!workerFailed) throw err;
        const fallback = await detectOnMain(manuals);
        found = fallback.boxes;
        nextBg = fallback.bgLab;
        manuals.length = 0;
      }
    } else {
      const fallback = await detectOnMain(manuals);
      found = fallback.boxes;
      nextBg = fallback.bgLab;
      manuals.length = 0;
    }

    if (generation !== detectGeneration) return;
    boxes = withManualBoxes(found, manuals);
    sortBoxesReadingOrder(boxes);
    bgLab = nextBg;
    selectedIdx = -1;
    highlightSet.clear();
    resultsPending = false;

    if (boxes.length === 0) {
      setStatus(
        detectorMode === 'color' && modelUnavailable
          ? 'Colour detector found no socks. Drag boxes manually, or try another photo.'
          : detectorMode === 'yolo'
            ? 'The trained detector found 0 socks. Try raising Sensitivity or dragging boxes manually.'
            : 'No socks detected automatically. Try raising Sensitivity or drag boxes manually.'
      );
    } else {
      const prefix = detectorMode === 'color' && modelUnavailable ? 'Colour detector found' : 'Found';
      setStatus(
        `${prefix} ${boxes.length} sock${boxes.length === 1 ? '' : 's'}. Tap a box to select it, drag a box to move it, or drag on empty space to add a missed sock.`
      );
    }

    await runMatch();
  } catch (err) {
    if (generation !== detectGeneration) return;
    if (detectorMode === 'yolo') {
      fallBackToColor(err.message);
      runAutoDetect({ resetManual: false });
      return;
    }
    resultsPending = false;
    setStatus(`Detection failed: ${err.message}`);
  }
}

function clearSelectionOnly() {
  selectedIdx = -1;
  highlightSet.clear();
}

function estimatePhotoBackground() {
  if (!imageLoaded) return null;
  return estimateBackgroundLab(
    sourceCtx.getImageData(0, 0, sourceCanvas.width, sourceCanvas.height)
  );
}

async function runMatch() {
  if (!imageLoaded) return;
  const generation = detectGeneration;
  const strictness = Number(strictnessInput.value);
  if (!bgLab) bgLab = estimatePhotoBackground();

  try {
    if (!workerFailed) {
      try {
        const payload = currentImagePayload();
        const result = await workerCall({
          type: 'match',
          ...payload,
          boxes,
          bgLab,
          strictness,
        });
        if (generation !== detectGeneration) return;
        features = attachThumbs(result.features);
        lastMatch = result.match;
      } catch (err) {
        if (!workerFailed) throw err;
        features = boxes.map((b) => extractFeatures(sourceCanvas, b, bgLab));
        lastMatch = matchSocks(features, { strictness });
      }
    } else {
      features = boxes.map((b) => extractFeatures(sourceCanvas, b, bgLab));
      lastMatch = matchSocks(features, { strictness });
    }
  } catch (err) {
    if (generation !== detectGeneration) return;
    setStatus(`Matching failed: ${err.message}`);
    return;
  }

  pairTagByIndex = new Map();
  lastMatch.pairs.forEach((p, idx) => {
    const num = idx + 1;
    pairTagByIndex.set(p.i, num);
    pairTagByIndex.set(p.j, num);
  });

  renderResults();
  drawCanvas();
  updateToolbarState();
}

function updateToolbarState() {
  removeSelectedBtn.disabled = selectedIdx < 0 || selectedIdx >= boxes.length;
  undoBtn.disabled = history.length === 0;
  clearBtn.disabled = boxes.length === 0;
}

function displayMetrics() {
  const rect = canvas.getBoundingClientRect();
  const scale = canvas.width / Math.max(1, rect.width);
  return { rect, scale };
}

function drawRoundRect(x, y, w, h, r) {
  const rad = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + rad, y);
  ctx.arcTo(x + w, y, x + w, y + h, rad);
  ctx.arcTo(x + w, y + h, x, y + h, rad);
  ctx.arcTo(x, y + h, x, y, rad);
  ctx.arcTo(x, y, x + w, y, rad);
  ctx.closePath();
}

function drawCanvas() {
  if (!imageLoaded) return;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(sourceCanvas, 0, 0);

  const { scale } = displayMetrics();
  const lineBase = Math.max(3, Math.round(2.4 * scale));
  const fontSize = Math.max(13 * scale, Math.round(canvas.width / 46));
  const handle = Math.max(10, 8 * scale);

  boxes.forEach((b, i) => {
    const isSelected = i === selectedIdx;
    const isHighlighted = highlightSet.has(i);
    const pairNum = pairTagByIndex.get(i);
    const isOdd = !pairNum && lastMatch.unmatched.includes(i);

    let stroke = '#2d5a43';
    let badgeBg = '#2d5a43';
    if (isOdd) {
      stroke = '#c27803';
      badgeBg = '#b4690e';
    }
    if (isSelected) {
      stroke = '#1e2420';
      badgeBg = '#1e2420';
    }

    const hasHighlight = highlightSet.size > 0;
    ctx.save();
    if (hasHighlight && !isHighlighted) {
      ctx.globalAlpha = 0.35;
    }

    if (isSelected || isHighlighted) {
      ctx.fillStyle = isOdd ? 'rgba(194, 120, 3, 0.14)' : 'rgba(45, 90, 67, 0.16)';
      ctx.fillRect(b.x, b.y, b.w, b.h);
    }

    ctx.strokeStyle = stroke;
    ctx.lineWidth = isSelected || isHighlighted ? lineBase + 2 : lineBase;
    if (isSelected) ctx.setLineDash([8, 6]);
    drawRoundRect(b.x, b.y, b.w, b.h, 8);
    ctx.stroke();
    ctx.setLineDash([]);

    const label = pairNum ? `${i + 1} · P${pairNum}` : `${i + 1}`;
    ctx.font = `700 ${fontSize}px ${getComputedStyle(document.body).fontFamily}`;
    const textW = ctx.measureText(label).width;
    const padX = 8 * Math.max(1, scale * 0.55);
    const badgeH = fontSize + 10 * Math.max(1, scale * 0.45);
    const badgeW = textW + padX * 2;
    const badgeY = Math.max(2, b.y - badgeH - 3 < 0 ? b.y + 4 : b.y - badgeH - 3);
    const badgeX = Math.min(canvas.width - badgeW - 2, Math.max(2, b.x));

    ctx.fillStyle = badgeBg;
    drawRoundRect(badgeX, badgeY, badgeW, badgeH, 6);
    ctx.fill();

    ctx.fillStyle = '#ffffff';
    ctx.textBaseline = 'middle';
    ctx.fillText(label, badgeX + padX, badgeY + badgeH / 2 + 0.5);

    if (isSelected) {
      ctx.fillStyle = '#ffffff';
      ctx.strokeStyle = '#1e2420';
      ctx.lineWidth = Math.max(2, scale);
      [[b.x, b.y], [b.x + b.w, b.y], [b.x, b.y + b.h], [b.x + b.w, b.y + b.h]].forEach(([hx, hy]) => {
        ctx.beginPath();
        ctx.rect(hx - handle / 2, hy - handle / 2, handle, handle);
        ctx.fill();
        ctx.stroke();
      });
    }

    ctx.restore();
  });

  if (drag) {
    const x = Math.min(drag.x, drag.x + drag.w);
    const y = Math.min(drag.y, drag.y + drag.h);
    const w = Math.abs(drag.w);
    const h = Math.abs(drag.h);
    ctx.save();
    ctx.strokeStyle = '#2d5a43';
    ctx.fillStyle = 'rgba(45, 90, 67, 0.12)';
    ctx.lineWidth = lineBase + 1;
    ctx.setLineDash([6, 5]);
    drawRoundRect(x, y, w, h, 8);
    ctx.fill();
    ctx.stroke();
    ctx.restore();
  }
}

function cardButton(className, dataset, inner, active) {
  const btn = document.createElement('button');
  btn.type = 'button';
  btn.className = `${className}${active ? ' is-highlighted' : ''}`;
  Object.entries(dataset).forEach(([key, value]) => {
    btn.dataset[key] = value;
  });
  btn.innerHTML = inner;
  return btn;
}

function renderResults() {
  statTotal.textContent = String(boxes.length);
  statPairs.textContent = String(lastMatch.pairs.length);
  statOdd.textContent = String(lastMatch.unmatched.length);

  pairsContainer.replaceChildren();
  if (resultsPending && boxes.length === 0) {
    pairsContainer.innerHTML = '<p class="empty-msg">Looking for socks…</p>';
  } else if (boxes.length === 0) {
    pairsContainer.innerHTML = '<p class="empty-msg">Add or draw boxes around your socks above to see matches.</p>';
  } else if (lastMatch.pairs.length === 0) {
    pairsContainer.innerHTML = '<p class="empty-msg">No strong pairs found at the current strictness. Try lowering <strong>Match strictness</strong> or adjusting the boxes.</p>';
  } else {
    lastMatch.pairs.forEach((p, idx) => {
      const fi = features[p.i];
      const fj = features[p.j];
      const active = highlightSet.has(p.i) && highlightSet.has(p.j);
      const card = cardButton(
        'pair-card',
        { pair: `${p.i},${p.j}` },
        `
          <div class="pair-thumbs">
            <div class="thumb">
              <img src="${fi.thumbUrl}" alt="Sock ${p.i + 1}">
              <span class="thumb-badge">${p.i + 1}</span>
            </div>
            <span class="pair-plus">+</span>
            <div class="thumb">
              <img src="${fj.thumbUrl}" alt="Sock ${p.j + 1}">
              <span class="thumb-badge">${p.j + 1}</span>
            </div>
          </div>
          <div class="pair-info">
            <div class="pair-title">
              <span>Pair ${idx + 1}: Sock ${p.i + 1} &amp; Sock ${p.j + 1}</span>
              <span class="conf-badge conf-${p.confidence}">${p.confidence} · ${p.similarity}%</span>
            </div>
            <div class="bar"><div class="bar-fill" style="width:${p.similarity}%"></div></div>
            <div class="pair-metrics">Colour ${p.colourPct}% · Pattern ${p.patternPct}% · Shape ${p.shapePct}%</div>
          </div>
        `,
        active
      );
      card.addEventListener('click', () => {
        const [a, b] = card.dataset.pair.split(',').map(Number);
        const already = highlightSet.size === 2 && highlightSet.has(a) && highlightSet.has(b);
        highlightSet = already ? new Set() : new Set([a, b]);
        selectedIdx = -1;
        renderResults();
        drawCanvas();
        updateToolbarState();
        if (!already) {
          workSection.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
        }
      });
      pairsContainer.appendChild(card);
    });
  }

  oddContainer.replaceChildren();
  if (resultsPending && boxes.length === 0) {
    oddContainer.innerHTML = '<p class="empty-msg">Looking for socks…</p>';
  } else if (lastMatch.unmatched.length === 0) {
    oddContainer.innerHTML = boxes.length
      ? '<p class="empty-msg">All detected socks are paired!</p>'
      : '<p class="empty-msg">None yet.</p>';
  } else {
    const grid = document.createElement('div');
    grid.className = 'odd-grid';
    lastMatch.unmatched.forEach((i) => {
      const f = features[i];
      const active = highlightSet.size === 1 && highlightSet.has(i);
      const card = cardButton(
        'odd-card',
        { sock: String(i) },
        `
          <div class="thumb">
            <img src="${f.thumbUrl}" alt="Unmatched sock ${i + 1}">
            <span class="thumb-badge">${i + 1}</span>
          </div>
          <div class="odd-label">Sock ${i + 1}</div>
          <div class="odd-note">No match</div>
        `,
        active
      );
      card.addEventListener('click', () => {
        const idx = Number(card.dataset.sock);
        const already = highlightSet.size === 1 && highlightSet.has(idx);
        highlightSet = already ? new Set() : new Set([idx]);
        selectedIdx = already ? -1 : idx;
        renderResults();
        drawCanvas();
        updateToolbarState();
        if (!already) {
          workSection.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
        }
      });
      grid.appendChild(card);
    });
    oddContainer.appendChild(grid);
  }
}

function canvasPoint(e) {
  const r = canvas.getBoundingClientRect();
  return {
    x: (e.clientX - r.left) * (canvas.width / r.width),
    y: (e.clientY - r.top) * (canvas.height / r.height),
  };
}

function hitTestBox(p) {
  let hit = -1;
  let bestArea = Infinity;
  boxes.forEach((b, i) => {
    if (p.x >= b.x && p.x <= b.x + b.w && p.y >= b.y && p.y <= b.y + b.h) {
      const area = b.w * b.h;
      if (area < bestArea) {
        bestArea = area;
        hit = i;
      }
    }
  });
  return hit;
}

function hitHandle(p) {
  if (selectedIdx < 0 || selectedIdx >= boxes.length) return null;
  const b = boxes[selectedIdx];
  const { scale } = displayMetrics();
  const reach = Math.max(16, 12 * scale);
  const handles = {
    nw: [b.x, b.y],
    ne: [b.x + b.w, b.y],
    sw: [b.x, b.y + b.h],
    se: [b.x + b.w, b.y + b.h],
  };
  for (const [name, [hx, hy]] of Object.entries(handles)) {
    if (Math.hypot(p.x - hx, p.y - hy) <= reach) return name;
  }
  return null;
}

function clampBox(box) {
  box.w = Math.max(18, Math.min(box.w, canvas.width));
  box.h = Math.max(18, Math.min(box.h, canvas.height));
  box.x = Math.max(0, Math.min(box.x, canvas.width - box.w));
  box.y = Math.max(0, Math.min(box.y, canvas.height - box.h));
}

function applyResize(orig, handle, p) {
  let x1 = orig.x;
  let y1 = orig.y;
  let x2 = orig.x + orig.w;
  let y2 = orig.y + orig.h;
  if (handle.includes('w')) x1 = p.x;
  if (handle.includes('e')) x2 = p.x;
  if (handle.includes('n')) y1 = p.y;
  if (handle.includes('s')) y2 = p.y;
  const box = boxes[selectedIdx];
  box.x = Math.min(x1, x2);
  box.y = Math.min(y1, y2);
  box.w = Math.abs(x2 - x1);
  box.h = Math.abs(y2 - y1);
  clampBox(box);
}

function resetGesture() {
  gesture = null;
  drag = null;
}

canvas.addEventListener('pointerdown', (e) => {
  if (!imageLoaded) return;
  const p = canvasPoint(e);
  const handle = hitHandle(p);
  const hit = hitTestBox(p);
  if (handle) {
    gesture = { kind: 'resize', handle, start: p, orig: { ...boxes[selectedIdx] }, changed: false };
  } else if (hit >= 0) {
    gesture = { kind: 'move', idx: hit, start: p, orig: { ...boxes[hit] }, moved: false };
  } else {
    gesture = { kind: 'draw', start: p };
    drag = { x: p.x, y: p.y, w: 0, h: 0 };
  }
  canvas.setPointerCapture(e.pointerId);
});

canvas.addEventListener('pointermove', (e) => {
  if (!gesture) return;
  const p = canvasPoint(e);
  if (gesture.kind === 'draw') {
    drag.w = p.x - drag.x;
    drag.h = p.y - drag.y;
    drawCanvas();
  } else if (gesture.kind === 'move') {
    const dx = p.x - gesture.start.x;
    const dy = p.y - gesture.start.y;
    if (Math.hypot(dx, dy) >= TAP_DIST) gesture.moved = true;
    if (gesture.moved) {
      const box = boxes[gesture.idx];
      box.x = gesture.orig.x + dx;
      box.y = gesture.orig.y + dy;
      clampBox(box);
      drawCanvas();
    }
  } else if (gesture.kind === 'resize') {
    gesture.changed = true;
    applyResize(gesture.orig, gesture.handle, p);
    drawCanvas();
  }
});

function finishPointer(cancelled) {
  if (!gesture) return;
  const current = gesture;
  const currentDrag = drag;
  resetGesture();

  if (cancelled) {
    if (current.kind === 'move') boxes[current.idx] = { ...current.orig };
    if (current.kind === 'resize') boxes[selectedIdx] = { ...current.orig };
    drawCanvas();
    return;
  }

  if (current.kind === 'draw' && currentDrag) {
    const w = Math.abs(currentDrag.w);
    const h = Math.abs(currentDrag.h);
    const x = Math.min(currentDrag.x, currentDrag.x + currentDrag.w);
    const y = Math.min(currentDrag.y, currentDrag.y + currentDrag.h);
    const dist = Math.hypot(currentDrag.w, currentDrag.h);
    if (dist < TAP_DIST) {
      selectedIdx = -1;
      highlightSet.clear();
      setStatus('Selection cleared.');
      drawCanvas();
      updateToolbarState();
      renderResults();
      return;
    }
    if (w > 18 && h > 18) {
      detectGeneration += 1;
      resultsPending = false;
      pushHistory();
      const box = {
        x: Math.max(0, x),
        y: Math.max(0, y),
        w,
        h,
        source: 'manual',
      };
      clampBox(box);
      boxes.push(box);
      selectedIdx = boxes.length - 1;
      highlightSet = new Set([selectedIdx]);
      setStatus(`Added Sock ${boxes.length} manually.`);
      runMatch();
      return;
    }
    drawCanvas();
    return;
  }

  if (current.kind === 'move') {
    if (!current.moved) {
      selectedIdx = selectedIdx === current.idx ? -1 : current.idx;
      highlightSet = selectedIdx >= 0 ? new Set([selectedIdx]) : new Set();
      setStatus(
        selectedIdx >= 0
          ? `Sock ${selectedIdx + 1} selected. Drag to move or resize, or tap Remove selected.`
          : 'Selection cleared.'
      );
      drawCanvas();
      updateToolbarState();
      renderResults();
      return;
    }
    pushHistory();
    history[history.length - 1][current.idx] = { ...current.orig };
    boxes[current.idx].source = boxes[current.idx].source === 'manual' ? 'manual' : 'adjusted';
    detectGeneration += 1;
    resultsPending = false;
    selectedIdx = current.idx;
    highlightSet = new Set([current.idx]);
    setStatus(`Moved Sock ${current.idx + 1}.`);
    runMatch();
    return;
  }

  if (current.kind === 'resize') {
    if (!current.changed) {
      drawCanvas();
      return;
    }
    pushHistory();
    history[history.length - 1][selectedIdx] = { ...current.orig };
    boxes[selectedIdx].source = boxes[selectedIdx].source === 'manual' ? 'manual' : 'adjusted';
    detectGeneration += 1;
    resultsPending = false;
    setStatus(`Resized Sock ${selectedIdx + 1}.`);
    runMatch();
  }
}

canvas.addEventListener('pointerup', () => finishPointer(false));
canvas.addEventListener('pointercancel', () => finishPointer(true));

canvas.addEventListener('keydown', (e) => {
  if (!imageLoaded) return;
  if ((e.key === 'Delete' || e.key === 'Backspace') && selectedIdx >= 0) {
    e.preventDefault();
    removeSelectedBtn.click();
  }
});

themeLightBtn.addEventListener('click', () => applyTheme('light'));
themeDarkBtn.addEventListener('click', () => applyTheme('dark'));
applyTheme(currentTheme());

cameraBtn.addEventListener('click', () => cameraInput.click());
galleryBtn.addEventListener('click', () => galleryInput.click());
cameraInput.addEventListener('change', () => handleFileInput(cameraInput));
galleryInput.addEventListener('change', () => handleFileInput(galleryInput));
sampleBtn.addEventListener('click', () => loadImageFromSrc('./assets/sample-socks.jpg', 'sample sock photo'));

removeSelectedBtn.addEventListener('click', () => {
  if (selectedIdx < 0 || selectedIdx >= boxes.length) return;
  detectGeneration += 1;
  resultsPending = false;
  pushHistory();
  const removedNum = selectedIdx + 1;
  boxes.splice(selectedIdx, 1);
  selectedIdx = -1;
  highlightSet.clear();
  setStatus(`Removed Sock ${removedNum}.`);
  runMatch();
});

undoBtn.addEventListener('click', () => {
  if (!history.length) return;
  detectGeneration += 1;
  resultsPending = false;
  boxes = history.pop();
  selectedIdx = -1;
  highlightSet.clear();
  setStatus('Restored the previous boxes.');
  runMatch();
});

clearBtn.addEventListener('click', () => {
  if (!boxes.length) return;
  detectGeneration += 1;
  resultsPending = false;
  pushHistory();
  boxes = [];
  selectedIdx = -1;
  highlightSet.clear();
  setStatus('All boxes cleared. Undo restores them, or drag boxes manually.');
  runMatch();
});

redetectBtn.addEventListener('click', () => {
  const manuals = boxes.filter(isManualBox);
  if (manuals.length && !window.confirm('Re-detect will replace hand-drawn or adjusted boxes. Continue?')) {
    return;
  }
  runAutoDetect({ resetManual: true });
});

let detectTimer = null;
function scheduleDetect() {
  clearTimeout(detectTimer);
  detectTimer = setTimeout(() => runAutoDetect(), 140);
}

sensitivityInput.addEventListener('input', () => {
  sensitivityVal.textContent = sensitivityInput.value;
  scheduleDetect();
});

minSizeInput.addEventListener('input', () => {
  minSizeVal.textContent = `${minSizeInput.value}%`;
  if (detectorMode === 'color') scheduleDetect();
});

strictnessInput.addEventListener('input', () => {
  strictnessVal.textContent = strictnessInput.value;
  if (imageLoaded && boxes.length) runMatch();
});

window.addEventListener('resize', () => {
  if (imageLoaded) drawCanvas();
});

updateModeButtons();
ensureModel().catch((err) => {
  fallBackToColor(err.message);
});
