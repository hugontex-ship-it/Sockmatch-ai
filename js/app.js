import { detectSocks, estimateBackgroundLab, extractFeatures, matchSocks } from './cv.js?v=7';
import { detectSocksYolo, loadYoloSession } from './yolo-onnx.js?v=7';

const el = (id) => document.getElementById(id);

const cameraInput = el('cameraInput');
const galleryInput = el('galleryInput');
const sampleBtn = el('sampleBtn');
const workSection = el('workSection');
const resultsSection = el('resultsSection');
const canvas = el('canvas');
const ctx = canvas.getContext('2d', { willReadFrequently: true });
const statusBar = el('statusBar');
const statusText = el('statusText');
const modeColorBtn = el('modeColorBtn');
const modeYoloBtn = el('modeYoloBtn');
const onnxBar = el('onnxBar');
const onnxStatus = el('onnxStatus');
const removeSelectedBtn = el('removeSelectedBtn');
const undoBtn = el('undoBtn');
const clearBtn = el('clearBtn');
const redetectBtn = el('redetectBtn');
const matchBtn = el('matchBtn');

const sensitivityInput = el('sensitivity');
const minSizeInput = el('minSize');
const strictnessInput = el('strictness');
const sensitivityVal = el('sensitivityVal');
const minSizeVal = el('minSizeVal');
const strictnessVal = el('strictnessVal');

const statTotal = el('statTotal');
const statPairs = el('statPairs');
const statOdd = el('statOdd');
const pairsContainer = el('pairsContainer');
const oddContainer = el('oddContainer');

// Offscreen clean copy of the resized photo so pixel reads are never polluted by drawn boxes
const sourceCanvas = document.createElement('canvas');
const sourceCtx = sourceCanvas.getContext('2d', { willReadFrequently: true });

// Default sensitivity is 55. The trained detector uses 0.25 there.
// 0.25 was chosen after the detector test photos: about 0.40 missed two socks on the user's desk photo.
const DEFAULT_YOLO_CONFIDENCE = 0.25;

let imageLoaded = false;
let boxes = [];
let bgLab = null;
let features = [];
let lastMatch = { pairs: [], unmatched: [] };
let pairTagByIndex = new Map(); // sockIndex -> pair number (1-based)
let selectedIdx = -1;
let highlightSet = new Set();
let drag = null;
let pointerDownPos = null;
let pointerHitIdx = -1;
let detectorMode = 'yolo'; // 'color' | 'yolo'
let yoloSession = null;
let modelLoadPromise = null;
let modelUnavailable = false;
let modelError = '';
let detectGeneration = 0;
let loadToken = 0;
let resultsPending = false;

function setStatus(message, busy = false) {
  statusText.textContent = message;
  statusBar.classList.toggle('is-busy', busy);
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

function updateModeButtons() {
  modeColorBtn.classList.toggle('is-active', detectorMode === 'color');
  modeYoloBtn.classList.toggle('is-active', detectorMode === 'yolo');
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

function ensureModel() {
  if (yoloSession) return Promise.resolve(yoloSession);
  if (modelUnavailable) return Promise.reject(new Error(modelError || 'The trained detector is unavailable.'));
  if (!modelLoadPromise) {
    onnxStatus.textContent = 'Loading the trained sock detector…';
    modelLoadPromise = loadYoloSession()
      .then((session) => {
        yoloSession = session;
        modelUnavailable = false;
        onnxStatus.textContent = 'Trained detector ready.';
        return session;
      })
      .catch((err) => {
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
    // An explicit switch retries a previous load failure.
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
    clearResults();

    workSection.classList.remove('hidden');
    resultsSection.classList.remove('hidden');
    drawCanvas();

    runAutoDetect({ resetManual: true });
  };
  img.onerror = () => {
    if (token !== loadToken) return;
    setStatus('Could not load that image. Please try another photo.', false);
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

async function runAutoDetect(options = {}) {
  if (!imageLoaded) return;
  const generation = ++detectGeneration;
  const resetManual = options.resetManual === true;
  const manuals = resetManual ? [] : boxes.filter((box) => box.source === 'manual');

  resultsPending = true;
  if (resetManual) {
    boxes = [];
    clearSelectionOnly();
    renderResults();
    drawCanvas();
    updateToolbarState();
  }

  if (detectorMode === 'yolo') {
    setStatus(yoloSession ? 'Running the trained sock detector…' : 'Loading the trained sock detector…', true);
    try {
      const session = await ensureModel();
      if (generation !== detectGeneration) return;
      setStatus('Running the trained sock detector…', true);
      const confThreshold = yoloConfidence(sensitivityInput.value);
      const found = await detectSocksYolo(sourceCanvas, { session, confThreshold });
      if (generation !== detectGeneration) return;
      boxes = withManualBoxes(found, manuals);
      // Matching needs the photo background so each sock is read against the
      // surface, not against colours guessed from inside its own box.
      bgLab = estimatePhotoBackground();
      selectedIdx = -1;
      highlightSet.clear();
      resultsPending = false;
      setStatus(
        boxes.length
          ? `Found ${boxes.length} sock${boxes.length === 1 ? '' : 's'}. Tap a box to remove it or drag to add a missed one.`
          : 'The trained detector found 0 socks. Try raising Sensitivity or dragging boxes manually.'
      );
      runMatch();
      return;
    } catch (err) {
      if (generation !== detectGeneration) return;
      fallBackToColor(err.message);
    }
  }

  if (generation !== detectGeneration) return;

  const sensitivity = Number(sensitivityInput.value);
  const minSizePercent = Number(minSizeInput.value);

  setStatus(
    modelUnavailable
      ? 'Trained detector unavailable. Scanning with the colour detector…'
      : 'Scanning photo for socks...',
    true
  );
  // Defer one frame so the busy status renders cleanly on mobile
  requestAnimationFrame(() => {
    if (generation !== detectGeneration) return;
    const result = detectSocks(sourceCanvas, { sensitivity, minSizePercent });
    boxes = withManualBoxes(result.boxes, manuals);
    bgLab = result.bgLab;
    selectedIdx = -1;
    highlightSet.clear();
    resultsPending = false;

    if (boxes.length === 0) {
      setStatus(
        modelUnavailable
          ? 'Colour detector found no socks. Drag boxes manually, or try another photo.'
          : 'No socks detected automatically. Try raising Sensitivity or drag boxes manually.'
      );
    } else {
      setStatus(
        modelUnavailable
          ? `Colour detector found ${boxes.length} sock${boxes.length === 1 ? '' : 's'}. Tap a box to remove it or drag to add a missed one.`
          : `Found ${boxes.length} sock${boxes.length === 1 ? '' : 's'}. Tap a box to remove it or drag to add a missed one.`
      );
    }

    runMatch();
  });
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

function runMatch() {
  if (!imageLoaded) return;
  const strictness = Number(strictnessInput.value);
  if (!bgLab) bgLab = estimatePhotoBackground();

  features = boxes.map((b) => extractFeatures(sourceCanvas, b, bgLab));
  lastMatch = matchSocks(features, { strictness });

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
  undoBtn.disabled = boxes.length === 0;
  clearBtn.disabled = boxes.length === 0;
  matchBtn.disabled = boxes.length < 2;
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

  const lineBase = Math.max(3, Math.round(canvas.width / 260));
  const fontSize = Math.max(15, Math.round(canvas.width / 46));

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

    // Dim non-highlighted boxes slightly when user clicks a result card
    const hasHighlight = highlightSet.size > 0;
    ctx.save();
    if (hasHighlight && !isHighlighted) {
      ctx.globalAlpha = 0.35;
    }

    // Subtle fill highlight for selected or active result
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

    // Badge label: e.g. "1 · P1" or "7"
    const label = pairNum ? `${i + 1} · P${pairNum}` : `${i + 1}`;
    ctx.font = `700 ${fontSize}px ${getComputedStyle(document.body).fontFamily}`;
    const textW = ctx.measureText(label).width;
    const padX = 8;
    const badgeH = fontSize + 10;
    const badgeW = textW + padX * 2;
    const badgeY = Math.max(2, b.y - badgeH - 3 < 0 ? b.y + 4 : b.y - badgeH - 3);
    const badgeX = Math.min(canvas.width - badgeW - 2, Math.max(2, b.x));

    ctx.fillStyle = badgeBg;
    drawRoundRect(badgeX, badgeY, badgeW, badgeH, 6);
    ctx.fill();

    ctx.fillStyle = '#ffffff';
    ctx.textBaseline = 'middle';
    ctx.fillText(label, badgeX + padX, badgeY + badgeH / 2 + 0.5);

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

function renderResults() {
  statTotal.textContent = String(boxes.length);
  statPairs.textContent = String(lastMatch.pairs.length);
  statOdd.textContent = String(lastMatch.unmatched.length);

  // Pairs
  if (resultsPending && boxes.length === 0) {
    pairsContainer.innerHTML = '<p class="empty-msg">Looking for socks…</p>';
  } else if (boxes.length === 0) {
    pairsContainer.innerHTML = '<p class="empty-msg">Add or draw boxes around your socks above to see matches.</p>';
  } else if (lastMatch.pairs.length === 0) {
    pairsContainer.innerHTML = '<p class="empty-msg">No strong pairs found at the current strictness. Try lowering <strong>Match strictness</strong> or adjusting the boxes.</p>';
  } else {
    pairsContainer.innerHTML = lastMatch.pairs
      .map((p, idx) => {
        const fi = features[p.i];
        const fj = features[p.j];
        const active = highlightSet.has(p.i) && highlightSet.has(p.j);
        return `
          <div class="pair-card${active ? ' is-highlighted' : ''}" data-pair="${p.i},${p.j}">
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
          </div>
        `;
      })
      .join('');

    pairsContainer.querySelectorAll('.pair-card').forEach((card) => {
      card.addEventListener('click', () => {
        const [a, b] = card.dataset.pair.split(',').map(Number);
        const already = highlightSet.size === 2 && highlightSet.has(a) && highlightSet.has(b);
        highlightSet = already ? new Set() : new Set([a, b]);
        selectedIdx = -1;
        renderResults();
        drawCanvas();
        if (!already) {
          workSection.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
        }
      });
    });
  }

  // Unmatched socks
  if (resultsPending && boxes.length === 0) {
    oddContainer.innerHTML = '<p class="empty-msg">Looking for socks…</p>';
  } else if (lastMatch.unmatched.length === 0) {
    oddContainer.innerHTML = boxes.length
      ? '<p class="empty-msg">All detected socks are paired!</p>'
      : '<p class="empty-msg">None yet.</p>';
  } else {
    oddContainer.innerHTML = `
      <div class="odd-grid">
        ${lastMatch.unmatched
          .map((i) => {
            const f = features[i];
            const active = highlightSet.size === 1 && highlightSet.has(i);
            return `
              <div class="odd-card${active ? ' is-highlighted' : ''}" data-sock="${i}">
                <div class="thumb">
                  <img src="${f.thumbUrl}" alt="Unmatched sock ${i + 1}">
                  <span class="thumb-badge">${i + 1}</span>
                </div>
                <div class="odd-label">Sock ${i + 1}</div>
                <div class="odd-note">No match</div>
              </div>
            `;
          })
          .join('')}
      </div>
    `;

    oddContainer.querySelectorAll('.odd-card').forEach((card) => {
      card.addEventListener('click', () => {
        const idx = Number(card.dataset.sock);
        const already = highlightSet.size === 1 && highlightSet.has(idx);
        highlightSet = already ? new Set() : new Set([idx]);
        selectedIdx = idx;
        renderResults();
        drawCanvas();
        updateToolbarState();
        if (!already) {
          workSection.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
        }
      });
    });
  }
}

// Pointer helpers for canvas editing (touch + mouse)
function canvasPoint(e) {
  const r = canvas.getBoundingClientRect();
  return {
    x: (e.clientX - r.left) * (canvas.width / r.width),
    y: (e.clientY - r.top) * (canvas.height / r.height),
  };
}

function hitTestBox(p) {
  // Check smallest/topmost box first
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

canvas.addEventListener('pointerdown', (e) => {
  if (!imageLoaded) return;
  const p = canvasPoint(e);
  pointerDownPos = p;
  pointerHitIdx = hitTestBox(p);
  drag = { x: p.x, y: p.y, w: 0, h: 0 };
  canvas.setPointerCapture(e.pointerId);
});

canvas.addEventListener('pointermove', (e) => {
  if (!drag) return;
  const p = canvasPoint(e);
  drag.w = p.x - drag.x;
  drag.h = p.y - drag.y;
  drawCanvas();
});

canvas.addEventListener('pointerup', () => {
  if (!drag || !pointerDownPos) return;
  const w = Math.abs(drag.w);
  const h = Math.abs(drag.h);
  const x = Math.min(drag.x, drag.x + drag.w);
  const y = Math.min(drag.y, drag.y + drag.h);
  const dist = Math.hypot(drag.w, drag.h);
  drag = null;

  if (dist < 12) {
    // Treat short tap as select / deselect box
    if (pointerHitIdx >= 0) {
      selectedIdx = selectedIdx === pointerHitIdx ? -1 : pointerHitIdx;
      highlightSet = selectedIdx >= 0 ? new Set([selectedIdx]) : new Set();
      setStatus(
        selectedIdx >= 0
          ? `Sock ${selectedIdx + 1} selected. Tap "Remove selected" to delete it.`
          : 'Selection cleared.'
      );
    } else {
      selectedIdx = -1;
      highlightSet.clear();
    }
    drawCanvas();
    updateToolbarState();
    renderResults();
  } else if (w > 18 && h > 18) {
    // Dragged rectangle adds a new manual sock box
    detectGeneration += 1;
    resultsPending = false;
    boxes.push({
      x: Math.max(0, x),
      y: Math.max(0, y),
      w: Math.min(canvas.width - Math.max(0, x), w),
      h: Math.min(canvas.height - Math.max(0, y), h),
      source: 'manual',
    });
    selectedIdx = -1;
    highlightSet.clear();
    setStatus(`Added Sock ${boxes.length} manually.`);
    runMatch();
  } else {
    drawCanvas();
  }

  pointerDownPos = null;
  pointerHitIdx = -1;
});

// Controls wiring
cameraInput.addEventListener('change', () => handleFileInput(cameraInput));
galleryInput.addEventListener('change', () => handleFileInput(galleryInput));
sampleBtn.addEventListener('click', () => loadImageFromSrc('./assets/sample-socks.jpg', 'sample sock photo'));

removeSelectedBtn.addEventListener('click', () => {
  if (selectedIdx < 0 || selectedIdx >= boxes.length) return;
  detectGeneration += 1;
  resultsPending = false;
  const removedNum = selectedIdx + 1;
  boxes.splice(selectedIdx, 1);
  selectedIdx = -1;
  highlightSet.clear();
  setStatus(`Removed Sock ${removedNum}.`);
  runMatch();
});

undoBtn.addEventListener('click', () => {
  if (!boxes.length) return;
  detectGeneration += 1;
  resultsPending = false;
  boxes.pop();
  selectedIdx = -1;
  highlightSet.clear();
  setStatus('Removed the last box.');
  runMatch();
});

clearBtn.addEventListener('click', () => {
  detectGeneration += 1;
  resultsPending = false;
  boxes = [];
  selectedIdx = -1;
  highlightSet.clear();
  setStatus('All boxes cleared. Tap "Re-detect" or drag boxes manually.');
  runMatch();
});

redetectBtn.addEventListener('click', () => runAutoDetect({ resetManual: true }));
matchBtn.addEventListener('click', () => {
  highlightSet.clear();
  runMatch();
  resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
});

// Live sliders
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
  scheduleDetect();
});

strictnessInput.addEventListener('input', () => {
  strictnessVal.textContent = strictnessInput.value;
  if (imageLoaded && boxes.length) runMatch();
});

// Start loading the trained detector as soon as the page opens.
ensureModel().catch((err) => {
  fallBackToColor(err.message);
});
