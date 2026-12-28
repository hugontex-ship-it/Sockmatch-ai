/**
 * Standard ONNX Runtime Web detector for YOLOv8 / YOLO11 single-class (sock) models.
 * Loads the self-hosted ONNX Runtime WebAssembly build from vendor/onnxruntime/.
 *
 * Expected model format:
 *   - Input tensor:  [1, 3, 640, 640] float32 RGB normalized 0..1 (letterboxed with gray 114)
 *   - Output tensor: [1, 4 + numClasses, numAnchors] (standard Ultralytics YOLOv8 / YOLO11 ONNX export)
 *                    or [1, numAnchors, 4 + numClasses] (transposed variant supported automatically)
 */

import { sortBoxesReadingOrder, toImageData } from './cv.js';

const ORT_SCRIPT = new URL('../vendor/onnxruntime/ort.wasm.min.js', import.meta.url).href;
const ORT_WASM_DIR = new URL('../vendor/onnxruntime/', import.meta.url).href;
const DEFAULT_MODEL_URL = new URL('../models/sock-yolo.onnx', import.meta.url).href;
const INPUT_SIZE = 640;

let ortPromise = null;
let cachedSession = null;
let cachedSource = null;
let cachedRaw = null;

function createWorkCanvas(width, height) {
  if (typeof OffscreenCanvas !== 'undefined') {
    return new OffscreenCanvas(width, height);
  }
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  return canvas;
}

async function loadOrt() {
  const scope = globalThis;
  if (scope.ort) return scope.ort;
  if (ortPromise) return ortPromise;
  ortPromise = (async () => {
    const response = await fetch(ORT_SCRIPT);
    if (!response.ok) throw new Error('Could not load the self-hosted ONNX Runtime.');
    const code = await response.text();
    const blob = new Blob([`${code}\nexport default ort;\n`], { type: 'text/javascript' });
    const module = await import(URL.createObjectURL(blob));
    const ort = module.default;
    if (!ort) throw new Error('ONNX Runtime Web failed to initialize.');
    ort.env.wasm.wasmPaths = ORT_WASM_DIR;
    ort.env.wasm.numThreads = 1;
    scope.ort = ort;
    return ort;
  })().catch((err) => {
    ortPromise = null;
    throw err;
  });
  return ortPromise;
}

/**
 * Load (and cache) an ONNX Runtime session from a URL string or a File/ArrayBuffer.
 */
export async function loadYoloSession(source = DEFAULT_MODEL_URL) {
  if (cachedSession && cachedSource === source) return cachedSession;
  const ort = await loadOrt();

  let modelInput = source;
  if (typeof File !== 'undefined' && source instanceof File) {
    modelInput = await source.arrayBuffer();
  }

  const session = await ort.InferenceSession.create(modelInput, {
    executionProviders: ['wasm'],
    graphOptimizationLevel: 'all',
  });

  cachedSession = session;
  cachedSource = source;
  cachedRaw = null;
  return session;
}

function sourceAsCanvas(source) {
  if (source && typeof source.getContext === 'function') return source;
  const imageData = toImageData(source);
  const canvas = createWorkCanvas(imageData.width, imageData.height);
  canvas.getContext('2d').putImageData(imageData, 0, 0);
  return canvas;
}

/** Standard letterbox resize keeping aspect ratio with gray (114) padding. */
function preprocessLetterbox(source, size = INPUT_SIZE) {
  const canvas = sourceAsCanvas(source);
  const srcW = canvas.width;
  const srcH = canvas.height;
  const scale = Math.min(size / srcW, size / srcH);
  const newW = Math.round(srcW * scale);
  const newH = Math.round(srcH * scale);
  const padX = Math.floor((size - newW) / 2);
  const padY = Math.floor((size - newH) / 2);

  const off = createWorkCanvas(size, size);
  const ctx = off.getContext('2d');
  ctx.fillStyle = 'rgb(114,114,114)';
  ctx.fillRect(0, 0, size, size);
  ctx.drawImage(canvas, 0, 0, srcW, srcH, padX, padY, newW, newH);

  const { data } = ctx.getImageData(0, 0, size, size);
  const area = size * size;
  const tensor = new Float32Array(3 * area);

  for (let i = 0; i < area; i++) {
    const p = i * 4;
    tensor[i] = data[p] / 255;
    tensor[area + i] = data[p + 1] / 255;
    tensor[2 * area + i] = data[p + 2] / 255;
  }

  return { tensor, scale, padX, padY, srcW, srcH };
}

function iou(a, b) {
  const x1 = Math.max(a.x, b.x);
  const y1 = Math.max(a.y, b.y);
  const x2 = Math.min(a.x + a.w, b.x + b.w);
  const y2 = Math.min(a.y + a.h, b.y + b.h);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  if (inter <= 0) return 0;
  return inter / (a.w * a.h + b.w * b.h - inter);
}

/** Standard Non-Maximum Suppression (NMS). */
function nms(boxes, iouThreshold = 0.45) {
  const sorted = [...boxes].sort((a, b) => b.score - a.score);
  const kept = [];
  for (const box of sorted) {
    if (kept.every((k) => iou(k, box) <= iouThreshold)) {
      kept.push(box);
    }
  }
  return kept;
}

function decodeYoloOutput(raw, confThreshold, iouThreshold) {
  const { data, dims, prep } = raw;
  const dim1 = dims[1];
  const dim2 = dims[2];
  const channelFirst = dim1 < dim2;
  const numChannels = channelFirst ? dim1 : dim2;
  const numAnchors = channelFirst ? dim2 : dim1;
  const numClasses = numChannels - 4;

  const candidates = [];
  for (let i = 0; i < numAnchors; i++) {
    const get = (c) => (channelFirst ? data[c * numAnchors + i] : data[i * numChannels + c]);
    let bestScore = 0;
    for (let c = 0; c < numClasses; c++) {
      const s = get(4 + c);
      if (s > bestScore) bestScore = s;
    }
    if (bestScore < confThreshold) continue;

    const cx = get(0);
    const cy = get(1);
    const bw = get(2);
    const bh = get(3);

    const x1 = Math.max(0, (cx - bw / 2 - prep.padX) / prep.scale);
    const y1 = Math.max(0, (cy - bh / 2 - prep.padY) / prep.scale);
    const x2 = Math.min(prep.srcW, (cx + bw / 2 - prep.padX) / prep.scale);
    const y2 = Math.min(prep.srcH, (cy + bh / 2 - prep.padY) / prep.scale);

    const w = x2 - x1;
    const h = y2 - y1;
    if (w < 12 || h < 12) continue;

    candidates.push({
      x: Math.round(x1),
      y: Math.round(y1),
      w: Math.round(w),
      h: Math.round(h),
      score: bestScore,
      source: 'yolo',
    });
  }

  const finalBoxes = nms(candidates, iouThreshold);
  sortBoxesReadingOrder(finalBoxes);
  return finalBoxes;
}

export async function runYoloInference(source, options = {}) {
  const ort = await loadOrt();
  const session = options.session || (await loadYoloSession(options.modelSource || DEFAULT_MODEL_URL));
  const cacheKey = options.cacheKey || null;
  if (cacheKey && cachedRaw && cachedRaw.cacheKey === cacheKey) {
    return cachedRaw;
  }

  const prep = preprocessLetterbox(source, INPUT_SIZE);
  const inputName = session.inputNames[0];
  const outputName = session.outputNames[0];

  const inputTensor = new ort.Tensor('float32', prep.tensor, [1, 3, INPUT_SIZE, INPUT_SIZE]);
  const outputs = await session.run({ [inputName]: inputTensor });
  const out = outputs[outputName];
  const raw = {
    cacheKey,
    data: out.data,
    dims: Array.from(out.dims),
    prep: {
      scale: prep.scale,
      padX: prep.padX,
      padY: prep.padY,
      srcW: prep.srcW,
      srcH: prep.srcH,
    },
  };
  cachedRaw = raw;
  return raw;
}

/**
 * Run YOLOv8/YOLO11 ONNX inference on a canvas or ImageData and return SockMatch bounding boxes.
 * Reuses the last raw model output when only the confidence threshold changes.
 */
export async function detectSocksYolo(canvas, options = {}) {
  // 0.25 was chosen after the detector test photos. At the previous default of about 0.40,
  // two socks on the user's desk photo were missed.
  const confThreshold = options.confThreshold ?? 0.25;
  const iouThreshold = options.iouThreshold ?? 0.45;
  const raw = options.raw || (await runYoloInference(canvas, options));
  return decodeYoloOutput(raw, confThreshold, iouThreshold);
}
