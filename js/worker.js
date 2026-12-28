import {
  detectSocks,
  estimateBackgroundLab,
  extractFeatures,
  matchSocks,
  sortBoxesReadingOrder,
} from './cv.js';
import { detectSocksYolo, loadYoloSession, runYoloInference } from './yolo-onnx.js';

let session = null;
let cachedPhotoId = null;
let cachedImage = null;
let cachedYoloRaw = null;
let cachedFeatures = null;
let cachedFeatureKey = '';
let cachedBgLab = null;

function imageFromMessage(msg) {
  if (msg.photoId && msg.photoId === cachedPhotoId && cachedImage) return cachedImage;
  const data = new Uint8ClampedArray(msg.buffer);
  cachedImage = new ImageData(data, msg.width, msg.height);
  cachedPhotoId = msg.photoId;
  cachedYoloRaw = null;
  cachedFeatures = null;
  cachedFeatureKey = '';
  cachedBgLab = estimateBackgroundLab(cachedImage);
  return cachedImage;
}

function boxesKey(boxes) {
  return boxes.map((b) => `${Math.round(b.x)},${Math.round(b.y)},${Math.round(b.w)},${Math.round(b.h)}`).join('|');
}

function featuresFor(image, boxes, bgLab) {
  const key = `${cachedPhotoId}|${boxesKey(boxes)}`;
  if (cachedFeatures && cachedFeatureKey === key) return cachedFeatures;
  cachedFeatures = boxes.map((box) => extractFeatures(image, box, bgLab, { skipThumb: true }));
  cachedFeatureKey = key;
  return cachedFeatures;
}

self.onmessage = async (event) => {
  const msg = event.data || {};
  try {
    if (msg.type === 'load-model') {
      session = await loadYoloSession();
      self.postMessage({ id: msg.id, ok: true, type: 'load-model' });
      return;
    }

    if (msg.type === 'detect') {
      const image = imageFromMessage(msg);
      let boxes = [];
      let bgLab = cachedBgLab;
      let usedMode = msg.mode;

      if (msg.mode === 'yolo') {
        if (!session) session = await loadYoloSession();
        cachedYoloRaw = await runYoloInference(image, {
          session,
          cacheKey: msg.photoId,
        });
        boxes = await detectSocksYolo(image, {
          session,
          raw: cachedYoloRaw,
          confThreshold: msg.confThreshold,
        });
      } else {
        const result = detectSocks(image, {
          sensitivity: msg.sensitivity,
          minSizePercent: msg.minSizePercent,
        });
        boxes = result.boxes;
        bgLab = result.bgLab;
        cachedBgLab = bgLab;
        usedMode = 'color';
      }

      sortBoxesReadingOrder(boxes);
      self.postMessage({
        id: msg.id,
        ok: true,
        type: 'detect',
        mode: usedMode,
        boxes,
        bgLab,
      });
      return;
    }

    if (msg.type === 'match') {
      const image = imageFromMessage(msg);
      const bgLab = msg.bgLab || cachedBgLab || estimateBackgroundLab(image);
      const features = featuresFor(image, msg.boxes, bgLab);
      const match = matchSocks(features, { strictness: msg.strictness });
      self.postMessage({
        id: msg.id,
        ok: true,
        type: 'match',
        features: features.map((feature) => ({
          lab: feature.lab,
          hist: Array.from(feature.hist),
          lStd: feature.lStd,
          edgeEnergy: feature.edgeEnergy,
          aspectRatio: feature.aspectRatio,
          area: feature.area,
        })),
        match,
        bgLab,
      });
      return;
    }

    throw new Error(`Unknown worker request: ${msg.type}`);
  } catch (err) {
    self.postMessage({
      id: msg.id,
      ok: false,
      type: msg.type,
      error: err && err.message ? err.message : String(err),
    });
  }
};
