/**
 * SockMatch CV Engine (pure browser JS, zero external dependencies).
 * Uses standard computer vision techniques:
 *  - CIE 1976 L*a*b* perceptual colour space (D65)
 *  - Robust border-median background estimation with shadow suppression
 *  - Morphological opening & closing
 *  - Two-pass connected-component labeling (Union-Find)
 *  - Foreground-masked colour histogram, Sobel edge texture & shape descriptors
 *  - Threshold-gated best-first pairing
 */

export function rgbToLab(r, g, b) {
  let sr = r / 255;
  let sg = g / 255;
  let sb = b / 255;

  sr = sr > 0.04045 ? Math.pow((sr + 0.055) / 1.055, 2.4) : sr / 12.92;
  sg = sg > 0.04045 ? Math.pow((sg + 0.055) / 1.055, 2.4) : sg / 12.92;
  sb = sb > 0.04045 ? Math.pow((sb + 0.055) / 1.055, 2.4) : sb / 12.92;

  const x = (sr * 0.4124564 + sg * 0.3575761 + sb * 0.1804375) / 0.95047;
  const y = sr * 0.2126729 + sg * 0.7151522 + sb * 0.0721750;
  const z = (sr * 0.0193339 + sg * 0.1191920 + sb * 0.9503041) / 1.08883;

  const f = (t) => (t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116);
  const fx = f(x);
  const fy = f(y);
  const fz = f(z);

  return [116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)];
}

export function rgbToHsl(r, g, b) {
  const rn = r / 255;
  const gn = g / 255;
  const bn = b / 255;
  const max = Math.max(rn, gn, bn);
  const min = Math.min(rn, gn, bn);
  const l = (max + min) / 2;
  let h = 0;
  let s = 0;
  if (max !== min) {
    const d = max - min;
    s = l > 0.5 ? d / (2 - max - min) : d / (max + min);
    switch (max) {
      case rn: h = (gn - bn) / d + (gn < bn ? 6 : 0); break;
      case gn: h = (bn - rn) / d + 2; break;
      case bn: h = (rn - gn) / d + 4; break;
    }
    h /= 6;
  }
  return [h, s, l];
}

function median(arr) {
  if (!arr.length) return 0;
  const s = Float32Array.from(arr).sort();
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

/**
 * Estimate dominant background surface colour in CIELAB using smooth-pixel mode clustering.
 * Works both on clean studio photos and on real photos where cluttered objects
 * (keyboard, floor, bag) sit near the image borders.
 */
export function estimateBackgroundLab(imageData) {
  const { width: w, height: h, data } = imageData;
  const step = Math.max(1, Math.floor(Math.min(w, h) / 96));
  const bins = new Map();
  const binSize = 8;

  for (let y = step; y < h - step; y += step) {
    for (let x = step; x < w - step; x += step) {
      const i = (y * w + x) * 4;
      const r = data[i];
      const g = data[i + 1];
      const b = data[i + 2];

      // Measure local smoothness against right and bottom neighbor
      const ir = (y * w + (x + step)) * 4;
      const ib = ((y + step) * w + x) * 4;
      const grad =
        Math.abs(r - data[ir]) + Math.abs(g - data[ir + 1]) + Math.abs(b - data[ir + 2]) +
        Math.abs(r - data[ib]) + Math.abs(g - data[ib + 1]) + Math.abs(b - data[ib + 2]);

      // Skip high-texture areas (patterns, keyboard keys, floor edges)
      if (grad > 38) continue;

      const [L, a, lb] = rgbToLab(r, g, b);
      // Prefer pixels closer to the border/table surface and very smooth areas
      const borderBonus = (y < h * 0.2 || y > h * 0.8 || x < w * 0.2 || x > w * 0.8) ? 1.25 : 1.0;
      const weight = borderBonus * (grad < 14 ? 1.4 : 1.0);

      const key = `${Math.round(L / binSize)},${Math.round(a / binSize)},${Math.round(lb / binSize)}`;
      let bin = bins.get(key);
      if (!bin) {
        bin = { w: 0, sL: 0, sa: 0, sb: 0 };
        bins.set(key, bin);
      }
      bin.w += weight;
      bin.sL += L * weight;
      bin.sa += a * weight;
      bin.sb += lb * weight;
    }
  }

  let best = null;
  for (const bin of bins.values()) {
    if (!best || bin.w > best.w) best = bin;
  }

  if (best && best.w > 0) {
    return [best.sL / best.w, best.sa / best.w, best.sb / best.w];
  }

  // Fallback: border median if image is extremely textured
  const ls = [];
  const as = [];
  const bs = [];
  const band = Math.max(3, Math.floor(Math.min(w, h) * 0.04));
  for (let y = 0; y < h; y += step) {
    for (let x = 0; x < w; x += step) {
      if (y < band || y >= h - band || x < band || x >= w - band) {
        const i = (y * w + x) * 4;
        const [L, a, lb] = rgbToLab(data[i], data[i + 1], data[i + 2]);
        ls.push(L);
        as.push(a);
        bs.push(lb);
      }
    }
  }
  return [median(ls), median(as), median(bs)];
}

/**
 * Perceptual distance from background with mild cast-shadow suppression:
 * darkening with nearly unchanged chromaticity (a*, b*) is weighted lower.
 */
function backgroundDistance(lab, bgLab) {
  const dL = lab[0] - bgLab[0];
  const da = lab[1] - bgLab[1];
  const db = lab[2] - bgLab[2];
  const chromaDist = Math.hypot(da, db);
  // Suppress neutral cast shadows (darker than bg, very low colour shift,
  // but still clearly lighter than true black/charcoal socks)
  let lWeight = 1.0;
  if (dL < 0 && chromaDist < 6 && lab[0] > bgLab[0] * 0.42) {
    lWeight = 0.38;
  } else if (dL < 0 && chromaDist < 8) {
    lWeight = 0.62;
  }
  return Math.hypot(dL * lWeight, da * 1.15, db * 1.15);
}

/** Colour distance used when reading a sock. Grey socks stay distinct from the surface. */
function sockColourDistance(lab, bgLab) {
  const dL = lab[0] - bgLab[0];
  const da = lab[1] - bgLab[1];
  const db = lab[2] - bgLab[2];
  return Math.hypot(dL, da * 1.15, db * 1.15);
}

export function toImageData(source) {
  if (source && source.data && source.width && source.height && typeof source.getContext !== 'function') {
    return source;
  }
  const ctx = source.getContext('2d', { willReadFrequently: true });
  return ctx.getImageData(0, 0, source.width, source.height);
}

function resizeImageData(src, dw, dh) {
  const out = new ImageData(dw, dh);
  const sw = src.width;
  const sh = src.height;
  for (let y = 0; y < dh; y++) {
    const sy = Math.min(sh - 1, Math.floor((y * sh) / dh));
    for (let x = 0; x < dw; x++) {
      const sx = Math.min(sw - 1, Math.floor((x * sw) / dw));
      const si = (sy * sw + sx) * 4;
      const di = (y * dw + x) * 4;
      out.data[di] = src.data[si];
      out.data[di + 1] = src.data[si + 1];
      out.data[di + 2] = src.data[si + 2];
      out.data[di + 3] = src.data[si + 3];
    }
  }
  return out;
}

function cropImageData(src, bx, by, bw, bh) {
  const out = new ImageData(bw, bh);
  for (let y = 0; y < bh; y++) {
    const sy = Math.min(src.height - 1, by + y);
    for (let x = 0; x < bw; x++) {
      const sx = Math.min(src.width - 1, bx + x);
      const si = (sy * src.width + sx) * 4;
      const di = (y * bw + x) * 4;
      out.data[di] = src.data[si];
      out.data[di + 1] = src.data[si + 1];
      out.data[di + 2] = src.data[si + 2];
      out.data[di + 3] = src.data[si + 3];
    }
  }
  return out;
}

/** Number boxes in reading order: top-to-bottom rows, then left-to-right. */
export function sortBoxesReadingOrder(boxes) {
  if (boxes.length < 2) return boxes;
  const items = boxes.map((box, index) => ({
    box,
    index,
    cx: box.x + box.w / 2,
    cy: box.y + box.h / 2,
  }));
  items.sort((a, b) => a.cy - b.cy || a.cx - b.cx);
  const heights = items.map((item) => item.box.h).sort((a, b) => a - b);
  const medianH = heights[Math.floor(heights.length / 2)] || 1;
  const rowTol = Math.max(18, medianH * 0.45);
  const rows = [];
  for (const item of items) {
    const row = rows.find((candidate) => Math.abs(candidate.cy - item.cy) <= rowTol);
    if (row) {
      row.items.push(item);
      row.cy = row.items.reduce((sum, entry) => sum + entry.cy, 0) / row.items.length;
    } else {
      rows.push({ cy: item.cy, items: [item] });
    }
  }
  rows.sort((a, b) => a.cy - b.cy);
  const ordered = [];
  for (const row of rows) {
    row.items.sort((a, b) => a.cx - b.cx);
    for (const item of row.items) ordered.push(item.box);
  }
  boxes.splice(0, boxes.length, ...ordered);
  return boxes;
}

/** Binary morphological dilate (square structuring element). */
function dilate(mask, w, h, radius) {
  const out = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    const y0 = Math.max(0, y - radius);
    const y1 = Math.min(h - 1, y + radius);
    for (let x = 0; x < w; x++) {
      const x0 = Math.max(0, x - radius);
      const x1 = Math.min(w - 1, x + radius);
      let hit = 0;
      for (let yy = y0; yy <= y1 && !hit; yy++) {
        const row = yy * w;
        for (let xx = x0; xx <= x1; xx++) {
          if (mask[row + xx]) {
            hit = 1;
            break;
          }
        }
      }
      out[y * w + x] = hit;
    }
  }
  return out;
}

/** Binary morphological erode (square structuring element). */
function erode(mask, w, h, radius) {
  const out = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    const y0 = Math.max(0, y - radius);
    const y1 = Math.min(h - 1, y + radius);
    for (let x = 0; x < w; x++) {
      const x0 = Math.max(0, x - radius);
      const x1 = Math.min(w - 1, x + radius);
      let keep = 1;
      for (let yy = y0; yy <= y1 && keep; yy++) {
        const row = yy * w;
        for (let xx = x0; xx <= x1; xx++) {
          if (!mask[row + xx]) {
            keep = 0;
            break;
          }
        }
      }
      out[y * w + x] = keep;
    }
  }
  return out;
}

/** Disjoint-Set (Union-Find) for two-pass connected component labeling. */
function connectedComponents(mask, w, h) {
  const labels = new Int32Array(w * h);
  const parent = [0];

  function find(x) {
    let r = x;
    while (parent[r] !== r) r = parent[r];
    let c = x;
    while (parent[c] !== r) {
      const next = parent[c];
      parent[c] = r;
      c = next;
    }
    return r;
  }

  function union(a, b) {
    const ra = find(a);
    const rb = find(b);
    if (ra !== rb) parent[rb] = ra;
  }

  let nextLabel = 1;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const idx = y * w + x;
      if (!mask[idx]) continue;

      const left = x > 0 ? labels[idx - 1] : 0;
      const up = y > 0 ? labels[idx - w] : 0;
      const upLeft = x > 0 && y > 0 ? labels[idx - w - 1] : 0;
      const upRight = x < w - 1 && y > 0 ? labels[idx - w + 1] : 0;

      const neighbors = [left, up, upLeft, upRight].filter((n) => n > 0);
      if (!neighbors.length) {
        labels[idx] = nextLabel;
        parent.push(nextLabel);
        nextLabel++;
      } else {
        const minL = Math.min(...neighbors);
        labels[idx] = minL;
        for (const n of neighbors) {
          if (n !== minL) union(minL, n);
        }
      }
    }
  }

  const comps = new Map();
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const l = labels[y * w + x];
      if (!l) continue;
      const root = find(l);
      let c = comps.get(root);
      if (!c) {
        c = { minX: x, minY: y, maxX: x, maxY: y, area: 0 };
        comps.set(root, c);
      }
      if (x < c.minX) c.minX = x;
      if (x > c.maxX) c.maxX = x;
      if (y < c.minY) c.minY = y;
      if (y > c.maxY) c.maxY = y;
      c.area++;
    }
  }

  return Array.from(comps.values());
}

/** Merge boxes that heavily overlap or sit inside another box (fixes split stripes). */
function mergeNestedBoxes(boxes) {
  let merged = boxes.map((b) => ({ ...b }));
  let changed = true;

  while (changed) {
    changed = false;
    for (let i = 0; i < merged.length; i++) {
      for (let j = i + 1; j < merged.length; j++) {
        const a = merged[i];
        const b = merged[j];

        const ix0 = Math.max(a.x, b.x);
        const iy0 = Math.max(a.y, b.y);
        const ix1 = Math.min(a.x + a.w, b.x + b.w);
        const iy1 = Math.min(a.y + a.h, b.y + b.h);
        const iw = Math.max(0, ix1 - ix0);
        const ih = Math.max(0, iy1 - iy0);
        const inter = iw * ih;

        const minArea = Math.min(a.w * a.h, b.w * b.h);
        if (minArea > 0 && inter / minArea > 0.72) {
          const x = Math.min(a.x, b.x);
          const y = Math.min(a.y, b.y);
          const x2 = Math.max(a.x + a.w, b.x + b.w);
          const y2 = Math.max(a.y + a.h, b.y + b.h);
          merged[i] = { x, y, w: x2 - x, h: y2 - y, source: 'auto' };
          merged.splice(j, 1);
          changed = true;
          break;
        }
      }
      if (changed) break;
    }
  }
  return merged;
}

/**
 * Automatically detect individual sock candidates on a plain/contrasting surface.
 * @param {HTMLCanvasElement} sourceCanvas
 * @param {{ sensitivity?: number, minSizePercent?: number }} options
 *   sensitivity: 0..100 (higher = detects lower-contrast socks)
 *   minSizePercent: 0.5..8 (minimum sock area as % of total image)
 * @returns {{ boxes: Array<{x:number,y:number,w:number,h:number,source:string}>, bgLab: number[] }}
 */
export function detectSocks(sourceCanvas, options = {}) {
  const sensitivity = options.sensitivity ?? 55;
  const minSizePercent = options.minSizePercent ?? 1.2;
  const source = toImageData(sourceCanvas);

  const maxSide = 420;
  const scale = Math.min(1, maxSide / Math.max(source.width, source.height));
  const w = Math.max(1, Math.round(source.width * scale));
  const h = Math.max(1, Math.round(source.height * scale));

  const imgData = scale === 1 ? source : resizeImageData(source, w, h);
  const { data } = imgData;
  const bgLab = estimateBackgroundLab(imgData);

  // Map sensitivity 0..100 -> ΔE threshold 28..7 (default 55 -> ~16.5)
  const threshold = 28 - (sensitivity / 100) * 21;

  const rawMask = new Uint8Array(w * h);
  for (let i = 0; i < w * h; i++) {
    const p = i * 4;
    const lab = rgbToLab(data[p], data[p + 1], data[p + 2]);
    if (backgroundDistance(lab, bgLab) > threshold) {
      rawMask[i] = 1;
    }
  }

  // Opening removes stray speckles; closing bridges light stripes/dots inside socks
  let mask = erode(rawMask, w, h, 1);
  mask = dilate(mask, w, h, 1);
  mask = dilate(mask, w, h, 2);
  mask = erode(mask, w, h, 2);

  const totalArea = w * h;
  const minArea = (minSizePercent / 100) * totalArea;
  const maxArea = totalArea * 0.42;
  const invScale = 1 / scale;
  const pad = 4;

  const comps = connectedComponents(mask, w, h);
  let boxes = [];

  for (const c of comps) {
    const bw = c.maxX - c.minX + 1;
    const bh = c.maxY - c.minY + 1;
    const bboxArea = bw * bh;

    if (c.area < minArea || bboxArea > maxArea) continue;
    // Ignore very thin edge artifacts
    if (Math.min(bw, bh) < 10) continue;

    const x = Math.max(0, Math.round(c.minX * invScale) - pad);
    const y = Math.max(0, Math.round(c.minY * invScale) - pad);
    const x2 = Math.min(source.width, Math.round((c.maxX + 1) * invScale) + pad);
    const y2 = Math.min(source.height, Math.round((c.maxY + 1) * invScale) + pad);

    boxes.push({
      x,
      y,
      w: x2 - x,
      h: y2 - y,
      source: 'auto',
    });
  }

  boxes = mergeNestedBoxes(boxes);
  sortBoxesReadingOrder(boxes);

  return { boxes, bgLab };
}

/**
 * Extract rich foreground-masked visual fingerprint & thumbnail for a single sock box.
 */
export function extractFeatures(canvas, box, bgLab, options = {}) {
  const source = toImageData(canvas);
  const bx = Math.max(0, Math.floor(box.x));
  const by = Math.max(0, Math.floor(box.y));
  const bw = Math.max(1, Math.min(source.width - bx, Math.floor(box.w)));
  const bh = Math.max(1, Math.min(source.height - by, Math.floor(box.h)));

  const imgData = cropImageData(source, bx, by, bw, bh);
  const { data } = imgData;

  // Fallback bg if user drew boxes manually without running detectSocks
  const refBg = bgLab || estimateBackgroundLab(imgData);

  // Downsample stride for speed on large images
  const stride = Math.max(1, Math.floor(Math.max(bw, bh) / 80));
  const sw = Math.max(1, Math.ceil(bw / stride));
  const sh = Math.max(1, Math.ceil(bh / stride));

  const lum = new Float32Array(sw * sh);
  const isFg = new Uint8Array(sw * sh);

  // 12 hue bins (for saturated colours) + 4 neutral lightness bins (black, dark grey, light grey, white)
  const hist = new Float32Array(16);
  let sumL = 0;
  let sumA = 0;
  let sumB = 0;
  let sumL2 = 0;
  let fgCount = 0;

  // Keep a second pass accumulator if foreground threshold is too strict
  const allL = [];
  const allA = [];
  const allB = [];
  const allHist = new Float32Array(16);

  for (let gy = 0; gy < sh; gy++) {
    const py = Math.min(bh - 1, gy * stride);
    for (let gx = 0; gx < sw; gx++) {
      const px = Math.min(bw - 1, gx * stride);
      const p = (py * bw + px) * 4;
      const r = data[p];
      const g = data[p + 1];
      const b = data[p + 2];

      const lab = rgbToLab(r, g, b);
      const [h, s, l] = rgbToHsl(r, g, b);
      const idx = gy * sw + gx;
      lum[idx] = lab[0];

      const bin = s > 0.16 && l > 0.08 && l < 0.94
        ? Math.min(11, Math.floor(h * 12))
        : 12 + Math.min(3, Math.floor(l * 4));

      allHist[bin] += 1;
      allL.push(lab[0]);
      allA.push(lab[1]);
      allB.push(lab[2]);

      if (sockColourDistance(lab, refBg) > 12) {
        isFg[idx] = 1;
        fgCount++;
        sumL += lab[0];
        sumA += lab[1];
        sumB += lab[2];
        sumL2 += lab[0] * lab[0];
        hist[bin] += 1;
      }
    }
  }

  // Fallback to all pixels if box barely differs from border background
  const useFg = fgCount >= sw * sh * 0.08;
  const finalHist = useFg ? hist : allHist;
  const count = useFg ? fgCount : Math.max(1, allL.length);

  let histSum = 0;
  for (let i = 0; i < 16; i++) histSum += finalHist[i];
  if (histSum > 0) {
    for (let i = 0; i < 16; i++) finalHist[i] /= histSum;
  }

  const meanL = useFg ? sumL / count : allL.reduce((a, c) => a + c, 0) / count;
  const meanA = useFg ? sumA / count : allA.reduce((a, c) => a + c, 0) / count;
  const meanB = useFg ? sumB / count : allB.reduce((a, c) => a + c, 0) / count;

  let lVar = 0;
  if (useFg) {
    lVar = Math.max(0, sumL2 / count - meanL * meanL);
  } else {
    for (const v of allL) lVar += (v - meanL) ** 2;
    lVar /= count;
  }
  const lStd = Math.sqrt(lVar);

  // Sobel edge density on foreground pixels to detect stripes / polka dots / knits
  let edgeSum = 0;
  let edgeCount = 0;
  for (let gy = 1; gy < sh - 1; gy++) {
    for (let gx = 1; gx < sw - 1; gx++) {
      const idx = gy * sw + gx;
      if (useFg && !isFg[idx]) continue;
      const gxVal =
        -lum[idx - sw - 1] + lum[idx - sw + 1]
        - 2 * lum[idx - 1] + 2 * lum[idx + 1]
        - lum[idx + sw - 1] + lum[idx + sw + 1];
      const gyVal =
        -lum[idx - sw - 1] - 2 * lum[idx - sw] - lum[idx - sw + 1]
        + lum[idx + sw - 1] + 2 * lum[idx + sw] + lum[idx + sw + 1];
      edgeSum += Math.hypot(gxVal, gyVal);
      edgeCount++;
    }
  }
  const edgeEnergy = edgeCount ? edgeSum / edgeCount : 0;

  let thumbUrl = '';
  if (!options.skipThumb && typeof document !== 'undefined' && canvas && typeof canvas.getContext === 'function') {
    const thumbMax = 132;
    const tScale = Math.min(1, thumbMax / Math.max(bw, bh));
    const thumb = document.createElement('canvas');
    thumb.width = Math.max(1, Math.round(bw * tScale));
    thumb.height = Math.max(1, Math.round(bh * tScale));
    thumb.getContext('2d').drawImage(canvas, bx, by, bw, bh, 0, 0, thumb.width, thumb.height);
    thumbUrl = thumb.toDataURL('image/jpeg', 0.85);
  }

  return {
    lab: [meanL, meanA, meanB],
    hist: finalHist,
    lStd,
    edgeEnergy,
    aspectRatio: Math.max(bw, bh) / Math.max(1, Math.min(bw, bh)),
    area: Math.sqrt(bw * bh),
    thumbUrl,
    box,
  };
}

function bhattacharyyaDistance(h1, h2) {
  let bc = 0;
  for (let i = 0; i < h1.length; i++) {
    bc += Math.sqrt(Math.max(0, h1[i] * h2[i]));
  }
  return Math.sqrt(Math.max(0, 1 - Math.min(1, bc)));
}

/**
 * Compare two sock feature fingerprints and return detailed distance + sub-scores.
 */
export function compareSocks(a, b) {
  // Colour histogram distance (0..1)
  const histDist = bhattacharyyaDistance(a.hist, b.hist);

  // Mean CIELAB perceptual colour distance normalized (0..1)
  const dL = a.lab[0] - b.lab[0];
  const da = a.lab[1] - b.lab[1];
  const db = a.lab[2] - b.lab[2];
  const labDist = Math.min(1, Math.hypot(dL, da, db) / 65);

  // Pattern / texture distance (stripes & dots have much higher edge energy & L std)
  const edgeDiff = Math.min(1, Math.abs(a.edgeEnergy - b.edgeEnergy) / 110);
  const stdDiff = Math.min(1, Math.abs(a.lStd - b.lStd) / 28);
  const patternDist = edgeDiff * 0.65 + stdDiff * 0.35;

  // Shape & size distance (distinguishes ankle socks from crew socks)
  const ratioDiff = Math.min(1, Math.abs(Math.log(a.aspectRatio / b.aspectRatio)) / 0.85);
  const sizeDiff = Math.min(1, Math.abs(Math.log(a.area / b.area)) / 0.75);
  const shapeDist = ratioDiff * 0.55 + sizeDiff * 0.45;

  const colourDist = histDist * 0.6 + labDist * 0.4;
  const totalDist = colourDist * 0.64 + patternDist * 0.22 + shapeDist * 0.14;

  return {
    distance: totalDist,
    similarity: Math.max(0, Math.min(100, Math.round((1 - totalDist) * 100))),
    colourPct: Math.max(0, Math.min(100, Math.round((1 - colourDist) * 100))),
    patternPct: Math.max(0, Math.min(100, Math.round((1 - patternDist) * 100))),
    shapePct: Math.max(0, Math.min(100, Math.round((1 - shapeDist) * 100))),
  };
}

/**
 * Match detected socks into pairs and separate unmatched socks.
 * @param {Array} features
 * @param {{ strictness?: number }} options  strictness: 0..100 (higher = stricter pairing)
 */
export function matchSocks(features, options = {}) {
  const strictness = options.strictness ?? 55;
  // Map strictness 0..100 -> max allowed distance 0.52..0.16 (default 55 -> ~0.32)
  const maxDistance = 0.52 - (strictness / 100) * 0.36;

  const candidates = [];
  for (let i = 0; i < features.length; i++) {
    for (let j = i + 1; j < features.length; j++) {
      const cmp = compareSocks(features[i], features[j]);
      candidates.push({ i, j, ...cmp });
    }
  }
  candidates.sort((a, b) => a.distance - b.distance);

  const used = new Set();
  const pairs = [];
  for (const c of candidates) {
    if (c.distance <= maxDistance && !used.has(c.i) && !used.has(c.j)) {
      used.add(c.i);
      used.add(c.j);
      let confidence = 'Low';
      if (c.similarity >= 82) confidence = 'High';
      else if (c.similarity >= 70) confidence = 'Medium';
      pairs.push({ ...c, confidence });
    }
  }

  const unmatched = [];
  for (let i = 0; i < features.length; i++) {
    if (!used.has(i)) unmatched.push(i);
  }

  return { pairs, unmatched, maxDistance };
}
