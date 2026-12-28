const APP_CACHE = 'sockmatch-app-v10';
const MODEL_CACHE = 'sockmatch-model-v1';

const APP_ASSETS = [
  './',
  './index.html',
  './styles.css',
  './js/app.js',
  './js/cv.js',
  './js/yolo-onnx.js',
  './js/worker.js',
  './manifest.webmanifest',
  './assets/sample-socks.jpg',
  './fonts/plus-jakarta-sans-latin.woff2',
  './fonts/plus-jakarta-sans-latin-ext.woff2',
  './fonts/OFL.txt',
  './icons/icon-192.png',
  './icons/icon-512.png',
  './icons/icon-512-maskable.png',
  './icons/apple-touch-icon.png'
];

const MODEL_ASSETS = [
  './models/sock-yolo.onnx',
  './vendor/onnxruntime/ort.wasm.min.js',
  './vendor/onnxruntime/ort-wasm-simd-threaded.mjs',
  './vendor/onnxruntime/ort-wasm-simd-threaded.wasm'
];

function isModelRequest(url) {
  return MODEL_ASSETS.some((asset) => url.pathname.endsWith(asset.replace('./', '/')));
}

self.addEventListener('install', (event) => {
  event.waitUntil(
    Promise.all([
      caches.open(APP_CACHE).then((cache) => cache.addAll(APP_ASSETS)),
      caches.open(MODEL_CACHE).then((cache) => cache.addAll(MODEL_ASSETS))
    ]).then(() => self.skipWaiting())
  );
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches.keys()
      .then((keys) => Promise.all(
        keys
          .filter((key) => key !== APP_CACHE && key !== MODEL_CACHE)
          .map((key) => caches.delete(key))
      ))
      .then(() => self.clients.claim())
  );
});

self.addEventListener('fetch', (event) => {
  if (event.request.method !== 'GET') return;
  const url = new URL(event.request.url);
  if (url.origin !== self.location.origin) return;

  event.respondWith((async () => {
    const cacheName = isModelRequest(url) ? MODEL_CACHE : APP_CACHE;
    const cache = await caches.open(cacheName);
    const cached = await cache.match(event.request, { ignoreSearch: true });
    if (cached) return cached;

    try {
      const response = await fetch(event.request);
      if (response && response.ok) {
        cache.put(event.request, response.clone());
      }
      return response;
    } catch (err) {
      const fallback = await caches.match(event.request, { ignoreSearch: true });
      if (fallback) return fallback;
      if (event.request.mode === 'navigate') {
        const page = await caches.match('./index.html');
        if (page) return page;
      }
      throw err;
    }
  })());
});
