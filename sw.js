const CACHE = 'sockmatch-v7';
const ASSETS = [
  './',
  './index.html',
  './styles.css',
  './js/app.js',
  './js/cv.js',
  './js/yolo-onnx.js',
  './vendor/onnxruntime/ort.wasm.min.js',
  './vendor/onnxruntime/ort-wasm-simd-threaded.mjs',
  './manifest.webmanifest',
  './assets/sample-socks.jpg'
];

self.addEventListener('install', (event) => {
  event.waitUntil(
    caches.open(CACHE)
      .then((cache) => cache.addAll(ASSETS))
      .then(() => self.skipWaiting())
  );
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches.keys()
      .then((keys) => Promise.all(keys.filter((k) => k !== CACHE).map((k) => caches.delete(k))))
      .then(() => self.clients.claim())
  );
});

self.addEventListener('fetch', (event) => {
  if (event.request.method !== 'GET') return;
  event.respondWith(
    fetch(event.request)
      .then((res) => {
        if (res && res.ok) {
          const copy = res.clone();
          caches.open(CACHE).then((cache) => cache.put(event.request, copy));
        }
        return res;
      })
      .catch(() => caches.match(event.request))
  );
});
