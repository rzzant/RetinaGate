/* Same-origin static asset cache only; never stores user-uploaded images or tensors. */
const CACHE_NAME = 'retinagate-static-v1';
const ALLOWED_PREFIXES = [
  '/',
  '/index.html',
  '/assets/',
  '/models/',
  '/ort/',
  '/data/',
  '/gallery/',
];

self.addEventListener('install', (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) =>
      cache.addAll([
        '/',
        '/index.html',
        '/data/evidence_bundle.json',
        '/models/retinagate_exp_b_fold3_fp32.onnx',
        '/ort/ort-wasm-simd-threaded.mjs',
        '/ort/ort-wasm-simd-threaded.wasm',
      ]).catch(() => undefined),
    ),
  );
  self.skipWaiting();
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches.keys().then((keys) =>
      Promise.all(
        keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k)),
      ),
    ),
  );
  self.clients.claim();
});

self.addEventListener('fetch', (event) => {
  const req = event.request;
  if (req.method !== 'GET') return;
  const url = new URL(req.url);
  if (url.origin !== self.location.origin) return;
  const isStaticAsset = ALLOWED_PREFIXES.some((prefix) =>
    prefix === '/' ? url.pathname === '/' : url.pathname.startsWith(prefix),
  );
  if (!isStaticAsset) return;

  event.respondWith(
    caches.open(CACHE_NAME).then(async (cache) => {
      try {
        const netResp = await fetch(req);
        if (netResp.ok) {
          cache.put(req, netResp.clone());
        }
        return netResp;
      } catch {
        const cached = await cache.match(req);
        if (cached) return cached;
        if (req.mode === 'navigate') {
          const fallback = await cache.match('/index.html');
          if (fallback) return fallback;
        }
        return Response.error();
      }
    }),
  );
});
