# RetinaGate — Static Deployment Guide (`DEPLOY.md`)

> **Deployment Policy Notice:** Per project security rules, no Cloudflare account login or remote `wrangler` deployment has been executed from this repository. This document specifies the verified local static build configuration for **Cloudflare Pages (Free Static Plan)** — zero server compute, zero external API calls, zero user-image uploads.

---

## 1. Build & Asset Budget Verification

- **Source directory:** `web/` (React 19 + TypeScript + Vite `8.4.0` + `onnxruntime-web 1.31.1`)
- **Output directory:** `web/dist/`
- **Largest individual static assets (measured cleanly within Cloudflare Pages' `25 MiB` / `26,214,400`-byte per-file ceiling):**
  - `web/dist/models/retinagate_exp_b_fold3_fp32.onnx`: **`16,609,116` bytes (`15.840 MiB <= 25 MiB`)**
  - `web/dist/assets/ort-wasm-simd-threaded-*.wasm`: **`14,848,852` bytes (`14.161 MiB <= 25 MiB`)**
  - `web/dist/ort/ort-wasm-simd-threaded.wasm`: **`14,848,852` bytes (`14.161 MiB <= 25 MiB`)**

## 2. Exact Static Build Commands (Run Locally or in Pages Build)

Stage the verified M7 ONNX model, ORT WebAssembly runtime, Fold-3 development gallery images, and `evidence_bundle.json` into `web/public/` before building `web/dist/` (the built Evidence page also includes the static Section 5 M8 Held-Out Test Results summary without external network calls or changes to `evidence_bundle.json`):

```bash
uv run python scripts/export_onnx_final.py
uv run python scripts/run_m7_explainability.py
uv run python scripts/prepare_web_assets.py
npm --prefix web ci
npm --prefix web run build
```

Optional local preview & full headless Playwright verification (`Google Chrome` + offline SW + browser parity audit):

```bash
npm --prefix web run preview
npm --prefix web run verify
```

## 3. Cloudflare Pages Project Settings

- **Framework preset:** Vite (`None` / custom static)
- **Root directory:** `web` (after staging `web/public/` assets) or repository root with custom build script above
- **Build command:** `npm --prefix web run build`
- **Build output directory:** `web/dist`
- **Environment variables required:** None

## 4. Security Headers & Offline Cache (`web/public/_headers` & `web/public/sw.js`)

Vite automatically copies `web/public/_headers` into `web/dist/_headers`, which Cloudflare Pages enforces on every static response:

```text
/*
  Content-Security-Policy: default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; worker-src 'self' blob:; connect-src 'self'; img-src 'self' blob: data:; style-src 'self' 'unsafe-inline'; object-src 'none'; base-uri 'self'; form-action 'none';
  X-Content-Type-Options: nosniff
  X-Frame-Options: DENY
  Referrer-Policy: no-referrer
  Permissions-Policy: camera=(), microphone=(), geolocation=()
```

- `connect-src 'self'` restricts page-initiated `fetch`/XHR/WebSocket connections to the same origin in compliant browsers (verified alongside offline Playwright network-audit checks; browser extensions and user network proxies operate outside page CSP).
- `web/public/sw.js` caches only same-origin application shell, JSON evidence, gallery PNGs, ORT WASM, and the ONNX binary; user-selected retinal images remain strictly in transient memory inside the browser tab and worker (`localStorage = 0`, `sessionStorage = 0`, `indexedDB = 0` verified in `results/m7_browser_e2e_report.json`).
