import { spawn } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import process from 'node:process';
import { createRequire } from 'node:module';

const repoRoot = path.resolve(import.meta.dirname, '..');
const webDir = path.join(repoRoot, 'web');
const require = createRequire(path.join(webDir, 'package.json'));
const { chromium } = require('playwright-core');

const chromePath = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const baseUrl = 'http://127.0.0.1:4174/';
const reportOutPath = path.join(repoRoot, 'results', 'm7_browser_e2e_report.json');

function runCmd(cmd, args, cwd) {
  return new Promise((resolve, reject) => {
    const child = spawn(cmd, args, { cwd, stdio: 'inherit' });
    child.on('exit', (code) => {
      if (code === 0) resolve();
      else reject(new Error(`${cmd} ${args.join(' ')} exited with code ${code}`));
    });
  });
}

async function waitForServer(url, timeoutMs = 20000) {
  const start = Date.now();
  while (Date.now() - start < timeoutMs) {
    try {
      const resp = await fetch(url);
      if (resp.ok) return;
    } catch {
      // retry until server listens
    }
    await new Promise((r) => setTimeout(r, 250));
  }
  throw new Error(`Timed out waiting for ${url}`);
}

async function main() {
  if (!fs.existsSync(chromePath)) {
    throw new Error(`Google Chrome not found at ${chromePath}`);
  }

  await runCmd('npm', ['test'], webDir);
  await runCmd('npm', ['run', 'build'], webDir);

  const server = spawn('npm', ['run', 'preview'], {
    cwd: webDir,
    stdio: ['ignore', 'pipe', 'pipe'],
  });

  let browser;
  try {
    await waitForServer(baseUrl);
    browser = await chromium.launch({
      executablePath: chromePath,
      headless: true,
      args: ['--no-sandbox'],
    });
    const browserVersion = browser.version();

    // ------------------------------------------------------------------
    // 1. E2E Four-Page Navigation, Accessibility, Upload Inference, Privacy & Offline Reload
    // ------------------------------------------------------------------
    const context = await browser.newContext({ viewport: { width: 1280, height: 900 } });
    const page = await context.newPage();

    const requests = [];
    const failedRequests = [];
    const httpErrors = [];
    const consoleErrors = [];
    const pageErrors = [];

    page.on('request', (req) => {
      requests.push({ url: req.url(), method: req.method(), resourceType: req.resourceType() });
    });
    page.on('response', (resp) => {
      if (resp.status() >= 400) httpErrors.push({ url: resp.url(), status: resp.status() });
    });
    page.on('requestfailed', (req) => {
      failedRequests.push({ url: req.url(), failure: req.failure()?.errorText || 'unknown' });
    });
    page.on('console', (msg) => {
      if (msg.type() === 'error') consoleErrors.push(msg.text());
    });
    page.on('pageerror', (err) => {
      pageErrors.push(err.message);
    });

    await page.goto(baseUrl, { waitUntil: 'networkidle' });
    await page.waitForSelector('h1');

    // Check strict CSP meta and disclaimer
    const cspContent = await page.evaluate(() => {
      const meta = document.querySelector('meta[http-equiv="Content-Security-Policy"]');
      return meta?.getAttribute('content') || '';
    });
    const disclaimerText = await page.locator('#research-disclaimer').textContent();

    // Wait for service worker active controller so offline reload caches cleanly
    const swReady = await page.evaluate(async () => {
      if (!('serviceWorker' in navigator)) return false;
      const reg = await navigator.serviceWorker.ready;
      return Boolean(reg.active);
    });

    // Visit Evidence page via keyboard Enter and test family selector + gallery images
    await page.getByRole('button', { name: 'Evidence', exact: true }).focus();
    await page.keyboard.press('Enter');
    await page.waitForSelector('h1:has-text("Development Evidence Summary")');
    await page.selectOption('#family-select', 'gaussian_blur');
    const evidenceImgLoaded = await page.evaluate(() => {
      const imgs = Array.from(document.querySelectorAll('img'));
      return imgs.length === 16 && imgs.every((img) => img.complete && img.naturalWidth > 0);
    });

    // Visit Method page
    await page.getByRole('button', { name: 'Method, Data & Limitations', exact: true }).click();
    await page.waitForSelector('h1:has-text("Method, Data & Limitations")');

    // Visit Try it page & test sample + real file upload + negative file error
    await page.getByRole('button', { name: 'Try it', exact: true }).click();
    await page.waitForSelector('text=Model ready locally', { timeout: 60000 });

    // 1a. Upload local CC BY 4.0 dev PNG (Grade 4) via file input
    const uploadPath = path.join(repoRoot, 'results', 'm7_gallery', 'success_clean_g4_orig.png');
    await page.setInputFiles('#fundus-file-input', uploadPath);
    await page.waitForSelector('[data-testid="decision-badge"]', { timeout: 60000 });
    const uploadDecision = await page.locator('[data-testid="decision-badge"]').textContent();
    const uploadPref = await page.locator('[data-testid="pref-value"]').textContent();
    const camCanvasHasInk = await page.evaluate(() => {
      const canvases = document.querySelectorAll('canvas');
      if (canvases.length < 2) return false;
      const ctx = canvases[1].getContext('2d');
      if (!ctx) return false;
      const data = ctx.getImageData(200, 200, 100, 100).data;
      let sum = 0;
      for (let i = 0; i < data.length; i += 4) sum += data[i] + data[i + 1] + data[i + 2];
      return sum > 0;
    });

    // 1b. Click sample G0 button
    await page.getByRole('button', { name: /Sample: IDRiD_255/ }).click();
    await page.waitForFunction(
      () => document.body.textContent?.includes('train/IDRiD_255'),
      { timeout: 60000 },
    );
    const samplePref = await page.locator('[data-testid="pref-value"]').textContent();

    // 1c. Upload corrupted non-image file -> expect clean recoverable error alert
    await page.setInputFiles('#fundus-file-input', {
      name: 'corrupt.jpg',
      mimeType: 'image/jpeg',
      buffer: Buffer.from('not-a-valid-image-payload'),
    });
    await page.waitForSelector('[role="alert"]');
    const corruptErrText = await page.locator('[role="alert"]').textContent();

    // Check browser storage persistence (must be empty of images/tensors)
    const storageAudit = await page.evaluate(async () => {
      const idbDbs = typeof indexedDB.databases === 'function' ? await indexedDB.databases() : [];
      return {
        localStorageLength: window.localStorage.length,
        sessionStorageLength: window.sessionStorage.length,
        indexedDbCount: idbDbs.length,
      };
    });

    const onlineExternal = requests.filter(
      (r) => !r.url.startsWith(baseUrl) && !r.url.startsWith('blob:') && !r.url.startsWith('data:'),
    );
    const onlineNonGet = requests.filter((r) => r.method !== 'GET');

    // ------------------------------------------------------------------
    // 2. Offline Reload & Offline Inference Verification
    // ------------------------------------------------------------------
    // Warm cache by reloading once online so SW controls page & caches static assets cleanly
    await page.reload({ waitUntil: 'networkidle' });
    await context.setOffline(true);
    await page.reload({ waitUntil: 'domcontentloaded' });
    await page.waitForSelector('h1');
    await page.getByRole('button', { name: 'Try it', exact: true }).click();
    await page.waitForSelector('text=Model ready locally', { timeout: 60000 });
    await page.getByRole('button', { name: /Sample: IDRiD_255/ }).click();
    await page.waitForSelector('[data-testid="decision-badge"]', { timeout: 60000 });
    const offlineDecision = await page.locator('[data-testid="decision-badge"]').textContent();
    await context.setOffline(false);
    await context.close();

    // ------------------------------------------------------------------
    // 3. Automated Browser vs PyTorch / ORT-Python Parity & +1e-3 Negative Control
    // ------------------------------------------------------------------
    const auditCtx = await browser.newContext();
    const auditPage = await auditCtx.newPage();
    const auditRequests = [];
    const auditErrors = [];
    const auditFailed = [];
    const auditHttpErrors = [];
    auditPage.on('request', (req) => auditRequests.push({ url: req.url(), method: req.method() }));
    auditPage.on('requestfailed', (req) =>
      auditFailed.push({ url: req.url(), failure: req.failure()?.errorText || 'unknown' }),
    );
    auditPage.on('response', (resp) => {
      if (resp.status() >= 400) auditHttpErrors.push({ url: resp.url(), status: resp.status() });
    });
    auditPage.on('pageerror', (err) => auditErrors.push(err.message));

    await auditPage.goto(`${baseUrl}?audit=1`, { waitUntil: 'domcontentloaded' });
    await auditPage.waitForFunction(() => Boolean(window.__RETINAGATE_AUDIT_RESULT__), {
      timeout: 120000,
    });
    const auditResult = await auditPage.evaluate(() => window.__RETINAGATE_AUDIT_RESULT__);
    await auditCtx.close();

    const auditExternal = auditRequests.filter(
      (r) => !r.url.startsWith(baseUrl) && !r.url.startsWith('blob:') && !r.url.startsWith('data:'),
    );

    const e2ePassed =
      cspContent.includes("default-src 'self'") &&
      Boolean(disclaimerText?.includes('does not diagnose disease')) &&
      evidenceImgLoaded &&
      camCanvasHasInk &&
      Boolean(uploadDecision) &&
      Boolean(samplePref) &&
      Boolean(corruptErrText?.includes('Could not process image locally')) &&
      storageAudit.localStorageLength === 0 &&
      storageAudit.sessionStorageLength === 0 &&
      storageAudit.indexedDbCount === 0 &&
      onlineExternal.length === 0 &&
      onlineNonGet.length === 0 &&
      failedRequests.length === 0 &&
      httpErrors.length === 0 &&
      consoleErrors.length === 0 &&
      pageErrors.length === 0 &&
      swReady &&
      Boolean(offlineDecision) &&
      auditResult?.ok === true &&
      auditResult?.allProbesPassed === true &&
      auditResult?.negativeControl?.negativeControlFailedParity === true &&
      auditExternal.length === 0 &&
      auditErrors.length === 0;

    const finalReport = {
      schema_version: 1,
      milestone: 'M7_BROWSER_E2E_AND_PARITY',
      browser_name: 'Google Chrome',
      browser_version: browserVersion,
      os_platform: `${process.platform} ${process.arch}`,
      served_url: baseUrl,
      e2e_passed: e2ePassed,
      privacy_and_security: {
        csp_meta_present: cspContent.includes("default-src 'self'"),
        csp_content: cspContent,
        total_online_requests: requests.length,
        external_requests: onlineExternal.length,
        non_get_requests: onlineNonGet.length,
        failed_requests: failedRequests.length,
        http_errors: httpErrors.length,
        console_errors: consoleErrors,
        page_errors: pageErrors,
        storage_persistence: storageAudit,
      },
      navigation_and_inference: {
        disclaimer_verified: Boolean(disclaimerText?.includes('does not diagnose disease')),
        evidence_gallery_all_16_loaded: evidenceImgLoaded,
        upload_g4_decision: uploadDecision,
        upload_g4_p_ref: uploadPref,
        sample_g0_p_ref: samplePref,
        cam_canvas_rendered: camCanvasHasInk,
        corrupt_file_error_handled: Boolean(corruptErrText?.includes('Could not process image locally')),
      },
      offline_reload: {
        service_worker_ready: swReady,
        offline_sample_decision: offlineDecision,
        passed: swReady && Boolean(offlineDecision),
      },
      audit_diagnostics: {
        audit_failed_requests: auditFailed,
        audit_http_errors: auditHttpErrors,
        audit_errors: auditErrors,
        audit_external_requests: auditExternal,
      },
      browser_python_parity_audit: auditResult,
    };

    fs.writeFileSync(reportOutPath, `${JSON.stringify(finalReport, null, 2)}\n`, 'utf-8');
    console.log(
      JSON.stringify(
        {
          e2e_passed: e2ePassed,
          browserVersion,
          allProbesPassed: auditResult?.allProbesPassed,
          negativeControlRejected: auditResult?.negativeControl?.negativeControlFailedParity,
          offlinePassed: finalReport.offline_reload.passed,
          storageAudit,
          externalRequests: onlineExternal.length,
        },
        null,
        2,
      ),
    );
    if (!e2ePassed) {
      process.exitCode = 1;
    }
  } finally {
    if (browser) await browser.close();
    server.kill('SIGTERM');
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
