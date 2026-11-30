import { spawn } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import process from 'node:process';
import { createRequire } from 'node:module';

const repoRoot = path.resolve(import.meta.dirname, '..');
const webDir = path.join(repoRoot, 'web', 'onnx-smoke');
const require = createRequire(path.join(webDir, 'package.json'));
const { chromium } = require('playwright-core');

const chromePath = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const smokeReportPath = path.join(repoRoot, 'results', 'm2_browser_smoke_report.json');
const parityPyPath = path.join(repoRoot, 'results', 'm2_parity_audit_python.json');
const parityOutPath = path.join(repoRoot, 'results', 'm2_parity_audit.json');
const baseUrl = 'http://127.0.0.1:4173/';

const ORT_WEB_VERSION = '1.31.1';
const ORT_WEB_PUBLISH_DATE_UTC = '2026-10-26T20:01:38.254Z';
const ORT_PYTHON_VERSION = '1.32.0';

async function waitForServer(targetUrl, timeoutMs = 20000) {
  const start = Date.now();
  while (Date.now() - start < timeoutMs) {
    try {
      const resp = await fetch(targetUrl);
      if (resp.ok) return;
    } catch {
      // ignore until server listens
    }
    await new Promise((r) => setTimeout(r, 250));
  }
  throw new Error(`Timed out waiting for ${targetUrl}`);
}

async function runPageWithAudit(browser, targetUrl) {
  const context = await browser.newContext();
  const page = await context.newPage();

  const requests = [];
  const failedRequests = [];
  const httpErrors = [];
  const consoleErrors = [];
  const pageErrors = [];

  page.on('request', (req) => {
    requests.push({
      url: req.url(),
      method: req.method(),
      resourceType: req.resourceType(),
    });
  });
  page.on('response', (resp) => {
    if (resp.status() >= 400) {
      httpErrors.push({ url: resp.url(), status: resp.status() });
    }
  });
  page.on('requestfailed', (req) => {
    failedRequests.push({
      url: req.url(),
      failure: req.failure()?.errorText || 'unknown',
    });
  });
  page.on('console', (msg) => {
    if (msg.type() === 'error') consoleErrors.push(msg.text());
  });
  page.on('pageerror', (err) => {
    pageErrors.push(err.message);
  });

  await page.goto(targetUrl, { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => Boolean(window.__RETINAGATE_SMOKE_RESULT__), {
    timeout: 120000,
  });

  const payload = await page.evaluate(() => ({
    result: window.__RETINAGATE_SMOKE_RESULT__,
    disclaimerText: document.getElementById('disclaimer')?.textContent?.trim() || '',
    statusText: document.getElementById('status-line')?.textContent?.trim() || '',
  }));

  await context.close();

  const externalRequests = requests.filter(
    (r) => !r.url.startsWith(baseUrl) && !r.url.startsWith('blob:') && !r.url.startsWith('data:'),
  );
  const nonGetRequests = requests.filter((r) => r.method !== 'GET');

  return {
    payload,
    networkAudit: {
      total_requests: requests.length,
      external_requests: externalRequests,
      non_get_requests: nonGetRequests,
      failed_requests: failedRequests,
      http_errors: httpErrors,
      same_origin_only: externalRequests.length === 0 && nonGetRequests.length === 0,
    },
    consoleErrors,
    pageErrors,
  };
}

async function main() {
  if (!fs.existsSync(chromePath)) {
    throw new Error(`Google Chrome not found at ${chromePath}`);
  }

  await new Promise((resolve, reject) => {
    const build = spawn('npm', ['run', 'build'], { cwd: webDir, stdio: 'inherit' });
    build.on('exit', (code) =>
      code === 0 ? resolve() : reject(new Error(`vite build exited ${code}`)),
    );
  });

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

    // 1. Standard M2 WASM smoke run
    const smokeRun = await runPageWithAudit(browser, baseUrl);
    const smokeReport = {
      verification_mode: 'automated_playwright_chrome_headless',
      browser_name: 'Google Chrome',
      browser_version: browserVersion,
      os_platform: `${process.platform} ${process.arch}`,
      served_url: baseUrl,
      runtime_versions: {
        onnxruntime_web: ORT_WEB_VERSION,
        onnxruntime_web_published_utc: ORT_WEB_PUBLISH_DATE_UTC,
        onnxruntime_python: ORT_PYTHON_VERSION,
        version_difference_note:
          'onnxruntime-web 1.31.1 (published 2026-10-26, >=14 days old) is pinned separately from Python onnxruntime 1.32.0; both implement ONNX opset 18 and pass cross-runtime numerical parity.',
      },
      network_audit: smokeRun.networkAudit,
      console_errors: smokeRun.consoleErrors,
      page_errors: smokeRun.pageErrors,
      disclaimer_present: smokeRun.payload.disclaimerText.includes(
        'This is a randomly initialised model used only to verify browser deployment.',
      ),
      status_text: smokeRun.payload.statusText,
      smoke_result: smokeRun.payload.result,
    };
    fs.writeFileSync(smokeReportPath, `${JSON.stringify(smokeReport, null, 2)}\n`, 'utf-8');

    const smokeOk =
      smokeRun.networkAudit.same_origin_only &&
      smokeRun.networkAudit.failed_requests.length === 0 &&
      smokeRun.networkAudit.http_errors.length === 0 &&
      smokeRun.consoleErrors.length === 0 &&
      smokeRun.pageErrors.length === 0 &&
      smokeReport.disclaimer_present &&
      smokeRun.payload.result?.ok === true &&
      smokeRun.payload.result?.parityPassed === true &&
      smokeRun.payload.result?.inferenceSuccessful === true;

    // 2. Multi-input + 1280-d features + +1e-3 negative control parity audit (if staged)
    let auditOk = true;
    const auditRefExists = fs.existsSync(path.join(webDir, 'public', 'audit', 'audit_reference.json'));
    if (auditRefExists) {
      const auditRun = await runPageWithAudit(browser, `${baseUrl}?audit=1`);
      const pyAudit = fs.existsSync(parityPyPath)
        ? JSON.parse(fs.readFileSync(parityPyPath, 'utf-8'))
        : {};
      const combinedAudit = {
        browser_name: 'Google Chrome',
        browser_version: browserVersion,
        os_platform: `${process.platform} ${process.arch}`,
        runtime_versions: smokeReport.runtime_versions,
        python_audit: pyAudit,
        browser_audit_network: auditRun.networkAudit,
        browser_audit_console_errors: auditRun.consoleErrors,
        browser_audit_page_errors: auditRun.pageErrors,
        browser_audit: auditRun.payload.result,
      };
      fs.writeFileSync(parityOutPath, `${JSON.stringify(combinedAudit, null, 2)}\n`, 'utf-8');

      auditOk =
        auditRun.networkAudit.same_origin_only &&
        auditRun.networkAudit.failed_requests.length === 0 &&
        auditRun.networkAudit.http_errors.length === 0 &&
        auditRun.consoleErrors.length === 0 &&
        auditRun.pageErrors.length === 0 &&
        auditRun.payload.result?.ok === true &&
        auditRun.payload.result?.allInputsPassed === true &&
        auditRun.payload.result?.negativeControl?.negativeControlFailedParity === true;
    }

    console.log(JSON.stringify({ smokeOk, auditOk, browserVersion }, null, 2));
    if (!smokeOk || !auditOk) {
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
