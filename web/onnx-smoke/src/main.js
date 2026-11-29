const statusEl = document.getElementById('status-line');
const tbody = document.getElementById('results-body');

function addRow(label, value, cssClass = '') {
  const tr = document.createElement('tr');
  const th = document.createElement('th');
  th.textContent = label;
  const td = document.createElement('td');
  td.textContent = value;
  if (cssClass) td.className = cssClass;
  tr.appendChild(th);
  tr.appendChild(td);
  tbody.appendChild(tr);
}

const params = new URLSearchParams(window.location.search);
const mode = params.get('audit') === '1' ? 'audit' : 'smoke';
const worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });

worker.onmessage = (event) => {
  const payload = event.data;
  if (!payload.ok) {
    statusEl.textContent = `Inference failed: ${payload.error}`;
    statusEl.className = 'fail';
    window.__RETINAGATE_SMOKE_RESULT__ = {
      ok: false,
      mode,
      error: payload.error,
      userAgent: navigator.userAgent,
      crossOriginIsolated: window.crossOriginIsolated,
    };
    return;
  }

  if (payload.mode === 'audit') {
    const a = payload.result;
    const passed = a.allInputsPassed && a.negativeControl.negativeControlFailedParity;
    statusEl.textContent = passed
      ? 'ONNX Runtime Web parity audit (3 inputs + 1280-d features + negative control) PASSED.'
      : 'ONNX Runtime Web parity audit FAILED.';
    statusEl.className = passed ? 'ok' : 'fail';
    tbody.innerHTML = '';
    for (const [name, res] of Object.entries(a.inputs)) {
      addRow(
        `Audit [${name}] logits maxAbs vs PyTorch`,
        `${res.logitsVsPyTorch.maxAbsDiff.toExponential(3)} (pass=${res.passed})`,
        res.passed ? 'ok' : 'fail',
      );
      addRow(
        `Audit [${name}] 1280-d feat maxAbs vs PyTorch`,
        `${res.featuresVsPyTorch.maxAbsDiff.toExponential(3)}`,
      );
    }
    addRow(
      'Negative control (+1e-3)',
      `maxAbs=${a.negativeControl.perturbedVsCleanPyTorch.maxAbsDiff.toExponential(3)} (failedParity=${a.negativeControl.negativeControlFailedParity})`,
      a.negativeControl.negativeControlFailedParity ? 'ok' : 'fail',
    );
    window.__RETINAGATE_SMOKE_RESULT__ = {
      ok: passed,
      mode: 'audit',
      ...a,
      userAgent: navigator.userAgent,
    };
    return;
  }

  const r = payload.result;
  statusEl.textContent = r.parityPassed
    ? 'ONNX Runtime Web WASM inference and numerical parity verification PASSED.'
    : 'ONNX Runtime Web WASM inference completed, but parity check FAILED.';
  statusEl.className = r.parityPassed ? 'ok' : 'fail';

  tbody.innerHTML = '';
  addRow('Model loaded', String(r.modelLoaded), 'ok');
  addRow('Runtime provider', `${r.runtimeProvider} (numThreads=${r.wasmNumThreads})`);
  addRow('Input dimensions', JSON.stringify(r.inputShape));
  addRow('Output dimensions', JSON.stringify(r.outputShape));
  addRow('Inference successful', String(r.inferenceSuccessful), r.inferenceSuccessful ? 'ok' : 'fail');
  addRow('All outputs finite', String(r.allFinite));
  addRow(
    'Numerical parity (vs PyTorch / ORT-Py)',
    `PASS=${r.parityPassed} | maxAbs=${r.maxAbsDiffVsPyTorch.toExponential(3)} | meanAbs=${r.meanAbsDiffVsPyTorch.toExponential(3)} (tol=${r.tolerance})`,
    r.parityPassed ? 'ok' : 'fail',
  );
  addRow('Model file size', `${r.modelSizeBytes.toLocaleString()} bytes (${r.modelSizeMiB} MiB)`);
  addRow(
    'Model load time',
    `${r.totalModelLoadTimeMs} ms (fetch ${r.fetchTimeMs} ms + session ${r.sessionCreateTimeMs} ms)`,
  );
  addRow('First inference time', `${r.firstInferenceTimeMs} ms`);
  addRow(
    `Warm latency (${r.warmupRuns} warmup, ${r.measuredRuns} measured)`,
    `median=${r.medianLatencyMs} ms | p95=${r.p95LatencyMs} ms (min=${r.minLatencyMs}, max=${r.maxLatencyMs})`,
  );
  addRow('Browser user agent', navigator.userAgent);

  window.__RETINAGATE_SMOKE_RESULT__ = {
    ok: true,
    ...r,
    userAgent: navigator.userAgent,
    crossOriginIsolated: window.crossOriginIsolated,
  };
};

worker.onerror = (err) => {
  const msg = err.message || 'Unknown Web Worker error';
  statusEl.textContent = `Worker error: ${msg}`;
  statusEl.className = 'fail';
  window.__RETINAGATE_SMOKE_RESULT__ = {
    ok: false,
    error: msg,
    userAgent: navigator.userAgent,
  };
};

worker.postMessage({ mode, warmupRuns: 3, measuredRuns: 15 });
