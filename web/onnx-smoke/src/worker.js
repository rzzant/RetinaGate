import * as ort from 'onnxruntime-web/wasm';

function percentile(sorted, p) {
  if (sorted.length === 0) return 0;
  const idx = Math.ceil((p / 100) * sorted.length) - 1;
  return sorted[Math.max(0, Math.min(sorted.length - 1, idx))];
}

function median(sorted) {
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 !== 0
    ? sorted[mid]
    : (sorted[mid - 1] + sorted[mid]) / 2;
}

function diffStats(arrA, arrB) {
  let maxAbs = 0;
  let sumAbs = 0;
  let maxRel = 0;
  for (let i = 0; i < arrA.length; i += 1) {
    const absD = Math.abs(arrA[i] - arrB[i]);
    if (absD > maxAbs) maxAbs = absD;
    sumAbs += absD;
    const relD = absD / Math.max(Math.abs(arrB[i]), 1e-12);
    if (relD > maxRel) maxRel = relD;
  }
  return {
    maxAbsDiff: maxAbs,
    meanAbsDiff: sumAbs / arrA.length,
    maxRelDiff: maxRel,
  };
}

async function runSmoke({ warmupRuns = 3, measuredRuns = 15 }) {
  const tLoadStart = performance.now();
  const [modelResp, binResp, refResp] = await Promise.all([
    fetch('/efficientnet_b0_random.onnx'),
    fetch('/reference_input_f32.bin'),
    fetch('/reference_io.json'),
  ]);
  if (!modelResp.ok) throw new Error(`Model fetch failed: ${modelResp.status}`);
  if (!binResp.ok) throw new Error(`Reference input fetch failed: ${binResp.status}`);
  if (!refResp.ok) throw new Error(`Reference metadata fetch failed: ${refResp.status}`);

  const modelBuf = await modelResp.arrayBuffer();
  const inputBuf = await binResp.arrayBuffer();
  const refIo = await refResp.json();
  const tFetchDone = performance.now();

  const expectedBytes = 1 * 3 * 512 * 512 * 4;
  if (inputBuf.byteLength !== expectedBytes) {
    throw new Error(`Unexpected input byte length ${inputBuf.byteLength} != ${expectedBytes}`);
  }

  const tSessionStart = performance.now();
  const session = await ort.InferenceSession.create(new Uint8Array(modelBuf), {
    executionProviders: ['wasm'],
  });
  const tSessionDone = performance.now();

  const inputData = new Float32Array(inputBuf);
  const inputTensor = new ort.Tensor('float32', inputData, [1, 3, 512, 512]);
  const inputName = session.inputNames[0];
  const outputName = session.outputNames[0];

  const tFirstStart = performance.now();
  const firstOutMap = await session.run({ [inputName]: inputTensor });
  const tFirstDone = performance.now();
  const firstOut = firstOutMap[outputName];
  const browserLogits = Array.from(firstOut.data);
  const outputDims = Array.from(firstOut.dims);

  for (let i = 0; i < warmupRuns; i += 1) {
    await session.run({ [inputName]: inputTensor });
  }

  const latenciesMs = [];
  for (let i = 0; i < measuredRuns; i += 1) {
    const t0 = performance.now();
    await session.run({ [inputName]: inputTensor });
    const t1 = performance.now();
    latenciesMs.push(t1 - t0);
  }

  const sorted = [...latenciesMs].sort((a, b) => a - b);
  const allFinite =
    browserLogits.length === 5 && browserLogits.every((v) => Number.isFinite(v));

  const ptStats = diffStats(browserLogits, refIo.pytorch_logits);
  const ortPyStats = diffStats(browserLogits, refIo.onnxruntime_python_logits);
  const tol = Number(refIo.max_abs_tolerance ?? 1e-4);
  const shapeOk = outputDims.length === 2 && outputDims[0] === 1 && outputDims[1] === 5;
  const parityPassed =
    allFinite && shapeOk && ptStats.maxAbsDiff <= tol && ortPyStats.maxAbsDiff <= tol;

  return {
    modelLoaded: true,
    runtimeProvider: 'wasm',
    wasmNumThreads: 1,
    weightsProvenance: refIo.weights_provenance,
    ortWebVersion: ort.env.versions?.web || '1.31.1',
    inputShape: [1, 3, 512, 512],
    outputShape: outputDims,
    inferenceSuccessful: allFinite && shapeOk,
    allFinite,
    modelSizeBytes: modelBuf.byteLength,
    modelSizeMiB: Number((modelBuf.byteLength / (1024 * 1024)).toFixed(4)),
    fetchTimeMs: Number((tFetchDone - tLoadStart).toFixed(2)),
    sessionCreateTimeMs: Number((tSessionDone - tSessionStart).toFixed(2)),
    totalModelLoadTimeMs: Number((tSessionDone - tLoadStart).toFixed(2)),
    firstInferenceTimeMs: Number((tFirstDone - tFirstStart).toFixed(2)),
    warmupRuns,
    measuredRuns,
    warmLatenciesMs: latenciesMs.map((v) => Number(v.toFixed(2))),
    medianLatencyMs: Number(median(sorted).toFixed(2)),
    p95LatencyMs: Number(percentile(sorted, 95).toFixed(2)),
    minLatencyMs: Number(sorted[0].toFixed(2)),
    maxLatencyMs: Number(sorted[sorted.length - 1].toFixed(2)),
    tolerance: tol,
    maxAbsDiffVsPyTorch: ptStats.maxAbsDiff,
    meanAbsDiffVsPyTorch: ptStats.meanAbsDiff,
    maxAbsDiffVsOrtPython: ortPyStats.maxAbsDiff,
    meanAbsDiffVsOrtPython: ortPyStats.meanAbsDiff,
    parityPassed,
    browserLogits,
  };
}

async function runAudit() {
  const [modelResp, refResp] = await Promise.all([
    fetch('/audit/audit_o1_dual.onnx'),
    fetch('/audit/audit_reference.json'),
  ]);
  if (!modelResp.ok) throw new Error(`Audit model fetch failed: ${modelResp.status}`);
  if (!refResp.ok) throw new Error(`Audit reference fetch failed: ${refResp.status}`);

  const modelBuf = await modelResp.arrayBuffer();
  const auditRef = await refResp.json();
  const tol = Number(auditRef.tolerance ?? 1e-4);

  const session = await ort.InferenceSession.create(new Uint8Array(modelBuf), {
    executionProviders: ['wasm'],
  });
  const inputName = session.inputNames[0];

  const inputResults = {};
  let noiseFloat32 = null;

  for (const [name, info] of Object.entries(auditRef.inputs)) {
    const binResp = await fetch(`/audit/${info.bin_filename}`);
    if (!binResp.ok) throw new Error(`Audit input fetch failed for ${name}: ${binResp.status}`);
    const inputBuf = await binResp.arrayBuffer();
    const inputArr = new Float32Array(inputBuf);
    if (name === 'noise') noiseFloat32 = new Float32Array(inputArr);

    const tensor = new ort.Tensor('float32', inputArr, [1, 3, 512, 512]);
    const outMap = await session.run({ [inputName]: tensor });
    const logits = Array.from(outMap.logits.data);
    const features = Array.from(outMap.features.data);

    const allFinite =
      logits.length === 5 &&
      features.length === 1280 &&
      logits.every((v) => Number.isFinite(v)) &&
      features.every((v) => Number.isFinite(v));

    const logitsVsPt = diffStats(logits, info.pytorch_logits);
    const logitsVsOrtPy = diffStats(logits, info.ort_python_logits);
    const featVsPt = diffStats(features, info.pytorch_features_1280);
    const featVsOrtPy = diffStats(features, info.ort_python_features_1280);

    const passed =
      allFinite &&
      logitsVsPt.maxAbsDiff <= tol &&
      logitsVsOrtPy.maxAbsDiff <= tol &&
      featVsPt.maxAbsDiff <= tol &&
      featVsOrtPy.maxAbsDiff <= tol;

    inputResults[name] = {
      allFinite,
      logitsShape: Array.from(outMap.logits.dims),
      featuresShape: Array.from(outMap.features.dims),
      browserLogits: logits,
      logitsVsPyTorch: logitsVsPt,
      logitsVsOrtPython: logitsVsOrtPy,
      featuresVsPyTorch: featVsPt,
      featuresVsOrtPython: featVsOrtPy,
      passed,
    };
  }

  // Negative control: perturb 'noise' input by +1e-3 in browser and verify parity check FAILS
  if (!noiseFloat32) throw new Error('Missing noise input for negative control');
  const perturbed = new Float32Array(noiseFloat32.length);
  for (let i = 0; i < noiseFloat32.length; i += 1) {
    perturbed[i] = noiseFloat32[i] + 1e-3;
  }
  const pertTensor = new ort.Tensor('float32', perturbed, [1, 3, 512, 512]);
  const pertOutMap = await session.run({ [inputName]: pertTensor });
  const pertLogits = Array.from(pertOutMap.logits.data);
  const pertVsCleanPt = diffStats(pertLogits, auditRef.inputs.noise.pytorch_logits);
  const pertVsExpectedPertPt = diffStats(
    pertLogits,
    auditRef.negative_control.python_perturbed_logits,
  );
  const negativeControlFailedParity = pertVsCleanPt.maxAbsDiff > tol;

  return {
    mode: 'audit',
    tolerance: tol,
    allInputsPassed: Object.values(inputResults).every((r) => r.passed),
    inputs: inputResults,
    negativeControl: {
      perturbation: '+1e-3 uniform on noise input in browser',
      browserPerturbedLogits: pertLogits,
      perturbedVsCleanPyTorch: pertVsCleanPt,
      perturbedVsPerturbedPyTorch: pertVsExpectedPertPt,
      negativeControlFailedParity,
    },
  };
}

self.onmessage = async (event) => {
  const { mode = 'smoke', warmupRuns = 3, measuredRuns = 15 } = event.data || {};
  try {
    ort.env.wasm.wasmPaths = new URL('/ort/', self.location.origin).href;
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.proxy = false;

    if (mode === 'audit') {
      const audit = await runAudit();
      self.postMessage({ ok: true, mode: 'audit', result: audit });
    } else {
      const smoke = await runSmoke({ warmupRuns, measuredRuns });
      self.postMessage({ ok: true, mode: 'smoke', result: smoke });
    }
  } catch (err) {
    self.postMessage({
      ok: false,
      mode,
      error: err instanceof Error ? `${err.name}: ${err.message}` : String(err),
    });
  }
};
