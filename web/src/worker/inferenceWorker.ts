import * as ort from 'onnxruntime-web/wasm';
import {
  argmax,
  diffStats,
  referableProbability,
  referableUncertainty,
  softmax,
} from '../lib/math';

let sessionPromise: Promise<ort.InferenceSession> | null = null;
let loadedModelUrl: string | null = null;

async function getSession(
  modelUrl = '/models/retinagate_exp_b_fold3_fp32.onnx',
  bypassHttpCache = false,
) {
  if (!sessionPromise || loadedModelUrl !== modelUrl) {
    loadedModelUrl = modelUrl;
    ort.env.wasm.wasmPaths = new URL('/ort/', self.location.origin).href;
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.proxy = false;

    sessionPromise = (async () => {
      const resp = await fetch(modelUrl, bypassHttpCache ? { cache: 'no-store' } : undefined);
      if (!resp.ok) {
        throw new Error(`Failed to fetch local ONNX model (${resp.status})`);
      }
      const buf = await resp.arrayBuffer();
      return ort.InferenceSession.create(new Uint8Array(buf), {
        executionProviders: ['wasm'],
      });
    })();
  }
  return sessionPromise;
}

async function runAuditMode() {
  const refResp = await fetch('/audit/reference_io.json', { cache: 'no-store' });
  if (!refResp.ok) throw new Error(`Audit reference fetch failed (${refResp.status})`);
  const refIo = await refResp.json();
  const tol = Number(refIo.tolerance_browser ?? 1e-4);
  const sess = await getSession(`/models/${refIo.onnx_filename}`, true);
  const inputName = sess.inputNames[0];

  const T = Number(refIo.temperature_T);
  const uncTau = Number(refIo.uncertainty_threshold);
  const probeResults: Record<string, unknown> = {};
  let noiseArr: Float32Array | null = null;

  for (const [name, info] of Object.entries<any>(refIo.probes)) {
    const binResp = await fetch(`/audit/${info.input_bin}`, { cache: 'no-store' });
    if (!binResp.ok) throw new Error(`Audit bin fetch failed (${name}: ${binResp.status})`);
    const inputBuf = await binResp.arrayBuffer();
    const arr = new Float32Array(inputBuf);
    if (name === 'synthetic_noise') noiseArr = new Float32Array(arr);

    const tensor = new ort.Tensor('float32', arr, [1, 3, 512, 512]);
    const t0 = performance.now();
    const outMap = await sess.run({ [inputName]: tensor });
    const latencyMs = performance.now() - t0;

    const logits = Array.from(outMap.logits.data as Float32Array);
    const camMaps = Array.from(outMap.cam_maps.data as Float32Array);
    const allFinite =
      logits.length === 5 &&
      camMaps.length === 5 * 16 * 16 &&
      logits.every((v) => Number.isFinite(v)) &&
      camMaps.every((v) => Number.isFinite(v));

    const vsPt = diffStats(logits, info.pytorch_logits);
    const vsOrtPy = diffStats(logits, info.onnxruntime_python_logits);

    const probsWasm = softmax(logits, T);
    const probsPt = softmax(info.pytorch_logits as number[], T);
    const probMaxAbsDiff = Math.max(...probsWasm.map((v, idx) => Math.abs(v - probsPt[idx])));
    const prefWasm = referableProbability(probsWasm);
    const prefPt = referableProbability(probsPt);
    const prefAbsDiff = Math.abs(prefWasm - prefPt);
    const gradeMatch = argmax(probsWasm) === argmax(probsPt);
    const decisionMatch =
      (referableUncertainty(prefWasm) > uncTau) === (referableUncertainty(prefPt) > uncTau);

    const strictLogit1e4Passed = allFinite && vsPt.maxAbsDiff <= tol && vsOrtPy.maxAbsDiff <= tol;
    const passed = strictLogit1e4Passed;

    probeResults[name] = {
      allFinite,
      logitsShape: Array.from(outMap.logits.dims),
      camShape: Array.from(outMap.cam_maps.dims),
      latencyMs: Number(latencyMs.toFixed(2)),
      browserLogits: logits,
      vsPyTorch: vsPt,
      vsOrtPython: vsOrtPy,
      strictLogit1e4Passed,
      calibratedProbMaxAbsDiff: probMaxAbsDiff,
      referableProbAbsDiff: prefAbsDiff,
      gradeMatch,
      decisionMatch,
      passed,
    };
  }

  if (!noiseArr) throw new Error('Missing synthetic_noise audit input.');
  const pert = new Float32Array(noiseArr.length);
  for (let i = 0; i < noiseArr.length; i += 1) pert[i] = noiseArr[i] + 1e-3;
  const pertOut = await sess.run({
    [inputName]: new ort.Tensor('float32', pert, [1, 3, 512, 512]),
  });
  const pertLogits = Array.from(pertOut.logits.data as Float32Array);
  const pertVsCleanPt = diffStats(pertLogits, refIo.probes.synthetic_noise.pytorch_logits);
  const pertVsPertPt = diffStats(pertLogits, refIo.negative_control.perturbed_pytorch_logits);

  return {
    mode: 'audit',
    tolerance: tol,
    allProbesPassed: Object.values(probeResults).every((r: any) => r.passed),
    probes: probeResults,
    negativeControl: {
      perturbation: '+1e-3 uniform on synthetic_noise',
      vsCleanPyTorch: pertVsCleanPt,
      vsPerturbedPyTorch: pertVsPertPt,
      negativeControlFailedParity: pertVsCleanPt.maxAbsDiff > tol,
    },
  };
}

self.onmessage = async (event: MessageEvent) => {
  const msg = event.data || {};
  const id = msg.id ?? null;
  try {
    if (msg.type === 'init') {
      const t0 = performance.now();
      await getSession(msg.modelUrl);
      self.postMessage({ id, ok: true, type: 'init', loadMs: performance.now() - t0 });
      return;
    }

    if (msg.type === 'audit') {
      const audit = await runAuditMode();
      self.postMessage({ id, ok: true, type: 'audit', result: audit });
      return;
    }

    if (msg.type === 'infer') {
      const sess = await getSession(msg.modelUrl);
      const inputName = sess.inputNames[0];
      const arr = msg.tensor as Float32Array;
      const tensor = new ort.Tensor('float32', arr, [1, 3, 512, 512]);
      const t0 = performance.now();
      const outMap = await sess.run({ [inputName]: tensor });
      const latencyMs = performance.now() - t0;
      const logits = Array.from(outMap.logits.data as Float32Array);
      const camMaps = Array.from(outMap.cam_maps.data as Float32Array);
      self.postMessage({
        id,
        ok: true,
        type: 'infer',
        logits,
        camMaps,
        latencyMs,
      });
      return;
    }

    throw new Error(`Unsupported worker command: ${String(msg.type)}`);
  } catch (err) {
    self.postMessage({
      id,
      ok: false,
      type: msg.type,
      error: err instanceof Error ? `${err.name}: ${err.message}` : String(err),
    });
  }
};
