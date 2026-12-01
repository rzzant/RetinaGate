import { useEffect, useRef, useState } from 'react';
import { renderCamOverlayImageData } from '../lib/cam';
import { DR_GRADE_NAMES } from '../lib/math';
import { preprocessImageFileInBrowser } from '../lib/preprocess';
import type { EvidenceBundle, InferenceAnalysisResult } from '../lib/types';
import { workerClient } from '../lib/workerClient';

interface TryItPageProps {
  bundle: EvidenceBundle;
}

export function TryItPage({ bundle }: TryItPageProps) {
  const [modelState, setModelState] = useState<'idle' | 'loading' | 'ready' | 'error'>('loading');
  const [loadMs, setLoadMs] = useState<number | null>(null);
  const [running, setRunning] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [sourceInfo, setSourceInfo] = useState<string>('');
  const [result, setResult] = useState<InferenceAnalysisResult | null>(null);
  const [showCam, setShowCam] = useState(true);

  const previewRef = useRef<HTMLCanvasElement | null>(null);
  const camRef = useRef<HTMLCanvasElement | null>(null);
  const lastPreviewDataRef = useRef<ImageData | null>(null);

  const policy = bundle.frozen_policy;
  const temperature = policy.calibration.frozen_temperature_T;
  const uncThreshold = policy.selective_prediction.frozen_threshold_nested_median;
  const qBounds = policy.quality_diagnostics.clean_403_reference_bounds_p05_p95;

  useEffect(() => {
    let active = true;
    setModelState('loading');
    workerClient
      .initModel(`/models/${bundle.m7_onnx.onnx_filename}`)
      .then((ms) => {
        if (!active) return;
        setLoadMs(ms);
        setModelState('ready');
      })
      .catch((err) => {
        if (!active) return;
        setModelState('error');
        setErrorMsg(err instanceof Error ? err.message : String(err));
      });
    return () => {
      active = false;
    };
  }, [bundle.m7_onnx.onnx_filename]);

  useEffect(() => {
    if (!result || !lastPreviewDataRef.current) return;
    if (previewRef.current) {
      const ctx = previewRef.current.getContext('2d');
      if (ctx) ctx.putImageData(lastPreviewDataRef.current, 0, 0);
    }
    if (camRef.current && showCam) {
      const ctxCam = camRef.current.getContext('2d');
      if (ctxCam) {
        const overlay = renderCamOverlayImageData(
          lastPreviewDataRef.current,
          result.camMaps,
          result.predGrade,
          0.45,
        );
        ctxCam.putImageData(overlay, 0, 0);
      }
    }
  }, [result, showCam]);

  async function runBlob(blob: Blob, label: string) {
    setErrorMsg(null);
    setRunning(true);
    try {
      const prep = await preprocessImageFileInBrowser(blob, {
        blurP05: qBounds.blur_laplacian_var_p05,
        lumaP05: qBounds.exposure_mean_luma_p05,
        lumaP95: qBounds.exposure_mean_luma_p95,
        glareP95: qBounds.glare_saturated_fraction_p95,
      });
      const out = await workerClient.infer(
        prep.tensor,
        prep.quality,
        temperature,
        uncThreshold,
        `/models/${bundle.m7_onnx.onnx_filename}`,
      );
      lastPreviewDataRef.current = prep.previewRgba512;
      setSourceInfo(`${label} (${prep.sourceWidth} × ${prep.sourceHeight} → 512 × 512)`);
      setResult(out);
      setModelState('ready');
    } catch (err) {
      setErrorMsg(
        `Could not process image locally: ${err instanceof Error ? err.message : String(err)}`,
      );
      setResult(null);
    } finally {
      setRunning(false);
    }
  }

  async function handleFileChange(event: React.ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    if (!file) return;
    await runBlob(file, file.name);
  }

  async function handleSample(url: string, label: string) {
    try {
      const resp = await fetch(url);
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const blob = await resp.blob();
      await runBlob(blob, label);
    } catch (err) {
      setErrorMsg(
        `Failed to load bundled dev sample: ${err instanceof Error ? err.message : String(err)}`,
      );
    }
  }

  const samples = bundle.m7_explainability.development_gallery.slice(0, 4);

  return (
    <div>
      <section className="card">
        <h1>Try Browser-Local Inference</h1>
        <p>
          Select a fundus image from your computer or test with a bundled IDRiD CC BY 4.0
          development-fold example. Preprocessing, quality heuristics, calibrated ONNX WASM
          inference, and CAM rendering run entirely inside your browser with zero uploads.
        </p>

        <div className="alert alert-ok" role="status">
          <strong>Runtime Status:</strong>{' '}
          {modelState === 'loading' && 'Loading local ONNX WASM model (~15.9 MiB)...'}
          {modelState === 'ready' &&
            `Model ready locally (${bundle.m7_onnx.onnx_filename}${
              loadMs !== null ? `, loaded in ${loadMs.toFixed(0)} ms` : ''
            }).`}
          {modelState === 'error' && 'Model load error — check console/offline cache.'}
          {running && ' Running 512 × 512 inference in Web Worker...'}
        </div>

        <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.75rem', alignItems: 'center' }}>
          <label htmlFor="fundus-file-input" className="btn btn-primary">
            Choose Retinal Image (PNG/JPEG)
          </label>
          <input
            id="fundus-file-input"
            type="file"
            accept="image/png,image/jpeg,image/webp"
            onChange={handleFileChange}
            disabled={modelState === 'loading' || running}
            style={{ position: 'absolute', width: 1, height: 1, opacity: 0, overflow: 'hidden' }}
          />
          {samples.map((s) => (
            <button
              key={s.slot}
              type="button"
              className="btn"
              disabled={modelState === 'loading' || running}
              onClick={() => handleSample(s.orig_url, `${s.canonical_id} (True G${s.true_dr_grade})`)}
            >
              Sample: {s.canonical_id.replace('train/', '')} (G{s.true_dr_grade})
            </button>
          ))}
        </div>

        {errorMsg && (
          <div className="alert alert-danger" role="alert" style={{ marginTop: '1rem' }}>
            {errorMsg}
          </div>
        )}
      </section>

      {result && (
        <section className="card" aria-live="polite">
          <div
            style={{
              display: 'flex',
              flexWrap: 'wrap',
              justifyContent: 'space-between',
              alignItems: 'center',
              gap: '0.5rem',
            }}
          >
            <h2>Research Estimate Result</h2>
            <span
              data-testid="decision-badge"
              className={`badge ${
                result.decisionLabel === 'ABSTAIN' ? 'badge-abstain' : 'badge-answer'
              }`}
            >
              {result.decisionLabel} (u = {result.referableUncertainty.toFixed(4)} vs τ ={' '}
              {uncThreshold.toFixed(4)})
            </span>
          </div>
          <p className="metric-sub">
            Input: {sourceInfo} · Browser worker time: {result.latencyMs.toFixed(1)} ms ·
            Temperature T = {temperature.toFixed(4)}
          </p>

          <div className="grid-3" style={{ marginTop: '0.75rem' }}>
            <div className="metric-box">
              <div className="metric-label">Calibrated P(Referable &ge; G2)</div>
              <div className="metric-val" data-testid="pref-value">
                {(result.referableProbCalibrated * 100).toFixed(1)}%
              </div>
              <div className="metric-sub">{result.referableCall}</div>
            </div>
            <div className="metric-box">
              <div className="metric-label">Top Predicted ICDR Grade</div>
              <div className="metric-val">Grade {result.predGrade}</div>
              <div className="metric-sub">{DR_GRADE_NAMES[result.predGrade]}</div>
            </div>
            <div className="metric-box">
              <div className="metric-label">Uncertainty Scores</div>
              <div className="metric-val">u = {result.referableUncertainty.toFixed(3)}</div>
              <div className="metric-sub">
                Entropy {result.predictiveEntropyNorm.toFixed(3)} · 1−maxP{' '}
                {result.maxProbUncertainty.toFixed(3)}
              </div>
            </div>
          </div>

          <div className="grid-2" style={{ marginTop: '1rem' }}>
            <div>
              <h3>Calibrated 5-Class Probabilities</h3>
              {result.probsCalibrated.map((prob, idx) => (
                <div key={DR_GRADE_NAMES[idx]} style={{ marginBottom: '0.55rem' }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.86rem' }}>
                    <span>{DR_GRADE_NAMES[idx]}</span>
                    <strong>{(prob * 100).toFixed(1)}%</strong>
                  </div>
                  <div className="prob-bar-track">
                    <div className="prob-bar-fill" style={{ width: `${(prob * 100).toFixed(1)}%` }} />
                  </div>
                </div>
              ))}
            </div>

            <div>
              <h3>Signal Quality Diagnostics (Non-Learned Heuristics)</h3>
              <table>
                <tbody>
                  <tr>
                    <td>FOV Area Ratio</td>
                    <td>{(result.quality.fovAreaRatio * 100).toFixed(1)}%</td>
                  </tr>
                  <tr>
                    <td>Mean Luma (Eroded FOV)</td>
                    <td>{result.quality.meanLuma.toFixed(1)}</td>
                  </tr>
                  <tr>
                    <td>Glare Saturated (&ge; 250)</td>
                    <td>{(result.quality.glareSaturatedFraction * 100).toFixed(2)}%</td>
                  </tr>
                  <tr>
                    <td>Laplacian Var Proxy</td>
                    <td>{result.quality.blurLaplacianVarProxy.toFixed(1)}</td>
                  </tr>
                </tbody>
              </table>
              {result.quality.warnings.length > 0 ? (
                <div className="alert alert-warn" style={{ marginTop: '0.6rem' }}>
                  <strong>Signal Warnings:</strong>
                  <ul style={{ margin: '0.25rem 0 0 1.1rem', padding: 0 }}>
                    {result.quality.warnings.map((w) => (
                      <li key={w}>{w}</li>
                    ))}
                  </ul>
                </div>
              ) : (
                <p className="metric-sub" style={{ marginTop: '0.5rem' }}>
                  Within empirical IDRiD dev reference bounds (note: additive Gaussian noise
                  elevates Laplacian variance and is not isolated by blur checks alone).
                </p>
              )}
            </div>
          </div>

          <div style={{ marginTop: '1rem' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <h3>Preprocessed 512 × 512 Input &amp; Class Activation Map</h3>
              <button type="button" className="btn" onClick={() => setShowCam((v) => !v)}>
                {showCam ? 'Hide CAM Overlay' : 'Show CAM Overlay'}
              </button>
            </div>
            <div className="canvas-pair" style={{ marginTop: '0.5rem' }}>
              <div className="canvas-frame">
                <canvas ref={previewRef} width={512} height={512} />
                <div style={{ fontSize: '0.82rem', marginTop: '0.4rem' }}>
                  Preprocessed 512 × 512 RGB (FOV cropped &amp; padded)
                </div>
              </div>
              {showCam && (
                <div className="canvas-frame">
                  <canvas ref={camRef} width={512} height={512} />
                  <div style={{ fontSize: '0.82rem', marginTop: '0.4rem' }}>
                    Exact Grade {result.predGrade} CAM —{' '}
                    <strong>attention map, not lesion localisation</strong> (16×16 resolution)
                  </div>
                </div>
              )}
            </div>
          </div>

          <div className="alert alert-warn" style={{ marginTop: '1rem' }}>
            <strong>Model Limitations:</strong> Trained on 323 IDRiD images (Grade 1 n=18 overall in
            dev pool). Does not diagnose DR, does not establish clinical gradability, conformal
            guarantees are NOT RUN, and severe Gaussian noise can produce over-confident errors.
          </div>
        </section>
      )}
    </div>
  );
}
