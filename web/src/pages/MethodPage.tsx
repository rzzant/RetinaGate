import type { EvidenceBundle } from '../lib/types';

interface MethodPageProps {
  bundle: EvidenceBundle;
}

export function MethodPage({ bundle }: MethodPageProps) {
  const ds = bundle.dataset;
  const onnx = bundle.m7_onnx;
  const pol = bundle.frozen_policy;

  return (
    <div>
      <section className="card">
        <h1>Method, Data &amp; Limitations</h1>
        <h2>1. Canonical Dataset &amp; Leakage Controls</h2>
        <p>
          <strong>Dataset &amp; Gallery Attribution:</strong> {ds.source} — Porwal et al.,{' '}
          <em>Indian Diabetic Retinopathy Image Dataset (IDRiD)</em>, DOI{' '}
          <code>10.21227/H25W98</code>, licensed under <code>CC BY 4.0</code>. Development gallery
          images (`results/m7_gallery/`) originate strictly from IDRiD Fold-3 development split
          with full attribution; original resolution is 4288 × 2848; no private or restricted
          cohorts are used.
        </p>
        <ul>
          <li>
            <strong>Effective Development Pool (`N = {ds.effective_train_count}`):</strong> Derived from{' '}
            {ds.official_train_count} official training images after excluding {ds.excluded_train_count}{' '}
            cross-split or within-train exact/near-duplicate pairs (`configs/idrid_exclusion_manifest.json`).
          </li>
          <li>
            <strong>Locked Test Partitions:</strong> Primary Test (`N = {ds.primary_test_count}`,
            excluding cross-split duplicate `test/IDRiD_064`) and Official Sensitivity Test (`N ={' '}
            {ds.official_test_sensitivity_count}`) remain strictly locked until M8 authorization.
          </li>
          <li>
            <strong>Preprocessing (512 &times; 512):</strong> Black-margin FOV crop (max(R,G,B) &gt; 8,
            min foreground `5%`), centered square zero-padding, bilinear resize to `512 × 512`, and
            ImageNet normalization.
          </li>
        </ul>
      </section>

      <section className="card">
        <h2>2. Architecture, Protocol Deviations &amp; Deployment Artifacts</h2>
        <ul>
          <li>
            <strong>Head Selection Deviation (CORAL vs. 5-Class Weighted CE):</strong> Pre-registered
            Section 3 proposed an ordinal CORAL head, which was never trained in M3. M5, M6, and M7
            evaluate the actual fine-tuned EfficientNet-B0 5-class weighted CE model (`M3 Exp B`,{' '}
            <code>coral_evaluated = false</code>), deriving{' '}
            <code>P(referable) = sum(softmax(logits / T)[2:])</code>.
          </li>
          <li>
            <strong>Single-Checkpoint Export Without Retraining:</strong> Consistent with the
            no-retrain fast-path rule, M7 exports <code>{onnx.checkpoint_path}</code> (Fold 3,
            lowest CV validation CE loss `0.7425`, SHA-256 <code>{onnx.checkpoint_sha256.slice(0, 12)}</code>
            ) directly to FP32 ONNX (`{onnx.onnx_filename}`, <strong>{onnx.onnx_size_mib.toFixed(3)} MiB</strong>,
            opset {onnx.opset_version}, SHA-256 <code>{onnx.onnx_sha256.slice(0, 12)}</code>). Fits
            the 25 MiB static asset budget; quantization is deferred.
          </li>
          <li>
            <strong>Calibration &amp; Selective Policy (`configs/m6_frozen_policy.json`):</strong>{' '}
            Scalar temperature <code>T = {pol.calibration.frozen_temperature_T.toFixed(4)}</code>,
            primary score <code>{pol.selective_prediction.primary_score}</code>, frozen nested-median
            threshold <code>&tau; = {pol.selective_prediction.frozen_threshold_nested_median.toFixed(4)}</code>.
          </li>
          <li>
            <strong>Conformal Prediction Status:</strong>{' '}
            <strong>{bundle.m6_calibration.conformal_prediction.status}</strong> (deferred in M6
            fast-path scope; no empirical set coverage guarantees are claimed).
          </li>
        </ul>
      </section>

      <section className="card">
        <h2>3. Browser Privacy &amp; Offline Execution</h2>
        <ul>
          <li>
            All inference executes client-side via <code>onnxruntime-web 1.31.1</code> WebAssembly
            inside a dedicated Web Worker using same-origin static files only.
          </li>
          <li>
            Strict Content Security Policy restricts page-initiated scripts, connections, and embeds
            to the same origin in compliant browsers (supplemented by offline network-audit tests;
            browser extensions operate outside page CSP). User images and input tensors remain strictly
            in transient browser RAM (`Float32Array`) and are never sent over the network or written
            to IndexedDB / Web Storage.
          </li>
        </ul>
      </section>

      <section className="card">
        <h2>4. Known Limitations (Honest Assessment)</h2>
        <ul>
          <li>
            <strong>Fellow-Eye Correlation:</strong> IDRiD lacks patient and eye laterality IDs; 5-fold
            CV estimates may be optimistic.
          </li>
          <li>
            <strong>Grade 1 Small Sample:</strong> Only 18 Grade 1 images exist in the 403-image
            effective training pool (and 5 in test).
          </li>
          <li>
            <strong>Nested Referable ECE:</strong> Temperature scaling reduced 5-class NLL and top-class
            ECE, but nested referable binary ECE (`0.0490 → 0.0498`) did not improve.
          </li>
          <li>
            <strong>Severe Additive Noise Failure:</strong> Synthetic Gaussian noise elevates
            Laplacian edge variance and induces confident mispredictions on answered samples (`selective risk 0.45–0.48`), defeating uncertainty-only abstention and simple blur rules.
          </li>
          <li>
            <strong>Coarse Attention Maps:</strong> 16 × 16 CAM visualisations are coarse regional
            evidence overlays, not lesion localisation or clinical explanation.
          </li>
        </ul>
      </section>
    </div>
  );
}
