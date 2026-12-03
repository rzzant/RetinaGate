import type { EvidenceBundle } from '../lib/types';

export type PageId = 'home' | 'try' | 'evidence' | 'method';

interface HomePageProps {
  bundle: EvidenceBundle;
  onNavigate: (page: PageId) => void;
}

export function HomePage({ bundle, onNavigate }: HomePageProps) {
  const m3b = bundle.m3_comparison.exp_b_finetuned_efficientnet_b0;
  const nestedCal = bundle.m6_calibration.nested_calibrated_oof;
  const primarySel = bundle.m6_selective_curves.referable_boundary;

  return (
    <div>
      <section className="card">
        <h1>RetinaGate: Quality-Aware Selective Prediction for Fundus Research Estimates</h1>
        <p>
          RetinaGate investigates whether a retinal image model can recognise degraded or
          uncertain inputs and abstain instead of emitting confident errors on diabetic
          retinopathy (DR) severity estimation.
        </p>
        <div className="alert alert-warn">
          <strong>Research Tool Only:</strong> Outputs are experimental DR research estimates
          (Sections 1–4 development OOF, `N = 403`; M8 held-out evaluation completed once and
          frozen, no rerun). RetinaGate does not diagnose disease, is not cleared for patient
          care, and does not guide medical decisions.
        </div>
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.75rem', marginTop: '0.75rem' }}>
          <button
            type="button"
            className="btn btn-primary"
            onClick={() => onNavigate('try')}
          >
            Try Browser-Local Inference
          </button>
          <button type="button" className="btn" onClick={() => onNavigate('evidence')}>
            Inspect Dev &amp; M8 Evidence
          </button>
          <button type="button" className="btn" onClick={() => onNavigate('method')}>
            Method, Data &amp; Limitations
          </button>
        </div>
      </section>

      <section className="grid-3" aria-label="Verified Development Summary">
        <div className="metric-box">
          <div className="metric-label">Dev OOF Referable AUROC (N=403)</div>
          <div className="metric-val">{m3b.referable_auroc.toFixed(4)}</div>
          <div className="metric-sub">
            95% CI [{m3b.referable_auroc_ci95.ci_low.toFixed(4)},{' '}
            {m3b.referable_auroc_ci95.ci_high.toFixed(4)}] · Non-confirmatory
          </div>
        </div>
        <div className="metric-box">
          <div className="metric-label">Nested Selective Risk / Coverage</div>
          <div className="metric-val">
            {(primarySel.nested_oof_selective_risk * 100).toFixed(2)}% @{' '}
            {(primarySel.nested_oof_coverage * 100).toFixed(1)}%
          </div>
          <div className="metric-sub">
            AURC {primarySel.aurc.toFixed(4)} · Threshold{' '}
            {primarySel.threshold_median.toFixed(4)}
          </div>
        </div>
        <div className="metric-box">
          <div className="metric-label">Browser ONNX Asset (FP32)</div>
          <div className="metric-val">{bundle.m7_onnx.onnx_size_mib.toFixed(2)} MiB</div>
          <div className="metric-sub">
            In-browser WASM (`onnxruntime-web 1.31.1`) · Top-Class ECE{' '}
            {nestedCal.ece_top_class.ece.toFixed(4)}
          </div>
        </div>
      </section>

      <section className="card">
        <h2>Key Safeguards &amp; Honest Status</h2>
        <ul>
          <li>
            <strong>100% Browser-Local Inference:</strong> Uploaded fundus images remain strictly
            in browser memory (`Float32Array` to WebAssembly worker) with zero server uploads
            and zero storage persistence.
          </li>
          <li>
            <strong>Honest Model &amp; Protocol Disclosure:</strong> Evaluates the implemented
            5-class weighted cross-entropy EfficientNet-B0 (`M3 Exp B`, Fold 3 lowest-loss
            checkpoint; CORAL not implemented/evaluated, `coral_evaluated = false`). Conformal
            prediction is marked{' '}
            <strong>{bundle.m6_calibration.conformal_prediction.status}</strong>.
          </li>
          <li>
            <strong>Held-Out M8 Evaluation (Completed Once &amp; Frozen):</strong> Primary test
            (`N = {bundle.dataset.primary_test_count}`) and official sensitivity evaluation (`N ={' '}
            {bundle.dataset.official_test_sensitivity_count}`) completed once; M8 results are
            frozen with no rerun (see Evidence Section 5).
          </li>
        </ul>
      </section>
    </div>
  );
}
