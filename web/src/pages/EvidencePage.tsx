import { useState } from 'react';
import type { EvidenceBundle } from '../lib/types';

interface EvidencePageProps {
  bundle: EvidenceBundle;
}

const CORRUPTION_LABELS: Record<string, string> = {
  gaussian_blur: 'Gaussian Blur',
  motion_blur: 'Motion Blur',
  defocus: 'Defocus Blur',
  under_exposure: 'Under-Exposure',
  over_exposure: 'Over-Exposure',
  low_contrast: 'Low Contrast',
  synthetic_glare: 'Synthetic Glare',
  additive_noise: 'Additive Gaussian Noise',
  jpeg_compression: 'JPEG Compression',
  partial_occlusion: 'Partial Occlusion Band',
};

export function EvidencePage({ bundle }: EvidencePageProps) {
  const [selectedFamily, setSelectedFamily] = useState<string>('additive_noise');
  const m3b = bundle.m3_comparison.exp_b_finetuned_efficientnet_b0;
  const cal = bundle.m6_calibration;
  const rawCal = cal.raw;
  const nestedCal = cal.nested_calibrated_oof;
  const calCi = cal.bootstrap_2000_ci.calibrated_nested;
  const curves = bundle.m6_selective_curves;
  const primaryCurve = curves.referable_boundary;

  const cleanCond = bundle.m5_summary.conditions.clean.calibrated_nested_primary;
  const sevRows = [1, 2, 3, 4, 5].map((s) => {
    const key = `${selectedFamily}_s${s}`;
    return { sev: s, key, metrics: bundle.m5_summary.conditions[key].calibrated_nested_primary };
  });

  // Simple SVG path helper for Risk-Coverage chart (width=520, height=220)
  const rcPath = (pts: Array<{ coverage: number; selective_risk: number }>) => {
    const padL = 42;
    const w = 460;
    const h = 175;
    return pts
      .filter((p) => p.coverage >= 0.05)
      .map((p, idx) => {
        const x = padL + p.coverage * w;
        const y = 12 + h - Math.min(0.14, p.selective_risk) * (h / 0.14);
        return `${idx === 0 ? 'M' : 'L'}${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(' ');
  };

  return (
    <div>
      <section className="card">
        <h1>Development Evidence Summary (Non-Confirmatory)</h1>
        <div className="alert alert-warn">
          <strong>Development-Set Evidence Only (`N = 403` Pooled/Nested OOF):</strong> The tables
          in Sections 1–4 summarize 5-fold pooled/nested OOF evaluation across the 403-image
          effective training pool (`M3 Exp B`, `coral_evaluated = false`) and are{' '}
          <strong>not standalone metrics of the shipped Fold-3 checkpoint (`fold_3_best.pt`)</strong>.
          Calibration temperature (`T`) and threshold (`&tau;`) come from pooled/nested OOF logits
          and are approximate for single-fold Fold 3. Conformal prediction is{' '}
          <strong>NOT RUN</strong>; one-shot held-out M8 evaluation has completed and is summarized
          below (see <code>docs/M8_TEST_RESULTS.md</code>).
        </div>

        <h2>1. Approved Model &amp; Calibration Metrics (`N = 403`)</h2>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Metric</th>
                <th>Raw / OOF Value</th>
                <th>Nested Calibrated (`T_f`) [95% CI]</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>Referable DR AUROC (grade &ge; 2)</td>
                <td>{m3b.referable_auroc.toFixed(4)}</td>
                <td>
                  {m3b.referable_auroc.toFixed(4)} [{m3b.referable_auroc_ci95.ci_low.toFixed(4)},{' '}
                  {m3b.referable_auroc_ci95.ci_high.toFixed(4)}]
                </td>
              </tr>
              <tr>
                <td>5-Class Quadratic Weighted Kappa (QWK)</td>
                <td>{m3b.qwk.toFixed(4)}</td>
                <td>5-Class Accuracy {m3b.accuracy.toFixed(4)} · Macro F1 {m3b.macro_f1.toFixed(4)}</td>
              </tr>
              <tr>
                <td>Multiclass NLL</td>
                <td>{rawCal.nll_multiclass.toFixed(4)}</td>
                <td>
                  {nestedCal.nll_multiclass.toFixed(4)} [
                  {calCi.nll_multiclass.ci_low.toFixed(4)}, {calCi.nll_multiclass.ci_high.toFixed(4)}]
                </td>
              </tr>
              <tr>
                <td>Top-Class ECE (10 equal-mass bins)</td>
                <td>{rawCal.ece_top_class.ece.toFixed(4)}</td>
                <td>
                  {nestedCal.ece_top_class.ece.toFixed(4)} [{calCi.ece_top_class.ci_low.toFixed(4)}
                  , {calCi.ece_top_class.ci_high.toFixed(4)}]
                </td>
              </tr>
              <tr>
                <td>Referable Binary ECE (10 equal-mass bins)</td>
                <td>{rawCal.ece_referable.ece.toFixed(4)}</td>
                <td>
                  {nestedCal.ece_referable.ece.toFixed(4)} [
                  {calCi.ece_referable.ci_low.toFixed(4)}, {calCi.ece_referable.ci_high.toFixed(4)}]
                  {' '}(did not improve over raw)
                </td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>

      <section className="card">
        <h2>2. Image-Level Nested LOFO Risk–Coverage Curves</h2>
        <p>
          Comparing all uncertainty scores evaluated out-of-fold at image level (`T_f`, threshold{' '}
          &tau;_f fit on training folds only; patient/fellow-eye separation is not guaranteed
          because IDRiD lacks patient IDs). Primary `referable_boundary` achieves{' '}
          <strong>AURC {primaryCurve.aurc.toFixed(4)}</strong>, nested coverage{' '}
          <strong>{(primaryCurve.nested_oof_coverage * 100).toFixed(1)}%</strong>, and nested
          selective risk <strong>{(primaryCurve.nested_oof_selective_risk * 100).toFixed(2)}%</strong>.
        </p>
        <div className="grid-2" style={{ alignItems: 'center' }}>
          <svg
            viewBox="0 0 520 220"
            role="img"
            aria-label="Development OOF Risk-Coverage SVG Chart"
            style={{ width: '100%', background: '#ffffff', border: '1px solid #cbd5e1', borderRadius: 8 }}
          >
            <line x1="42" y1="187" x2="502" y2="187" stroke="#64748b" strokeWidth="1" />
            <line x1="42" y1="12" x2="42" y2="187" stroke="#64748b" strokeWidth="1" />
            <text x="270" y="210" fontSize="11" textAnchor="middle" fill="#334155">
              Coverage (0 to 1.0)
            </text>
            <text x="14" y="100" fontSize="11" textAnchor="middle" transform="rotate(-90 14 100)" fill="#334155">
              Selective Risk (0–0.14)
            </text>
            <path d={rcPath(curves.max_prob_complement.curve)} fill="none" stroke="#b45309" strokeWidth="2" />
            <path d={rcPath(curves.predictive_entropy_norm.curve)} fill="none" stroke="#7c3aed" strokeWidth="2" />
            <path d={rcPath(curves.referable_boundary.curve)} fill="none" stroke="#0f766e" strokeWidth="2.5" />
          </svg>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Uncertainty Score</th>
                  <th>AURC</th>
                  <th>Nested Cov</th>
                  <th>Nested Risk</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(curves).map(([name, c]) => (
                  <tr key={name}>
                    <td><code>{name}</code></td>
                    <td>{c.aurc.toFixed(4)}</td>
                    <td>{(c.nested_oof_coverage * 100).toFixed(1)}%</td>
                    <td>{(c.nested_oof_selective_risk * 100).toFixed(2)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </section>

      <section className="card">
        <h2>3. M5 Controlled-Corruption Findings (`403 × 51` OOF Sweep)</h2>
        <p>
          Explore nested-calibrated performance across all 10 synthetic 512 px corruption families
          (`2,000`-resample paired stratified bootstrap CIs). Notable negative findings: mild `s1`
          blur is attenuated at 512 px, `partial_occlusion` leaves AUROC nearly flat (`0.9724` at
          `s5`), and severe `additive_noise` triggers over-confident errors (selective risk jumps to
          `44.6%–48.5%` on answered images).
        </p>
        <div style={{ marginBottom: '0.75rem' }}>
          <label htmlFor="family-select" style={{ fontWeight: 600, marginRight: '0.6rem' }}>
            Corruption Family:
          </label>
          <select
            id="family-select"
            value={selectedFamily}
            onChange={(e) => setSelectedFamily(e.target.value)}
            style={{ padding: '0.4rem 0.65rem', borderRadius: 6, border: '1px solid #94a3b8' }}
          >
            {Object.entries(CORRUPTION_LABELS).map(([k, lbl]) => (
              <option key={k} value={k}>
                {lbl}
              </option>
            ))}
          </select>
        </div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Severity</th>
                <th>Referable AUROC [95% CI]</th>
                <th>Accuracy</th>
                <th>Ref ECE</th>
                <th>Cov (u &le; 0.258)</th>
                <th>Sel Risk (u &le; 0.258)</th>
                <th>AURC</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td><strong>Clean (s0)</strong></td>
                <td>
                  {cleanCond.referable_auroc.point.toFixed(4)} [
                  {cleanCond.referable_auroc.ci_low.toFixed(4)},{' '}
                  {cleanCond.referable_auroc.ci_high.toFixed(4)}]
                </td>
                <td>{cleanCond.accuracy.point.toFixed(4)}</td>
                <td>{cleanCond.ece_referable.point.toFixed(4)}</td>
                <td>{(cleanCond.exploratory_coverage.point * 100).toFixed(1)}%</td>
                <td>{(cleanCond.exploratory_selective_risk.point * 100).toFixed(2)}%</td>
                <td>{cleanCond.aurc.point.toFixed(4)}</td>
              </tr>
              {sevRows.map(({ sev, key, metrics }) => (
                <tr key={key}>
                  <td>s{sev}</td>
                  <td>
                    {metrics.referable_auroc.point.toFixed(4)} [
                    {metrics.referable_auroc.ci_low.toFixed(4)},{' '}
                    {metrics.referable_auroc.ci_high.toFixed(4)}]
                  </td>
                  <td>{metrics.accuracy.point.toFixed(4)}</td>
                  <td>{metrics.ece_referable.point.toFixed(4)}</td>
                  <td>{(metrics.exploratory_coverage.point * 100).toFixed(1)}%</td>
                  <td>
                    {(metrics.exploratory_selective_risk.point * 100).toFixed(2)}%
                    {metrics.exploratory_selective_risk.n_undefined_resamples
                      ? ` (n=${metrics.exploratory_selective_risk.n_valid_resamples}/2000)`
                      : ''}
                  </td>
                  <td>{metrics.aurc.point.toFixed(4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section className="card">
        <h2>
          4. Development Success &amp; Failure Gallery (IDRiD, Porwal et al., DOI 10.21227/H25W98,
          CC BY 4.0, Fold 3)
        </h2>
        <p>
          Parameter-randomisation sanity check passed (`n=8` Fold-3 images): Pearson{' '}
          <code>|r|</code> dropped from <code>1.000</code> to{' '}
          <strong>
            {bundle.m7_explainability.parameter_randomisation_sanity_check.classifier_head_randomised.mean_abs_pearson_r.toFixed(
              3,
            )}
          </strong>{' '}
          (classifier head randomised) and{' '}
          <strong>
            {bundle.m7_explainability.parameter_randomisation_sanity_check.full_network_randomised.mean_abs_pearson_r.toFixed(
              3,
            )}
          </strong>{' '}
          (full network randomised; top-20% IoU{' '}
          <code>
            {bundle.m7_explainability.parameter_randomisation_sanity_check.full_network_randomised.mean_top20_iou.toFixed(
              3,
            )}
          </code>
          ). All overlays below are <strong>attention maps, not lesion localisation</strong>.
        </p>
        <div className="grid-2">
          {bundle.m7_explainability.development_gallery.map((g) => (
            <div key={g.slot} className="metric-box">
              <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '0.4rem' }}>
                <strong>
                  {g.canonical_id} ({g.corruption_family} s{g.severity})
                </strong>
                <span className={`badge ${g.abstained ? 'badge-abstain' : 'badge-answer'}`}>
                  {g.abstained ? 'ABSTAIN' : 'ANSWER'} · {g.referable_correct ? 'OK' : 'ERROR'}
                </span>
              </div>
              <div className="canvas-pair">
                <div className="canvas-frame">
                  <img src={g.orig_url} alt={`${g.canonical_id} original`} width={220} height={220} />
                </div>
                <div className="canvas-frame">
                  <img
                    src={g.cam_url}
                    alt={`${g.canonical_id} attention map, not lesion localisation`}
                    width={220}
                    height={220}
                  />
                </div>
              </div>
              <div className="metric-sub" style={{ marginTop: '0.45rem' }}>
                True G{g.true_dr_grade} → Pred G{g.pred_dr_grade} · P(ref)=
                {(g.calibrated_p_referable * 100).toFixed(1)}% · u={g.uncertainty_referable.toFixed(3)}{' '}
                · {g.attention_label}
              </div>
            </div>
          ))}
        </div>
      </section>

      <section className="card">
        <h2>5. Held-Out M8 Test Results (One-Shot Locked Evaluation)</h2>
        <div className="alert alert-warn">
          <strong>Research-Only Demonstration Notice:</strong> RetinaGate is an educational /
          research engineering project. It is <strong>not</strong> medical-device validated, does{' '}
          <strong>not</strong> diagnose disease, and is not for clinical diagnosis, screening, or
          patient care. Synthetic corruptions test specific perturbation axes only and do not
          establish real-world out-of-distribution robustness.
        </div>
        <p className="muted" style={{ marginTop: 0 }}>
          Completed once under <code>results/m8_test_lock.json</code> (git SHA{' '}
          <code>8ac2a8be</code>, frozen Fold-3 checkpoint, <code>T = 1.1346</code>,{' '}
          <code>seed = 2026</code>, max clean PyTorch vs ONNX diff <code>2.480e-05</code>,
          conformal prediction <code>NOT RUN</code>; see <code>docs/M8_TEST_RESULTS.md</code>).
        </p>
        <div className="grid-2">
          <div className="metric-box">
            <div className="metric-title">Primary Clean Test (N = 102)</div>
            <div className="metric-val">AUROC 0.9296</div>
            <div className="metric-sub">
              95% CI [0.8714, 0.9760] · AUPRC 0.9688 · Sens 0.8254 (52/63) · Spec 1.0000 (39/39) ·
              Sens@Spec90 0.8889 · QWK 0.6757 · Acc 0.6176 · Macro F1 0.5011
            </div>
            <div className="metric-sub" style={{ marginTop: '0.35rem' }}>
              Selective (referable_boundary): cov 0.6961 (71/102), risk 0.0704 (5/71), AURC 0.0461,
              quality flag 0.1569.
            </div>
          </div>
          <div className="metric-box">
            <div className="metric-title">Sensitivity Clean Test (N = 103, +IDRiD_064)</div>
            <div className="metric-val">AUROC 0.9283</div>
            <div className="metric-sub">
              95% CI [0.8690, 0.9744] · AUPRC 0.9681 · Sens 0.8125 (52/64) · Spec 1.0000 (39/39) ·
              Sens@Spec90 0.8750 · QWK 0.6681 · Acc 0.6117 · Macro F1 0.4880
            </div>
            <div className="metric-sub" style={{ marginTop: '0.35rem' }}>
              Selective (referable_boundary): cov 0.6893 (71/103), risk 0.0704 (5/71), AURC 0.0479,
              quality flag 0.1553.
            </div>
          </div>
        </div>
        <div className="metric-box" style={{ marginTop: '0.75rem' }}>
          <div className="metric-title">Observed Test Failure Modes &amp; Calibration Trade-Offs</div>
          <div className="metric-sub">
            • <strong>Temperature Scaling (T = 1.1346):</strong> Improved multiclass NLL (1.0631 →
            1.0349 primary; 1.0878 → 1.0571 sensitivity) and top-class ECE (0.1651 → 0.1541), but
            slightly worsened binary referable ECE (0.0990 → 0.1043 primary; 0.0909 → 0.0964
            sensitivity).
            <br />• <strong>Severe-Grade Under-Staging:</strong> Multiclass recall remained low on
            Grade 3 (0.1667, 3/18 primary; 0.1579, 3/19 sensitivity) and Grade 4 (0.2308, 3/13 on
            both partitions).
            <br />• <strong>Synthetic Additive Noise Failure (N = 102):</strong> Across 50
            synthetic settings, <code>additive_noise</code> s3–s5 collapsed referable AUROC
            (0.4367–0.5024) and rebounded selective coverage (0.3627–0.4706) with high risk
            (0.3684–0.4595), while quality heuristics flagged only 8.8%–16.7% (s4 hit an
            all-negative ROC sentinel with Sens@Spec90 = 0.0 and JSON <code>null</code> threshold).
          </div>
        </div>
      </section>
    </div>
  );
}
