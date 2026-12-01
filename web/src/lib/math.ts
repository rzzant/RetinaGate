export const DR_GRADE_NAMES = [
  'Grade 0 — No apparent DR',
  'Grade 1 — Mild NPDR',
  'Grade 2 — Moderate NPDR',
  'Grade 3 — Severe NPDR',
  'Grade 4 — Proliferative DR',
] as const;

export function softmax(logits: number[], temperature = 1.0): number[] {
  if (temperature <= 0 || !Number.isFinite(temperature)) {
    throw new Error(`Invalid temperature: ${temperature}`);
  }
  const scaled = logits.map((v) => v / temperature);
  const maxVal = Math.max(...scaled);
  const exps = scaled.map((v) => Math.exp(v - maxVal));
  const sum = exps.reduce((acc, v) => acc + v, 0);
  return exps.map((v) => v / sum);
}

export function referableProbability(probs: number[]): number {
  if (probs.length !== 5) {
    throw new Error(`Expected 5 class probabilities, got ${probs.length}`);
  }
  const sum = probs[2] + probs[3] + probs[4];
  return Math.max(0, Math.min(1, sum));
}

export function referableUncertainty(pReferable: number): number {
  const p = Math.max(0, Math.min(1, pReferable));
  return 1 - Math.abs(2 * p - 1);
}

export function maxProbUncertainty(probs: number[]): number {
  const maxP = Math.max(...probs);
  return Math.max(0, Math.min(1, 1 - maxP));
}

export function predictiveEntropyNorm(probs: number[]): number {
  const eps = 1e-12;
  const clamped = probs.map((p) => Math.max(eps, Math.min(1, p)));
  const total = clamped.reduce((a, b) => a + b, 0);
  const norm = clamped.map((p) => p / total);
  const ent = -norm.reduce((acc, p) => acc + p * Math.log(p), 0);
  return Math.max(0, Math.min(1, ent / Math.log(probs.length)));
}

export function argmax(values: number[]): number {
  let bestIdx = 0;
  let bestVal = values[0];
  for (let i = 1; i < values.length; i += 1) {
    if (values[i] > bestVal) {
      bestVal = values[i];
      bestIdx = i;
    }
  }
  return bestIdx;
}

export function diffStats(
  arrA: number[],
  arrB: number[],
): { maxAbsDiff: number; meanAbsDiff: number } {
  let maxAbs = 0;
  let sumAbs = 0;
  for (let i = 0; i < arrA.length; i += 1) {
    const d = Math.abs(arrA[i] - arrB[i]);
    if (d > maxAbs) maxAbs = d;
    sumAbs += d;
  }
  return { maxAbsDiff: maxAbs, meanAbsDiff: sumAbs / Math.max(1, arrA.length) };
}
