import assert from 'node:assert/strict';
import test from 'node:test';
import {
  argmax,
  diffStats,
  maxProbUncertainty,
  predictiveEntropyNorm,
  referableProbability,
  referableUncertainty,
  softmax,
} from '../src/lib/math.ts';

test('softmax temperature scaling sums to 1 and softens logits', () => {
  const logits = [3.0, 0.5, -1.0, -2.0, -2.5];
  const raw = softmax(logits, 1.0);
  const scaled = softmax(logits, 1.5);
  assert.ok(Math.abs(raw.reduce((a, b) => a + b, 0) - 1.0) < 1e-12);
  assert.ok(Math.abs(scaled.reduce((a, b) => a + b, 0) - 1.0) < 1e-12);
  assert.ok(scaled[0] < raw[0]);
  assert.equal(argmax(logits), 0);
});

test('referable probability and uncertainty scores behave cleanly', () => {
  const probsConfidentNeg = [0.9, 0.05, 0.03, 0.01, 0.01];
  const pRefNeg = referableProbability(probsConfidentNeg);
  assert.ok(Math.abs(pRefNeg - 0.05) < 1e-12);
  assert.ok(Math.abs(referableUncertainty(pRefNeg) - 0.1) < 1e-12);

  const uniform = [0.2, 0.2, 0.2, 0.2, 0.2];
  assert.ok(Math.abs(maxProbUncertainty(uniform) - 0.8) < 1e-12);
  assert.ok(Math.abs(predictiveEntropyNorm(uniform) - 1.0) < 1e-12);

  const d = diffStats([1.0, 2.0], [1.05, 2.0]);
  assert.ok(Math.abs(d.maxAbsDiff - 0.05) < 1e-12);
});
