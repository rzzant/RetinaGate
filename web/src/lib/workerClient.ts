import {
  argmax,
  maxProbUncertainty,
  predictiveEntropyNorm,
  referableProbability,
  referableUncertainty,
  softmax,
} from './math';
import type { BrowserQualityDiagnostics, InferenceAnalysisResult } from './types';

class WorkerClient {
  private worker: Worker | null = null;
  private reqId = 0;
  private pending = new Map<
    number,
    { resolve: (val: any) => void; reject: (err: Error) => void }
  >();

  private ensureWorker(): Worker {
    if (!this.worker) {
      this.worker = new Worker(
        new URL('../worker/inferenceWorker.ts', import.meta.url),
        { type: 'module' },
      );
      this.worker.onmessage = (event: MessageEvent) => {
        const data = event.data || {};
        const entry = this.pending.get(data.id);
        if (!entry) return;
        this.pending.delete(data.id);
        if (data.ok) {
          entry.resolve(data);
        } else {
          entry.reject(new Error(data.error || 'Worker inference error'));
        }
      };
      this.worker.onerror = (err) => {
        for (const [, p] of this.pending) {
          p.reject(new Error(err.message || 'Worker runtime failure'));
        }
        this.pending.clear();
      };
    }
    return this.worker;
  }

  private call(payload: Record<string, unknown>, transfer: Transferable[] = []): Promise<any> {
    const worker = this.ensureWorker();
    const id = ++this.reqId;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      worker.postMessage({ id, ...payload }, transfer);
    });
  }

  async initModel(modelUrl = '/models/retinagate_exp_b_fold3_fp32.onnx'): Promise<number> {
    const res = await this.call({ type: 'init', modelUrl });
    return Number(res.loadMs ?? 0);
  }

  async runAudit(): Promise<any> {
    const res = await this.call({ type: 'audit' });
    return res.result;
  }

  async infer(
    tensor: Float32Array,
    quality: BrowserQualityDiagnostics,
    temperatureT: number,
    uncertaintyThreshold: number,
    modelUrl = '/models/retinagate_exp_b_fold3_fp32.onnx',
  ): Promise<InferenceAnalysisResult> {
    // Copy before transfer so caller retains nothing unexpected if detached
    const bufCopy = new Float32Array(tensor);
    const res = await this.call(
      { type: 'infer', modelUrl, tensor: bufCopy },
      [bufCopy.buffer],
    );

    const logits = res.logits as number[];
    const camMaps = res.camMaps as number[];
    const probsRaw = softmax(logits, 1.0);
    const probsCalibrated = softmax(logits, temperatureT);
    const predGrade = argmax(probsCalibrated);
    const referableProbCalibrated = referableProbability(probsCalibrated);
    const uRef = referableUncertainty(referableProbCalibrated);
    const uMax = maxProbUncertainty(probsCalibrated);
    const uEnt = predictiveEntropyNorm(probsCalibrated);
    const decisionLabel = uRef > uncertaintyThreshold ? 'ABSTAIN' : 'ANSWER';
    const referableCall =
      referableProbCalibrated >= 0.5
        ? 'Referable (>= Grade 2)'
        : 'Non-Referable (< Grade 2)';

    return {
      logits,
      probsRaw,
      probsCalibrated,
      predGrade,
      referableProbCalibrated,
      referableUncertainty: uRef,
      maxProbUncertainty: uMax,
      predictiveEntropyNorm: uEnt,
      decisionLabel,
      referableCall,
      camMaps,
      latencyMs: Number(res.latencyMs ?? 0),
      quality,
    };
  }
}

export const workerClient = new WorkerClient();
