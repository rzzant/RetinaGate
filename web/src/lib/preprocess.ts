import type { BrowserQualityDiagnostics } from './types';

export const IMAGENET_MEAN: [number, number, number] = [0.485, 0.456, 0.406];
export const IMAGENET_STD: [number, number, number] = [0.229, 0.224, 0.225];
export const TARGET_SIZE = 512;

export function cropBoundsFromRgb(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  threshold = 8,
  minFgFraction = 0.05,
): { x0: number; y0: number; cropW: number; cropH: number; side: number } {
  let minX = width;
  let maxX = -1;
  let minY = height;
  let maxY = -1;
  let fgCount = 0;

  for (let y = 0; y < height; y += 1) {
    const rowOffset = y * width * 4;
    for (let x = 0; x < width; x += 1) {
      const idx = rowOffset + x * 4;
      const maxCh = Math.max(rgba[idx], rgba[idx + 1], rgba[idx + 2]);
      if (maxCh > threshold) {
        fgCount += 1;
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }

  const total = width * height;
  const fgFraction = total > 0 ? fgCount / total : 0;
  if (fgFraction < minFgFraction || maxX < minX || maxY < minY) {
    const side = Math.max(width, height);
    return { x0: 0, y0: 0, cropW: width, cropH: height, side };
  }

  const cropW = maxX - minX + 1;
  const cropH = maxY - minY + 1;
  return {
    x0: minX,
    y0: minY,
    cropW,
    cropH,
    side: Math.max(cropW, cropH),
  };
}

export function normalizeRgb512ToNchwFloat32(rgba512: Uint8ClampedArray): Float32Array {
  const hw = TARGET_SIZE * TARGET_SIZE;
  const out = new Float32Array(3 * hw);
  for (let i = 0; i < hw; i += 1) {
    const p = i * 4;
    const r = rgba512[p] / 255.0;
    const g = rgba512[p + 1] / 255.0;
    const b = rgba512[p + 2] / 255.0;
    out[i] = (r - IMAGENET_MEAN[0]) / IMAGENET_STD[0];
    out[hw + i] = (g - IMAGENET_MEAN[1]) / IMAGENET_STD[1];
    out[2 * hw + i] = (b - IMAGENET_MEAN[2]) / IMAGENET_STD[2];
  }
  return out;
}

export function computeQualityFromRgba512(
  rgba512: Uint8ClampedArray,
  bounds?: { blurP05: number; lumaP05: number; lumaP95: number; glareP95: number },
): BrowserQualityDiagnostics {
  const w = TARGET_SIZE;
  const h = TARGET_SIZE;
  const hw = w * h;
  const fovMask = new Uint8Array(hw);
  const green = new Float64Array(hw);
  const gray = new Float64Array(hw);

  let fovCount = 0;
  let borderBright = 0;
  let borderTotal = 0;

  for (let y = 0; y < h; y += 1) {
    for (let x = 0; x < w; x += 1) {
      const idx = y * w + x;
      const p = idx * 4;
      const r = rgba512[p];
      const g = rgba512[p + 1];
      const b = rgba512[p + 2];
      const maxCh = Math.max(r, g, b);
      const isFov = maxCh > 8 ? 1 : 0;
      fovMask[idx] = isFov;
      fovCount += isFov;
      green[idx] = g;
      gray[idx] = 0.299 * r + 0.587 * g + 0.114 * b;

      if (y === 0 || y === h - 1 || x === 0 || x === w - 1) {
        borderTotal += 1;
        borderBright += isFov;
      }
    }
  }

  let lumaSum = 0;
  let underCount = 0;
  let overCount = 0;
  let glareCount = 0;
  let lapSum = 0;
  let lapSqSum = 0;
  let innerCount = 0;

  const margin = 8;
  for (let y = margin; y < h - margin; y += 1) {
    for (let x = margin; x < w - margin; x += 1) {
      const idx = y * w + x;
      // Only include pixels well inside FOV (avoid circular edge gradient artifact)
      if (
        fovMask[idx] === 0 ||
        fovMask[idx - margin] === 0 ||
        fovMask[idx + margin] === 0 ||
        fovMask[idx - margin * w] === 0 ||
        fovMask[idx + margin * w] === 0
      ) {
        continue;
      }
      innerCount += 1;
      const luma = gray[idx];
      lumaSum += luma;
      if (luma < 20) underCount += 1;
      if (luma > 240) overCount += 1;

      const p = idx * 4;
      const maxCh = Math.max(rgba512[p], rgba512[p + 1], rgba512[p + 2]);
      if (maxCh >= 250) glareCount += 1;

      const lap =
        green[idx - w] + green[idx + w] + green[idx - 1] + green[idx + 1] - 4 * green[idx];
      lapSum += lap;
      lapSqSum += lap * lap;
    }
  }

  const denom = Math.max(1, innerCount);
  const meanLuma = lumaSum / denom;
  const lapMean = lapSum / denom;
  const blurLaplacianVarProxy = Math.max(0, lapSqSum / denom - lapMean * lapMean);
  const underexposedFraction = underCount / denom;
  const overexposedFraction = overCount / denom;
  const glareSaturatedFraction = glareCount / denom;
  const fovAreaRatio = fovCount / hw;
  const borderTouchFraction = borderBright / Math.max(1, borderTotal);

  const refBlur = bounds?.blurP05 ?? 476.6;
  const refLowLuma = bounds?.lumaP05 ?? 61.9;
  const refHighLuma = bounds?.lumaP95 ?? 124.4;
  const refGlare = bounds?.glareP95 ?? 0.0587;

  const warnings: string[] = [];
  if (blurLaplacianVarProxy < refBlur * 0.5) {
    warnings.push(
      `Low edge sharpness (Laplacian variance proxy ${blurLaplacianVarProxy.toFixed(1)} < ref p05 ${refBlur.toFixed(0)}); possible blur or defocus.`,
    );
  }
  if (meanLuma < refLowLuma) {
    warnings.push(
      `Dark exposure (mean luma ${meanLuma.toFixed(1)} < dev p05 ${refLowLuma.toFixed(1)}).`,
    );
  } else if (meanLuma > refHighLuma) {
    warnings.push(
      `Bright exposure (mean luma ${meanLuma.toFixed(1)} > dev p95 ${refHighLuma.toFixed(1)}).`,
    );
  }
  if (glareSaturatedFraction > refGlare) {
    warnings.push(
      `Elevated highlight saturation (${(glareSaturatedFraction * 100).toFixed(1)}% > dev p95 ${(refGlare * 100).toFixed(1)}%).`,
    );
  }
  if (fovAreaRatio < 0.25) {
    warnings.push(`Small fundus field-of-view ratio (${(fovAreaRatio * 100).toFixed(1)}%).`);
  }

  return {
    isLearnedGradabilityModel: false,
    fovAreaRatio,
    borderTouchFraction,
    meanLuma,
    underexposedFraction,
    overexposedFraction,
    glareSaturatedFraction,
    blurLaplacianVarProxy,
    warnings,
  };
}

export async function preprocessImageFileInBrowser(
  file: Blob,
  bounds?: { blurP05: number; lumaP05: number; lumaP95: number; glareP95: number },
): Promise<{
  tensor: Float32Array;
  previewRgba512: ImageData;
  quality: BrowserQualityDiagnostics;
  sourceWidth: number;
  sourceHeight: number;
}> {
  const bitmap = await createImageBitmap(file);
  try {
    const srcCanvas = document.createElement('canvas');
    srcCanvas.width = bitmap.width;
    srcCanvas.height = bitmap.height;
    const srcCtx = srcCanvas.getContext('2d');
    if (!srcCtx) throw new Error('2D canvas context unavailable.');
    srcCtx.drawImage(bitmap, 0, 0);
    const srcData = srcCtx.getImageData(0, 0, bitmap.width, bitmap.height);

    const crop = cropBoundsFromRgb(srcData.data, bitmap.width, bitmap.height, 8, 0.05);
    const squareCanvas = document.createElement('canvas');
    squareCanvas.width = crop.side;
    squareCanvas.height = crop.side;
    const sqCtx = squareCanvas.getContext('2d');
    if (!sqCtx) throw new Error('Square 2D canvas context unavailable.');
    sqCtx.fillStyle = '#000000';
    sqCtx.fillRect(0, 0, crop.side, crop.side);
    const dx = Math.floor((crop.side - crop.cropW) / 2);
    const dy = Math.floor((crop.side - crop.cropH) / 2);
    sqCtx.drawImage(
      srcCanvas,
      crop.x0,
      crop.y0,
      crop.cropW,
      crop.cropH,
      dx,
      dy,
      crop.cropW,
      crop.cropH,
    );

    const outCanvas = document.createElement('canvas');
    outCanvas.width = TARGET_SIZE;
    outCanvas.height = TARGET_SIZE;
    const outCtx = outCanvas.getContext('2d');
    if (!outCtx) throw new Error('512x512 2D canvas context unavailable.');
    outCtx.imageSmoothingEnabled = true;
    outCtx.imageSmoothingQuality = 'high';
    outCtx.drawImage(squareCanvas, 0, 0, TARGET_SIZE, TARGET_SIZE);

    const previewRgba512 = outCtx.getImageData(0, 0, TARGET_SIZE, TARGET_SIZE);
    const tensor = normalizeRgb512ToNchwFloat32(previewRgba512.data);
    const quality = computeQualityFromRgba512(previewRgba512.data, bounds);
    return {
      tensor,
      previewRgba512,
      quality,
      sourceWidth: bitmap.width,
      sourceHeight: bitmap.height,
    };
  } finally {
    bitmap.close();
  }
}
