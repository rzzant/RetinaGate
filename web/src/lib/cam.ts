import { TARGET_SIZE } from './preprocess';

function infernoStop(t: number): [number, number, number] {
  const stops: Array<[number, number, number]> = [
    [0, 0, 4],
    [40, 11, 84],
    [101, 21, 110],
    [159, 42, 99],
    [212, 72, 66],
    [245, 125, 21],
    [250, 193, 39],
    [252, 255, 164],
  ];
  const clamped = Math.max(0, Math.min(1, t));
  const scaled = clamped * (stops.length - 1);
  const idx = Math.min(stops.length - 2, Math.floor(scaled));
  const frac = scaled - idx;
  const c0 = stops[idx];
  const c1 = stops[idx + 1];
  return [
    Math.round(c0[0] + frac * (c1[0] - c0[0])),
    Math.round(c0[1] + frac * (c1[1] - c0[1])),
    Math.round(c0[2] + frac * (c1[2] - c0[2])),
  ];
}

export function renderCamOverlayImageData(
  baseRgba512: ImageData,
  camMaps: number[],
  classIdx: number,
  alpha = 0.45,
): ImageData {
  const w = TARGET_SIZE;
  const h = TARGET_SIZE;
  const grid = 16;
  const offset = classIdx * grid * grid;

  // Extract ReLU 16x16 CAM
  const cam16 = new Float32Array(grid * grid);
  for (let i = 0; i < grid * grid; i += 1) {
    cam16[i] = Math.max(0, camMaps[offset + i] ?? 0);
  }

  // Bilinear upsample 16x16 -> 512x512 inside FOV mask
  const upsampled = new Float32Array(w * h);
  let minVal = Infinity;
  let maxVal = -Infinity;
  const src = baseRgba512.data;

  for (let y = 0; y < h; y += 1) {
    const gy = ((y + 0.5) * grid) / h - 0.5;
    const y0 = Math.max(0, Math.min(grid - 1, Math.floor(gy)));
    const y1 = Math.max(0, Math.min(grid - 1, y0 + 1));
    const wy = Math.max(0, Math.min(1, gy - y0));

    for (let x = 0; x < w; x += 1) {
      const idx = y * w + x;
      const p = idx * 4;
      const maxCh = Math.max(src[p], src[p + 1], src[p + 2]);
      if (maxCh <= 8) continue;

      const gx = ((x + 0.5) * grid) / w - 0.5;
      const x0 = Math.max(0, Math.min(grid - 1, Math.floor(gx)));
      const x1 = Math.max(0, Math.min(grid - 1, x0 + 1));
      const wx = Math.max(0, Math.min(1, gx - x0));

      const v00 = cam16[y0 * grid + x0];
      const v01 = cam16[y0 * grid + x1];
      const v10 = cam16[y1 * grid + x0];
      const v11 = cam16[y1 * grid + x1];
      const val =
        (1 - wy) * ((1 - wx) * v00 + wx * v01) + wy * ((1 - wx) * v10 + wx * v11);

      upsampled[idx] = val;
      if (val < minVal) minVal = val;
      if (val > maxVal) maxVal = val;
    }
  }

  const out = new Uint8ClampedArray(src.length);
  const span = maxVal - minVal;
  for (let i = 0; i < w * h; i += 1) {
    const p = i * 4;
    const maxCh = Math.max(src[p], src[p + 1], src[p + 2]);
    if (maxCh <= 8 || span <= 1e-8) {
      out[p] = src[p];
      out[p + 1] = src[p + 1];
      out[p + 2] = src[p + 2];
      out[p + 3] = 255;
    } else {
      const norm = Math.max(0, Math.min(1, (upsampled[i] - minVal) / span));
      const [hr, hg, hb] = infernoStop(norm);
      out[p] = Math.round((1 - alpha) * src[p] + alpha * hr);
      out[p + 1] = Math.round((1 - alpha) * src[p + 1] + alpha * hg);
      out[p + 2] = Math.round((1 - alpha) * src[p + 2] + alpha * hb);
      out[p + 3] = 255;
    }
  }
  return new ImageData(out, w, h);
}
