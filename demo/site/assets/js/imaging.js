// Photo -> model input, exactly as the reference predict.py prepares it:
//   1. decode to RGB, no colour-profile conversion (PIL ignores embedded profiles too);
//   2. squash the whole photo to 384 x 384 with Pillow's BICUBIC resize (Image.resize), reproduced here bit for bit:
//      Pillow's coefficients, its 22-bit fixed-point sums, its pass order, 8-bit result after each pass;
//   3. divide by 255 and resize to 224 x 224 like torch F.interpolate(mode='bilinear', antialias=True,
//      align_corners=False): the same separable filter, with a triangle kernel, in floating point;
//   4. (the ImageNet mean/std normalisation is inside the ONNX model).
// One difference by design: the browser turns phone photos upright from their EXIF tag (what you see is what the
// model sees); predict.py reads the stored pixels as they are.

export const CACHE_SIDE = 384;
export const INPUT_SIZE = 224;
const MAX_PIXELS = 16e6;      // larger photos are first shrunk by the browser (iOS Safari refuses bigger canvases)

// ------------------------------------------------------------------------------------------------ decoding (page)
function context2d(w, h) {
  if (typeof OffscreenCanvas !== 'undefined') {
    try {
      const ctx = new OffscreenCanvas(w, h).getContext('2d', { willReadFrequently: true });
      if (ctx) return ctx;
    } catch (e) { /* older Safari: use a page canvas */ }
  }
  const c = document.createElement('canvas');
  c.width = w; c.height = h;
  return c.getContext('2d', { willReadFrequently: true });
}

export async function decodeImage(blob) {
  let bmp = null;
  for (const opts of [{ colorSpaceConversion: 'none', premultiplyAlpha: 'none' }, undefined]) {
    try { bmp = await createImageBitmap(blob, opts); break; } catch (e) { /* try the next way */ }
  }
  let src = bmp, w, h;
  if (bmp) { w = bmp.width; h = bmp.height; } else {          // last resort: an <img> element
    const url = URL.createObjectURL(blob);
    try {
      src = new Image();
      src.src = url;
      await src.decode();
      w = src.naturalWidth; h = src.naturalHeight;
    } catch (e) {
      throw new Error('This file could not be read as a photo. Try a JPG, PNG or WebP file.');
    } finally { URL.revokeObjectURL(url); }
  }
  if (!w || !h) throw new Error('This file could not be read as a photo. Try a JPG, PNG or WebP file.');
  const original = [w, h];
  let shrunk = false;
  if (w * h > MAX_PIXELS) {
    const s = Math.sqrt(MAX_PIXELS / (w * h));
    w = Math.max(1, Math.floor(w * s)); h = Math.max(1, Math.floor(h * s));
    shrunk = true;
  }
  const ctx = context2d(w, h);
  if (shrunk) { ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = 'high'; }
  ctx.drawImage(src, 0, 0, w, h);
  const data = ctx.getImageData(0, 0, w, h).data;
  if (bmp && bmp.close) bmp.close();
  return { rgba: data, width: w, height: h, original, shrunk };
}

// ------------------------------------------------------------------------------------------------ resampling
function bicubic(x) {                       // Pillow's bicubic_filter, a = -0.5
  const a = -0.5;
  if (x < 0) x = -x;
  if (x < 1) return ((a + 2) * x - (a + 3)) * x * x + 1;
  if (x < 2) return (((x - 5) * x + 8) * x - 4) * a;
  return 0;
}

function triangle(x) {                      // torch's antialias filter for bilinear (and Pillow's BILINEAR)
  if (x < 0) x = -x;
  return x < 1 ? 1 - x : 0;
}

// Pillow's precompute_coeffs (libImaging/Resample.c) and torch's _compute_indices_min_size_weights_aa: for each
// output pixel, the first input pixel, the number of input pixels, and their normalised weights.
function coeffs(inSize, outSize, filter, filterSupport) {
  const scale = inSize / outSize;
  const filterscale = scale < 1 ? 1 : scale;
  const support = filterSupport * filterscale;
  const ksize = Math.ceil(support) * 2 + 1;
  const kk = new Float64Array(outSize * ksize);
  const bounds = new Int32Array(outSize * 2);
  const ss = 1 / filterscale;
  for (let xx = 0; xx < outSize; xx++) {
    const center = (xx + 0.5) * scale;
    let xmin = Math.trunc(center - support + 0.5);
    if (xmin < 0) xmin = 0;
    let xmax = Math.trunc(center + support + 0.5);
    if (xmax > inSize) xmax = inSize;
    xmax -= xmin;
    if (xmax > ksize) xmax = ksize;
    let ww = 0;
    const base = xx * ksize;
    for (let x = 0; x < xmax; x++) {
      const w = filter((x + xmin - center + 0.5) * ss);
      kk[base + x] = w;
      ww += w;
    }
    if (ww !== 0) for (let x = 0; x < xmax; x++) kk[base + x] /= ww;
    bounds[xx * 2] = xmin;
    bounds[xx * 2 + 1] = xmax;
  }
  return { ksize, kk, bounds };
}

const PRECISION_BITS = 22;                  // 32 - 8 - 2, as in Pillow
const HALF = 1 << (PRECISION_BITS - 1);

function fixedPoint(kk) {                   // Pillow's normalize_coeffs_8bpc
  const out = new Int32Array(kk.length);
  const one = 1 << PRECISION_BITS;
  for (let i = 0; i < kk.length; i++) out[i] = Math.trunc(kk[i] < 0 ? -0.5 + kk[i] * one : 0.5 + kk[i] * one);
  return out;
}

function clip8(s) {                         // Pillow's clip8: s >> 22, clamped to 0..255
  const v = s >> PRECISION_BITS;
  return v < 0 ? 0 : v > 255 ? 255 : v;
}

// One horizontal pass (Pillow's ImagingResampleHorizontal_8bpc) over `rows` rows of src starting at row `first`.
// src has `sw` pixels per row and `stride` bytes per pixel; the result is RGB, 3 bytes per pixel.
function passH(src, sw, stride, first, rows, dw, c) {
  const k = fixedPoint(c.kk);
  const out = new Uint8Array(dw * rows * 3);
  let o = 0;
  for (let yy = 0; yy < rows; yy++) {
    const row = (yy + first) * sw * stride;
    for (let xx = 0; xx < dw; xx++) {
      const xmin = c.bounds[xx * 2], xmax = c.bounds[xx * 2 + 1], kb = xx * c.ksize;
      let s0 = HALF, s1 = HALF, s2 = HALF;
      let p = row + xmin * stride;
      for (let x = 0; x < xmax; x++, p += stride) {
        const w = k[kb + x];
        s0 += src[p] * w; s1 += src[p + 1] * w; s2 += src[p + 2] * w;
      }
      out[o++] = clip8(s0); out[o++] = clip8(s1); out[o++] = clip8(s2);
    }
  }
  return out;
}

// One vertical pass (ImagingResampleVertical_8bpc) over `width` columns; src row 0 is source row `shift`.
function passV(src, width, stride, dh, c, shift) {
  const k = fixedPoint(c.kk);
  const out = new Uint8Array(width * dh * 3);
  const step = width * stride;
  let o = 0;
  for (let yy = 0; yy < dh; yy++) {
    const ymin = c.bounds[yy * 2] - shift, ymax = c.bounds[yy * 2 + 1], kb = yy * c.ksize;
    for (let xx = 0; xx < width; xx++) {
      let s0 = HALF, s1 = HALF, s2 = HALF;
      let p = ymin * step + xx * stride;
      for (let y = 0; y < ymax; y++, p += step) {
        const w = k[kb + y];
        s0 += src[p] * w; s1 += src[p + 1] * w; s2 += src[p + 2] * w;
      }
      out[o++] = clip8(s0); out[o++] = clip8(s1); out[o++] = clip8(s2);
    }
  }
  return out;
}

// Pillow Image.resize((dw, dh), Image.BICUBIC) of an 8-bit RGB image. src: pixels with `stride` bytes each
// (4 for canvas RGBA, alpha ignored as PIL's convert('RGB') does). Returns RGB, 3 bytes per pixel, rows top first.
// The pass order follows ImagingResampleInner in Pillow 13: the vertical pass goes first when the height shrinks by
// more than twice as many pixels as the width (narrow portrait photos: 141 of the project's 2,373). The result is
// rounded to 8 bits after each pass, so the order changes some pixels by a few levels.
export function resizeBicubicPIL(src, sw, sh, stride, dw, dh) {
  const needH = sw !== dw, needV = sh !== dh;
  const hFirst = !(sh - dh > 0 && sh - dh > (sw - dw) * 2);
  const ch = needH ? coeffs(sw, dw, bicubic, 2) : null;
  const cv = needV ? coeffs(sh, dh, bicubic, 2) : null;
  let out = null;
  if (hFirst) {
    let first = 0, rows = sh;              // only the rows the vertical pass reads (Pillow's ybox_first..ybox_last)
    if (needV) { first = cv.bounds[0]; rows = cv.bounds[(dh - 1) * 2] + cv.bounds[(dh - 1) * 2 + 1] - first; }
    if (needH) out = passH(src, sw, stride, first, rows, dw, ch);
    if (needV) out = out ? passV(out, dw, 3, dh, cv, first) : passV(src, sw, stride, dh, cv, 0);
  } else {                                 // needV is always true here
    out = passV(src, sw, stride, dh, cv, 0);
    if (needH) out = passH(out, sw, 3, 0, dh, dw, ch);
  }
  if (out) return out;
  out = new Uint8Array(dw * dh * 3);       // same size: copy the pixels as they are (Pillow copies too)
  for (let i = 0, j = 0; i < dw * dh; i++, j += stride) { out[i * 3] = src[j]; out[i * 3 + 1] = src[j + 1]; out[i * 3 + 2] = src[j + 2]; }
  return out;
}

// torch F.interpolate(x / 255, size=(n, n), mode='bilinear', antialias=True, align_corners=False) of a square RGB
// image (3 bytes per pixel). Returns float32 CHW (3, n, n), values in [0, 1]: the model's input.
export function resizeBilinearAA(rgb, side, n) {
  const c = coeffs(side, n, triangle, 1);
  const x01 = new Float32Array(rgb.length);
  for (let i = 0; i < rgb.length; i++) x01[i] = rgb[i] / 255;
  const tmp = new Float32Array(side * n * 3);                 // horizontal pass: (side rows, n columns, 3)
  for (let y = 0; y < side; y++) {
    for (let xx = 0; xx < n; xx++) {
      const xmin = c.bounds[xx * 2], xmax = c.bounds[xx * 2 + 1], kb = xx * c.ksize;
      let s0 = 0, s1 = 0, s2 = 0;
      for (let x = 0; x < xmax; x++) {
        const p = (y * side + xmin + x) * 3, w = c.kk[kb + x];
        s0 += x01[p] * w; s1 += x01[p + 1] * w; s2 += x01[p + 2] * w;
      }
      const o = (y * n + xx) * 3;
      tmp[o] = s0; tmp[o + 1] = s1; tmp[o + 2] = s2;
    }
  }
  const out = new Float32Array(3 * n * n);                    // vertical pass, written as CHW
  const plane = n * n;
  for (let yy = 0; yy < n; yy++) {
    const ymin = c.bounds[yy * 2], ymax = c.bounds[yy * 2 + 1], kb = yy * c.ksize;
    for (let xx = 0; xx < n; xx++) {
      let s0 = 0, s1 = 0, s2 = 0;
      for (let y = 0; y < ymax; y++) {
        const p = ((ymin + y) * n + xx) * 3, w = c.kk[kb + y];
        s0 += tmp[p] * w; s1 += tmp[p + 1] * w; s2 += tmp[p + 2] * w;
      }
      const o = yy * n + xx;
      out[o] = s0; out[plane + o] = s1; out[2 * plane + o] = s2;
    }
  }
  return out;
}

// The whole preparation: canvas RGBA -> (384 x 384 RGB bytes, 224 x 224 float CHW input).
export function prepare(rgba, width, height) {
  const rgb384 = resizeBicubicPIL(rgba, width, height, 4, CACHE_SIDE, CACHE_SIDE);
  const input = resizeBilinearAA(rgb384, CACHE_SIDE, INPUT_SIZE);
  return { rgb384, input };
}
