// The model's own thread (a module Web Worker), so the page stays responsive while it works.
//   {type: 'init', model: {url, bytes, sha256}, wasm: {url, bytes}, ortBase}
//       downloads the WebAssembly runtime and the model with progress, checks the model's SHA-256, starts the session
//   {type: 'run', id, rgba, width, height, debug}
//       prepares the photo (imaging.js: 384 px bicubic, then 224 px) and runs the model -> two probability vectors
// Nothing leaves the browser: the photo arrives here as pixels from the page and the answer goes back to the page.
import * as ort from '../../ort/ort.wasm.min.mjs';
import { prepare, INPUT_SIZE } from './imaging.js';

let session = null;
let queue = Promise.resolve();

const post = (msg, transfer) => self.postMessage(msg, transfer || []);

async function download(url, onBytes) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Could not download ${url.split('/').pop()} (HTTP ${res.status}).`);
  if (!res.body || !res.body.getReader) {
    const all = new Uint8Array(await res.arrayBuffer());
    onBytes(all.length);
    return all;
  }
  const reader = res.body.getReader();
  const parts = [];
  let size = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    size += value.length;
    onBytes(value.length);
  }
  const all = new Uint8Array(size);
  let at = 0;
  for (const p of parts) { all.set(p, at); at += p.length; }
  return all;
}

async function sha256(bytes) {
  if (!self.crypto || !crypto.subtle) return null;              // only on https:// or localhost
  const d = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
  return Array.from(d, b => b.toString(16).padStart(2, '0')).join('');
}

async function init({ model, wasm, ortBase }) {
  const t0 = performance.now();
  const total = model.bytes + wasm.bytes;
  let loaded = 0, last = 0;
  const onBytes = n => {
    loaded += n;
    const now = performance.now();
    if (now - last > 80 || loaded >= total) { last = now; post({ type: 'progress', loaded, total }); }
  };
  const [wasmBytes, modelBytes] = await Promise.all([download(wasm.url, onBytes), download(model.url, onBytes)]);
  const t1 = performance.now();
  if (model.sha256) {
    const h = await sha256(modelBytes);
    if (h && h !== model.sha256) throw new Error('The model file is damaged or out of date. Please reload the page.');
  }
  post({ type: 'starting' });
  ort.env.logLevel = 'error';
  ort.env.wasm.wasmPaths = ortBase;
  ort.env.wasm.wasmBinary = wasmBytes;
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
  session = await ort.InferenceSession.create(modelBytes, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
  ort.env.wasm.wasmBinary = undefined;                          // the runtime is running: free its 15 MB download
  const t2 = performance.now();
  const blank = new Float32Array(3 * INPUT_SIZE * INPUT_SIZE).fill(0.5);       // warm-up: the first run is slower
  await session.run({ pixels: new ort.Tensor('float32', blank, [1, 3, INPUT_SIZE, INPUT_SIZE]) });
  const t3 = performance.now();
  post({ type: 'ready', threads: ort.env.wasm.numThreads,
         ms: { download: Math.round(t1 - t0), start: Math.round(t2 - t1), warmup: Math.round(t3 - t2) } });
}

async function run({ id, rgba, width, height, debug }) {
  const t0 = performance.now();
  const { rgb384, input } = prepare(new Uint8Array(rgba), width, height);
  const t1 = performance.now();
  const out = await session.run({ pixels: new ort.Tensor('float32', input, [1, 3, INPUT_SIZE, INPUT_SIZE]) });
  const t2 = performance.now();
  const msg = { type: 'result', id, element: Array.from(out.element.data), damage: Array.from(out.damage.data),
                ms: { prepare: t1 - t0, model: t2 - t1 } };
  if (debug) {                                                 // for tools/browser_test.py: the prepared inputs
    msg.rgb384 = rgb384.buffer;
    msg.input = input.buffer;
    post(msg, [rgb384.buffer, input.buffer]);
  } else post(msg);
}

self.onmessage = ({ data }) => {
  if (data.type === 'init') {
    init(data).catch(e => post({ type: 'error', stage: 'init', message: String(e && e.message || e) }));
  } else if (data.type === 'run') {
    queue = queue.then(() => run(data)).catch(e =>
      post({ type: 'error', stage: 'run', id: data.id, message: String(e && e.message || e) }));
  }
};
