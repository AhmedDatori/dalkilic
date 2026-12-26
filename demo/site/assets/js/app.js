// =====================================================================================================================
//  CONFIG: the one place to edit. A link that is still a placeholder (it starts with '#' or '@@') is shown as
//  "soon" and does nothing.
// =====================================================================================================================
const CONFIG = {
  links: {
    drive: 'https://drive.google.com/drive/folders/1CV7aIsEPIaDFk_fnosudnagn1BVN9ZDX',                      // the project's shared Google Drive folder
    github: 'https://github.com/AhmedDatori/dalkilic',
    site: 'https://capstone.vps.ahmedcan.com',    // the main project site
  },
  model: {                                        // DINOv3 ViT-S/16 + 2 heads; int8 weights in blocks of 16 (README.md)
    url: 'model/crack_vits16_int8b16.onnx',
    bytes: 25040349,
    sha256: 'fe765f0da8ce380e108b952ff852be1c6559c48dd901142596f7bf8fd071929d',
  },
  runtime: { base: 'ort/', wasm: 'ort/ort-wasm-simd-threaded.wasm', bytes: 14848852 },   // onnxruntime-web 1.31.1
  threshold: 0.14,         // list every element with p >= 0.14: mean of the five validation-chosen thresholds (0.137)
  elements: ['Wall', 'Beam', 'Slab', 'Column'],   // the model's output order
  levels: ['Low', 'Medium', 'High'],
  examples: 'examples/examples.json',
};
// =====================================================================================================================

import { decodeImage } from './imaging.js';

const $ = (sel, root = document) => root.querySelector(sel);
const abs = u => new URL(u, document.baseURI).href;
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const pct = p => { const v = p * 100; return v < 0.5 ? '<1%' : v >= 99.5 ? '>99%' : `${Math.round(v)}%`; };
const words = p => { const v = p * 100; return v < 0.5 ? 'under 1 percent' : `${Math.round(v)} percent`; };
const mb = b => (b / 1e6).toFixed(1);
const secs = ms => (ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(2)} s`);
const reducedMotion = () => matchMedia('(prefers-reduced-motion: reduce)').matches;
const TOTAL_BYTES = CONFIG.model.bytes + CONFIG.runtime.bytes;

// ------------------------------------------------------------------------------------------------ links and theme
function applyLinks() {
  document.querySelectorAll('a[data-link]').forEach(a => {
    const href = CONFIG.links[a.dataset.link];
    if (!href) return;
    a.href = href;
    const placeholder = /^(#|@@)/.test(href);
    a.classList.toggle('placeholder', placeholder);
    if (placeholder) {
      a.setAttribute('aria-disabled', 'true');
      a.title = 'Link coming soon';
      if (!a.querySelector('.soon')) a.insertAdjacentHTML('beforeend', ' <span class="soon">soon</span>');
      a.addEventListener('click', e => e.preventDefault());
    } else {
      a.removeAttribute('aria-disabled');
      a.querySelector('.soon')?.remove();
    }
  });
}

function setupTheme() {
  const btn = $('#themeToggle');
  const root = document.documentElement;
  const media = matchMedia('(prefers-color-scheme: dark)');
  const current = () => root.dataset.theme || (media.matches ? 'dark' : 'light');
  const sync = () => btn.setAttribute('aria-pressed', String(current() === 'dark'));
  btn.addEventListener('click', () => {
    root.dataset.theme = current() === 'dark' ? 'light' : 'dark';
    try { localStorage.setItem('theme', root.dataset.theme); } catch (e) { /* private mode */ }
    sync();
  });
  media.addEventListener?.('change', sync);
  sync();
}

// ------------------------------------------------------------------------------------------------ the model (worker)
const model = { state: 'idle', ready: null, worker: null, loaded: 0, runs: new Map(), nextId: 1, info: null };

function startModel() {
  if (model.ready) return model.ready;
  model.ready = new Promise((resolve, reject) => {
    const fail = message => {
      model.state = 'error';
      model.error = message;
      status();
      reject(new Error(message));
    };
    let worker;
    try {
      worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
    } catch (e) {
      fail('This browser cannot run the model here. Please try a recent Chrome, Edge, Firefox or Safari.');
      return;
    }
    model.worker = worker;
    model.state = 'loading';
    model.loaded = 0;
    status();
    worker.onmessage = ({ data }) => {
      if (data.type === 'progress') { model.loaded = data.loaded; status(); }
      else if (data.type === 'starting') { model.state = 'starting'; status(); }
      else if (data.type === 'ready') { model.state = 'ready'; model.info = data; status(); resolve(); }
      else if (data.type === 'result' || (data.type === 'error' && data.stage === 'run')) {
        const run = model.runs.get(data.id);
        if (!run) return;
        model.runs.delete(data.id);
        data.type === 'result' ? run.resolve(data) : run.reject(new Error(data.message));
      } else if (data.type === 'error') fail(data.message);
    };
    worker.onerror = e => {
      e.preventDefault?.();
      if (model.state !== 'ready') fail('The model could not be started in this browser.');
    };
    worker.postMessage({
      type: 'init', ortBase: abs(CONFIG.runtime.base),
      model: { url: abs(CONFIG.model.url), bytes: CONFIG.model.bytes, sha256: CONFIG.model.sha256 },
      wasm: { url: abs(CONFIG.runtime.wasm), bytes: CONFIG.runtime.bytes },
    });
  });
  model.ready.catch(() => {});
  return model.ready;
}

function retryModel() {
  model.worker?.terminate();
  Object.assign(model, { state: 'idle', ready: null, worker: null, error: null });
  startModel();
}

function runModel(img, debug) {
  return new Promise((resolve, reject) => {
    const id = model.nextId++;
    model.runs.set(id, { resolve, reject });
    model.worker.postMessage({ type: 'run', id, rgba: img.rgba.buffer, width: img.width, height: img.height, debug },
      [img.rgba.buffer]);
  });
}

// Photo (Blob) -> { element: [4 probabilities], damage: [3 probabilities], ms }. Used by the page and by the tests.
async function classify(blob, { debug = false } = {}) {
  const t0 = performance.now();
  const img = await decodeImage(blob);
  const t1 = performance.now();
  await startModel();
  const res = await runModel(img, debug);
  res.ms.decode = t1 - t0;
  res.size = img.original;
  res.shrunk = img.shrunk;
  return res;
}
window.crackDemo = { classify, ready: () => startModel(), config: CONFIG };    // tools/browser_test.py uses this

// ------------------------------------------------------------------------------------------------ status line
function status() {
  const box = $('#modelStatus');
  const text = $('#msText', box), bar = $('#msBar', box), act = $('#msAction', box);
  box.dataset.state = model.state;
  act.hidden = true;
  if (model.state === 'idle') {
    text.textContent = `Data saver is on: the model (${mb(TOTAL_BYTES)} MB) loads when you choose a photo.`;
    act.textContent = 'Load it now';
    act.hidden = false;
  } else if (model.state === 'loading') {
    text.textContent = `Downloading the model: ${mb(model.loaded)} of ${mb(TOTAL_BYTES)} MB`;
    bar.style.width = `${Math.min(100, (100 * model.loaded) / TOTAL_BYTES).toFixed(1)}%`;
  } else if (model.state === 'starting') {
    text.textContent = 'Starting the model…';
    bar.style.width = '100%';
  } else if (model.state === 'ready') {
    text.textContent = 'Model ready. It runs on this device.';
  } else if (model.state === 'error') {
    text.textContent = model.error || 'The model could not be loaded.';
    act.textContent = 'Try again';
    act.hidden = false;
  }
  const busy = $('#busyText');
  if (busy && busy.dataset.waiting === '1') busy.textContent = waitingText();
}

function waitingText() {
  if (model.state === 'loading') return `Downloading the model (${Math.round((100 * model.loaded) / TOTAL_BYTES)}%)…`;
  if (model.state === 'starting') return 'Starting the model…';
  if (model.state === 'error') return model.error || 'The model could not be loaded.';
  return 'Running the model…';
}

// ------------------------------------------------------------------------------------------------ results panel
const out = () => $('#out');
let ticket = 0;
let lastUrl = null;

function announce(msg) { $('#announce').textContent = msg; }

function photoFigure(url, meta) {
  const cap = meta.label
    ? `Project label: <b>${esc(meta.label.element)} · ${esc(meta.label.damage)}</b>${meta.credit ? `<br><span class="muted">Photo: ${esc(meta.credit.short)}, ${esc(meta.credit.licence)}</span>` : ''}`
    : `Your photo${meta.name ? ` <span class="muted">(${esc(meta.name)})</span>` : ''}`;
  return `<figure class="res-photo"><img src="${esc(url)}" alt="${esc(meta.alt || 'The photo you chose.')}"><figcaption>${cap}</figcaption></figure>`;
}

function showBusy(url, meta) {
  out().innerHTML = `<div class="res busy">${photoFigure(url, meta)}
    <div class="res-body busy-body"><div class="spinner" aria-hidden="true"></div>
    <p id="busyText" data-waiting="0">Reading the photo…</p></div></div>`;
}

function renderError(message, url, meta) {
  out().innerHTML = `<div class="res">${url ? photoFigure(url, meta) : ''}<div class="res-body">
    <div class="res-err" role="alert"><b>Something went wrong.</b><span>${esc(message)}</span></div></div></div>`;
  announce(`Error: ${message}`);
}

function renderResult(res, url, meta) {
  const E = CONFIG.elements, L = CONFIG.levels, e = res.element, d = res.damage;
  const order = E.map((_, i) => i).sort((a, b) => e[b] - e[a]);
  const listed = order.filter((i, k) => k === 0 || e[i] >= CONFIG.threshold);
  const top = d.indexOf(Math.max(...d));
  const level = L[top], key = level.toLowerCase();
  const thr = Math.round(CONFIG.threshold * 100);
  const row = i => {
    const on = listed.includes(i);
    return `<li class="el ${on ? 'on' : 'off'}">
      <span class="el-name">${E[i]}</span>
      <span class="bar" aria-hidden="true"><i style="width:${(e[i] * 100).toFixed(1)}%"></i></span>
      <span class="el-pct num">${pct(e[i])}</span>
      ${on ? `<span class="lvl ${key}" title="The model gives one damage level for the whole photo">${level}<span class="sr">, </span><small>photo level</small></span>`
           : `<span class="below">below ${thr}%</span>`}
    </li>`;
  };
  const t = res.ms;
  out().innerHTML = `<div class="res">${photoFigure(url, meta)}
    <div class="res-body">
      <section class="res-sec" aria-labelledby="hEl">
        <h3 id="hEl">Elements in this photo</h3>
        <p class="res-note">A crack can run over several elements, so the model lists every element it finds likely enough.</p>
        <ul class="el-list">${order.map(row).join('')}</ul>
        <p class="res-fine">Listed: every element at ${thr}% or more (a threshold chosen on validation photos), always
          including the first choice; the rest are greyed out. Each listed element carries the photo's one damage level,
          as the model has a single damage output; a level per element is future work.</p>
      </section>
      <section class="res-sec" aria-labelledby="hDm">
        <h3 id="hDm">Damage level of the photo</h3>
        <ul class="dm-list">${L.map((name, i) => `<li class="dm ${name.toLowerCase()}${i === top ? ' top' : ''}">
          <span class="dm-name">${name}</span>
          <span class="bar" aria-hidden="true"><i style="width:${(d[i] * 100).toFixed(1)}%"></i></span>
          <span class="dm-pct num">${pct(d[i])}</span></li>`).join('')}</ul>
        <p class="res-note">The damage level describes the visible cracking in this photo. It is not a safety verdict:
          an engineer decides.</p>
      </section>
      <p class="res-meta">Ran on this device in ${secs(t.prepare + t.model)} (preparing the photo ${secs(t.prepare)},
        model ${secs(t.model)}).${res.shrunk ? ` The photo (${res.size[0]} × ${res.size[1]} pixels) was first shrunk to
        16 megapixels.` : ''} The photo never left this device.</p>
    </div></div>`;
  announce(`Result. Elements in this photo: ${listed.map(i => `${E[i]}, ${words(e[i])}`).join('; ')}. `
    + `Damage level of the photo: ${level}, ${words(d[top])}.`);
}

async function handle(blob, meta = {}) {
  const mine = ++ticket;
  if (lastUrl) { URL.revokeObjectURL(lastUrl); lastUrl = null; }
  const url = meta.src || (lastUrl = URL.createObjectURL(blob));
  showBusy(url, meta);
  if (matchMedia('(max-width: 900px)').matches) out().scrollIntoView({ behavior: reducedMotion() ? 'auto' : 'smooth', block: 'start' });
  try {
    const img = await decodeImage(blob);
    if (mine !== ticket) return;
    const busy = $('#busyText');
    if (model.state !== 'ready') { busy.dataset.waiting = '1'; startModel(); busy.textContent = waitingText(); }
    else busy.textContent = 'Running the model…';
    await startModel();
    if (mine !== ticket) return;
    busy.dataset.waiting = '0';
    busy.textContent = 'Running the model…';
    const res = await runModel(img, false);
    res.size = img.original;
    res.shrunk = img.shrunk;
    if (mine !== ticket) return;
    renderResult(res, url, meta);
  } catch (e) {
    if (mine === ticket) renderError(e.message || String(e), meta.src ? url : null, meta);
  }
}

// ------------------------------------------------------------------------------------------------ inputs
function setupInputs() {
  const drop = $('#drop'), input = $('#file');
  input.addEventListener('change', () => {
    const f = input.files && input.files[0];
    if (f) { clearExample(); handle(f, { name: f.name }); }
    input.value = '';
  });
  let depth = 0;
  const hasFiles = e => Array.from(e.dataTransfer?.types || []).includes('Files');
  document.addEventListener('dragenter', e => { if (hasFiles(e)) { depth++; drop.classList.add('over'); } });
  document.addEventListener('dragleave', e => { if (hasFiles(e) && --depth <= 0) { depth = 0; drop.classList.remove('over'); } });
  document.addEventListener('dragover', e => { if (hasFiles(e)) e.preventDefault(); });
  document.addEventListener('drop', e => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    depth = 0;
    drop.classList.remove('over');
    const files = Array.from(e.dataTransfer.files);
    const f = files.find(x => x.type.startsWith('image/')) || files[0];
    if (f) { clearExample(); handle(f, { name: f.name }); }
  });
  document.addEventListener('paste', e => {
    const f = Array.from(e.clipboardData?.files || []).find(x => x.type.startsWith('image/'));
    if (f) { clearExample(); handle(f, { name: 'pasted image' }); }
  });
  $('#msAction').addEventListener('click', () => (model.state === 'error' ? retryModel() : startModel()));
}

function clearExample() { document.querySelectorAll('.ex[aria-pressed="true"]').forEach(b => b.setAttribute('aria-pressed', 'false')); }

async function loadExamples() {
  const box = $('#examples');
  try {
    const { items, sources = {} } = await (await fetch(CONFIG.examples)).json();
    box.innerHTML = '';
    items.forEach(it => {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'ex';
      b.setAttribute('aria-pressed', 'false');
      b.innerHTML = `<img src="${esc(it.file)}" width="${it.width}" height="${it.height}" alt="${esc(it.alt)}" decoding="async">
        <span class="ex-cap"><span class="sr">Project label: </span>${esc(it.element)} · ${esc(it.damage)}</span>`;
      b.addEventListener('click', async () => {
        clearExample();
        b.setAttribute('aria-pressed', 'true');
        try {
          const blob = await (await fetch(it.file)).blob();
          handle(blob, { src: it.file, alt: it.alt, label: it, credit: sources[it.source] });
        } catch (e) { renderError('The example photo could not be loaded.', null, {}); }
      });
      box.append(b);
    });
    $('#exCredits').innerHTML = Object.entries(sources).map(([key, s]) => {
      const cells = items.filter(it => it.source === key).map(it => `${it.element} · ${it.damage}`).join(', ');
      return `<p><b>${esc(cells)}:</b> ${esc(s.authors)} (${esc(s.year)}), “${esc(s.title)}”, ${esc(s.publisher)},
        <a href="${esc(s.url)}">doi:${esc(s.doi)}</a>, <a href="${esc(s.licence_url)}">${esc(s.licence)}</a>, ${esc(s.changes)}.</p>`;
    }).join('');
  } catch (e) {
    box.innerHTML = '<p class="muted small">The example photos could not be loaded.</p>';
  }
}

// ------------------------------------------------------------------------------------------------ start
applyLinks();
setupTheme();
setupInputs();
loadExamples();
if (navigator.connection && navigator.connection.saveData) status();       // wait for a photo (or "Load it now")
else startModel();
