// Drives the viewer's inline script against a stubbed NiiVue so the
// interaction tuning (pixel-ratio downscale + deferred panel sync) can be
// asserted without a browser or a GPU. Usage:
//
//   node niivue_harness.mjs <viewer.html>
//
// Prints one JSON object describing what the script did.
import { readFileSync } from 'node:fs';
import vm from 'node:vm';

const html = readFileSync(process.argv[2], 'utf8');
const source = html.split('<script>')[1].split('</script>')[0];

const listeners = {};
const elements = new Map();
function element(id) {
  if (!elements.has(id)) {
    elements.set(id, {
      id, style: {}, dataset: {}, textContent: '', innerHTML: '',
      value: '0', max: '0',
      addEventListener() {}, querySelectorAll: () => [], focus() {},
    });
  }
  return elements.get(id);
}

const pool = [];

class FakeNiivue {
  constructor(opts) {
    pool.push(this);
    this.opts = Object.assign({ isResizeCanvas: true }, opts);
    this.volumes = [];
    this.otherNV = undefined;
    this.syncOpts = {};
    this.scene = { crosshairPos: [0.5, 0.5, 0.5] };
    this.resizeCount = 0;
    this.syncCount = 0;
    this.dprHistory = [opts.forceDevicePixelRatio];
  }
  attachTo(id) { this.canvasId = id; }
  addColormap() {}
  setSliceType(t) { this.sliceType = t; }
  loadVolumes(vols) { this.volumes = vols.map(() => ({ opacity: 1 })); return Promise.resolve(); }
  broadcastTo(others, opts) { this.otherNV = others; this.syncOpts = opts; }
  sync() { this.syncCount += 1; }
  resizeListener() { this.resizeCount += 1; this.dprHistory.push(this.opts.forceDevicePixelRatio); }
  drawScene() {}
  setOpacity() {}
  createOnLocationChange() {}
}

const sandbox = {
  console: { info() {}, warn() {}, error() {}, debug() {} },
  setTimeout, clearTimeout, Promise, Math, JSON, isNaN, parseInt, parseFloat,
  document: {
    getElementById: element,
    head: {
      appendChild(node) {
        sandbox.niivue = { Niivue: FakeNiivue };
        setTimeout(() => node.onload(), 0);
      },
    },
    createElement: () => ({ set src(v) { this._src = v; } }),
  },
  window: {
    devicePixelRatio: 2,
    addEventListener(type, fn) { (listeners[type] ||= []).push(fn); },
  },
  niivue: undefined,
};
sandbox.globalThis = sandbox;
vm.createContext(sandbox);
vm.runInContext(source, sandbox);

const fire = (type) => (listeners[type] || []).forEach((fn) => fn({}));

// The script loads NiiVue and its volumes across two microtask turns.
await new Promise((r) => setTimeout(r, 10));

const snapshot = (label) => ({
  label,
  dpr: pool.map((nv) => nv.opts.forceDevicePixelRatio),
  syncTargets: pool.map((nv) => (nv.otherNV || []).length),
  syncCalls: pool.map((nv) => nv.syncCount),
  resizes: pool.map((nv) => nv.resizeCount),
});

const states = [snapshot('idle')];
fire('pointerdown');
states.push(snapshot('dragging'));
fire('pointerup');
states.push(snapshot('released'));

console.log(JSON.stringify({ panels: pool.length, states }, null, 2));
