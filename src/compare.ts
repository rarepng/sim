import type GUI from 'lil-gui';
import * as THREE from 'three';
import type {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import type {WebGPURenderer} from 'three/webgpu';

export type Style = 'spheres'|'wireframe'|'surface';
export type Physics = Record<string, number>;
export type ParamSpec = {
  key: string; name: string; min: number; max: number;
  step?: number
};
export type Clock = {
  simDt: number; timeScale: number; useTicks: boolean
};
export type Look = {
  solver: number; style: Style; color: string; opacity: number; size: number;
  visible: boolean;
  solo: boolean;
};


export interface ClothSim {
  readonly root: THREE.Object3D;
  setSolver(solver: number): void;
  applyPhysics(phys: Physics): void;
  applyLook(look: Look): void;
  setRenderOrder(order: number): void;
  reset(phys: Physics, solver: number): void;
  copyStateFrom(other: this): void;
  costText(): string;
  exploded(): boolean;
  dispose(): void;
}

export type Hit<C> = {
  cloth: C; ray: THREE.Ray
};
export type EngineUI<C> = {
  gui: GUI; sim: GUI; all: () => C[]; rebuild: () => void;
};

export interface Engine<C extends ClothSim> {
  readonly physics: ParamSpec[];
  readonly physicsDefaults: Physics;
  readonly styles: Record<string, Style>;
  readonly defaultStyle: Style;
  readonly defaultSolver: number;
  readonly maxStepsPerFrame: number;
  readonly breakPhysics?: Physics;
  readonly hasSize: boolean;
  readonly hint: string;
  createCloth(solver: number, phys: Physics, clock: Clock): C;

  stepAll(cloths: C[], steps: number, stepDt: number, clock: Clock): void;
  totalCostText(cloths: C[]): string;


  pointerDown(e: PointerEvent, hits: Hit<C>[], all: C[]): C|null;


  pointerMove(hits: Hit<C>[], all: C[]): void;
  pointerUp(all: C[]): void;
  addControls?(ui: EngineUI<C>): void;
  onReset?(): void;
  dispose(): void;
}

export type CompareContext = {
  camera: THREE.PerspectiveCamera; controls: OrbitControls
};
export type EngineFactory<C extends ClothSim> =
    (scene: THREE.Scene, renderer: WebGPURenderer) => Promise<Engine<C>>;

export const SOLVERS: Record<string, number> = {
  'Explicit Euler': 0,
  'Symplectic Euler': 1,
  'Verlet': 2,
  'TC Verlet': 3,
  'RK2 (Midpoint)': 4,
  'RK4': 5,
  'Implicit Euler': 6,
  'Velocity Verlet': 7
};
export const solverName = (v: number) =>
    Object.keys(SOLVERS).find((k) => SOLVERS[k] === v) ?? `solver ${v}`;
export const clothGrid = (count: number, aspect: number, max: number) => {
  const n = Math.min(Math.max(count, 4), max);
  const w = Math.max(2, Math.round(Math.sqrt(n * aspect)));
  const h = Math.max(2, Math.min(Math.round(n / w), Math.floor(max / w)));
  return {w, h};
};
const ADD_ORDER = [2, 5, 6, 0, 1, 7, 3, 4];


const PALETTE = [
  '#e02020', '#f09000', '#18a838', '#2060f0', '#9030d8', '#d82888', '#08a0a0',
  '#b0b0b0'
];
const MAX_CLOTHS = 8;
const MAX_STEPS_PER_FRAME = 3;
const GAP = 2;



export const setOpacity = (m: THREE.Material, opacity: number) => {
  m.opacity = opacity;
  const translucent = opacity < 0.999;
  if (m.transparent !== translucent) {
    m.transparent = translucent;
    m.depthWrite = !translucent;
    m.needsUpdate = true;
  }
};

type Rect = {
  x: number; y: number; w: number; h: number
};
const setRect = (r: Rect, x: number, y: number, w: number, h: number) => {
  r.x = x;
  r.y = y;
  r.w = w;
  r.h = h;
};

type Entry<C> = {
  sim: C; look: Look; phys: Physics; folder: GUI; physFolder: GUI;
  label: HTMLDivElement;
  labelText: HTMLSpanElement;
  swatch: HTMLSpanElement;
  frame: HTMLDivElement;
  rect: Rect;
  target: Rect;
  shown: boolean;
};

export const createCompareFactory = <C extends ClothSim>(
    ctx: CompareContext, makeEngine: EngineFactory<C>) =>
    async (scene: THREE.Scene, renderer: WebGPURenderer, gui: GUI) => {
  const {camera, controls} = ctx;
  const engine = await makeEngine(scene, renderer);
  const dom = renderer.domElement;



  const saved = {
    background: scene.background,
    autoClear: renderer.autoClear,
    clearColor: renderer.getClearColor(
        new THREE.Color() as Parameters<WebGPURenderer['getClearColor']>[0]),
    clearAlpha: renderer.getClearAlpha()
  };
  renderer.setClearColor(
      scene.background instanceof THREE.Color ? scene.background : 0x1e1e1e, 1);
  scene.background = null;
  renderer.autoClear = false;

  const clock: Clock = {timeScale: 1.0, simDt: 0.016, useTicks: false};
  const shared: Physics = {...engine.physicsDefaults};
  const view = {
    layout: 'grid' as 'grid' | 'overlay',
    link: true,
    hint: engine.hint,
    physics: '-',
    frame: '-'
  };
  const entries: Entry<C>[] = [];
  const size = new THREE.Vector2();
  let accumulator = 0;
  let lastDt = 1 / 60;
  let frameMs = 1000 / 60;
  let lastW = 0;
  let lastH = 0;
  let labelTimer = 0;
  let wasMoving = false;
  let lastVis: Entry<C>[] = [];

  gui.domElement.style.maxHeight = 'calc(100vh - 16px)';
  gui.domElement.style.overflowY = 'auto';

  const labelLayer = document.createElement('div');
  labelLayer.style.cssText =
      'position:fixed;left:0;top:0;pointer-events:none;z-index:5;font:12px/1.3 system-ui,sans-serif';
  document.body.appendChild(labelLayer);

  const sims = () => entries.map((e) => e.sim);
  const entryOf = (sim: C) => entries.find((e) => e.sim === sim);



  const applyLook = (e: Entry<C>) => {
    e.sim.applyLook(e.look);
    e.folder.domElement.style.borderLeft = `3px solid ${e.look.color}`;
    e.swatch.style.background = e.look.color;
  };

  const addPhysicsControls =
      (folder: GUI, p: Physics, onChange: () => void) => {
        for (const s of engine.physics)
          folder.add(p, s.key, s.min, s.max, s.step)
              .name(s.name)
              .onChange(onChange);
      };

  const refreshOrder = () => entries.forEach((e, i) => e.sim.setRenderOrder(i));

  const nextColor = () =>
      PALETTE.find((col) => !entries.some((e) => e.look.color === col)) ??
      PALETTE[0];
  const nextSolver = () =>
      ADD_ORDER.find((s) => !entries.some((e) => e.look.solver === s)) ?? 2;

  const addCloth = (opts: {solver?: number; from?: Entry<C>} = {}) => {
    if (entries.length >= MAX_CLOTHS) return;
    const from = opts.from;
    const phys: Physics = {...(from && !view.link ? from.phys : shared)};
    const look: Look = {
      solver: from?.look.solver ?? opts.solver ?? nextSolver(),
      style: from?.look.style ?? engine.defaultStyle,
      color: nextColor(),
      opacity: from?.look.opacity ?? 1,
      size: from?.look.size ?? 0.5,
      visible: true,
      solo: false
    };
    const sim = engine.createCloth(look.solver, phys, clock);
    if (from) sim.copyStateFrom(from.sim);
    scene.add(sim.root);

    const frame = document.createElement('div');
    frame.style.cssText =
        'position:absolute;display:none;box-sizing:border-box;' +
        'border:1px solid rgba(255,255,255,.14);border-radius:3px';
    const label = document.createElement('div');
    label.style.cssText =
        'position:absolute;display:none;align-items:center;gap:6px;padding:3px 8px;' +
        'border-radius:4px;background:rgba(0,0,0,.6);color:#eee;white-space:nowrap;' +
        'transform:translateY(-100%)';
    const swatch = document.createElement('span');
    swatch.style.cssText =
        'width:10px;height:10px;border-radius:2px;display:inline-block';
    const labelText = document.createElement('span');
    label.append(swatch, labelText);
    labelLayer.append(frame, label);

    const folder = gui.addFolder(solverName(look.solver));
    folder.add(look, 'solver', SOLVERS)
        .name('Integrator')
        .onChange((v: number) => {
          sim.setSolver(v);
          folder.title(solverName(v));
        });
    folder.add(look, 'style', engine.styles)
        .name('Style')
        .onChange(() => applyLook(e));
    folder.addColor(look, 'color').name('Color').onChange(() => applyLook(e));
    folder.add(look, 'opacity', 0, 1)
        .name('Opacity')
        .onChange(() => applyLook(e));
    if (engine.hasSize)
      folder.add(look, 'size', 0.01, 4)
          .name('Sphere size')
          .onChange(() => applyLook(e));
    folder.add(look, 'visible').name('Visible');
    folder.add(look, 'solo').name('Solo').onChange((on: boolean) => {
      if (!on) return;
      for (const o of entries) {
        if (o === e || !o.look.solo) continue;
        o.look.solo = false;
        o.folder.controllersRecursive().forEach((ct) => ct.updateDisplay());
      }
    });
    folder.add({fork: () => addCloth({from: e})}, 'fork').name('Fork');

    folder.add({remove: () => setTimeout(() => removeCloth(e))}, 'remove')
        .name('Remove');
    const physFolder = folder.addFolder('Physics (this cloth)');
    addPhysicsControls(physFolder, phys, () => sim.applyPhysics(phys));

    const e: Entry<C> = {
      sim,
      look,
      phys,
      folder,
      physFolder,
      label,
      labelText,
      swatch,
      frame,
      rect: {x: 0, y: 0, w: 0, h: 0},
      target: {x: 0, y: 0, w: 0, h: 0},
      shown: false
    };
    entries.push(e);
    applyLook(e);
    if (entries.length > 1) folder.close();
    physFolder.close();
    physFolder.show(!view.link);
    refreshOrder();
    addCtrl.disable(entries.length >= MAX_CLOTHS);
  };

  const destroy = (e: Entry<C>) => {
    scene.remove(e.sim.root);
    e.sim.dispose();
    e.folder.destroy();
    e.label.remove();
    e.frame.remove();
  };

  const removeCloth = (e: Entry<C>) => {
    const i = entries.indexOf(e);
    if (i < 0 || entries.length <= 1) return;
    if (drag?.entry === e) endDrag();
    entries.splice(i, 1);
    destroy(e);
    refreshOrder();
    addCtrl.disable(entries.length >= MAX_CLOTHS);
  };

  const resetAll = () => {
    endDrag();
    engine.onReset?.();
    for (const e of entries) e.sim.reset(e.phys, e.look.solver);
    accumulator = 0;
  };

  const applyLink = () => {
    for (const e of entries) {
      if (view.link) {
        Object.assign(e.phys, shared);
        e.sim.applyPhysics(e.phys);
        e.physFolder.controllersRecursive().forEach((ct) => ct.updateDisplay());
      }
      e.physFolder.show(!view.link);
    }
    fShared.show(view.link);
  };



  const fCompare = gui.addFolder('Compare');
  fCompare.add(view, 'layout', {'Side by side': 'grid', 'Overlaid': 'overlay'})
      .name('Layout');
  const addCtrl =
      fCompare.add({add: () => addCloth()}, 'add').name('Add cloth');
  fCompare.add({reset: resetAll}, 'reset').name('Reset all (same start)');
  fCompare.add(view, 'link').name('Link physics').onChange(applyLink);
  fCompare.add(view, 'hint').name('Interact').disable();
  const physicsCtrl =
      fCompare.add(view, 'physics').name('Physics cost').disable();
  const frameCtrl = fCompare.add(view, 'frame').name('Frame time').disable();

  const fSim = gui.addFolder('Simulation (all cloths)');
  fSim.add(clock, 'timeScale', 0.1, 2.0).name('Time Scale');
  const simDtCtrl =
      fSim.add(clock, 'simDt', 0.005, 0.05).name('Fixed TimeStep (s)');
  fSim.add(clock, 'useTicks').name('Ticks instead of time').onChange(() => {
    accumulator = 0;
  });
  fSim.add(
          {
            explode: () => {
              clock.simDt = 0.05;
              simDtCtrl.updateDisplay();
              const b = engine.breakPhysics;
              if (!b) return;
              Object.assign(shared, b);
              for (const e of entries) {
                Object.assign(e.phys, b);
                e.sim.applyPhysics(e.phys);
              }
              gui.controllersRecursive().forEach((ct) => ct.updateDisplay());
            }
          },
          'explode')
      .name('Break Physics (0.05 dt)');

  const fShared = gui.addFolder('Physics (all cloths)');
  addPhysicsControls(fShared, shared, () => {
    if (!view.link) return;
    for (const e of entries) {
      Object.assign(e.phys, shared);
      e.sim.applyPhysics(e.phys);
    }
  });

  engine.addControls?.({gui, sim: fSim, all: sims, rebuild: resetAll});
  addCloth({solver: engine.defaultSolver});

  const update = (dt: number) => {
    lastDt = dt;
    frameMs += (dt * 1000 - frameMs) * 0.05;

    let steps = 0;
    let stepDt = clock.simDt;
    if (!clock.useTicks) {
      const maxSteps =
          entries.length === 1 ? engine.maxStepsPerFrame : MAX_STEPS_PER_FRAME;
      accumulator += Math.min(dt, 0.1) * clock.timeScale;
      while (accumulator >= clock.simDt && steps < maxSteps) {
        accumulator -= clock.simDt;
        steps++;
      }
      if (steps === maxSteps) accumulator %= clock.simDt;
    } else {
      steps = 1;
      stepDt = Math.min(clock.simDt * clock.timeScale, 0.1);
    }

    engine.stepAll(sims(), steps, stepDt, clock);
  };



  const shownEntries = () => {
    const solo = entries.find((e) => e.look.solo);
    return solo ? [solo] : entries.filter((e) => e.look.visible);
  };

  const layoutTargets = (vis: Entry<C>[], W: number, H: number) => {
    const n = vis.length;
    if (view.layout === 'overlay' || n <= 1) {
      for (const e of vis) setRect(e.target, 0, 0, W, H);
      return;
    }

    let cols = 1;
    let best = -1;
    for (let k = 1; k <= n; k++) {
      const rows = Math.ceil(n / k);
      const score =
          Math.min((W - GAP * (k - 1)) / k, (H - GAP * (rows - 1)) / rows);
      if (score > best) {
        best = score;
        cols = k;
      }
    }
    const rows = Math.ceil(n / cols);
    const cw = (W - GAP * (cols - 1)) / cols;
    const ch = (H - GAP * (rows - 1)) / rows;
    vis.forEach((e, k) => {
      const row = Math.floor(k / cols);
      const inRow = row === rows - 1 ? n - cols * (rows - 1) : cols;
      const offset = ((cols - inRow) * (cw + GAP)) / 2;
      setRect(
          e.target, offset + (k % cols) * (cw + GAP), row * (ch + GAP), cw, ch);
    });
  };

  const animateRects = (vis: Entry<C>[], snap: boolean) => {
    const a = 1 - Math.exp(-Math.min(lastDt, 0.1) * 14);
    let moving = false;
    for (const e of vis) {
      const r = e.rect;
      const t = e.target;
      if (snap) {
        setRect(r, t.x, t.y, t.w, t.h);
        continue;
      }
      if (!e.shown) setRect(r, t.x + t.w / 2, t.y + t.h / 2, 0, 0);
      r.x += (t.x - r.x) * a;
      r.y += (t.y - r.y) * a;
      r.w += (t.w - r.w) * a;
      r.h += (t.h - r.h) * a;
      if (Math.abs(t.x - r.x) + Math.abs(t.y - r.y) + Math.abs(t.w - r.w) +
              Math.abs(t.h - r.h) <
          1)
        setRect(r, t.x, t.y, t.w, t.h);
      else
        moving = true;
    }
    for (const e of entries) e.shown = vis.includes(e);
    return moving;
  };

  const render = () => {
    renderer.getSize(size);
    const W = size.x;
    const H = size.y;
    const vis = shownEntries();
    layoutTargets(vis, W, H);
    const resized = W !== lastW || H !== lastH;
    lastW = W;
    lastH = H;
    const moving = animateRects(vis, resized);

    if (!moving && (vis.length <= 1 || view.layout === 'overlay')) {
      for (const e of entries) e.sim.root.visible = vis.includes(e);
      camera.aspect = W / H;
      camera.updateProjectionMatrix();
      renderer.autoClear = true;
      renderer.render(scene, camera);
    } else {
      renderer.autoClear = false;
      renderer.setScissorTest(false);
      renderer.setViewport(0, 0, W, H);
      renderer.clear();
      renderer.setScissorTest(true);
      for (const e of vis) {
        const x0 = Math.round(e.rect.x);
        const y0 = Math.round(e.rect.y);
        const w = Math.round(e.rect.x + e.rect.w) - x0;
        const h = Math.round(e.rect.y + e.rect.h) - y0;
        if (w < 1 || h < 1) continue;
        for (const o of entries) o.sim.root.visible = o === e;
        renderer.setViewport(x0, y0, w, h);
        renderer.setScissor(x0, y0, w, h);
        camera.aspect = w / h;
        camera.updateProjectionMatrix();
        renderer.render(scene, camera);
      }
      renderer.setScissorTest(false);
      renderer.setViewport(0, 0, W, H);
    }
    const visChanged =
        vis.length !== lastVis.length || vis.some((e, i) => e !== lastVis[i]);
    updateLabels(vis, H, moving || wasMoving || resized || visChanged);
    wasMoving = moving;
    lastVis = vis;
  };

  const placeLabels = (vis: Entry<C>[], H: number) => {
    const box = dom.getBoundingClientRect();
    const legend = view.layout === 'overlay' && vis.length > 1;
    const framed = !legend && vis.length > 1;
    vis.forEach((e, k) => {
      const s = e.label.style;
      s.display = 'flex';
      if (legend) {
        s.left = `${box.left + 12}px`;
        s.top = `${box.top + H - 12 - (vis.length - 1 - k) * 26}px`;
      } else {
        s.left = `${box.left + e.rect.x + 8}px`;
        s.top = `${box.top + e.rect.y + e.rect.h - 8}px`;
      }
      const f = e.frame.style;
      f.display = framed ? 'block' : 'none';
      if (framed) {
        f.left = `${box.left + e.rect.x}px`;
        f.top = `${box.top + e.rect.y}px`;
        f.width = `${e.rect.w}px`;
        f.height = `${e.rect.h}px`;
      }
    });
    for (const e of entries) {
      if (vis.includes(e)) continue;
      e.label.style.display = 'none';
      e.frame.style.display = 'none';
    }
  };
  const updateLabels = (vis: Entry<C>[], H: number, relayout: boolean) => {
    if (relayout) placeLabels(vis, H);
    labelTimer -= lastDt;
    if (labelTimer > 0) return;
    labelTimer = 0.25;
    for (const e of entries) {
      e.labelText.textContent =
          `${solverName(e.look.solver)} · ${e.sim.costText()}` +
          (e.sim.exploded() ? ' · exploded' : '');
    }
    view.physics = engine.totalCostText(sims());
    view.frame = `${frameMs.toFixed(1)} ms`;
    physicsCtrl.updateDisplay();
    frameCtrl.updateDisplay();
  };



  let drag: {entry: Entry<C>; pointerId: number}|null = null;
  const raycaster = new THREE.Raycaster();
  const ndc = new THREE.Vector2();

  const localPointer = (e: PointerEvent) => {
    const b = dom.getBoundingClientRect();
    return {px: e.clientX - b.left, py: e.clientY - b.top};
  };
  const inside = (r: Rect, px: number, py: number) => r.w >= 1 && r.h >= 1 &&
      px >= r.x && py >= r.y && px <= r.x + r.w && py <= r.y + r.h;


  const rayThrough = (px: number, py: number, r: Rect) => {
    ndc.set(((px - r.x) / r.w) * 2 - 1, -((py - r.y) / r.h) * 2 + 1);
    camera.aspect = r.w / r.h;
    camera.updateProjectionMatrix();
    raycaster.setFromCamera(ndc, camera);
    return raycaster.ray.clone();
  };


  const hitsAt = (px: number, py: number): Hit<C>[] =>
      shownEntries()
          .filter((e) => inside(e.rect, px, py))
          .map((e) => ({cloth: e.sim, ray: rayThrough(px, py, e.rect)}));

  const onPointerDown = (ev: PointerEvent) => {
    const {px, py} = localPointer(ev);
    const hits = hitsAt(px, py);
    const grabbed = engine.pointerDown(ev, hits, sims());
    const entry = grabbed && entryOf(grabbed);
    if (!entry) return;

    controls.enabled = false;
    drag = {entry, pointerId: ev.pointerId};
    dom.setPointerCapture(ev.pointerId);
  };

  const onPointerMove = (ev: PointerEvent) => {
    const {px, py} = localPointer(ev);
    if (drag) {
      if (ev.pointerId !== drag.pointerId) return;
      const r = drag.entry.rect;
      if (r.w >= 1 && r.h >= 1)
        engine.pointerMove(
            [{cloth: drag.entry.sim, ray: rayThrough(px, py, r)}], sims());
    } else {
      engine.pointerMove(hitsAt(px, py), sims());
    }
  };

  const onPointerLeave = () => {
    if (!drag) engine.pointerMove([], sims());
  };

  const endDrag = () => {
    if (!drag) return;
    engine.pointerUp(sims());
    if (dom.hasPointerCapture(drag.pointerId))
      dom.releasePointerCapture(drag.pointerId);
    drag = null;
    controls.enabled = true;
  };

  const onPointerUp = (ev: PointerEvent) => {
    if (drag && ev.pointerId === drag.pointerId) endDrag();
  };

  dom.addEventListener('pointerdown', onPointerDown, {capture: true});
  dom.addEventListener('pointermove', onPointerMove);
  dom.addEventListener('pointerleave', onPointerLeave);
  window.addEventListener('pointerup', onPointerUp);
  window.addEventListener('pointercancel', onPointerUp);



  const dispose = () => {
    endDrag();
    dom.removeEventListener('pointerdown', onPointerDown, {capture: true});
    dom.removeEventListener('pointermove', onPointerMove);
    dom.removeEventListener('pointerleave', onPointerLeave);
    window.removeEventListener('pointerup', onPointerUp);
    window.removeEventListener('pointercancel', onPointerUp);
    for (const e of entries) destroy(e);
    entries.length = 0;
    engine.dispose();
    labelLayer.remove();

    scene.background = saved.background;
    renderer.setClearColor(saved.clearColor, saved.clearAlpha);
    renderer.autoClear = saved.autoClear;
    renderer.setScissorTest(false);
    renderer.getSize(size);
    renderer.setViewport(0, 0, size.x, size.y);
    camera.aspect = size.x / size.y;
    camera.updateProjectionMatrix();
    controls.enabled = true;
  };

  return {update, render, dispose};
};