import * as THREE from 'three';
import {type ClothSim, clothGrid, type Engine, type Hit, type Look, type Physics, setOpacity, type Style} from './compare.js';
import {pickParticle} from './pick.js';
import type {SimModule} from './sim.js';
import {addSwirlControls, Swirl} from './swirl.js';

type World = InstanceType<SimModule['PhysicsWorld']>;

const SPACING = 20;
const ORIGIN_Y = 200;
const MAX_SPHERES = 1_000_000;
const P_STRIDE = 16;
const P_PINNED = 13;
const SPHERE_RADIUS = 25;

type Grid = {
  w: number; h: number; n: number; wire: number[]; surface: number[];
};

const makeGrid = (count: number, prev?: Grid): Grid => {
  const {w, h} = clothGrid(count, 4 / 3, MAX_SPHERES);
  if (prev && prev.w === w && prev.h === h) return prev;
  const wire: number[] = [];
  const surface: number[] = [];
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      if (x < w - 1) wire.push(i, i + 1);
      if (y < h - 1) wire.push(i, i + w);
      if (x < w - 1 && y < h - 1)
        surface.push(i, i + w, i + 1, i + 1, i + w, i + w + 1);
    }
  }
  return {w, h, n: w * h, wire, surface};
};

type Shared = {
  grid: Grid;
  spheres: number;
  pinnedColor: string;
  pinned: THREE.Color;
  metalness: number;
  roughness: number;
  emission: number;
};

const makeGeometry = (index: number[], n: number) => {
  const g = new THREE.BufferGeometry();
  g.setAttribute(
      'position',
      new THREE.BufferAttribute(new Float32Array(n * 3), 3)
          .setUsage(THREE.DynamicDrawUsage));
  g.setIndex(index);
  return g;
};

class WasmCloth implements ClothSim {
  readonly root = new THREE.Group();
  readonly world: World;
  grid: Grid;
  private spheres:
      THREE.InstancedMesh<THREE.SphereGeometry, THREE.MeshStandardMaterial>;
  private colors: THREE.InstancedBufferAttribute;
  private readonly wire:
      THREE.LineSegments<THREE.BufferGeometry, THREE.LineBasicMaterial>;
  private readonly surface:
      THREE.Mesh<THREE.BufferGeometry, THREE.MeshStandardMaterial>;
  private readonly rgb = new THREE.Color();
  private style: Style = 'spheres';
  private size = 0.5;
  private isExploded = false;
  private readonly marker: THREE.Mesh;
  markedIdx = -1;
  costMs = 0;

  constructor(
      wasm: SimModule, private readonly shared: Shared,
      sphereGeo: THREE.SphereGeometry, solver: number, phys: Physics,
      markerGeo: THREE.SphereGeometry, markerMat: THREE.Material) {
    this.grid = shared.grid;
    const {n} = this.grid;
    this.world = new wasm.PhysicsWorld();
    this.buildWorld(phys);
    this.colors =
        new THREE.InstancedBufferAttribute(new Float32Array(n * 3), 3);
    this.spheres = new THREE.InstancedMesh(
        sphereGeo, new THREE.MeshStandardMaterial({emissive: 0xff77aa}), n);
    this.spheres.instanceColor = this.colors;
    this.wire = new THREE.LineSegments(
        makeGeometry(this.grid.wire, n), new THREE.LineBasicMaterial());
    this.surface = new THREE.Mesh(
        makeGeometry(this.grid.surface, n), new THREE.MeshStandardMaterial({
          roughness: 0.7,
          metalness: 0.0,
          side: THREE.DoubleSide,
          flatShading: true
        }));
    this.marker = new THREE.Mesh(markerGeo, markerMat);
    this.marker.visible = false;
    for (const o of [this.spheres, this.wire, this.surface, this.marker]) {
      o.frustumCulled = false;
      this.root.add(o);
    }
    this.applyMaterial();
    this.applyPhysics(phys);
    this.world.setSolver(solver);
  }

  setSolver(solver: number) {
    this.world.setSolver(solver);
  }

  applyPhysics(p: Physics) {
    const w = this.world;
    w.setSubSteps(p.subSteps);
    w.setGravity(0, p.gravity, 0);
    w.setWind(0, 0, 0);
    w.setDamping(p.airResistance);
    w.setMass(p.mass);
    w.setSpringParams(p.stiffness, p.damping);
  }

  applyMaterial() {
    const m = this.spheres.material;
    m.metalness = this.shared.metalness;
    m.roughness = this.shared.roughness;
    m.emissiveIntensity = this.shared.emission;
  }

  applyLook(look: Look) {
    this.rgb.set(look.color);
    this.wire.material.color.copy(this.rgb);
    this.surface.material.color.copy(this.rgb);
    for (const m
             of [this.spheres.material, this.wire.material,
                 this.surface.material])
      setOpacity(m, look.opacity);
    this.style = look.style;
    this.size = look.size;
    this.spheres.visible = look.style === 'spheres';
    this.wire.visible = look.style === 'wireframe';
    this.surface.visible = look.style === 'surface';
  }

  setRenderOrder(order: number) {
    this.spheres.renderOrder = this.wire.renderOrder =
        this.surface.renderOrder = order;
  }

  reset(phys: Physics, solver: number) {
    if (this.grid !== this.shared.grid) this.resize();
    this.buildWorld(phys);
    this.applyPhysics(phys);
    this.world.setSolver(solver);
  }

  private buildWorld(phys: Physics) {
    const {w, h} = this.grid;
    this.world.createCloth(
        -w * SPACING / 2, ORIGIN_Y, 0, w, h, SPACING, phys.stiffness,
        phys.damping);
  }

  private resize() {
    const g = (this.grid = this.shared.grid);
    const old = this.spheres;
    this.colors =
        new THREE.InstancedBufferAttribute(new Float32Array(g.n * 3), 3);
    this.spheres = new THREE.InstancedMesh(old.geometry, old.material, g.n);
    this.spheres.instanceColor = this.colors;
    this.spheres.frustumCulled = false;
    this.spheres.visible = old.visible;
    this.spheres.renderOrder = old.renderOrder;
    this.root.remove(old);
    this.root.add(this.spheres);
    old.dispose();
    this.wire.geometry.dispose();
    this.wire.geometry = makeGeometry(g.wire, g.n);
    this.surface.geometry.dispose();
    this.surface.geometry = makeGeometry(g.surface, g.n);
    this.markedIdx = -1;
  }

  copyStateFrom(other: WasmCloth) {
    this.world.copyStateFrom(other.world);
  }

  costText() {
    return `${this.costMs.toFixed(2)} ms`;
  }

  drawnRadius() {
    return this.style === 'spheres' ? SPHERE_RADIUS * this.size : 0;
  }

  center(heap: Float32Array, i: number) {
    const k = (this.world.getPPtr() >>> 2) + i * P_STRIDE;
    return new THREE.Vector3(heap[k], heap[k + 1], heap[k + 2]);
  }

  exploded() {
    return this.isExploded;
  }

  sync(heap: Float32Array, pickRadius: number, showPickArea: boolean) {
    this.marker.visible = showPickArea && this.markedIdx >= 0;
    if (this.marker.visible) {
      this.marker.position.copy(this.center(heap, this.markedIdx));
      this.marker.scale.setScalar(pickRadius);
    }
    const n = this.grid.n;
    const base = this.world.getPPtr() >>> 2;
    let sum = 0;
    if (this.style === 'spheres') {
      const m = this.spheres.instanceMatrix.array as Float32Array;
      const col = this.colors.array as Float32Array;
      const s = this.size;
      const {r, g, b} = this.rgb;
      const {r: pr, g: pg, b: pb} = this.shared.pinned;
      for (let i = 0; i < n; i++) {
        const k = base + i * P_STRIDE;
        const x = heap[k], y = heap[k + 1], z = heap[k + 2];
        sum += x + y + z;
        const o = i * 16;
        m[o] = s;
        m[o + 5] = s;
        m[o + 10] = s;
        m[o + 12] = x;
        m[o + 13] = y;
        m[o + 14] = z;
        const o3 = i * 3;
        const pinned = heap[k + P_PINNED] > 0.5;
        col[o3] = pinned ? pr : r;
        col[o3 + 1] = pinned ? pg : g;
        col[o3 + 2] = pinned ? pb : b;
      }
      this.spheres.instanceMatrix.needsUpdate = true;
      this.colors.needsUpdate = true;
    } else {
      const geo = this.style === 'wireframe' ? this.wire.geometry :
                                               this.surface.geometry;
      const attr = geo.getAttribute('position') as THREE.BufferAttribute;
      const pos = attr.array as Float32Array;
      for (let i = 0; i < n; i++) {
        const k = base + i * P_STRIDE;
        const x = heap[k], y = heap[k + 1], z = heap[k + 2];
        sum += x + y + z;
        pos[i * 3] = x;
        pos[i * 3 + 1] = y;
        pos[i * 3 + 2] = z;
      }
      attr.needsUpdate = true;
    }
    this.isExploded = !Number.isFinite(sum);
  }

  dispose() {
    this.wire.geometry.dispose();
    this.surface.geometry.dispose();
    this.spheres.material.dispose();
    this.wire.material.dispose();
    this.surface.material.dispose();
    this.spheres.dispose();
    this.world.delete();
  }
}

export const createWasmEngine = async(
    getWasmModule: () => Promise<SimModule>,
    camera: THREE.Camera): Promise<Engine<WasmCloth>> => {
  const wasm = await getWasmModule();
  const sphereGeo = new THREE.SphereGeometry(SPHERE_RADIUS, 8, 6);
  const markerGeo = new THREE.SphereGeometry(1, 24, 16);
  const markerMat = new THREE.MeshBasicMaterial(
      {color: 0xffffff, transparent: true, opacity: 0.15, depthWrite: false});
  const picking = {pickRadius: 30, showPickArea: true};
  const grid = makeGrid(1200);
  const pinnedColor = '#ffffff';
  const shared: Shared = {
    grid,
    spheres: grid.n,
    pinnedColor,
    pinned: new THREE.Color(pinnedColor),
    metalness: 0.1,
    roughness: 0.45,
    emission: 0
  };
  const swirl = new Swirl(100);
  let totalMs = 0;
  let drag: {idx: number; wasAnchor: boolean; cloth: WasmCloth}|null = null;
  const dragPlane = new THREE.Plane();
  const hitPoint = new THREE.Vector3();
  const grabOffset = new THREE.Vector3();
  const pickAcross = (hits: Hit<WasmCloth>[]) => {
    let best: {
      idx: number; distance: number; depth: number; cloth: WasmCloth;
      ray: THREE.Ray
    }|null = null;
    for (const {cloth, ray} of hits) {
      const h = pickParticle(
          wasm.HEAPF32, cloth.world.getPPtr() >>> 2, cloth.grid.n, P_STRIDE,
          ray, picking.pickRadius, cloth.drawnRadius());
      if (h &&
          (!best || h.distance < best.distance ||
           (h.distance === best.distance && h.depth < best.depth)))
        best = {idx: h.index, distance: h.distance, depth: h.depth, cloth, ray};
    }
    return best;
  };
  const mark = (all: WasmCloth[], cloth: WasmCloth|null, idx: number) => {
    for (const c of all) c.markedIdx = c === cloth ? idx : -1;
  };
  const moveSwirledPins = (cloths: WasmCloth[], dt: number) => {
    swirl.advance(dt);
    const ref = cloths[0];
    const {w, n} = ref.grid;
    const heap = wasm.HEAPF32;
    const base = ref.world.getPPtr() >>> 2;
    for (let i = 0; i < n; i++) {
      const k = base + i * P_STRIDE;
      if (heap[k + P_PINNED] < 0.5 || i === drag?.idx) continue;
      const p = swirl.place(
          i, heap[k], heap[k + 1], heap[k + 2], (i % w) / (w - 1));
      for (const c of cloths) c.world.setParticlePos(i, p.x, p.y, p.z);
    }
    swirl.prune();
  };
  const engine: Engine<WasmCloth> = {
    physics: [
      {key: 'subSteps', name: 'Sub-Steps', min: 1, max: 20, step: 1},
      {key: 'gravity', name: 'Gravity Y (- = down)', min: -10000, max: 10000},
      {key: 'airResistance', name: 'Air Resistance', min: 0.85, max: 1.0},
      {key: 'mass', name: 'Particle Mass (kg)', min: 0.1, max: 5.0},
      {key: 'stiffness', name: 'Spring Stiffness (k)', min: 100, max: 8000},
      {key: 'damping', name: 'Spring Damping', min: 0, max: 20}
    ],
    physicsDefaults: {
      subSteps: 16,
      gravity: -400,
      airResistance: 0.94,
      mass: 1.0,
      stiffness: 500,
      damping: 10.0
    },
    styles: {Spheres: 'spheres', Wireframe: 'wireframe', Surface: 'surface'},
    defaultStyle: 'spheres',
    defaultSolver: 2,
    maxStepsPerFrame: 8,
    hasSize: true,
    hint: 'drag · ctrl+click pins',
    addControls(ui) {
      const spheresCtrl =
          ui.sim.add(shared, 'spheres', 100, 10000, 1)
              .name('Spheres')
              .onFinishChange((v: number) => {
                shared.grid = makeGrid(v, shared.grid);
                shared.spheres = shared.grid.n;
                spheresCtrl.updateDisplay();
                ui.rebuild();
              });
      addSwirlControls(ui.gui, swirl, 400);
      const fRender = ui.gui.addFolder('Rendering');
      const applyMaterial = () => {
        for (const c of ui.all()) c.applyMaterial();
      };
      fRender.add(shared, 'metalness', 0, 1)
          .name('Metalness')
          .onChange(applyMaterial);
      fRender.add(shared, 'roughness', 0, 1)
          .name('Roughness')
          .onChange(applyMaterial);
      fRender.add(shared, 'emission', 0, 5)
          .name('Glow Strength')
          .onChange(applyMaterial);
      fRender.addColor(shared, 'pinnedColor')
          .name('Pinned Color')
          .onChange((v: string) => shared.pinned.set(v));
      const fPick = ui.gui.addFolder('Picking');
      fPick.add(picking, 'pickRadius', 1, 150).name('Pick radius');
      fPick.add(picking, 'showPickArea').name('Show pick area');
    },
    onReset: () => swirl.clear(),
    createCloth: (solver, phys) => new WasmCloth(
        wasm, shared, sphereGeo, solver, phys, markerGeo, markerMat),
    stepAll(cloths, steps, stepDt) {
      if (steps > 0 && swirl.active && cloths.length > 0)
        moveSwirledPins(cloths, steps * stepDt);
      let total = 0;
      for (const c of cloths) {
        const t0 = performance.now();
        for (let s = 0; s < steps; s++) c.world.step(stepDt);
        const ms = performance.now() - t0;
        total += ms;
        c.costMs = c.costMs === 0 ? ms : c.costMs + (ms - c.costMs) * 0.05;
      }
      totalMs = totalMs === 0 ? total : totalMs + (total - totalMs) * 0.05;
      const heap = wasm.HEAPF32;
      for (const c of cloths)
        c.sync(heap, picking.pickRadius, picking.showPickArea);
    },
    totalCostText: () => `${totalMs.toFixed(2)} ms / frame (CPU)`,
    pointerDown(e: PointerEvent, hits: Hit<WasmCloth>[], all: WasmCloth[]) {
      if (e.button !== 0 && !e.ctrlKey) return null;
      const hit = pickAcross(hits);
      if (!hit) return null;
      const pinnedNow = hit.cloth.world.isPinned(hit.idx);
      const wasAnchor = e.ctrlKey ? !pinnedNow : pinnedNow;
      for (const c of all)
        c.world.setPinned(hit.idx, e.ctrlKey ? wasAnchor : true);
      const center = hit.cloth.center(wasm.HEAPF32, hit.idx);
      dragPlane.setFromNormalAndCoplanarPoint(
          camera.getWorldDirection(new THREE.Vector3()), center);
      if (hit.ray.intersectPlane(dragPlane, hitPoint))
        grabOffset.subVectors(center, hitPoint);
      else
        grabOffset.set(0, 0, 0);
      drag = {idx: hit.idx, wasAnchor, cloth: hit.cloth};
      mark(all, hit.cloth, hit.idx);
      return hit.cloth;
    },
    pointerMove(hits, all) {
      if (!drag) {
        const h = picking.showPickArea ? pickAcross(hits) : null;
        mark(all, h?.cloth ?? null, h?.idx ?? -1);
        return;
      }
      const ray = hits[0]?.ray;
      if (!ray || !ray.intersectPlane(dragPlane, hitPoint)) return;
      const p = hitPoint.add(grabOffset);
      for (const c of all) c.world.setParticlePos(drag.idx, p.x, p.y, p.z);
    },
    pointerUp(all) {
      if (!drag) return;
      for (const c of all) c.world.setPinned(drag.idx, drag.wasAnchor);
      drag = null;
    },
    dispose() {
      sphereGeo.dispose();
      markerGeo.dispose();
      markerMat.dispose();
    }
  };
  return engine;
};
