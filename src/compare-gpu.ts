import * as THREE from 'three';
import * as TSL from 'three/tsl';
import {LineBasicNodeMaterial, MeshBasicNodeMaterial, MeshStandardNodeMaterial, StorageBufferNode, type WebGPURenderer} from 'three/webgpu';
import {type Clock, type ClothSim, clothGrid, type Engine, type Hit, type Look, type Physics, setOpacity, type Style} from './compare.js';
import {createGpuSim, GlKit, glKit, type GpuSim} from './gl-cloth.js';
import {getGpuKit, gpuBackend, type GpuKit, type GpuParams, maxParticles} from './gpu-cloth.js';
import {pickParticle} from './pick.js';
import {addSwirlControls, Swirl} from './swirl.js';

const SPHERE_RADIUS = 25;
const MAX_SPHERES = 1_000_000;
const VELOCITY_VERLET = 7;

const gpuParams = (solver: number, p: Physics, clock: Clock): GpuParams => ({
  timeScale: clock.timeScale,
  subSteps: p.subSteps,
  solver,
  gravityY: p.gravity,
  mass: p.mass,
  stiffness: p.stiffness,
  damping: p.damping,
  airResistance: p.airResistance,
  useTicks: clock.useTicks
});

const colorUniform = (hex: string) => TSL.uniform(new THREE.Color(hex));
const numberUniform = (value: number) => TSL.uniform(value);

type Shared = {
  kit: GpuKit|GlKit; w: number; h: number; plane: THREE.PlaneGeometry;
  wire: THREE.BufferGeometry | null;
  sphereGeo: THREE.InstancedBufferGeometry;
  markerGeo: THREE.SphereGeometry;
  spheres: number;
  pinnedColor: string;
  pinned: ReturnType<typeof colorUniform>;
  metalness: number;
  roughness: number;
  emission: number;
  pickRadius: ReturnType<typeof numberUniform>;
};

const makePlane = (w: number, h: number) =>
    new THREE.PlaneGeometry(1, 1, w - 1, h - 1);

const makeSpheres = (n: number) => {
  const sphere = new THREE.SphereGeometry(SPHERE_RADIUS, 8, 6);
  const g = new THREE.InstancedBufferGeometry();
  g.setIndex(sphere.getIndex());
  for (const name of ['position', 'normal', 'uv'])
    g.setAttribute(name, sphere.getAttribute(name));
  g.instanceCount = n;
  return g;
};

const wireOf = (s: Shared) => {
  if (s.wire) return s.wire;
  const {w, h} = s;
  const g = new THREE.BufferGeometry();
  g.setAttribute(
      'position', new THREE.BufferAttribute(new Float32Array(w * h * 3), 3));
  const edges: number[] = [];
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      if (x < w - 1) edges.push(i, i + 1);
      if (y < h - 1) edges.push(i, i + w);
    }
  }
  g.setIndex(edges);
  s.wire = g;
  return g;
};

class GpuClothView implements ClothSim {
  readonly root = new THREE.Group();
  sim: GpuSim;
  private readonly spheres:
      THREE.Mesh<THREE.InstancedBufferGeometry, MeshStandardNodeMaterial>;
  private readonly surface:
      THREE.Mesh<THREE.PlaneGeometry, MeshStandardNodeMaterial>;
  private readonly wire:
      THREE.LineSegments<THREE.BufferGeometry, LineBasicNodeMaterial>;
  private readonly marker:
      THREE.Mesh<THREE.SphereGeometry, MeshBasicNodeMaterial>;
  private readonly color = colorUniform('#ffffff');
  private readonly size = numberUniform(0.5);
  private readonly markNode = numberUniform(0);
  private style: Style = 'spheres';
  solver: number;
  phys: Physics;
  markedIdx = -1;
  dispatches = 0;

  constructor(
      private readonly shared: Shared, solver: number, phys: Physics,
      private readonly clock: Clock) {
    this.solver = solver;
    this.phys = phys;
    this.sim = createGpuSim(
        shared.kit, gpuParams(solver, phys, clock), clock.simDt, shared.w,
        shared.h);
    this.spheres = new THREE.Mesh(
        shared.sphereGeo, new MeshStandardNodeMaterial({emissive: 0xff77aa}));
    this.surface = new THREE.Mesh(shared.plane, new MeshStandardNodeMaterial({
      roughness: 0.7,
      metalness: 0.0,
      side: THREE.DoubleSide,
      flatShading: true
    }));
    this.wire = new THREE.LineSegments(
        new THREE.BufferGeometry(), new LineBasicNodeMaterial());
    this.wire.visible = false;
    this.marker = new THREE.Mesh(shared.markerGeo, new MeshBasicNodeMaterial({
      color: 0xffffff,
      transparent: true,
      opacity: 0.15,
      depthWrite: false
    }));
    this.marker.visible = false;
    this.bindPositions();
    for (const o of [this.spheres, this.wire, this.surface, this.marker]) {
      o.frustumCulled = false;
      this.root.add(o);
    }
    this.applyMaterial();
    if (solver === VELOCITY_VERLET) this.prime();
  }

  setSolver(solver: number) {
    this.solver = solver;
    if (solver === VELOCITY_VERLET) this.prime();
  }

  applyPhysics(p: Physics) {
    this.phys = p;
  }

  applyMaterial() {
    const m = this.spheres.material;
    m.metalness = this.shared.metalness;
    m.roughness = this.shared.roughness;
    m.emissiveIntensity = this.shared.emission;
  }

  applyLook(look: Look) {
    this.color.value.set(look.color);
    this.wire.material.color.copy(this.color.value);
    this.surface.material.color.copy(this.color.value);
    for (const m
             of [this.spheres.material, this.wire.material,
                 this.surface.material])
      setOpacity(m, look.opacity);
    this.style = look.style;
    this.size.value = look.size;
    this.spheres.visible = look.style === 'spheres';
    this.wire.visible = look.style === 'wireframe';
    this.surface.visible = look.style === 'surface';
    if (this.wire.visible) this.wire.geometry = wireOf(this.shared);
  }

  setRenderOrder(order: number) {
    this.spheres.renderOrder = this.wire.renderOrder =
        this.surface.renderOrder = order;
  }

  reset(phys: Physics, solver: number) {
    this.phys = phys;
    this.solver = solver;
    const s = this.shared;
    if (this.sim.w === s.w && this.sim.h === s.h) {
      this.sim.reset();
    } else {
      this.sim.dispose();
      this.sim = createGpuSim(
          s.kit, gpuParams(solver, phys, this.clock), this.clock.simDt, s.w,
          s.h);
      this.bindPositions();
      this.surface.geometry = s.plane;
      if (this.wire.visible) this.wire.geometry = wireOf(s);
      this.markedIdx = -1;
    }
    // WasmCloth.reset ends with setSolver.
    if (solver === VELOCITY_VERLET) this.prime();
  }

  copyStateFrom(other: GpuClothView) {
    this.sim.copyStateFrom(other.sim);
    if (this.solver === VELOCITY_VERLET) this.prime();
  }

  costText() {
    return `${Math.round(this.dispatches)} dispatches`;
  }

  exploded() {
    return this.sim.exploded;
  }

  drawnRadius() {
    return this.style === 'spheres' ? SPHERE_RADIUS * this.size.value : 0;
  }

  center(i: number) {
    const p = this.sim.pinnedPos(i);
    if (p) return new THREE.Vector3(p[0], p[1], p[2]);
    const s = this.sim.snapshot;
    return s ? new THREE.Vector3(s[i * 4], s[i * 4 + 1], s[i * 4 + 2]) :
               new THREE.Vector3();
  }

  syncMarker(showPickArea: boolean) {
    this.marker.visible = showPickArea && this.markedIdx >= 0;
    if (this.marker.visible) this.markNode.value = this.markedIdx;
  }

  dispose() {
    this.spheres.material.dispose();
    this.surface.material.dispose();
    this.wire.material.dispose();
    this.marker.material.dispose();
    this.sim.dispose();
  }

  private prime() {
    this.sim.prime(
        gpuParams(this.solver, this.phys, this.clock), this.clock.simDt);
  }

  private bindPositions() {
    const positions = this.sim.positions;
    const particle = positions.element(TSL.instanceIndex);
    const vertex = positions.element(TSL.vertexIndex).xyz;
    const spheres = this.spheres.material;
    spheres.positionNode = TSL.positionLocal.mul(this.size).add(particle.xyz);
    spheres.colorNode = TSL.varying(TSL.select(
        particle.w.greaterThan(0.5), this.shared.pinned, this.color));
    this.surface.material.positionNode = vertex;
    this.wire.material.positionNode = vertex;
    this.marker.material.positionNode =
        TSL.positionLocal.mul(this.shared.pickRadius)
            .add(positions.element(TSL.int(this.markNode)).xyz);
    for (const m
             of [spheres, this.surface.material, this.wire.material,
                 this.marker.material])
      m.needsUpdate = true;
  }
}

export const createGpuEngine = async(
    renderer: WebGPURenderer,
    camera: THREE.Camera): Promise<Engine<GpuClothView>> => {
  const gl = glKit(renderer);
  const backend = gl ? undefined : gpuBackend(renderer);
  const device = backend?.device;
  const kit = device ? await getGpuKit(device) : gl;
  if (!kit) throw new Error('compute: no WebGPU or WebGL2 float targets');
  const maxPoints = Math.min(
      MAX_SPHERES,
      kit instanceof GlKit ? kit.maxParticles : maxParticles(kit.device));
  const backendName = gl ? 'WebGL2' : 'GPU';
  const {w, h} = clothGrid(1200, 4 / 3, maxPoints);
  const pinnedColor = '#ffffff';
  const shared: Shared = {
    kit,
    w,
    h,
    plane: makePlane(w, h),
    wire: null,
    sphereGeo: makeSpheres(w * h),
    markerGeo: new THREE.SphereGeometry(1, 24, 16),
    spheres: w * h,
    pinnedColor,
    pinned: colorUniform(pinnedColor),
    metalness: 0.1,
    roughness: 0.45,
    emission: 0,
    pickRadius: numberUniform(30)
  };
  const picking = {pickRadius: 30, showPickArea: true};
  const swirl = new Swirl(100);
  let totalDispatches = 0;
  let drag: {idx: number; wasAnchor: boolean; cloth: GpuClothView}|null = null;
  const dragPlane = new THREE.Plane();
  const hitPoint = new THREE.Vector3();
  const grabOffset = new THREE.Vector3();

  const pickAcross = (hits: Hit<GpuClothView>[]) => {
    let best: {
      idx: number; distance: number; depth: number; cloth: GpuClothView;
      ray: THREE.Ray
    }|null = null;
    for (const {cloth, ray} of hits) {
      const snapshot = cloth.sim.snapshot;
      if (!snapshot) continue;
      const h = pickParticle(
          snapshot, 0, cloth.sim.count, 4, ray, picking.pickRadius,
          cloth.drawnRadius());
      if (h &&
          (!best || h.distance < best.distance ||
           (h.distance === best.distance && h.depth < best.depth)))
        best = {idx: h.index, distance: h.distance, depth: h.depth, cloth, ray};
    }
    return best;
  };
  const mark = (all: GpuClothView[], cloth: GpuClothView|null, idx: number) => {
    for (const c of all) c.markedIdx = c === cloth ? idx : -1;
  };
  const moveSwirledPins = (cloths: GpuClothView[], dt: number) => {
    swirl.advance(dt);
    const ref = cloths[0].sim;
    const w = shared.w;
    for (const [i, p] of ref.pinEntries()) {
      if (!p || i === drag?.idx) continue;
      const q = swirl.place(i, p[0], p[1], p[2], (i % w) / (w - 1));
      for (const c of cloths) c.sim.setParticlePos(i, q.x, q.y, q.z);
    }
    swirl.prune();
  };
  const engine: Engine<GpuClothView> = {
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
          ui.sim.add(shared, 'spheres', 100, maxPoints, 1)
              .name('Spheres')
              .onFinishChange((v: number) => {
                const g = clothGrid(v, 4 / 3, maxPoints);
                if (g.w !== shared.w || g.h !== shared.h) {
                  shared.w = g.w;
                  shared.h = g.h;
                  shared.plane.dispose();
                  shared.plane = makePlane(g.w, g.h);
                  shared.wire?.dispose();
                  shared.wire = null;
                  shared.sphereGeo.instanceCount = g.w * g.h;
                }
                shared.spheres = g.w * g.h;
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
          .onChange((v: string) => shared.pinned.value.set(v));
      const fPick = ui.gui.addFolder('Picking');
      fPick.add(picking, 'pickRadius', 1, 150).name('Pick radius');
      fPick.add(picking, 'showPickArea').name('Show pick area');
    },
    onReset: () => swirl.clear(),
    createCloth: (solver, phys, clock) =>
        new GpuClothView(shared, solver, phys, clock),
    stepAll(cloths, steps, stepDt, clock) {
      if (steps > 0 && swirl.active && cloths.length > 0)
        moveSwirledPins(cloths, steps * stepDt);
      for (const c of cloths)
        c.sim.prepareFrame(gpuParams(c.solver, c.phys, clock), stepDt);
      const encoder = device?.createCommandEncoder();
      const pass = encoder?.beginComputePass();
      let total = 0;
      for (const c of cloths) {
        const n = c.sim.encode(pass, steps, c.solver);
        c.dispatches =
            c.dispatches === 0 ? n : c.dispatches + (n - c.dispatches) * 0.05;
        total += n;
      }
      pass?.end();
      for (const c of cloths) c.sim.encodeCopies(encoder, backend);
      if (device && encoder) device.queue.submit([encoder.finish()]);
      for (const c of cloths) c.sim.afterSubmit();
      shared.pickRadius.value = picking.pickRadius;
      for (const c of cloths) c.syncMarker(picking.showPickArea);
      totalDispatches = totalDispatches === 0 ?
          total :
          totalDispatches + (total - totalDispatches) * 0.05;
    },
    totalCostText: () =>
        `${Math.round(totalDispatches)} dispatches / frame (${backendName})`,
    pointerDown(
        e: PointerEvent, hits: Hit<GpuClothView>[], all: GpuClothView[]) {
      if (e.button !== 0 && !e.ctrlKey) return null;
      for (const h of hits) h.cloth.sim.requestSnapshot();
      const hit = pickAcross(hits);
      if (!hit) return null;
      const pinnedNow = hit.cloth.sim.isPinned(hit.idx);
      const wasAnchor = e.ctrlKey ? !pinnedNow : pinnedNow;
      for (const c of all)
        c.sim.setPinned(hit.idx, e.ctrlKey ? wasAnchor : true);
      const center = hit.cloth.center(hit.idx);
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
        for (const h of hits) h.cloth.sim.requestSnapshot();
        const h = picking.showPickArea ? pickAcross(hits) : null;
        mark(all, h?.cloth ?? null, h?.idx ?? -1);
        return;
      }
      const ray = hits[0]?.ray;
      if (!ray || !ray.intersectPlane(dragPlane, hitPoint)) return;
      const p = hitPoint.add(grabOffset);
      for (const c of all) c.sim.setParticlePos(drag.idx, p.x, p.y, p.z);
    },
    pointerUp(all) {
      if (!drag) return;
      for (const c of all) c.sim.setPinned(drag.idx, drag.wasAnchor);
      drag = null;
    },
    dispose() {
      shared.plane.dispose();
      shared.wire?.dispose();
      shared.sphereGeo.dispose();
      shared.markerGeo.dispose();
    }
  };
  return engine;
};
