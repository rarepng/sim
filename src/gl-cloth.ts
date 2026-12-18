import * as THREE from 'three';
import {int, ivec2, texture, textureLoad, uniform} from 'three/tsl';
import {type Node, type NodeMaterial, QuadMesh, type StorageBufferNode, type TextureNode, type WebGPURenderer} from 'three/webgpu';

import {EDIT_TEXTURES, EDITS_PER_ROW, type GlIO, glKernels, type GlKernels, SCALAR_TEXTURES, SCRATCH_TEXTURES, STATE_TEXTURES} from './gl-kernels.js';
import {CG_MAX_ITERS, cornerPins, EDIT_PIN, EDIT_POS, type GpuBackend, GpuCloth, type GpuKit, type GpuParams, initialState, SOLVER_IMPLICIT, SOLVER_RK2, SOLVER_RK4, SOLVER_VELOCITY_VERLET, SPACING, WORKGROUP_SIZE} from './gpu-cloth.js';

type RT = THREE.RenderTarget;
type Pins = Map<number, Float32Array|null>;
type Edits = {
  capacity: number; posData: Float32Array; infoData: Float32Array;
  pos: THREE.DataTexture;
  info: THREE.DataTexture;
  state: RT;
};

export class GlKit {
  readonly maxParticles: number;
  private readonly quad = new QuadMesh();
  private readonly camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  private readonly edits: THREE.Mesh<THREE.InstancedBufferGeometry>;
  private depth = 0;
  private savedTarget: ReturnType<WebGPURenderer['getRenderTarget']> = null;
  private savedAutoClear = true;

  constructor(readonly renderer: WebGPURenderer) {
    const gl = renderer.getContext() as WebGL2RenderingContext;
    const size = gl.getParameter(gl.MAX_TEXTURE_SIZE) as number;
    this.maxParticles =
        Math.min(Math.floor(size * size * 3 / 4), size * EDITS_PER_ROW);
    const quad = new THREE.PlaneGeometry(0.5, 0.5);
    const geometry = new THREE.InstancedBufferGeometry();
    geometry.setIndex(quad.getIndex());
    geometry.setAttribute('position', quad.getAttribute('position'));
    this.edits = new THREE.Mesh(geometry);
    this.edits.frustumCulled = false;
  }

  passes(run: () => void) {
    const r = this.renderer;
    if (this.depth++ === 0) {
      this.savedTarget = r.getRenderTarget();
      this.savedAutoClear = r.autoClear;
      r.autoClear = false;
    }
    try {
      run();
    } finally {
      if (--this.depth === 0) {
        r.setRenderTarget(this.savedTarget);
        r.autoClear = this.savedAutoClear;
      }
    }
  }

  draw(material: NodeMaterial, target: RT) {
    this.quad.material = material;
    this.renderer.setRenderTarget(target);
    this.quad.render(this.renderer);
  }

  drawEdits(material: NodeMaterial, target: RT, count: number) {
    this.edits.material = material;
    this.edits.geometry.instanceCount = count;
    this.renderer.setRenderTarget(target);
    this.renderer.render(this.edits, this.camera);
  }
}

const kits = new WeakMap<WebGPURenderer, GlKit>();

export const glKit = (renderer: WebGPURenderer): GlKit|null => {
  const backend = renderer.backend as unknown as {
    isWebGLBackend?: boolean;
    extensions?: {get(name: string): unknown}
  };
  if (!backend.isWebGLBackend ||
      !backend.extensions?.get('EXT_color_buffer_float'))
    return null;
  let kit = kits.get(renderer);
  if (!kit) {
    kit = new GlKit(renderer);
    kits.set(renderer, kit);
  }
  return kit;
};

export interface GpuSim {
  readonly count: number;
  readonly w: number;
  readonly h: number;
  readonly positions: Pick<StorageBufferNode<'vec4'>, 'element'>;
  readonly snapshot: Float32Array|null;
  readonly exploded: boolean;
  prepareFrame(p: GpuParams, stepDt: number): void;
  encode(pass: GPUComputePassEncoder|undefined, steps: number, solver: number):
      number;
  encodeCopies(
      encoder: GPUCommandEncoder|undefined,
      backend: GpuBackend|undefined): void;
  afterSubmit(): void;
  requestSnapshot(): void;
  isPinned(i: number): boolean;
  pinnedPos(i: number): Float32Array|null;
  pinEntries(): Iterable<[number, Float32Array|null]>;
  setPinned(i: number, pin: boolean): void;
  setParticlePos(i: number, x: number, y: number, z: number): void;
  prime(p: GpuParams, simDt: number): void;
  reset(): void;
  copyStateFrom(src: this): void;
  dispose(): void;
}

export class GlCloth implements GpuSim {
  readonly count: number;
  readonly positions: Pick<StorageBufferNode<'vec4'>, 'element'>;
  snapshot: Float32Array|null = null;
  private readonly groups: number;
  private readonly io: GlIO;
  private readonly kernels: GlKernels;
  private readonly renderPos: TextureNode;
  private readonly state: [RT, RT];
  private scratch: [RT, RT]|null = null;
  private q: RT|null = null;
  private readonly partials: RT;
  private readonly lanes: RT;
  private readonly scalars: [RT, RT];
  private readonly flag: RT;
  private edits: Edits;
  private editCount = 0;
  private pingPong = 0;
  private scalarSide = 0;
  private dispatched = 0;
  private subSteps = 1;

  private pins: Pins;
  private readonly queued = new Map < number, {
    pin?: boolean;
    pos?: Float32Array
  }
  >();
  private readonly fetchTokens = new Map<number, number>();
  private readonly toFetch = new Set<number>();
  private tokens = 0;
  private generation = 0;
  private disposed = false;
  private unchecked = true;
  private flagBusy = false;
  private flagCopy = false;
  private explodedFlag = false;
  private snapshotWanted = false;
  private snapshotBusy = false;

  constructor(
      private readonly kit: GlKit, params: GpuParams, simDt: number,
      readonly w: number, readonly h: number) {
    this.count = w * h;
    this.groups = Math.ceil(this.count / WORKGROUP_SIZE);
    this.state =
        [this.target(w, h, STATE_TEXTURES), this.target(w, h, STATE_TEXTURES)];
    this.partials = this.target(
        WORKGROUP_SIZE, Math.ceil(this.groups / WORKGROUP_SIZE), ['out']);
    this.lanes = this.target(WORKGROUP_SIZE, 1, ['out']);
    this.scalars = [
      this.target(1, 1, SCALAR_TEXTURES), this.target(1, 1, SCALAR_TEXTURES)
    ];
    this.flag = this.target(1, 1, ['out']);
    this.edits = this.makeEdits(EDITS_PER_ROW);
    const nodes = (rt: RT) => rt.textures.map((t) => texture(t));
    const placeholder = this.state[1].textures[0];
    this.io = {
      state: nodes(this.state[0]),
      scratch: nodes(this.state[1]),
      q: texture(placeholder),
      red: texture(placeholder),
      partials: texture(this.partials.textures[0]),
      lanes: texture(this.lanes.textures[0]),
      scalA: texture(this.scalars[0].textures[0]),
      scalB: texture(this.scalars[0].textures[1]),
      editPos: texture(this.edits.pos),
      editInfo: texture(this.edits.info),
      edit: nodes(this.edits.state),
      src: nodes(this.state[1]),
      gridW: uniform(int(w)),
      gridH: uniform(int(h)),
      count: uniform(int(this.count)),
      groups: uniform(int(this.groups)),
      editCount: uniform(int(0)),
      subSteps: uniform(int(1)),
      solver: uniform(int(0)),
      gravityY: uniform(0),
      mass: uniform(1),
      stiffness: uniform(0),
      damping: uniform(0),
      simDt: uniform(0),
      restLen: uniform(SPACING),
      scale: uniform(1),
      globalDamping: uniform(1)
    };
    this.kernels = glKernels(this.io);
    this.renderPos = texture(this.state[0].textures[0]);
    this.positions = {
      element: (index: Node|number) => this.positionAt(index)
    } as unknown as Pick<StorageBufferNode<'vec4'>, 'element'>;
    this.syncUniforms(params, simDt);
    this.pins = cornerPins(w);
    this.load();
  }

  prepareFrame(p: GpuParams, stepDt: number) {
    this.syncUniforms(p, stepDt);
    this.writeEdits();
  }

  encode(_pass: unknown, steps: number, solver: number) {
    const k = this.kernels;
    const start = this.dispatched;
    this.kit.passes(() => {
      if (this.editCount > 0) this.applyEdits();
      const substeps = steps * this.subSteps;
      for (let s = 0; s < substeps; s++) {
        if (solver === SOLVER_VELOCITY_VERLET) {
          this.dispatch(k.vvPass1);
          this.dispatch(k.vvPass2);
        } else if (solver === SOLVER_IMPLICIT) {
          this.implicitStep();
        } else if (solver === SOLVER_RK4) {
          const [a, b] = this.scratchTargets();
          this.rkStage(k.rkStage1, a, b);
          this.rkStage(k.rk4Stage2, b, a);
          this.rkStage(k.rk4Stage3, a, b);
          this.bindScratch(a);
          this.dispatch(k.rk4Final);
        } else if (solver === SOLVER_RK2) {
          const [a, b] = this.scratchTargets();
          this.rkStage(k.rkStage1, a, b);
          this.bindScratch(a);
          this.dispatch(k.rk2Final);
        } else {
          this.dispatch(k.cxextra);
        }
      }
      if (substeps > 0) this.unchecked = true;
      if (this.unchecked && !this.flagBusy) {
        this.run(k.finitePartials, this.partials);
        this.total(k.finiteReduce, this.flag);
        this.unchecked = false;
        this.flagBusy = this.flagCopy = true;
      }
    });
    return this.dispatched - start;
  }

  encodeCopies(_encoder?: unknown, _backend?: unknown) {
    const side = this.readSide();
    if (this.flagCopy) {
      this.flagCopy = false;
      this.readBack(
          this.flag, 0, 0, 1, 1,
          (data) => {
            this.explodedFlag = data[0] > 0.5;
          },
          () => {
            this.flagBusy = false;
          });
    }
    if (this.snapshotWanted && !this.snapshotBusy) {
      this.snapshotWanted = false;
      this.snapshotBusy = true;
      this.readBack(
          side, 0, 0, this.w, this.h,
          (data) => {
            const s = (this.snapshot ??= new Float32Array(this.count * 4));
            const row = this.w * 4;
            for (let r = 0; r < this.h; r++)
              s.set(
                  data.subarray(r * row, (r + 1) * row),
                  (this.h - 1 - r) * row);
          },
          () => {
            this.snapshotBusy = false;
          });
    }
    for (const i of this.toFetch) {
      const token = this.fetchTokens.get(i);
      const x = i % this.w;
      const y = (i - x) / this.w;
      this.readBack(side, x, this.h - 1 - y, 1, 1, (data) => {
        if (this.fetchTokens.get(i) !== token) return;
        this.fetchTokens.delete(i);
        this.pins.set(i, data.slice(0, 3));
      }, () => {});
    }
    this.toFetch.clear();
  }

  afterSubmit() {}

  requestSnapshot() {
    this.snapshotWanted = true;
  }

  get exploded() {
    return this.explodedFlag;
  }

  isPinned(i: number) {
    return this.pins.has(i);
  }

  pinnedPos(i: number) {
    return this.pins.get(i) ?? null;
  }

  pinEntries() {
    return this.pins.entries();
  }

  setPinned(i: number, pin: boolean) {
    this.queue(i).pin = pin;
    if (!pin) {
      this.pins.delete(i);
      this.cancelFetch(i);
    } else if (!this.pins.has(i)) {
      this.pins.set(i, null);
      this.requestFetch(i);
    }
  }

  setParticlePos(i: number, x: number, y: number, z: number) {
    const p = Float32Array.of(x, y, z);
    this.queue(i).pos = p;
    if (this.pins.has(i)) {
      this.pins.set(i, p);
      this.cancelFetch(i);
    }
  }

  flushEdits() {
    if (this.queued.size === 0) return;
    this.writeEdits();
    this.kit.passes(() => this.applyEdits());
  }

  prime(p: GpuParams, simDt: number) {
    this.syncUniforms(p, simDt);
    this.writeEdits();
    this.kit.passes(() => {
      if (this.editCount > 0) this.applyEdits();
      this.dispatch(this.kernels.vvPrime);
    });
  }

  reset() {
    this.load();
    this.restart(cornerPins(this.w));
  }

  copyStateFrom(src: GlCloth) {
    if (src.w !== this.w || src.h !== this.h)
      throw new Error('copyStateFrom: cloths differ in size');
    src.flushEdits();
    src.readSide().textures.forEach((t, i) => {
      this.io.src[i].value = t;
    });
    this.kit.passes(() => this.run(this.kernels.copy, this.state[0]));
    this.pingPong = 0;
    this.bindState();
    this.restart(new Map(src.pins));
    for (const [i, p] of this.pins)
      if (!p) this.requestFetch(i);
    this.explodedFlag = src.explodedFlag;
  }

  dispose() {
    this.disposed = true;
    const targets = [
      ...this.state, ...(this.scratch ?? []), this.q, this.partials, this.lanes,
      ...this.scalars, this.flag
    ];
    for (const t of targets) t?.dispose();
    this.disposeEdits();
    for (const m of Object.values(this.kernels)) m.dispose();
  }

  private implicitStep() {
    const k = this.kernels;
    const sets = this.scratchTargets();
    const q = this.qTarget();
    this.run(k.implicitSetup, sets[0]);
    this.reduce(sets[0].textures[2], k.cgInit);
    let c = 0;
    for (let i = 0; i < CG_MAX_ITERS; i++) {
      this.bindScratch(sets[c]);
      this.run(k.cgMatvec, q);
      this.reduce(q.textures[0], k.cgAlpha);
      this.run(k.cgUpdate, sets[1 - c]);
      c = 1 - c;
      this.reduce(sets[c].textures[2], k.cgBeta);
    }
    this.bindScratch(sets[c]);
    this.dispatch(k.implicitApply);
  }

  private rkStage(material: NodeMaterial, write: RT, read: RT) {
    this.bindScratch(read);
    this.run(material, write);
  }

  private reduce(input: THREE.Texture, l3: NodeMaterial) {
    this.io.red.value = input;
    this.run(this.kernels.cgPartials, this.partials);
    this.total(l3, this.scalars[1 - this.scalarSide]);
    this.scalarSide = 1 - this.scalarSide;
    this.bindScalars();
  }

  private total(l3: NodeMaterial, target: RT) {
    if (this.groups > WORKGROUP_SIZE) {
      this.run(this.kernels.laneSums, this.lanes);
      this.io.lanes.value = this.lanes.textures[0];
    } else {
      this.io.lanes.value = this.partials.textures[0];
    }
    this.run(l3, target);
  }

  private applyEdits() {
    this.run(this.kernels.editGather, this.edits.state);
    this.kit.drawEdits(
        this.kernels.editScatter, this.readSide(), this.editCount);
    this.dispatched++;
    this.unchecked = true;
  }

  private dispatch(material: NodeMaterial) {
    this.run(material, this.state[(this.pingPong + 1) % 2]);
    this.pingPong++;
    this.bindState();
  }

  private run(material: NodeMaterial, target: RT) {
    this.kit.draw(material, target);
    this.dispatched++;
  }

  private readSide() {
    return this.state[this.pingPong % 2];
  }

  private bindState() {
    const side = this.readSide();
    side.textures.forEach((t, i) => {
      this.io.state[i].value = t;
    });
    this.renderPos.value = side.textures[0];
  }

  private bindScratch(target: RT) {
    target.textures.forEach((t, i) => {
      this.io.scratch[i].value = t;
    });
  }

  private bindScalars() {
    const side = this.scalars[this.scalarSide];
    this.io.scalA.value = side.textures[0];
    this.io.scalB.value = side.textures[1];
  }

  private scratchTargets() {
    return this.scratch ??= [
      this.target(this.w, this.h, SCRATCH_TEXTURES),
      this.target(this.w, this.h, SCRATCH_TEXTURES)
    ];
  }

  private qTarget() {
    if (!this.q) {
      this.q = this.target(this.w, this.h, ['q']);
      this.io.q.value = this.q.textures[0];
    }
    return this.q;
  }

  private writeEdits() {
    const n = this.queued.size;
    this.editCount = n;
    this.io.editCount.value = n;
    if (n === 0) return;
    if (n > this.edits.capacity) {
      let capacity = this.edits.capacity;
      while (capacity < n) capacity *= 2;
      this.disposeEdits();
      this.edits = this.makeEdits(capacity);
      this.bindEdits();
    }
    const {posData, infoData} = this.edits;
    let o = 0;
    for (const [i, e] of this.queued) {
      if (e.pos)
        posData.set(e.pos, o);
      else
        posData.fill(0, o, o + 3);
      infoData[o] = i;
      infoData[o + 1] =
          (e.pin === undefined ? 0 : EDIT_PIN) | (e.pos ? EDIT_POS : 0);
      infoData[o + 2] = e.pin ? 1 : 0;
      o += 4;
    }
    this.queued.clear();
    this.edits.pos.needsUpdate = true;
    this.edits.info.needsUpdate = true;
  }

  private makeEdits(capacity: number): Edits {
    const rows = capacity / EDITS_PER_ROW;
    const posData = new Float32Array(capacity * 4);
    const infoData = new Float32Array(capacity * 4);
    return {
      capacity,
      posData,
      infoData,
      pos: this.dataTexture(posData, EDITS_PER_ROW, rows),
      info: this.dataTexture(infoData, EDITS_PER_ROW, rows),
      state: this.target(EDITS_PER_ROW, rows, EDIT_TEXTURES)
    };
  }

  private bindEdits() {
    this.io.editPos.value = this.edits.pos;
    this.io.editInfo.value = this.edits.info;
    this.edits.state.textures.forEach((t, i) => {
      this.io.edit[i].value = t;
    });
  }

  private disposeEdits() {
    this.edits.pos.dispose();
    this.edits.info.dispose();
    this.edits.state.dispose();
  }

  private load() {
    const init = initialState(this.w, this.h);
    const n = this.count;
    const m = init.motion;
    const vel = new Float32Array(n * 4);
    const old = new Float32Array(n * 4);
    const acc = new Float32Array(n * 4);
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < 4; j++) {
        vel[i * 4 + j] = m[i * 12 + j];
        old[i * 4 + j] = m[i * 12 + 4 + j];
        acc[i * 4 + j] = m[i * 12 + 8 + j];
      }
    }
    const data = [init.pos, vel, old, acc].map(
        (d) => this.dataTexture(d, this.w, this.h));
    data.forEach((t, i) => {
      this.io.src[i].value = t;
    });
    this.kit.passes(() => this.run(this.kernels.copy, this.state[0]));
    for (const t of data) t.dispose();
    this.pingPong = 0;
    this.bindState();
  }

  private restart(pins: Pins) {
    this.queued.clear();
    this.pins = pins;
    this.fetchTokens.clear();
    this.toFetch.clear();
    this.generation++;
    this.snapshot = null;
    this.explodedFlag = false;
    this.unchecked = true;
  }

  private requestFetch(i: number) {
    this.fetchTokens.set(i, ++this.tokens);
    this.toFetch.add(i);
  }

  private cancelFetch(i: number) {
    this.fetchTokens.delete(i);
    this.toFetch.delete(i);
  }

  private queue(i: number) {
    let e = this.queued.get(i);
    if (!e) {
      e = {};
      this.queued.set(i, e);
    }
    return e;
  }

  private readBack(
      target: RT, x: number, y: number, w: number, h: number,
      use: (data: Float32Array) => void, done: () => void) {
    const generation = this.generation;
    this.kit.renderer.readRenderTargetPixelsAsync(target, x, y, w, h, 0)
        .then(
            (data) => {
              if (!this.disposed && generation === this.generation)
                use(data as Float32Array);
            },
            () => {})
        .finally(done);
  }

  private positionAt(index: Node|number) {
    const i: Node<'int'> = typeof index === 'number' ? int(index) : int(index);
    const y = i.div(this.io.gridW);
    return textureLoad(this.renderPos, ivec2(i.sub(y.mul(this.io.gridW)), y));
  }

  private syncUniforms(p: GpuParams, stepDt: number) {
    const u = this.io;
    this.subSteps = Math.max(1, Math.trunc(p.subSteps));
    u.subSteps.value = this.subSteps;
    u.solver.value = p.solver;
    u.gravityY.value = p.gravityY;
    u.mass.value = Math.max(0.1, p.mass);
    u.stiffness.value = p.stiffness;
    u.damping.value = p.damping;
    u.simDt.value = Math.min(stepDt, 0.1);
    u.globalDamping.value = p.airResistance;
  }

  private target(w: number, h: number, names: string[]) {
    const rt = new THREE.RenderTarget(w, h, {
      count: names.length,
      type: THREE.FloatType,
      format: THREE.RGBAFormat,
      minFilter: THREE.NearestFilter,
      magFilter: THREE.NearestFilter,
      depthBuffer: false
    });
    rt.textures.forEach((t, i) => {
      t.name = names[i];
    });
    this.kit.renderer.initRenderTarget(rt);
    return rt;
  }

  private dataTexture(data: Float32Array, w: number, h: number) {
    const t =
        new THREE.DataTexture(data, w, h, THREE.RGBAFormat, THREE.FloatType);
    t.minFilter = THREE.NearestFilter;
    t.magFilter = THREE.NearestFilter;
    t.needsUpdate = true;
    return t;
  }
}

export const createGpuSim =
    (kit: GpuKit|GlKit, params: GpuParams, simDt: number, w: number, h: number):
        GpuSim => kit instanceof GlKit ? new GlCloth(kit, params, simDt, w, h) :
                                         new GpuCloth(kit, params, simDt, w, h);