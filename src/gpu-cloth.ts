import * as TSL from 'three/tsl';
import {type StorageBufferNode, StorageInstancedBufferAttribute} from 'three/webgpu';



export const SPACING = 20.0;
const ORIGIN_Y = 200;
const WORKGROUP_SIZE = 64;
const PREV_DT0 = 1 / 60;
const SCRATCH_STRIDE = 6 * 16;
const CG_MAX_ITERS = 30;
const R_EXPLODED = 5;
const R_PARTIALS = 8;
const EDIT_PIN = 1;
const EDIT_POS = 2;
const EDIT_BYTES = 32;
const SOLVER_RK2 = 4;
const SOLVER_RK4 = 5;
const SOLVER_IMPLICIT = 6;
const SOLVER_VELOCITY_VERLET = 7;


export const P_IDX = {
  timeScale: 0,
  subSteps: 1,
  solver: 2,
  count: 3,
  gravity: 4,
  mass: 8,
  stiffness: 9,
  damping: 10,
  simDt: 11,
  gridW: 12,
  gridH: 13,
  restLen: 14,
  scale: 15,
  global_damping: 16,
  scount: 17,
  acount: 18,
  useTicks: 19,
  editCount: 20
};

export type GpuParams = {
  timeScale: number; subSteps: number; solver: number; gravityY: number;
  mass: number;
  stiffness: number;
  damping: number;
  airResistance: number;
  useTicks: boolean;
};

type Pins = Map<number, Float32Array|null>;



export type GpuKit = {
  device: GPUDevice; layout: GPUBindGroupLayout; pipelines: {
    standard: GPUComputePipeline; vv1: GPUComputePipeline;
    vv2: GPUComputePipeline;
    vvPrime: GPUComputePipeline;
    rk1: GPUComputePipeline;
    rk4s2: GPUComputePipeline;
    rk4s3: GPUComputePipeline;
    rk4Final: GPUComputePipeline;
    rk2Final: GPUComputePipeline;
    impSetup: GPUComputePipeline;
    cgInit: GPUComputePipeline;
    cgMatvec: GPUComputePipeline;
    cgAlpha: GPUComputePipeline;
    cgUpdate: GPUComputePipeline;
    cgBeta: GPUComputePipeline;
    impApply: GPUComputePipeline;
    edits: GPUComputePipeline;
    finite: GPUComputePipeline;
    finiteReduce: GPUComputePipeline;
  };
};


export type GpuBackend = {
  device: GPUDevice; get: (o: object) => {
    buffer?: GPUBuffer
  } | undefined
};
export const gpuBackend = (renderer: {backend: unknown}) =>
    renderer.backend as GpuBackend;



export const maxParticles = (device: GPUDevice) => Math.min(
    Math.floor(
        Math.min(
            device.limits.maxStorageBufferBindingSize,
            device.limits.maxBufferSize) /
        SCRATCH_STRIDE),
    device.limits.maxComputeWorkgroupsPerDimension * WORKGROUP_SIZE);

const kits = new WeakMap<GPUDevice, Promise<GpuKit>>();
export const getGpuKit = (device: GPUDevice): Promise<GpuKit> => {
  let kit = kits.get(device);
  if (!kit) {
    kit = makeKit(device);
    kits.set(device, kit);
  }
  return kit;
};

const makeKit = async(device: GPUDevice): Promise<GpuKit> => {
  const shaders = (await import('./shaders.slang?target=wgsl')) as unknown as
      Record<string, {code: string}>;


  const layout = device.createBindGroupLayout({
    entries: [
      {
        binding: 0,
        visibility: GPUShaderStage.COMPUTE,
        buffer: {type: 'uniform'}
      },
      {
        binding: 1,
        visibility: GPUShaderStage.COMPUTE,
        buffer: {type: 'read-only-storage'}
      },
      {
        binding: 2,
        visibility: GPUShaderStage.COMPUTE,
        buffer: {type: 'storage'}
      },
      {
        binding: 3,
        visibility: GPUShaderStage.COMPUTE,
        buffer: {type: 'read-only-storage'}
      },
      {
        binding: 4,
        visibility: GPUShaderStage.COMPUTE,
        buffer: {type: 'storage'}
      },
      {
        binding: 5,
        visibility: GPUShaderStage.COMPUTE,
        buffer: {type: 'storage'}
      },
      {
        binding: 6,
        visibility: GPUShaderStage.COMPUTE,
        buffer: {type: 'storage'}
      },
      {
        binding: 7,
        visibility: GPUShaderStage.COMPUTE,
        buffer: {type: 'read-only-storage'}
      }
    ]
  });
  const pipelineLayout =
      device.createPipelineLayout({bindGroupLayouts: [layout]});
  const pipeline = (entryPoint: string) => {
    const shader = shaders[entryPoint];
    if (!shader)
      throw new Error(`shaders.slang has no entry point ${entryPoint}`);
    const module =
        device.createShaderModule({label: entryPoint, code: shader.code});
    return device.createComputePipeline({
      label: entryPoint,
      layout: pipelineLayout,
      compute: {module, entryPoint}
    });
  };

  device.pushErrorScope('validation');
  const kit: GpuKit = {
    device,
    layout,
    pipelines: {
      standard: pipeline('cxextra'),
      vv1: pipeline('vv_pass1'),
      vv2: pipeline('vv_pass2'),
      vvPrime: pipeline('vv_prime'),
      rk1: pipeline('rk_stage1'),
      rk4s2: pipeline('rk4_stage2'),
      rk4s3: pipeline('rk4_stage3'),
      rk4Final: pipeline('rk4_final'),
      rk2Final: pipeline('rk2_final'),
      impSetup: pipeline('implicit_setup'),
      cgInit: pipeline('cg_init'),
      cgMatvec: pipeline('cg_matvec'),
      cgAlpha: pipeline('cg_alpha'),
      cgUpdate: pipeline('cg_update'),
      cgBeta: pipeline('cg_beta'),
      impApply: pipeline('implicit_apply'),
      edits: pipeline('apply_edits'),
      finite: pipeline('check_finite'),
      finiteReduce: pipeline('check_finite_reduce')
    }
  };
  const error = await device.popErrorScope();
  if (error) throw new Error(`compute shaders: ${error.message}`);
  return kit;
};



const initialState = (w: number, h: number) => {
  const count = w * h;
  const pos = new Float32Array(count * 4);
  const motion = new Float32Array(count * 12);
  const x0 = -w * SPACING / 2;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      const px = x0 + x * SPACING;
      const py = ORIGIN_Y + y * SPACING;
      const pz = y * 0.5;

      pos[i * 4 + 0] = px;
      pos[i * 4 + 1] = py;
      pos[i * 4 + 2] = pz;
      pos[i * 4 + 3] = y === 0 && (x === 0 || x === w - 1) ? 1.0 : 0.0;


      motion[i * 12 + 4] = px;
      motion[i * 12 + 5] = py;
      motion[i * 12 + 6] = pz;
      motion[i * 12 + 7] = PREV_DT0;
    }
  }
  return {pos, motion};
};

const cornerPins = (w: number): Pins => {
  const x0 = -w * SPACING / 2;
  return new Map<number, Float32Array|null>([
    [0, Float32Array.of(x0, ORIGIN_Y, 0)],
    [w - 1, Float32Array.of(x0 + (w - 1) * SPACING, ORIGIN_Y, 0)]
  ]);
};

export class GpuCloth {
  readonly count: number;
  private readonly workgroupCount: number;
  readonly backing = new ArrayBuffer(128);
  private readonly f32 = new Float32Array(this.backing);
  private readonly u32 = new Uint32Array(this.backing);
  private readonly buffers: GPUBuffer[] = [];
  private readonly posA: GPUBuffer;
  private readonly posB: GPUBuffer;
  private readonly motionA: GPUBuffer;
  private readonly motionB: GPUBuffer;
  private readonly scratch: GPUBuffer;
  private readonly reduce: GPUBuffer;
  private readonly flagBuf: GPUBuffer;
  private readonly uniform: GPUBuffer;
  private edits: GPUBuffer;
  private editCapacity = 64;
  private editCount = 0;
  private bindGroupA!: GPUBindGroup;
  private bindGroupB!: GPUBindGroup;
  private pingPong = 0;
  private dispatched = 0;
  private subSteps = 1;

  private pins: Pins;
  private readonly queued =
      new Map<number, {pin?: boolean; pos?: Float32Array}>();
  private readonly fetchTokens = new Map<number, number>();
  private readonly toFetch = new Set<number>();
  private tokens = 0;
  private generation = 0;
  private disposed = false;
  private readonly later: (() => void)[] = [];
  private dirty = true;
  private unchecked = true;
  private flagBusy = false;
  private flagCopy = false;
  private explodedFlag = false;
  private snapshotBuf: GPUBuffer|null = null;
  private snapshotWanted = false;
  private snapshotBusy = false;
  snapshot: Float32Array|null = null;

  readonly posAttr: StorageInstancedBufferAttribute;
  readonly positions: StorageBufferNode<'vec4'>;


  constructor(
      private readonly kit: GpuKit, params: GpuParams, simDt: number,
      readonly w: number, readonly h: number) {
    this.count = w * h;
    this.workgroupCount = Math.ceil(this.count / WORKGROUP_SIZE);
    this.syncUniforms(params, simDt);

    const init = initialState(w, h);
    const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC |
        GPUBufferUsage.COPY_DST;
    this.posA = this.createBuf(init.pos, usage);
    this.posB = this.createBuf(init.pos, usage);
    this.motionA = this.createBuf(init.motion, usage);
    this.motionB = this.createBuf(init.motion, usage);
    this.scratch =
        this.emptyBuf(this.count * SCRATCH_STRIDE, GPUBufferUsage.STORAGE);
    this.reduce = this.emptyBuf(
        (R_PARTIALS + this.workgroupCount) * 4,
        GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
    this.flagBuf =
        this.emptyBuf(4, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
    this.edits = this.emptyBuf(
        this.editCapacity * EDIT_BYTES,
        GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    this.uniform = this.createBuf(
        this.backing, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    this.makeBindGroups();

    this.posAttr = new StorageInstancedBufferAttribute(init.pos, 4);
    this.positions = TSL.storage(this.posAttr, 'vec4', this.count);
    this.pins = cornerPins(w);
  }


  prepareFrame(p: GpuParams, stepDt: number) {
    this.syncUniforms(p, stepDt);
    this.writeEdits();
    this.kit.device.queue.writeBuffer(this.uniform, 0, this.backing);
  }

  encode(pass: GPUComputePassEncoder, steps: number, solver: number) {
    const p = this.kit.pipelines;
    const start = this.dispatched;
    if (this.editCount > 0) this.applyEdits(pass);
    const substeps = steps * this.subSteps;
    for (let s = 0; s < substeps; s++) {
      if (solver === SOLVER_VELOCITY_VERLET) {
        this.dispatch(pass, p.vv1);
        this.dispatch(pass, p.vv2);
      } else if (solver === SOLVER_IMPLICIT) {
        this.run(pass, p.impSetup);
        this.run(pass, p.cgInit, 1);
        for (let k = 0; k < CG_MAX_ITERS; k++) {
          this.run(pass, p.cgMatvec);
          this.run(pass, p.cgAlpha, 1);
          this.run(pass, p.cgUpdate);
          this.run(pass, p.cgBeta, 1);
        }
        this.dispatch(pass, p.impApply);
      } else if (solver === SOLVER_RK4) {
        this.run(pass, p.rk1);
        this.run(pass, p.rk4s2);
        this.run(pass, p.rk4s3);
        this.dispatch(pass, p.rk4Final);
      } else if (solver === SOLVER_RK2) {
        this.run(pass, p.rk1);
        this.dispatch(pass, p.rk2Final);
      } else {
        this.dispatch(pass, p.standard);
      }
    }
    if (substeps > 0) this.dirty = this.unchecked = true;
    if (this.unchecked && !this.flagBusy) {
      this.run(pass, p.finite);
      this.run(pass, p.finiteReduce, 1);
      this.unchecked = false;
      this.flagBusy = this.flagCopy = true;
    }
    return this.dispatched - start;
  }

  encodeCopies(encoder: GPUCommandEncoder, backend: GpuBackend) {
    const device = this.kit.device;
    const pos = this.readSide().pos;
    const bytes = this.count * 16;
    if (this.dirty) {
      const target = backend.get(this.posAttr)?.buffer;
      if (target) {
        encoder.copyBufferToBuffer(pos, 0, target, 0, bytes);
        this.dirty = false;
      }
    }
    if (this.flagCopy) {
      this.flagCopy = false;
      encoder.copyBufferToBuffer(this.reduce, R_EXPLODED * 4, this.flagBuf, 0, 4);
      this.later.push(() => this.readBack(this.flagBuf, (data) => {
        this.explodedFlag = new Float32Array(data)[0] > 0.5;
      }, () => {
        this.flagBusy = false;
      }));
    }
    if (this.snapshotWanted && !this.snapshotBusy) {
      this.snapshotWanted = false;
      this.snapshotBusy = true;
      const buf = this.snapshotBuf ??
          (this.snapshotBuf = this.emptyBuf(
               bytes, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST));
      encoder.copyBufferToBuffer(pos, 0, buf, 0, bytes);
      this.later.push(() => this.readBack(buf, (data) => {
        (this.snapshot ??= new Float32Array(this.count * 4))
            .set(new Float32Array(data));
      }, () => {
        this.snapshotBusy = false;
      }));
    }
    for (const i of this.toFetch) {
      const token = this.fetchTokens.get(i);
      const buf = device.createBuffer(
          {size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST});
      encoder.copyBufferToBuffer(pos, i * 16, buf, 0, 16);
      this.later.push(() => this.readBack(buf, (data) => {
        if (this.fetchTokens.get(i) !== token) return;
        this.fetchTokens.delete(i);
        this.pins.set(i, new Float32Array(data, 0, 3).slice());
      }, () => buf.destroy()));
    }
    this.toFetch.clear();
  }

  afterSubmit() {
    for (const map of this.later) map();
    this.later.length = 0;
  }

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
    const device = this.kit.device;
    this.writeEdits();
    device.queue.writeBuffer(this.uniform, 0, this.backing);
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    this.applyEdits(pass);
    pass.end();
    device.queue.submit([encoder.finish()]);
  }

  prime(p: GpuParams, simDt: number) {
    const device = this.kit.device;
    this.syncUniforms(p, simDt);
    this.writeEdits();
    device.queue.writeBuffer(this.uniform, 0, this.backing);
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    if (this.editCount > 0) this.applyEdits(pass);
    this.dispatch(pass, this.kit.pipelines.vvPrime);
    pass.end();
    device.queue.submit([encoder.finish()]);
  }

  reset() {
    const init = initialState(this.w, this.h);
    const q = this.kit.device.queue;
    q.writeBuffer(this.posA, 0, init.pos);
    q.writeBuffer(this.posB, 0, init.pos);
    q.writeBuffer(this.motionA, 0, init.motion);
    q.writeBuffer(this.motionB, 0, init.motion);
    this.pingPong = 0;
    this.restart(cornerPins(this.w));
  }

  copyStateFrom(src: GpuCloth) {
    if (src.w !== this.w || src.h !== this.h)
      throw new Error('copyStateFrom: cloths differ in size');
    src.flushEdits();
    const from = src.readSide();
    const enc = this.kit.device.createCommandEncoder();
    enc.copyBufferToBuffer(from.pos, 0, this.posA, 0, this.count * 16);
    enc.copyBufferToBuffer(from.motion, 0, this.motionA, 0, this.count * 48);
    this.kit.device.queue.submit([enc.finish()]);
    this.pingPong = 0;
    this.restart(new Map(src.pins));
    for (const [i, p] of this.pins)
      if (!p) this.requestFetch(i);
    this.explodedFlag = src.explodedFlag;
  }

  dispose() {
    this.disposed = true;
    for (const b of this.buffers) b.destroy();
    this.buffers.length = 0;
  }


  private restart(pins: Pins) {
    this.queued.clear();
    this.pins = pins;
    this.fetchTokens.clear();
    this.toFetch.clear();
    this.generation++;
    this.snapshot = null;
    this.explodedFlag = false;
    this.dirty = this.unchecked = true;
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

  private writeEdits() {
    const n = this.queued.size;
    this.editCount = n;
    this.u32[P_IDX.editCount] = n;
    if (n === 0) return;
    if (n > this.editCapacity) {
      while (this.editCapacity < n) this.editCapacity *= 2;
      this.edits.destroy();
      this.buffers.splice(this.buffers.indexOf(this.edits), 1);
      this.edits = this.emptyBuf(
          this.editCapacity * EDIT_BYTES,
          GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
      this.makeBindGroups();
    }
    const data = new ArrayBuffer(n * EDIT_BYTES);
    const f32 = new Float32Array(data);
    const u32 = new Uint32Array(data);
    let o = 0;
    for (const [i, e] of this.queued) {
      if (e.pos) f32.set(e.pos, o);
      u32[o + 4] = i;
      u32[o + 5] =
          (e.pin === undefined ? 0 : EDIT_PIN) | (e.pos ? EDIT_POS : 0);
      u32[o + 6] = e.pin ? 1 : 0;
      o += EDIT_BYTES / 4;
    }
    this.queued.clear();
    this.kit.device.queue.writeBuffer(this.edits, 0, data);
  }

  private applyEdits(pass: GPUComputePassEncoder) {
    pass.setPipeline(this.kit.pipelines.edits);
    pass.setBindGroup(
        0, this.pingPong % 2 === 0 ? this.bindGroupB : this.bindGroupA);
    pass.dispatchWorkgroups(Math.ceil(this.editCount / WORKGROUP_SIZE));
    this.dispatched++;
    this.dirty = this.unchecked = true;
  }

  private readBack(
      buffer: GPUBuffer, use: (data: ArrayBuffer) => void, done: () => void) {
    const generation = this.generation;
    buffer.mapAsync(GPUMapMode.READ)
        .then(
            () => {
              if (this.disposed) return;
              if (generation === this.generation) use(buffer.getMappedRange());
              buffer.unmap();
            },
            () => {})
        .finally(done);
  }


  private readSide() {
    return this.pingPong % 2 === 0 ? {pos: this.posA, motion: this.motionA} :
                                     {pos: this.posB, motion: this.motionB};
  }

  private dispatch(pass: GPUComputePassEncoder, pipeline: GPUComputePipeline) {
    this.run(pass, pipeline);
    this.pingPong++;
  }

  private run(
      pass: GPUComputePassEncoder, pipeline: GPUComputePipeline,
      groups = this.workgroupCount) {
    pass.setPipeline(pipeline);
    pass.setBindGroup(
        0, this.pingPong % 2 === 0 ? this.bindGroupA : this.bindGroupB);
    pass.dispatchWorkgroups(groups);
    this.dispatched++;
  }

  private makeBindGroups() {
    const bindGroup =
        (readPos: GPUBuffer, writePos: GPUBuffer, readMot: GPUBuffer,
         writeMot: GPUBuffer) => this.kit.device.createBindGroup({
          layout: this.kit.layout,
          entries: [
            {binding: 0, resource: {buffer: this.uniform}},
            {binding: 1, resource: {buffer: readPos}},
            {binding: 2, resource: {buffer: writePos}},
            {binding: 3, resource: {buffer: readMot}},
            {binding: 4, resource: {buffer: writeMot}},
            {binding: 5, resource: {buffer: this.scratch}},
            {binding: 6, resource: {buffer: this.reduce}},
            {binding: 7, resource: {buffer: this.edits}}
          ]
        });
    this.bindGroupA =
        bindGroup(this.posA, this.posB, this.motionA, this.motionB);
    this.bindGroupB =
        bindGroup(this.posB, this.posA, this.motionB, this.motionA);
  }

  private syncUniforms(p: GpuParams, stepDt: number) {
    const f32 = this.f32;
    const u32 = this.u32;
    this.subSteps = Math.max(1, Math.trunc(p.subSteps));
    f32[P_IDX.timeScale] = p.timeScale;
    u32[P_IDX.subSteps] = this.subSteps;
    u32[P_IDX.solver] = p.solver;
    u32[P_IDX.count] = this.count;
    f32.set([0, p.gravityY, 0, 0], P_IDX.gravity);
    f32[P_IDX.mass] = Math.max(0.1, p.mass);
    f32[P_IDX.stiffness] = p.stiffness;
    f32[P_IDX.damping] = p.damping;
    f32[P_IDX.simDt] = Math.min(stepDt, 0.1);
    u32[P_IDX.gridW] = this.w;
    u32[P_IDX.gridH] = this.h;
    f32[P_IDX.restLen] = SPACING;
    f32[P_IDX.scale] = 1.0;
    f32[P_IDX.global_damping] = p.airResistance;
    u32[P_IDX.useTicks] = p.useTicks ? 1 : 0;
  }

  private createBuf(
      arr: ArrayBufferView|ArrayBuffer, usage: GPUBufferUsageFlags) {
    const device = this.kit.device;
    const buf = device.createBuffer({size: arr.byteLength, usage});
    this.buffers.push(buf);
    device.queue.writeBuffer(buf, 0, arr as BufferSource);
    return buf;
  }

  private emptyBuf(size: number, usage: GPUBufferUsageFlags) {
    const buf = this.kit.device.createBuffer({size, usage});
    this.buffers.push(buf);
    return buf;
  }
}

export {
  CG_MAX_ITERS,
  cornerPins,
  EDIT_PIN,
  EDIT_POS,
  initialState,
  SOLVER_IMPLICIT,
  SOLVER_RK2,
  SOLVER_RK4,
  SOLVER_VELOCITY_VERLET,
  WORKGROUP_SIZE
};
