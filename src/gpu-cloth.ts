


import * as TSL from 'three/tsl';
import {StorageInstancedBufferAttribute} from 'three/webgpu';



export const GRID_W = 200;
export const GRID_H = 200;
export const COUNT = GRID_W * GRID_H;
export const SPACING = 2.0;
const TOP_Y = GRID_H * SPACING;
const WORKGROUP_SIZE = 64;


export const P_IDX = {
  timeScale: 0,
  subSteps: 1,
  solver: 2,
  count: 3,
  gravity: 4,
  wind: 8,
  mass: 12,
  stiffness: 13,
  damping: 14,
  simDt: 15,
  gridW: 16,
  gridH: 17,
  restLen: 18,
  scale: 19,
  global_damping: 20,
  scount: 21,
  acount: 22,
  useTicks: 23,
  rayo: 24,
  isdown: 27,
  rayd: 28,
  prevSubDt: 31
};

export type GpuParams = {
  timeScale: number; subSteps: number; solver: number; gravityY: number;
  windZ: number;
  mass: number;
  stiffness: number;
  damping: number;
  airResistance: number;
  useTicks: boolean;
  jacobiIters: number;
};

type Vec3Like = {
  x: number; y: number; z: number
};



export type GpuKit = {
  device: GPUDevice; layout: GPUBindGroupLayout; pipelines: {
    standard: GPUComputePipeline; vv1: GPUComputePipeline;
    vv2: GPUComputePipeline;
    impSetup: GPUComputePipeline;
    impJacobi: GPUComputePipeline;
    impApply: GPUComputePipeline;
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
        48),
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
  const {default: shaders} = await import('./shaders.slang');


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
        buffer: {type: 'read-only-storage'}
      },
      {
        binding: 6,
        visibility: GPUShaderStage.COMPUTE,
        buffer: {type: 'read-only-storage'}
      },
      {
        binding: 7,
        visibility: GPUShaderStage.COMPUTE,
        buffer: {type: 'storage'}
      }
    ]
  });
  const pipelineLayout =
      device.createPipelineLayout({bindGroupLayouts: [layout]});
  const module = device.createShaderModule({code: shaders.code});
  const pipeline = (entryPoint: string) => device.createComputePipeline(
      {layout: pipelineLayout, compute: {module, entryPoint}});

  return {
    device,
    layout,
    pipelines: {
      standard: pipeline('cxextra'),
      vv1: pipeline('vv_pass1'),
      vv2: pipeline('vv_pass2'),
      impSetup: pipeline('implicit_setup'),
      impJacobi: pipeline('implicit_jacobi'),
      impApply: pipeline('implicit_apply')
    }
  };
};



const initialState = (w: number, h: number) => {
  const count = w * h;
  const pos = new Float32Array(count * 4);
  const motion = new Float32Array(count * 12);
  const pin = new Float32Array(count);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      const px = (x - w / 2) * SPACING;
      const py = TOP_Y - y * SPACING;
      const pz = Math.sin(x * 0.08) * 1.5;

      pos[i * 4 + 0] = px;
      pos[i * 4 + 1] = py;
      pos[i * 4 + 2] = pz;
      pos[i * 4 + 3] = 1.0;


      motion[i * 12 + 4] = px;
      motion[i * 12 + 5] = py;
      motion[i * 12 + 6] = pz;
      motion[i * 12 + 7] = 1.0;

      if (y === 0) pin[i] = 1.0;
    }
  }
  return {pos, motion, pin, dv: new Float32Array(count * 4)};
};

export class GpuCloth {
  readonly count: number;
  private readonly workgroupCount: number;
  readonly pinnedHome: Float32Array;
  readonly backing = new ArrayBuffer(128);
  private readonly f32 = new Float32Array(this.backing);
  private readonly u32 = new Uint32Array(this.backing);
  private readonly buffers: GPUBuffer[] = [];
  private readonly posA: GPUBuffer;
  private readonly posB: GPUBuffer;
  private readonly motionA: GPUBuffer;
  private readonly motionB: GPUBuffer;
  private readonly dvA: GPUBuffer;
  private readonly dvB: GPUBuffer;
  private readonly uniform: GPUBuffer;
  private readonly bindGroupA: GPUBindGroup;
  private readonly bindGroupB: GPUBindGroup;
  private pingPong = 0;
  private prevSubDt: number;

  readonly posAttr: StorageInstancedBufferAttribute;


  constructor(
      private readonly kit: GpuKit, params: GpuParams, simDt: number,
      readonly w = GRID_W, readonly h = GRID_H) {
    this.count = w * h;
    this.workgroupCount = Math.ceil(this.count / WORKGROUP_SIZE);
    this.prevSubDt = simDt / params.subSteps;
    this.syncUniforms(params, simDt, this.prevSubDt);

    const init = initialState(w, h);
    this.pinnedHome = init.pos.slice(0, w * 4);
    const posUsage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC |
        GPUBufferUsage.COPY_DST;
    this.posA = this.createBuf(init.pos, posUsage);
    this.posB = this.createBuf(init.pos, posUsage);

    const storageUsage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC |
        GPUBufferUsage.COPY_DST;
    this.motionA = this.createBuf(init.motion, storageUsage);
    this.motionB = this.createBuf(init.motion, storageUsage);
    this.dvA = this.createBuf(init.dv, storageUsage);
    this.dvB = this.createBuf(init.dv, storageUsage);
    const pin = this.createBuf(init.pin, storageUsage);
    this.uniform = this.createBuf(
        this.backing, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);

    const bindGroup =
        (readPos: GPUBuffer, writePos: GPUBuffer, readMot: GPUBuffer,
         writeMot: GPUBuffer, readDv: GPUBuffer, writeDv: GPUBuffer) =>
            kit.device.createBindGroup({
              layout: kit.layout,
              entries: [
                {binding: 0, resource: {buffer: this.uniform}},
                {binding: 1, resource: {buffer: readPos}},
                {binding: 2, resource: {buffer: writePos}},
                {binding: 3, resource: {buffer: readMot}},
                {binding: 4, resource: {buffer: writeMot}},
                {binding: 5, resource: {buffer: pin}},
                {binding: 6, resource: {buffer: readDv}},
                {binding: 7, resource: {buffer: writeDv}}
              ]
            });
    this.bindGroupA = bindGroup(
        this.posA, this.posB, this.motionA, this.motionB, this.dvA, this.dvB);
    this.bindGroupB = bindGroup(
        this.posB, this.posA, this.motionB, this.motionA, this.dvB, this.dvA);

    this.posAttr = new StorageInstancedBufferAttribute(init.pos, 4);
  }



  positionNode() {
    return TSL.storage(this.posAttr, 'vec4', this.count)
        .element(TSL.vertexIndex)
        .xyz;
  }


  prepareFrame(p: GpuParams, effectiveDt: number) {
    this.syncUniforms(p, effectiveDt, this.prevSubDt);
    this.prevSubDt = effectiveDt / p.subSteps;
    this.kit.device.queue.writeBuffer(this.uniform, 0, this.backing);
  }



  encode(
      pass: GPUComputePassEncoder, substeps: number, solver: number,
      jacobiIters: number) {
    const p = this.kit.pipelines;


    const iters = jacobiIters + (jacobiIters % 2);
    const start = this.pingPong;
    for (let s = 0; s < substeps; s++) {
      if (solver === 7) {
        this.dispatch(pass, p.vv1);
        this.dispatch(pass, p.vv2);
      } else if (solver === 6) {
        this.dispatch(pass, p.impSetup);
        for (let k = 0; k < iters; k++) this.dispatch(pass, p.impJacobi);
        this.dispatch(pass, p.impApply);
      } else {
        this.dispatch(pass, p.standard);
      }
    }
    return this.pingPong - start;
  }



  copyToAttribute(encoder: GPUCommandEncoder, backend: GpuBackend) {
    const target = backend.get(this.posAttr)?.buffer;
    if (target)
      encoder.copyBufferToBuffer(
          this.readSide().pos, 0, target, 0, this.count * 16);
  }

  setRay(ray: {origin: Vec3Like; direction: Vec3Like}) {
    this.f32.set([ray.origin.x, ray.origin.y, ray.origin.z], P_IDX.rayo);
    this.f32.set(
        [ray.direction.x, ray.direction.y, ray.direction.z], P_IDX.rayd);
  }

  setDown(down: boolean) {
    this.f32[P_IDX.isdown] = down ? 1.0 : 0.0;
  }



  movePinned(pos: Float32Array) {
    const q = this.kit.device.queue;
    q.writeBuffer(this.posA, 0, pos as BufferSource);
    q.writeBuffer(this.posB, 0, pos as BufferSource);
  }

  reset() {
    const init = initialState(this.w, this.h);
    const q = this.kit.device.queue;
    q.writeBuffer(this.posA, 0, init.pos);
    q.writeBuffer(this.posB, 0, init.pos);
    q.writeBuffer(this.motionA, 0, init.motion);
    q.writeBuffer(this.motionB, 0, init.motion);
    q.writeBuffer(this.dvA, 0, init.dv);
    q.writeBuffer(this.dvB, 0, init.dv);
    this.pingPong = 0;
  }


  copyStateFrom(src: GpuCloth) {
    if (src.w !== this.w || src.h !== this.h)
      throw new Error('copyStateFrom: cloths differ in size');
    const from = src.readSide();
    const enc = this.kit.device.createCommandEncoder();
    enc.copyBufferToBuffer(from.pos, 0, this.posA, 0, this.count * 16);
    enc.copyBufferToBuffer(from.motion, 0, this.motionA, 0, this.count * 48);
    enc.copyBufferToBuffer(from.dv, 0, this.dvA, 0, this.count * 16);
    this.kit.device.queue.submit([enc.finish()]);
    this.pingPong = 0;
    this.prevSubDt = src.prevSubDt;
  }

  dispose() {
    for (const b of this.buffers) b.destroy();
    this.buffers.length = 0;
    this.posAttr.dispose();
  }


  private readSide() {
    return this.pingPong % 2 === 0 ?
        {pos: this.posA, motion: this.motionA, dv: this.dvA} :
        {pos: this.posB, motion: this.motionB, dv: this.dvB};
  }

  private dispatch(pass: GPUComputePassEncoder, pipeline: GPUComputePipeline) {
    pass.setPipeline(pipeline);
    pass.setBindGroup(
        0, this.pingPong % 2 === 0 ? this.bindGroupA : this.bindGroupB);
    pass.dispatchWorkgroups(this.workgroupCount);
    this.pingPong++;
  }

  private syncUniforms(p: GpuParams, effectiveDt: number, prevSubDt: number) {
    const f32 = this.f32;
    const u32 = this.u32;
    f32[P_IDX.timeScale] = p.timeScale;
    u32[P_IDX.subSteps] = p.subSteps;
    u32[P_IDX.solver] = p.solver;
    u32[P_IDX.count] = this.count;
    f32.set([0, p.gravityY, 0, 0], P_IDX.gravity);
    f32.set([0, 0, p.windZ, 0], P_IDX.wind);
    f32[P_IDX.mass] = p.mass;
    f32[P_IDX.stiffness] = p.stiffness;
    f32[P_IDX.damping] = p.damping;
    f32[P_IDX.simDt] = effectiveDt;
    u32[P_IDX.gridW] = this.w;
    u32[P_IDX.gridH] = this.h;
    f32[P_IDX.restLen] = SPACING;
    f32[P_IDX.scale] = 1.0;
    f32[P_IDX.global_damping] = p.airResistance;
    u32[P_IDX.useTicks] = p.useTicks ? 1 : 0;
    f32[P_IDX.prevSubDt] = prevSubDt;
  }

  private createBuf(
      arr: ArrayBufferView|ArrayBuffer, usage: GPUBufferUsageFlags) {
    const device = this.kit.device;
    const buf = device.createBuffer({size: arr.byteLength, usage});
    this.buffers.push(buf);
    device.queue.writeBuffer(buf, 0, arr as BufferSource);
    return buf;
  }
}