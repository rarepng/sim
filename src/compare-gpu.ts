


import * as THREE from 'three';
import {LineBasicNodeMaterial, MeshStandardNodeMaterial, type WebGPURenderer} from 'three/webgpu';

import {type Clock, type ClothSim, type Engine, type Hit, type Look, type Physics, setOpacity} from './compare.js';
import {COUNT, getGpuKit, gpuBackend, GpuCloth, type GpuKit, type GpuParams, GRID_H, GRID_W} from './gpu-cloth.js';

const gpuParams = (solver: number, p: Physics, clock: Clock): GpuParams => ({
  timeScale: clock.timeScale,
  subSteps: p.subSteps,
  solver,
  gravityY: p.gravityY,
  windZ: p.windZ,
  mass: p.mass,
  stiffness: p.stiffness,
  damping: p.damping,
  airResistance: p.airResistance,
  useTicks: clock.useTicks,
  jacobiIters: p.jacobiIters
});

class GpuClothView implements ClothSim {
  readonly root = new THREE.Group();
  readonly sim: GpuCloth;
  private readonly surface:
      THREE.Mesh<THREE.PlaneGeometry, MeshStandardNodeMaterial>;
  private readonly wire:
      THREE.LineSegments<THREE.BufferGeometry, LineBasicNodeMaterial>;
  solver: number;
  phys: Physics;
  dispatches = 0;

  constructor(
      kit: GpuKit, plane: THREE.PlaneGeometry, wireGeo: THREE.BufferGeometry,
      solver: number, phys: Physics, clock: Clock) {
    this.solver = solver;
    this.phys = phys;
    this.sim = new GpuCloth(kit, gpuParams(solver, phys, clock), clock.simDt);
    const position = this.sim.positionNode();
    const surfaceMat = new MeshStandardNodeMaterial({
      roughness: 0.5,
      metalness: 0.1,
      side: THREE.DoubleSide,
      flatShading: true
    });
    surfaceMat.positionNode = position;
    const wireMat = new LineBasicNodeMaterial();
    wireMat.positionNode = position;
    this.surface = new THREE.Mesh(plane, surfaceMat);
    this.wire = new THREE.LineSegments(wireGeo, wireMat);
    for (const o of [this.surface, this.wire]) {
      o.frustumCulled = false;
      this.root.add(o);
    }
  }

  setSolver(solver: number) {
    this.solver = solver;
  }

  applyPhysics(p: Physics) {
    this.phys = p;
  }

  applyLook(look: Look) {
    this.surface.material.color.set(look.color);
    this.wire.material.color.set(look.color);
    setOpacity(this.surface.material, look.opacity);
    setOpacity(this.wire.material, look.opacity);
    this.surface.visible = look.style !== 'wireframe';
    this.wire.visible = look.style === 'wireframe';
  }

  setRenderOrder(order: number) {
    this.surface.renderOrder = this.wire.renderOrder = order;
  }

  reset(phys: Physics, solver: number) {
    this.phys = phys;
    this.solver = solver;
    this.sim.reset();
  }

  copyStateFrom(other: GpuClothView) {
    this.sim.copyStateFrom(other.sim);
  }

  costText() {
    return `${Math.round(this.dispatches)} dispatches`;
  }

  exploded() {
    return false;
  }

  dispose() {
    this.surface.material.dispose();
    this.wire.material.dispose();
    this.sim.dispose();
  }
}

export const createGpuEngine =
    async(renderer: WebGPURenderer): Promise<Engine<GpuClothView>> => {
  const backend = gpuBackend(renderer);
  const device = backend.device;
  const kit = await getGpuKit(device);



  const plane = new THREE.PlaneGeometry(1, 1, GRID_W - 1, GRID_H - 1);
  const wireGeo = new THREE.BufferGeometry();
  wireGeo.setAttribute(
      'position', new THREE.BufferAttribute(new Float32Array(COUNT * 3), 3));
  const edges: number[] = [];
  for (let y = 0; y < GRID_H; y++) {
    for (let x = 0; x < GRID_W; x++) {
      const i = y * GRID_W + x;
      if (x < GRID_W - 1) edges.push(i, i + 1);
      if (y < GRID_H - 1) edges.push(i, i + GRID_W);
    }
  }
  wireGeo.setIndex(edges);

  let totalDispatches = 0;

  const engine: Engine<GpuClothView> = {

    physics: [
      {key: 'subSteps', name: 'Sub-Steps', min: 1, max: 32, step: 1},
      {key: 'gravityY', name: 'Gravity Y', min: -1000, max: 1000},
      {key: 'windZ', name: 'Wind Z', min: -200, max: 200},
      {key: 'airResistance', name: 'Air Resistance', min: 0.85, max: 1.0},
      {key: 'mass', name: 'Particle Mass (kg)', min: 0.1, max: 5.0},
      {key: 'stiffness', name: 'Spring Stiffness (k)', min: 50, max: 8000},
      {key: 'damping', name: 'Spring Damping', min: 0, max: 30}, {
        key: 'jacobiIters',
        name: 'Implicit Iterations',
        min: 2,
        max: 32,
        step: 2
      }
    ],
    physicsDefaults: {
      subSteps: 16,
      gravityY: -120,
      windZ: 15,
      airResistance: 0.94,
      mass: 1.0,
      stiffness: 500,
      damping: 10,
      jacobiIters: 12
    },
    styles: {Surface: 'surface', Wireframe: 'wireframe'},
    defaultStyle: 'surface',
    hasSize: false,
    hint: 'shift+drag to pull',

    createCloth: (solver, phys, clock) =>
        new GpuClothView(kit, plane, wireGeo, solver, phys, clock),

    stepAll(cloths, steps, stepDt, clock) {
      let total = 0;
      if (steps > 0) {
        for (const c of cloths)
          c.sim.prepareFrame(gpuParams(c.solver, c.phys, clock), stepDt);
        const encoder = device.createCommandEncoder();
        const pass = encoder.beginComputePass();
        for (const c of cloths) {
          const n = c.sim.encode(
              pass, steps * c.phys.subSteps, c.solver, c.phys.jacobiIters);
          c.dispatches =
              c.dispatches === 0 ? n : c.dispatches + (n - c.dispatches) * 0.05;
          total += n;
        }
        pass.end();
        for (const c of cloths) c.sim.copyToAttribute(encoder, backend);
        device.queue.submit([encoder.finish()]);
      } else {
        for (const c of cloths) c.dispatches *= 0.95;
      }
      totalDispatches = totalDispatches === 0 ?
          total :
          totalDispatches + (total - totalDispatches) * 0.05;
    },

    totalCostText: () =>
        `${Math.round(totalDispatches)} dispatches / frame (GPU)`,



    pointerDown(
        e: PointerEvent, hits: Hit<GpuClothView>[], all: GpuClothView[]) {
      if (e.button !== 0 || !e.shiftKey || hits.length === 0) return null;
      for (const c of all) {
        c.sim.setRay(hits[0].ray);
        c.sim.setDown(true);
      }
      return hits[0].cloth;
    },

    pointerMove(hits, all) {
      const ray = hits[0]?.ray;
      if (!ray) return;
      for (const c of all) c.sim.setRay(ray);
    },

    pointerUp(all) {
      for (const c of all) c.sim.setDown(false);
    },

    dispose() {
      plane.dispose();
      wireGeo.dispose();
    }
  };
  return engine;
};