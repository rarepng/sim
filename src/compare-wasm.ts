

import type GUI from 'lil-gui';
import * as THREE from 'three';

import {type ClothSim, type Engine, type Hit, type Look, type Physics, setOpacity, type Style} from './compare.js';
import {pickParticle} from './pick.js';
import type {SimModule} from './sim.js';

type World = InstanceType<SimModule['PhysicsWorld']>;


const GRID_W = 40;
const GRID_H = 30;
const SPACING = 20;
const ORIGIN = {
  x: -400,
  y: 200,
  z: 0
};
const N = GRID_W * GRID_H;
const P_STRIDE = 16;
const P_PINNED = 13;
const SPHERE_RADIUS = 25;
const PINNED_COLOR = new THREE.Color('#ffffff');


const WIRE_INDEX: number[] = [];
const SURFACE_INDEX: number[] = [];
for (let y = 0; y < GRID_H; y++) {
  for (let x = 0; x < GRID_W; x++) {
    const i = y * GRID_W + x;
    if (x < GRID_W - 1) WIRE_INDEX.push(i, i + 1);
    if (y < GRID_H - 1) WIRE_INDEX.push(i, i + GRID_W);
    if (x < GRID_W - 1 && y < GRID_H - 1)
      SURFACE_INDEX.push(
          i, i + GRID_W, i + 1, i + 1, i + GRID_W, i + GRID_W + 1);
  }
}

const makeGeometry = (index: number[]) => {
  const g = new THREE.BufferGeometry();
  g.setAttribute(
      'position',
      new THREE.BufferAttribute(new Float32Array(N * 3), 3)
          .setUsage(THREE.DynamicDrawUsage));
  g.setIndex(index);
  return g;
};

class WasmCloth implements ClothSim {
  readonly root = new THREE.Group();
  readonly world: World;
  readonly spheres:
      THREE.InstancedMesh<THREE.SphereGeometry, THREE.MeshStandardMaterial>;
  private readonly colors =
      new THREE.InstancedBufferAttribute(new Float32Array(N * 3), 3);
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
      wasm: SimModule, sphereGeo: THREE.SphereGeometry, solver: number,
      phys: Physics, markerGeo: THREE.SphereGeometry,
      markerMat: THREE.Material) {
    this.world = new wasm.PhysicsWorld();
    this.world.createCloth(
        ORIGIN.x, ORIGIN.y, ORIGIN.z, GRID_W, GRID_H, SPACING, phys.stiffness,
        phys.damping);
    this.spheres = new THREE.InstancedMesh(
        sphereGeo,
        new THREE.MeshStandardMaterial({roughness: 0.45, metalness: 0.1}), N);
    this.spheres.instanceColor = this.colors;
    this.wire = new THREE.LineSegments(
        makeGeometry(WIRE_INDEX), new THREE.LineBasicMaterial());
    this.surface = new THREE.Mesh(
        makeGeometry(SURFACE_INDEX), new THREE.MeshStandardMaterial({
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
    this.world.createCloth(
        ORIGIN.x, ORIGIN.y, ORIGIN.z, GRID_W, GRID_H, SPACING, phys.stiffness,
        phys.damping);
    this.applyPhysics(phys);
    this.world.setSolver(solver);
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
    const base = this.world.getPPtr() >>> 2;
    let sum = 0;
    if (this.style === 'spheres') {
      const m = this.spheres.instanceMatrix.array as Float32Array;
      const col = this.colors.array as Float32Array;
      const s = this.size;
      const {r, g, b} = this.rgb;
      for (let i = 0; i < N; i++) {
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
        col[o3] = pinned ? PINNED_COLOR.r : r;
        col[o3 + 1] = pinned ? PINNED_COLOR.g : g;
        col[o3 + 2] = pinned ? PINNED_COLOR.b : b;
      }
      this.spheres.instanceMatrix.needsUpdate = true;
      this.colors.needsUpdate = true;
    } else {
      const geo = this.style === 'wireframe' ? this.wire.geometry :
                                               this.surface.geometry;
      const attr = geo.getAttribute('position') as THREE.BufferAttribute;
      const pos = attr.array as Float32Array;
      for (let i = 0; i < N; i++) {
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
          wasm.HEAPF32, cloth.world.getPPtr() >>> 2, N, P_STRIDE, ray,
          picking.pickRadius, cloth.drawnRadius());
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
    hasSize: true,
    hint: 'drag · ctrl+click pins',

    addControls(folder: GUI) {
      folder.add(picking, 'pickRadius', 1, 150).name('Pick radius');
      folder.add(picking, 'showPickArea').name('Show pick area');
    },

    createCloth: (solver, phys) =>
        new WasmCloth(wasm, sphereGeo, solver, phys, markerGeo, markerMat),

    stepAll(cloths, steps, stepDt) {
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