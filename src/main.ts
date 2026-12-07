import createSimModule from '@wasm';
import GUI, {NumberController} from 'lil-gui';
import * as THREE from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {HDRLoader} from 'three/addons/loaders/HDRLoader.js';
import {MeshStandardNodeMaterial, WebGPURenderer} from 'three/webgpu';

import {createGpuEngine} from './compare-gpu.js';
import {createWasmEngine} from './compare-wasm.js';
import {createCompareFactory} from './compare.js';
import {COUNT, getGpuKit, gpuBackend, GpuCloth, maxParticles} from './gpu-cloth.js';
import {pickParticle} from './pick.js';
import type {SimModule} from './sim.js';
import {addSwirlControls, Swirl} from './swirl.js';



const clampToSliderRange = NumberController.prototype._clamp;
NumberController.prototype._clamp = function(value: number) {
  return this._inputFocused ? value : clampToSliderRange.call(this, value);
};

// trying to move common functions(&others) out such as orbitcontrols wip

const canvas = document.getElementById('webgpu-canvas') as HTMLCanvasElement;
const renderer =
    new WebGPURenderer({canvas: canvas, antialias: true, forceWebGL: false});
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.setPixelRatio(window.devicePixelRatio);
renderer.shadowMap.enabled = false;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
document.body.appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x1e1e1e);

new HDRLoader()
    .setPath('https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/1k/')
    .load('royal_esplanade_1k.hdr', (texture) => {
      texture.mapping = THREE.EquirectangularReflectionMapping;
      scene.environment = texture;
    });
const camera = new THREE.PerspectiveCamera(
    45, window.innerWidth / window.innerHeight, 1, 10000);
camera.position.set(0, 900, 1800);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.mouseButtons = {
  LEFT: THREE.MOUSE.ROTATE,
  MIDDLE: THREE.MOUSE.DOLLY,
  RIGHT: THREE.MOUSE.ROTATE
};

controls.touches = {
  ONE: THREE.TOUCH.ROTATE,


  TWO: THREE.TOUCH.DOLLY_ROTATE
};
renderer.domElement.style.touchAction = 'none';


window.addEventListener('resize', () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});
renderer.domElement.addEventListener('contextmenu', (e) => e.preventDefault());


const ambientLight = new THREE.AmbientLight(0xffffff, 9.0);
scene.add(ambientLight);

const dirLight = new THREE.DirectionalLight(0xffffff, 2);
dirLight.position.set(500, 1000, 500);
dirLight.castShadow = true;


{
  const sc = dirLight.shadow.camera;
  sc.left = -1200;
  sc.right = 1200;
  sc.top = 1200;
  sc.bottom = -1200;
  sc.near = 100;
  sc.far = 3000;
  sc.updateProjectionMatrix();
  dirLight.shadow.mapSize.set(2048, 2048);
  dirLight.shadow.normalBias = 2;
}
scene.add(dirLight);


// const destroyer: Array<{destroy: () => void}> = [];



const raycaster = new THREE.Raycaster();
const mouse = new THREE.Vector2();

const guiSwitch = new GUI({title: 'Engine'});
guiSwitch.domElement.style.cssText = 'position:absolute;top:15px;left:15px;';

let guiSim: GUI|null = null;
let currentSim: SimInstance|null = null;

enum mode {
  wasm = 0,
  compute = 1,
  compare = 2,
  computeCompare = 3
}
const global_params = {
  mode: mode.wasm
}

type SimInstance = {
  update: (dt: number) => void; dispose: () => void;
  render?: () => void;
}

type SimFactory = (scene: THREE.Scene, renderer: WebGPURenderer, gui: GUI) =>
    Promise<SimInstance>;



let wasmModule: Promise<SimModule>|null = null;
const getWasmModule = () => (wasmModule ??= createSimModule());



const clothGrid = (count: number, aspect: number, max: number) => {
  const n = Math.min(Math.max(count, 4), max);
  const w = Math.max(2, Math.round(Math.sqrt(n * aspect)));
  const h = Math.max(2, Math.min(Math.round(n / w), Math.floor(max / w)));
  return {w, h};
};

const createComputeSim: SimFactory = async (scene, renderer, gui) => {
  const backend = gpuBackend(renderer);
  const device = backend.device;
  const kit = await getGpuKit(device);

  const simParams = {
    points: COUNT,
    timeScale: 1.0,
    subSteps: 16,
    solver: 7,
    gravityY: -120.0,
    windZ: 15.0,
    mass: 1.0,
    stiffness: 500.0,
    damping: 10.0,
    simDt: 0.016,
    airResistance: 0.94,
    useTicks: false,
    jacobiIters: 12
  };
  let accumulator = 0;



  const maxPoints = maxParticles(device);
  const makeCloth = () => {
    const {w, h} = clothGrid(simParams.points, 1, maxPoints);
    simParams.points = w * h;
    return new GpuCloth(kit, simParams, simParams.simDt, w, h);
  };
  let cloth = makeCloth();

  const makePlane = () =>
      new THREE.PlaneGeometry(1, 1, cloth.w - 1, cloth.h - 1);


  const swirl = new Swirl(40);
  let pinRow = new Float32Array(0);
  const moveSwirledPins = (simTime: number) => {
    const home = cloth.pinnedHome;
    if (pinRow.length !== home.length) pinRow = new Float32Array(home.length);
    swirl.advance(simTime);
    for (let x = 0; x < cloth.w; x++) {
      const p = swirl.place(
          x, home[x * 4], home[x * 4 + 1], home[x * 4 + 2], x / (cloth.w - 1));
      pinRow.set([p.x, p.y, p.z, 1], x * 4);
    }
    swirl.prune();
    cloth.movePinned(pinRow);
  };

  const material = new MeshStandardNodeMaterial({
    color: 0xff77aa,
    roughness: 0.25,
    metalness: 0.1,
    side: THREE.DoubleSide,
    flatShading: true
  });
  material.positionNode = cloth.positionNode();

  const particleMesh = new THREE.Mesh(makePlane(), material);
  particleMesh.castShadow = true;
  particleMesh.receiveShadow = true;
  particleMesh.frustumCulled = false;
  scene.add(particleMesh);

  const resetCloth = () => {
    cloth.reset();
    swirl.clear();
    accumulator = 0;
  };


  const rebuildCloth = () => {
    cloth.dispose();
    cloth = makeCloth();
    swirl.clear();
    pointsCtrl.updateDisplay();
    particleMesh.geometry.dispose();
    particleMesh.geometry = makePlane();
    material.positionNode = cloth.positionNode();
    material.needsUpdate = true;
    accumulator = 0;
  };


  const folderSim = gui.addFolder('Simulation');

  const pointsCtrl = folderSim.add(simParams, 'points', 1000, 1_000_000, 1)
                         .name('Points')
                         .onFinishChange(rebuildCloth);
  folderSim.add(simParams, 'timeScale', 0.1, 2.0).name('Time Scale');
  const subStepsCtrl =
      folderSim.add(simParams, 'subSteps', 1, 32, 1).name('Sub-Steps');
  folderSim.add(simParams, 'gravityY', -1000, 1000).name('Gravity Y');
  folderSim.add(simParams, 'windZ', -200, 200).name('Wind Z');
  const simDtCtrl =
      folderSim.add(simParams, 'simDt', 0.005, 0.05).name('Fixed TimeStep (s)');
  folderSim.add(simParams, 'airResistance', 0.85, 1.0).name('Air Resistance');
  folderSim.add(simParams, 'useTicks').name('Ticks instead of time');

  addSwirlControls(gui, swirl, 200);

  const folderPhys = gui.addFolder('Physics Properties');
  folderPhys.add(simParams, 'mass', 0.1, 5.0).name('Particle Mass (kg)');
  folderPhys.add(simParams, 'stiffness', 50, 8000).name('Spring Stiffness (k)');
  folderPhys.add(simParams, 'damping', 0, 30).name('Spring Damping');

  const folderSolver = gui.addFolder('Solver Engine');
  folderSolver
      .add(simParams, 'solver', {
        'Explicit Euler (Unstable)': 0,
        'Symplectic Euler': 1,
        'Verlet (Standard)': 2,
        'TC Verlet (Variable FPS)': 3,
        'RK2 (Midpoint)': 4,
        'RK4 (Runge-Kutta)': 5,
        'Implicit Euler (Block-Jacobi)': 6,
        'Velocity Verlet': 7
      })
      .name('Integrator');
  folderSolver.add(simParams, 'jacobiIters', 2, 32, 2)
      .name('Implicit Iterations');
  folderSolver
      .add(
          {
            explode: () => {
              simParams.simDt = 0.05;
              simParams.subSteps = 2;
              simDtCtrl.updateDisplay();
              subStepsCtrl.updateDisplay();
            }
          },
          'explode')
      .name('Break Physics (0.05 dt)');
  folderSolver.add({reset: resetCloth}, 'reset')
      .name('Reset Cloth (Shift+Drag to Pull)');

  const dom = renderer.domElement;

  const onPointerMove = (e: PointerEvent) => {
    mouse.x = (e.clientX / window.innerWidth) * 2 - 1;
    mouse.y = -(e.clientY / window.innerHeight) * 2 + 1;
    raycaster.setFromCamera(mouse, camera);
    cloth.setRay(raycaster.ray);
  };

  const onPointerDown = (e: PointerEvent) => {
    if (e.button !== 0 || !e.shiftKey) return;
    if (e.target instanceof HTMLElement && e.target.closest('.lil-gui')) return;
    controls.enabled = false;
    cloth.setDown(true);
  };

  const onPointerUp = (e: PointerEvent) => {
    if (e.button !== 0) return;
    controls.enabled = true;
    cloth.setDown(false);
  };

  dom.addEventListener('pointerdown', onPointerDown, {capture: true});
  dom.addEventListener('pointermove', onPointerMove);
  window.addEventListener('pointerup', onPointerUp, {capture: true});

  const dispose = () => {
    dom.removeEventListener('pointerdown', onPointerDown, {capture: true});
    dom.removeEventListener('pointermove', onPointerMove);
    window.removeEventListener('pointerup', onPointerUp, {capture: true});
    controls.enabled = true;

    scene.remove(particleMesh);
    particleMesh.geometry.dispose();
    if (particleMesh.material.map) particleMesh.material.map.dispose();
    particleMesh.material.dispose();
    cloth.dispose();
  };

  const MAX_TICKS = 4;
  const update = (dt: number) => {
    let ticks = 0;
    let effectiveDt = simParams.simDt;

    if (!simParams.useTicks) {
      accumulator += Math.min(dt, 0.1) * simParams.timeScale;
      while (accumulator >= simParams.simDt && ticks < MAX_TICKS) {
        accumulator -= simParams.simDt;
        ticks++;
      }

      if (ticks === MAX_TICKS) accumulator %= simParams.simDt;
    } else {
      ticks = 1;
      effectiveDt = Math.min(simParams.simDt * simParams.timeScale, 0.1);
    }

    if (ticks === 0) return;

    if (swirl.active) moveSwirledPins(ticks * effectiveDt);
    cloth.prepareFrame(simParams, effectiveDt);
    const encoder = device.createCommandEncoder();

    const pass = encoder.beginComputePass();
    cloth.encode(
        pass, ticks * simParams.subSteps, simParams.solver,
        simParams.jacobiIters);
    pass.end();
    cloth.copyToAttribute(encoder, backend);
    device.queue.submit([encoder.finish()]);
  };

  return {update, dispose};
};

const createWasmSim: SimFactory =
    async (scene, renderer, gui) => {
  const P_STRIDE = 16;
  const P_PINNED = 13;
  const wasm = await getWasmModule();
  const world = new wasm.PhysicsWorld();

  const params = {
    spheres: 1200,
    timeScale: 1.0,
    subSteps: 16,
    gravity: -400,
    airResistance: 0.94,
    metalness: 0.5,
    roughness: 0.5,
    mass: 1.0,
    stiffness: 500,
    damping: 10.0,
    solver: 2,
    simDt: 0.016,
    useTicks: false,
    emission: 0.0,
    transmission: 0.0,
    ior: 1.5,
    scale: 1.0,
    colorPinned: '#ff00aa',
    colorDefault: '#ffaa00',
    useHeatmap: false,  // wip
    pickRadius: 30,
    showPickArea: true
  };



  const MAX_SPHERES = 1_000_000;
  let gridW = 0;
  const createCloth = () => {
    const {w, h} = clothGrid(params.spheres, 4 / 3, MAX_SPHERES);
    gridW = w;
    world.createCloth(
        -w * 10, 200, 0, w, h, 20, params.stiffness, params.damping);
    world.setMass(params.mass);
    world.setSolver(params.solver);
    params.spheres = w * h;
    return w * h;
  };
  let pCount = createCloth();



  const swirl = new Swirl(100);
  const moveSwirledPins = (frameDt: number) => {
    swirl.advance(
        params.useTicks ? Math.min(params.simDt * params.timeScale, 0.1) :
                          Math.min(frameDt, 0.1) * params.timeScale);
    const base = world.getPPtr() >>> 2;
    const heap = wasm.HEAPF32;
    for (let i = 0; i < pCount; i++) {
      const k = base + i * P_STRIDE;
      if (heap[k + P_PINNED] < 0.5 || i === draggedIdx) continue;
      const p = swirl.place(
          i, heap[k], heap[k + 1], heap[k + 2], (i % gridW) / (gridW - 1));
      world.setParticlePos(i, p.x, p.y, p.z);
    }
    swirl.prune();
  };



  // new HDRLoader()
  //     .setPath('https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/1k/')  //
  //     temp .load('royal_esplanade_1k.hdr', function(texture: THREE.Texture) {
  //       texture.mapping = THREE.EquirectangularReflectionMapping;
  //       scene.environment = texture;
  //       // scene.background = texture;
  //     });


  const SPHERE_RADIUS = 25;
  const geometry = new THREE.SphereGeometry(SPHERE_RADIUS, 16, 16);
  const material = new THREE.MeshPhysicalMaterial({
    color: 0xffffff,
    roughness: 0.5,
    metalness: 0.5,
    transmission: 0.0,
    thickness: 1.0,
    emissive: 0xff77aa,
    emissiveIntensity: 0.0,
    sheen: 1.0,
    sheenRoughness: 0.6,
    transparent: true,
  });

  const makeSpheres = (count: number) => {
    const mesh = new THREE.InstancedMesh(geometry, material, count);
    mesh.frustumCulled = false;
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    scene.add(mesh);
    return mesh;
  };
  let particleMesh = makeSpheres(pCount);

  const dummy = new THREE.Object3D();


  const pickMarker = new THREE.Mesh(
      new THREE.SphereGeometry(1, 24, 16), new THREE.MeshBasicMaterial({
        color: 0xffffff,
        transparent: true,
        opacity: 0.15,
        depthWrite: false
      }));
  pickMarker.visible = false;
  pickMarker.frustumCulled = false;
  scene.add(pickMarker);
  let markedIdx = -1;

  const dragPlane = new THREE.Plane();
  const dragIntersectPoint = new THREE.Vector3();
  const grabOffset = new THREE.Vector3();
  let isDragging = false;
  let draggedIdx = -1;

  const particleCenter = (i: number) => {
    const k = (world.getPPtr() >>> 2) + i * P_STRIDE;
    const heap = wasm.HEAPF32;
    return new THREE.Vector3(heap[k], heap[k + 1], heap[k + 2]);
  };



  const pickAt = (event: PointerEvent) => {
    const coords = getMousePos(event);
    mouse.set(coords.x, coords.y);
    raycaster.setFromCamera(mouse, camera);
    return pickParticle(
        wasm.HEAPF32, world.getPPtr() >>> 2, pCount, P_STRIDE, raycaster.ray,
        params.pickRadius, SPHERE_RADIUS * params.scale);
  };

  // const debugCursor = new THREE.Mesh(
  //     new THREE.SphereGeometry(5, 8, 8),
  //     new THREE.MeshBasicMaterial({color: 0xff0000}));
  // scene.add(debugCursor);

  function getMousePos(event: PointerEvent) {
    const rect = renderer.domElement.getBoundingClientRect();

    const x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
    const y = -((event.clientY - rect.top) / rect.height) * 2 + 1;

    return {x, y};
  }

  let wasAnchor = false;

  function onPointerDown(event: PointerEvent) {
    if (event.button !== 0 && !event.ctrlKey) return;

    const hit = pickAt(event);
    if (!hit) {
      controls.enabled = true;
      return;
    }
    controls.enabled = false;
    draggedIdx = hit.index;
    isDragging = true;
    markedIdx = draggedIdx;
    const currentlyPinned = world.isPinned(draggedIdx);

    if (event.ctrlKey) {
      const newState = !currentlyPinned;
      world.setPinned(draggedIdx, newState);
      wasAnchor = newState;
    } else {
      wasAnchor = currentlyPinned;
      world.setPinned(draggedIdx, true);
    }



    const center = particleCenter(draggedIdx);
    dragPlane.setFromNormalAndCoplanarPoint(
        camera.getWorldDirection(new THREE.Vector3()), center);
    if (raycaster.ray.intersectPlane(dragPlane, dragIntersectPoint))
      grabOffset.subVectors(center, dragIntersectPoint);
    else
      grabOffset.set(0, 0, 0);
  }

  function onPointerUp() {
    controls.enabled = true;
    if (draggedIdx === -1) return;

    if (!wasAnchor) {
      world.setPinned(draggedIdx, false);
    } else {
      world.setPinned(draggedIdx, true);
    }

    isDragging = false;
    draggedIdx = -1;
  }
  function onPointerMove(event: PointerEvent) {
    if (!isDragging || draggedIdx === -1) {
      markedIdx =
          params.showPickArea ? (pickAt(event)?.index ?? -1) : -1;  // hover
      return;
    }
    const coords = getMousePos(event);
    mouse.set(coords.x, coords.y);
    raycaster.setFromCamera(mouse, camera);
    if (raycaster.ray.intersectPlane(dragPlane, dragIntersectPoint)) {
      const p = dragIntersectPoint.add(grabOffset);
      world.setParticlePos(draggedIdx, p.x, p.y, p.z);
    }
  }
  const onPointerLeave = () => {
    if (!isDragging) markedIdx = -1;
  };

  const dom = renderer.domElement;
  dom.addEventListener('pointerdown', onPointerDown);
  dom.addEventListener('pointermove', onPointerMove);
  dom.addEventListener('pointerleave', onPointerLeave);
  window.addEventListener('pointerup', onPointerUp);

  world.setGravity(0, params.gravity, 0);
  world.setWind(0, 0, 0);
  world.setDamping(params.airResistance);
  world.setSpringParams(params.stiffness, params.damping);
  world.setSubSteps(params.subSteps);
  world.setMass(params.mass);
  world.setSolver(params.solver);
  world.setSimDt(params.simDt);
  world.set_use_ticks(params.useTicks);



  const rebuildCloth = () => {
    pCount = createCloth();
    swirl.clear();
    scene.remove(particleMesh);
    particleMesh.dispose();
    particleMesh = makeSpheres(pCount);
    isDragging = false;
    draggedIdx = -1;
    markedIdx = -1;
    spheresCtrl.updateDisplay();
  };

  const folderSim = gui.addFolder('Simulation');


  const spheresCtrl = folderSim.add(params, 'spheres', 100, 10000, 1)
                          .name('Spheres')
                          .onFinishChange(rebuildCloth);

  folderSim.add(params, 'timeScale', 0.1, 2.0).name('Time Scale');

  folderSim.add(params, 'subSteps', 1, 20, 1)
      .name('Sub-Steps')
      .onChange((v: number) => world.setSubSteps(v));

  folderSim.add(params, 'gravity', -10000, 10000)
      .name('Gravity Y (- = down)')
      .onChange((v: number) => world.setGravity(0, v, 0));

  const simDtCtrl = folderSim.add(params, 'simDt', 0.005, 0.05)
                        .name('Fixed TimeStep (s)')
                        .onChange((v: number) => world.setSimDt(v));

  addSwirlControls(gui, swirl, 400);

  const folderMat = gui.addFolder('Rendering');
  folderMat.add(params, 'metalness', 0, 1)
      .onChange((v: number) => material.metalness = v);
  folderMat.add(params, 'roughness', 0, 1)
      .onChange((v: number) => material.roughness = v);
  folderMat.add(params, 'emission', 0.0, 5.0)
      .name('Glow Strength')
      .onChange((v: number) => material.emissiveIntensity = v);
  // add back later
  // folderMat.add(params, 'transmission', 0.0, 1.0)
  //     .name('Invisibility (transmission)')
  //     .onChange((v: number) => material.transmission = v);

  // folderMat.add(params, 'ior', 1.0, 2.33)
  //     .name('Refraction Index')
  //     .onChange((v: number) => material.ior = v);
  folderMat.add(material, 'opacity', 0.0, 1.0)
      .name('primitive opacity')
      .onChange((v: number) => material.opacity = v);
  folderMat.add(params, 'scale', 0.01, 4.0).name('scale');
  folderMat.addColor(params, 'colorDefault').name('Default Color');
  folderMat.addColor(params, 'colorPinned').name('Pinned Color');
  // folderMat.add(params, 'useHeatmap').name('Velocity Heatmap'); //todo

  const folderPick = gui.addFolder('Picking');
  folderPick.add(params, 'pickRadius', 1, 150).name('Pick radius');
  folderPick.add(params, 'showPickArea')
      .name('Show pick area')
      .onChange((v: boolean) => {
        if (!v && !isDragging) markedIdx = -1;
      });

  const folderPhys = gui.addFolder('Physics Properties');

  folderPhys.add(params, 'mass', 0.1, 5.0)
      .name('Particle Mass (kg)')
      .onChange((v: number) => world.setMass(v));

  folderPhys.add(params, 'stiffness', 100, 8000)
      .name('Spring Stiffness (k)')
      .onChange((v: number) => world.setSpringParams(v, params.damping));

  folderPhys.add(params, 'damping', 0, 20)
      .name('Spring Damping')
      .onChange((v: number) => world.setSpringParams(params.stiffness, v));
  folderSim.add(params, 'airResistance', 0.85, 1.0)
      .name('Air Resistance')
      .onChange((v: number) => world.setDamping(v));
  const folderSolver = gui.addFolder('Solver Engine');

  folderSolver
      .add(params, 'solver', {
        'Explicit Euler (Unstable)': 0,
        'Symplectic Euler': 1,
        'Verlet (Standard)': 2,
        'TC Verlet (Variable FPS)': 3,
        'RK2 (Midpoint)': 4,
        'RK4 (Runge-Kutta)': 5,
        'Implicit Euler (Damped)': 6,
        'Velocity Verlet': 7
      })
      .name('Integrator')
      .onChange((v: number) => world.setSolver(v));

  folderSolver.add(params, 'useTicks')
      .name('Ticks instead of time')
      .onChange((v: boolean) => world.set_use_ticks(v));

  const debug = {
    explode: () => {
      params.simDt = 0.05;
      world.setSimDt(0.05);
      simDtCtrl.updateDisplay();
    }
  };
  folderSolver.add(debug, 'explode')
      .name('Break Physics (0.05 dt) explicit euler might explode');

  const cPinned = new THREE.Color();
  const cDefault = new THREE.Color();



  const dispose = () => {
    dom.removeEventListener('pointerdown', onPointerDown);
    dom.removeEventListener('pointermove', onPointerMove);
    dom.removeEventListener('pointerleave', onPointerLeave);
    window.removeEventListener('pointerup', onPointerUp);
    controls.enabled = true;

    scene.remove(particleMesh);
    particleMesh.geometry.dispose();
    if (particleMesh.material.map) particleMesh.material.map.dispose();
    particleMesh.material.dispose();
    particleMesh.dispose();
    scene.remove(pickMarker);
    pickMarker.geometry.dispose();
    pickMarker.material.dispose();

    world.delete();
  };

  const update = (dt: number) => {
    if (swirl.active) moveSwirledPins(dt);
    world.update(dt, params.timeScale);

    const pPtr = world.getPPtr() >>>
        2;  // >>> : pointers above 2 GB apparently must not go negative
    const buffer = wasm.HEAPF32;

    cPinned.set(params.colorPinned);
    cDefault.set(params.colorDefault);

    for (let i = 0; i < pCount; i++) {
      const idx = pPtr + i * P_STRIDE;
      const x = buffer[idx];
      const y = buffer[idx + 1];
      const z = buffer[idx + 2];
      const isPinned = buffer[idx + P_PINNED] > 0.5;

      particleMesh.setColorAt(i, isPinned ? cPinned : cDefault);

      dummy.position.set(x, y, z);
      dummy.scale.set(params.scale, params.scale, params.scale);
      dummy.updateMatrix();
      particleMesh.setMatrixAt(i, dummy.matrix);
    }
    particleMesh.instanceMatrix.needsUpdate = true;
    if (particleMesh.instanceColor)
      particleMesh.instanceColor.needsUpdate = true;


    pickMarker.visible = params.showPickArea && markedIdx >= 0;
    if (pickMarker.visible) {
      pickMarker.position.copy(particleCenter(markedIdx));
      pickMarker.scale.setScalar(params.pickRadius);
    }
  };
  return {update, dispose};
}


const createCompareSim: SimFactory = createCompareFactory(
    {camera, controls}, () => createWasmEngine(getWasmModule, camera));
const createComputeCompareSim: SimFactory = createCompareFactory(
    {camera, controls}, (_scene, renderer) => createGpuEngine(renderer));

let switchToken = 0;
const switchSim = async (factory: SimFactory) => {
  const token = ++switchToken;
  if (currentSim) {
    currentSim.dispose();
    currentSim = null;
  }
  if (guiSim) {
    guiSim.destroy();
  }
  guiSim = new GUI({title: 'Sim Settings'});


  guiSim.add({reset: () => setTimeout(() => switchSim(factory))}, 'reset')
      .name('Reset to defaults');
  let sim: SimInstance;
  try {
    sim = await factory(scene, renderer, guiSim);
  } catch (err) {
    console.error('Failed to start simulator:', err);
    return;
  }
  if (token !== switchToken) {
    sim.dispose();
    return;
  }
  currentSim = sim;
};

const clock = new THREE.Timer();
clock.connect(document);

await renderer.init();
const hasWebGPU = Boolean((renderer.backend as any)?.isWebGPUBackend);

renderer.setAnimationLoop((timestamp) => {
  clock.update(timestamp);
  const dt = Math.min(clock.getDelta(), 0.05);
  controls.update();

  if (currentSim) {
    currentSim.update(dt);
  }

  if (currentSim?.render) {
    currentSim.render();
  } else {
    renderer.render(scene, camera);
  }
});

const modes: Record<string, number> = {
  'wasm (1k spheres)': mode.wasm,
  'wasm compare': mode.compare
};
if (hasWebGPU) {
  modes['compute (40k points)'] = mode.compute;
  modes['compute compare'] = mode.computeCompare;
}

const factories: Record<number, SimFactory> = {
  [mode.wasm]: createWasmSim,
  [mode.compute]: createComputeSim,
  [mode.compare]: createCompareSim,
  [mode.computeCompare]: createComputeCompareSim
};



guiSwitch.add(global_params, 'mode', modes)
    .name('simulator')
    .onChange((v: number) => {
      switchSim(factories[v] ?? createWasmSim);
    });

const needsWebGPU = global_params.mode === mode.compute ||
    global_params.mode === mode.computeCompare;
switchSim(
    needsWebGPU && !hasWebGPU ? createWasmSim :
                                factories[global_params.mode] ?? createWasmSim);