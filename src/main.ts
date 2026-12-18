import createSimModule from '@wasm';
import GUI, {NumberController} from 'lil-gui';
import * as THREE from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {HDRLoader} from 'three/addons/loaders/HDRLoader.js';
import {WebGPURenderer} from 'three/webgpu';

import {createGpuEngine} from './compare-gpu.js';
import {createWasmEngine} from './compare-wasm.js';
import {createCompareFactory} from './compare.js';
import {glKit} from './gl-cloth.js';
import type {SimModule} from './sim.js';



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

const guiSwitch = new GUI({title: 'Engine'});
guiSwitch.domElement.style.cssText = 'position:absolute;top:15px;left:15px;';

let guiSim: GUI|null = null;
let currentSim: SimInstance|null = null;

enum mode {
  wasm = 0,
  compute = 1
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
const createWasmSim: SimFactory = createCompareFactory(
    {camera, controls}, () => createWasmEngine(getWasmModule, camera));
const createComputeSim: SimFactory = createCompareFactory(
    {camera, controls}, (_scene, renderer) => createGpuEngine(renderer, camera));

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

  guiSim = new GUI({title: 'Sim Settings', container: dock});
  helpBody.innerHTML = factory === createComputeSim ? HELP.compute : HELP.wasm;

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
  'wasm': mode.wasm
};
// WebGPU, or WebGL2 that can render to float32 targets (gl-cloth.ts).
const hasCompute = hasWebGPU || glKit(renderer) !== null;
if (hasCompute) {
  modes['compute'] = mode.compute;
}

const factories: Record<number, SimFactory> = {
  [mode.wasm]: createWasmSim,
  [mode.compute]: createComputeSim
};



guiSwitch.add(global_params, 'mode', modes)
    .name('simulator')
    .onChange((v: number) => {
      switchSim(factories[v] ?? createWasmSim);
    });

const dock = document.createElement('div');
dock.style.cssText = 'position:fixed;top:0;right:15px;z-index:1001;' +
    'display:flex;gap:6px;align-items:flex-start';
document.body.appendChild(dock);
const guiHelp = new GUI({title: 'Controls', container: dock});
guiHelp.close();
const helpBody = document.createElement('div');
helpBody.style.cssText = 'display:grid;grid-template-columns:max-content 1fr;' +
    'gap:4px 10px;padding:8px;line-height:1.35';
guiHelp.$children.appendChild(helpBody);
type Row = [string, string];
const rows = (r: Row[]) =>
    r.map(([k, v]) => `<b>${k}</b><span>${v}</span>`).join('');
const COMPARE: Row[] = [
  ['Touch', '1 finger orbit, 2 zoom/rotate'],
  ['Mouse actions', 'hit every cloth'],
  ['Add cloth', 'fresh start, next integrator'],
  ['Fork', 'copy a cloth mid-run'],
  ['Reset all', 'restart all from one state'],
  ['Link physics off', 'per-cloth physics'],
];
const HELP = {
  wasm: rows([
    ['Drag empty space', 'orbit'],
    ['Right-drag', 'orbit, also over the cloth'],
    ['Wheel / mid-drag', 'zoom'],
    ['Ctrl+drag (empty)', 'pan'],
    ['Drag a particle', 'move it; pins stay where dropped'],
    ['Ctrl+click', 'pin / unpin a particle'],
    ['Ghost ball', 'what a click grabs'],
    ...COMPARE,
  ]),
  compute: rows([
    ['Drag empty space', 'orbit'],
    ['Right-drag', 'orbit, also over the cloth'],
    ['Wheel / mid-drag', 'zoom'],
    ['Ctrl+drag (empty)', 'pan'],
    ['Drag a particle', 'move it; pins stay where dropped'],
    ['Ctrl+click', 'pin / unpin a particle'],
    ['Ghost ball', 'what a click grabs'],
    ...COMPARE,
  ]),
};

const needsWebGPU = global_params.mode === mode.compute;

switchSim(
    needsWebGPU && !hasCompute ? createWasmSim :
                                factories[global_params.mode] ?? createWasmSim);