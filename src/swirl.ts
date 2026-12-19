



import type GUI from 'lil-gui';

const EASE_S = 0.5;

type Anchor = {
  x: number; y: number; z: number; k: number; frame: number
};

export class Swirl {
  on = false;
  speed = 0.5;
  private phase = 0;
  private dt = 0;
  private frame = 0;
  private readonly anchors = new Map<number, Anchor>();
  private readonly out = {x: 0, y: 0, z: 0};

  constructor(public radius: number) {}


  get active() {
    return this.on || this.anchors.size > 0;
  }


  clear() {
    this.anchors.clear();
  }


  advance(dt: number) {
    this.dt = Math.abs(dt);
    this.phase += 2 * Math.PI * this.speed * dt;
    this.frame++;
  }



  place(i: number, x: number, y: number, z: number, u: number) {
    let a = this.anchors.get(i);
    if (!a) {
      a = {x, y, z, k: 0, frame: 0};
      this.anchors.set(i, a);
    }
    a.frame = this.frame;
    a.k =
        Math.min(1, Math.max(0, a.k + (this.on ? this.dt : -this.dt) / EASE_S));
    const r = this.radius * a.k * a.k * (3 - 2 * a.k);
    const angle = this.phase + Math.PI * u;
    this.out.x = a.x + r * Math.cos(angle);
    this.out.y = a.y + 0.5 * r * Math.sin(2 * angle);
    this.out.z = a.z + r * Math.sin(angle);
    return this.out;
  }



  prune() {
    for (const [i, a] of this.anchors) {
      if (a.frame !== this.frame || (!this.on && a.k === 0))
        this.anchors.delete(i);
    }
  }
}


export const addSwirlControls = (gui: GUI, swirl: Swirl, maxRadius: number) => {
  const folder = gui.addFolder('Swirl pinned');
  const button =
      folder
          .add(
              {
                toggle: () => {
                  swirl.on = !swirl.on;
                  button.name(swirl.on ? 'Stop swirl' : 'Start swirl');
                }
              },
              'toggle')
          .name('Start swirl');
  folder.add(swirl, 'radius', 0, maxRadius).name('Radius');
  folder.add(swirl, 'speed', 0, 3).name('Speed (turns/s)');
};