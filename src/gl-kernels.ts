import * as THREE from 'three';
import {clamp, dot, float, floatBitsToUint, Fn, If, instanceIndex, int, ivec2, length, log, Loop, max, mrt, positionGeometry, pow, screenCoordinate, select, textureLoad, uint, varying, vec3, vec4} from 'three/tsl';
import {type Node, NodeMaterial, type TextureNode, type UniformNode, type VarNode} from 'three/webgpu';

import {EDIT_PIN, EDIT_POS, WORKGROUP_SIZE} from './gpu-cloth.js';

export const STATE_TEXTURES = ['pos', 'vel', 'old', 'acc'];
export const SCRATCH_TEXTURES = ['s0', 's1', 's2', 's3'];
export const SCALAR_TEXTURES = ['cgA', 'cgB'];
export const EDIT_TEXTURES = ['e0', 'e1', 'e2', 'e3'];
export const EDITS_PER_ROW = 1024;

type Tex = TextureNode;
type IntU = UniformNode<'int', number>;
type FloatU = UniformNode<'float', number>;

export type GlIO = {
  state: Tex[]; scratch: Tex[]; q: Tex; red: Tex; partials: Tex; lanes: Tex;
  scalA: Tex;
  scalB: Tex;
  editPos: Tex;
  editInfo: Tex;
  edit: Tex[];
  src: Tex[];
  gridW: IntU;
  gridH: IntU;
  count: IntU;
  groups: IntU;
  editCount: IntU;
  subSteps: IntU;
  solver: IntU;
  gravityY: FloatU;
  mass: FloatU;
  stiffness: FloatU;
  damping: FloatU;
  simDt: FloatU;
  restLen: FloatU;
  scale: FloatU;
  globalDamping: FloatU;
};

type Ivec2 = Node<'ivec2'>;
type Vec3 = Node<'vec3'>;
type Vec4 = Node<'vec4'>;
type Float = Node<'float'>;
type Int = Node<'int'>;
type Bool = Node<'bool'>;
type Var4 = VarNode<'vec4'>;
type Src = 'state'|'scratch';
type Spring = {
  dir: Vec3; wPerp: Float; h2k: Float; cPerp: Float; cPar: Float;
};

const WG = WORKGROUP_SIZE;
const NEIGHBOURS: [number, number][] =
    [[1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [-1, 1], [1, -1], [-1, -1]];

const material = (fragmentNode: Node) => {
  const m = new NodeMaterial();
  m.fragmentNode = fragmentNode;
  m.depthTest = false;
  m.depthWrite = false;
  m.blending = THREE.NoBlending;
  return m;
};

const groupSum = (values: Float[]) => {
  let v = values;
  for (let s = v.length / 2; s >= 1; s /= 2) {
    const prev = v;
    v = prev.slice(0, s).map((a, i) => a.add(prev[i + s]));
  }
  return v[0];
};

const nonFinite = (x: Float) =>
    uint(floatBitsToUint(x)).bitAnd(uint(0x7f800000)).equal(uint(0x7f800000));

export const glKernels = (io: GlIO) => {
  const W = io.gridW;
  const H = io.gridH;
  const at = (t: Tex, c: Ivec2) => textureLoad(t, c);
  const texel = (i: Int) => {
    const y = i.div(W);
    return ivec2(i.sub(y.mul(W)), y);
  };
  const editTexel = (e: Int) => {
    const y = e.div(int(EDITS_PER_ROW));
    return ivec2(e.sub(y.mul(int(EDITS_PER_ROW))), y);
  };
  const isPinned = (c: Ivec2) => at(io.state[0], c).w.greaterThan(0.5);
  const statePos = (c: Ivec2, src: Src) =>
      at(src === 'state' ? io.state[0] : io.scratch[0], c).xyz;
  const stateVel = (c: Ivec2, src: Src) =>
      at(src === 'state' ? io.state[1] : io.scratch[1], c).xyz;
  const subStepDt = () => io.simDt.div(float(io.subSteps)).toVar();
  const dragOf = (dt: Float) =>
      pow(clamp(io.globalDamping, 0.01, 1.0), dt.mul(60.0)).toVar();
  const cgA = () => at(io.scalA, ivec2(0, 0));
  const cgB = () => at(io.scalB, ivec2(0, 0));

  const kernel = (names: string[], body: (c: Ivec2) => Vec4[]) => {
    const rest = names.slice(1).map(() => vec4(0, 0, 0, 0).toVar());
    const first = Fn(() => {
      const out =
          body(ivec2(int(screenCoordinate.x), int(screenCoordinate.y)).toVar());
      rest.forEach((r, i) => {
        r.assign(out[i + 1]);
      });
      return out[0];
    })();
    if (rest.length === 0) return material(first);
    const outputs: Record<string, Node> = {[names[0]]: first};
    rest.forEach((r, i) => {
      outputs[names[i + 1]] = r;
    });
    return material(mrt(outputs));
  };

  const inside = (c: Ivec2, dx: number, dy: number) => {
    const tests: Bool[] = [];
    if (dx > 0) tests.push(c.x.add(int(1)).lessThan(W));
    if (dx < 0) tests.push(c.x.greaterThan(int(0)));
    if (dy > 0) tests.push(c.y.add(int(1)).lessThan(H));
    if (dy < 0) tests.push(c.y.greaterThan(int(0)));
    return tests.length === 2 ? tests[0].and(tests[1]) : tests[0];
  };
  const springs = (c: Ivec2, spring: (n: Ivec2, restLen: Float) => void) => {
    const rest = io.restLen.mul(io.scale).toVar();
    const diagRest = rest.mul(1.41421356).toVar();
    NEIGHBOURS.forEach(([dx, dy], i) => {
      If(inside(c, dx, dy), () => {
        spring(
            ivec2(c.x.add(int(dx)), c.y.add(int(dy))), i < 4 ? rest : diagRest);
      });
    });
  };

  const springForcePair =
      (n: Ivec2, myPos: Vec3, myVel: Vec3, restLen: Float, src: Src) => {
        const delta = myPos.sub(statePos(n, src));
        const len = length(delta);
        const dir = delta.mul(float(1.0).div(len));
        const fSpring = len.sub(restLen).mul(io.stiffness);
        const fDamp = dot(myVel.sub(stateVel(n, src)), dir).mul(io.damping);
        return select(
            len.lessThan(0.0001), vec3(0, 0, 0),
            dir.negate().mul(fSpring.add(fDamp)));
      };

  const totalAcceleration =
      (c: Ivec2, pos: Vec3, vel: Vec3, includeAirDrag: boolean, src: Src) => {
        const p = pos.toVar();
        const v = vel.toVar();
        const springF = vec3(0, 0, 0).toVar();
        springs(c, (n, restLen) => {
          springF.assign(springF.add(springForcePair(n, p, v, restLen, src)));
        });
        const acc = vec3(0, io.gravityY, 0)
                        .add(springF.mul(float(1.0).div(io.mass)))
                        .toVar();
        if (includeAirDrag) {
          const dragRate =
              float(-60.0).mul(log(clamp(io.globalDamping, 0.01, 1.0)));
          acc.assign(acc.sub(v.mul(dragRate)));
        }
        return acc;
      };

  const stateKernel =
      (integrate: (c: Ivec2, read: Var4[], out: Var4[]) => void) =>
          kernel(STATE_TEXTURES, (c) => {
            const read = io.state.map((t) => at(t, c).toVar());
            const out = read.map(() => vec4(0, 0, 0, 0).toVar());
            If(read[0].w.greaterThan(0.5), () => {
              out.forEach((o, i) => {
                o.assign(read[i]);
              });
            }).Else(() => {
              integrate(c, read, out);
            });
            return out;
          });

  const cxextra = stateKernel((c, [pos0, vel0, old0], [pos, vel, old, acc]) => {
    const dt = subStepDt();
    const drag = dragOf(dt);
    const p = pos0.xyz.toVar();
    const v = vel0.xyz.toVar();
    const oldPos = old0.xyz.toVar();
    const prevDt = old0.w.toVar();
    const newPos = p.toVar();
    const newVel = v.toVar();
    const newOldPos = p.toVar();
    If(io.solver.equal(int(0)),
       () => {
         const a = totalAcceleration(c, p, v, false, 'state');
         newPos.assign(p.add(v.mul(dt)));
         newVel.assign(v.add(a.mul(dt)).mul(drag));
         newOldPos.assign(newPos.sub(newVel.mul(dt)));
       })
        .ElseIf(
            io.solver.equal(int(1)),
            () => {
              const a = totalAcceleration(c, p, v, false, 'state');
              newVel.assign(v.add(a.mul(dt)).mul(drag));
              newPos.assign(p.add(newVel.mul(dt)));
              newOldPos.assign(newPos.sub(newVel.mul(dt)));
            })
        .ElseIf(
            io.solver.equal(int(2)),
            () => {
              const a = totalAcceleration(c, p, v, false, 'state');
              const stepVec = p.sub(oldPos).mul(drag);
              newPos.assign(p.add(stepVec).add(a.mul(dt.mul(dt))));
              newOldPos.assign(p);
              newVel.assign(newPos.sub(p).mul(float(1.0).div(dt)));
            })
        .ElseIf(io.solver.equal(int(3)), () => {
          const a = totalAcceleration(c, p, v, false, 'state');
          const dtPrev = select(prevDt.lessThan(1e-5), dt, prevDt).toVar();
          const expansion = p.sub(oldPos).mul(dt.div(dtPrev)).mul(drag);
          newPos.assign(
              p.add(expansion).add(a.mul(dt.mul(dt.add(dtPrev)).mul(0.5))));
          newOldPos.assign(p);
          newVel.assign(newPos.sub(p).mul(float(1.0).div(dt)));
        });
    pos.assign(vec4(newPos, 0));
    vel.assign(vec4(newVel, 0));
    old.assign(vec4(newOldPos, dt));
    acc.assign(vec4(0, 0, 0, 0));
  });

  const vvPass1 =
      stateKernel((_c, [pos0, vel0, old0, acc0], [pos, vel, old, acc]) => {
        const dt = subStepDt();
        const p = pos0.xyz.toVar();
        const vHalf = vel0.xyz.add(acc0.xyz.mul(dt.mul(0.5))).toVar();
        const newPos = p.add(vHalf.mul(dt));
        pos.assign(vec4(newPos, 0));
        vel.assign(vec4(vHalf, 0));
        old.assign(vec4(p, old0.w));
        acc.assign(vec4(0, 0, 0, 0));
      });

  const vvPass2 = stateKernel((c, [pos0, vel0], [pos, vel, old, acc]) => {
    const dt = subStepDt();
    const drag = dragOf(dt);
    const p = pos0.xyz.toVar();
    const vHalf = vel0.xyz.toVar();
    const newAcc = totalAcceleration(c, p, vHalf, false, 'state');
    const newVel = vHalf.add(newAcc.mul(dt.mul(0.5))).mul(drag).toVar();
    pos.assign(vec4(p, 0));
    vel.assign(vec4(newVel, 0));
    old.assign(vec4(p.sub(newVel.mul(dt)), dt));
    acc.assign(vec4(newAcc, 0));
  });

  const vvPrime = kernel(STATE_TEXTURES, (c) => {
    const read = io.state.map((t) => at(t, c).toVar());
    const a = vec3(0, 0, 0).toVar();
    If(read[0].w.greaterThan(0.5).not(), () => {
      a.assign(totalAcceleration(c, read[0].xyz, read[1].xyz, false, 'state'));
    });
    return [read[0], read[1], read[2], vec4(a, 0)];
  });

  const rkStage = (src: Src, cStep: number, w: number) =>
      kernel(SCRATCH_TEXTURES, (c) => {
        const dt = subStepDt();
        const kx = vec3(0, 0, 0).toVar();
        const kv = vec3(0, 0, 0).toVar();
        If(isPinned(c).not(), () => {
          kx.assign(stateVel(c, src));
          kv.assign(totalAcceleration(c, statePos(c, src), kx, true, src));
        });
        const x = at(io.state[0], c).xyz.add(kx.mul(dt.mul(cStep)));
        const v = at(io.state[1], c).xyz.add(kv.mul(dt.mul(cStep)));
        const sx = w === 0 ? kx : at(io.scratch[2], c).xyz.add(kx.mul(w));
        const sv = w === 0 ? kv : at(io.scratch[3], c).xyz.add(kv.mul(w));
        return [vec4(x, 0), vec4(v, 0), vec4(sx, 0), vec4(sv, 0)];
      });

  const rk4Final = stateKernel((c, [pos0, vel0], [pos, vel, old, acc]) => {
    const dt = subStepDt();
    const k4x = stateVel(c, 'scratch').toVar();
    const k4v =
        totalAcceleration(c, statePos(c, 'scratch'), k4x, true, 'scratch');
    const dt6 = dt.div(6.0).toVar();
    const newPos =
        pos0.xyz.add(at(io.scratch[2], c).xyz.add(k4x).mul(dt6)).toVar();
    const newVel =
        vel0.xyz.add(at(io.scratch[3], c).xyz.add(k4v).mul(dt6)).toVar();
    pos.assign(vec4(newPos, 0));
    vel.assign(vec4(newVel, 0));
    old.assign(vec4(newPos.sub(newVel.mul(dt)), dt));
    acc.assign(vec4(0, 0, 0, 0));
  });

  const rk2Final = stateKernel((c, [pos0, vel0], [pos, vel, old, acc]) => {
    const dt = subStepDt();
    const k2x = stateVel(c, 'scratch').toVar();
    const k2v =
        totalAcceleration(c, statePos(c, 'scratch'), k2x, true, 'scratch');
    const newPos = pos0.xyz.add(k2x.mul(dt)).toVar();
    const newVel = vel0.xyz.add(k2v.mul(dt)).toVar();
    pos.assign(vec4(newPos, 0));
    vel.assign(vec4(newVel, 0));
    old.assign(vec4(newPos.sub(newVel.mul(dt)), dt));
    acc.assign(vec4(0, 0, 0, 0));
  });

  const implicitSpring =
      (n: Ivec2, pos: Vec3, restLen: Float, dt: Float,
       add: (s: Spring) => void) => {
        const delta = pos.sub(at(io.state[0], n).xyz);
        const len = length(delta);
        If(len.lessThan(0.0001).not(), () => {
          const dir = delta.mul(float(1.0).div(len));
          const wPerp = max(0.0, float(1.0).sub(restLen.div(len)));
          const h2k = dt.mul(dt).mul(io.stiffness);
          const cPerp = h2k.mul(wPerp);
          const cPar = h2k.add(dt.mul(io.damping)).sub(cPerp);
          add({dir, wPerp, h2k, cPerp, cPar});
        });
      };

  const implicitSetup = kernel(SCRATCH_TEXTURES, (c) => {
    const r = vec3(0, 0, 0).toVar();
    const inv = vec3(0, 0, 0).toVar();
    const rz = float(0).toVar();
    If(isPinned(c).not(), () => {
      const dt = subStepDt();
      const pos = at(io.state[0], c).xyz.toVar();
      const vel = at(io.state[1], c).xyz.toVar();
      const a = totalAcceleration(c, pos, vel, false, 'state');
      const b = a.mul(io.mass.mul(dt)).toVar();
      const diag = vec3(io.mass, io.mass, io.mass).toVar();
      springs(c, (n, restLen) => {
        implicitSpring(
            n, pos, restLen, dt, ({dir, wPerp, h2k, cPerp, cPar}) => {
              const otherVel =
                  select(isPinned(n), vec3(0, 0, 0), at(io.state[1], n).xyz);
              const dvRel = vel.sub(otherVel);
              b.assign(b.sub(
                  dir.mul(h2k.mul(float(1.0).sub(wPerp)).mul(dot(dvRel, dir)))
                      .add(dvRel.mul(cPerp))));
              diag.assign(diag.add(cPar.mul(dir).mul(dir).add(cPerp)));
            });
      });
      inv.assign(vec3(
          float(1.0).div(diag.x), float(1.0).div(diag.y),
          float(1.0).div(diag.z)));
      r.assign(b);
      rz.assign(dot(r, r.mul(inv)));
    });
    return [
      vec4(0, 0, 0, inv.x), vec4(r, inv.y), vec4(r.mul(inv), rz),
      vec4(0, 0, 0, inv.z)
    ];
  });

  const cgDirection = (n: Ivec2, beta: Float) =>
      at(io.scratch[2], n).xyz.add(at(io.scratch[3], n).xyz.mul(beta));

  const cgMatvec = kernel(['q'], (c) => {
    const q = vec3(0, 0, 0).toVar();
    const pq = float(0).toVar();
    If(cgB().x.greaterThan(0.5).and(isPinned(c).not()), () => {
      const dt = subStepDt();
      const beta = cgA().w.toVar();
      const pos = at(io.state[0], c).xyz.toVar();
      const pI = cgDirection(c, beta).toVar();
      q.assign(pI.mul(io.mass));
      springs(c, (n, restLen) => {
        implicitSpring(n, pos, restLen, dt, ({dir, cPerp, cPar}) => {
          const u = pI.sub(cgDirection(n, beta));
          q.assign(q.add(dir.mul(cPar.mul(dot(u, dir))).add(u.mul(cPerp))));
        });
      });
      pq.assign(dot(pI, q));
    });
    return [vec4(q, pq)];
  });

  const cgUpdate = kernel(SCRATCH_TEXTURES, (c) => {
    const X = at(io.scratch[0], c).toVar();
    const R = at(io.scratch[1], c).toVar();
    const Z = at(io.scratch[2], c).toVar();
    const P = at(io.scratch[3], c).toVar();
    const out = [X, R, vec4(Z.xyz, 0), P].map((v) => v.toVar());
    If(cgB().x.greaterThan(0.5).and(isPinned(c).not()), () => {
      const alpha = cgA().z.toVar();
      const p = cgDirection(c, cgA().w).toVar();
      const x = X.xyz.add(p.mul(alpha));
      const r = R.xyz.sub(at(io.q, c).xyz.mul(alpha)).toVar();
      const z = r.mul(vec3(X.w, R.w, P.w)).toVar();
      out[0].assign(vec4(x, X.w));
      out[1].assign(vec4(r, R.w));
      out[2].assign(vec4(z, dot(r, z)));
      out[3].assign(vec4(p, P.w));
    });
    return out;
  });

  const implicitApply = stateKernel((c, [pos0, vel0], [pos, vel, old, acc]) => {
    const dt = subStepDt();
    const drag = dragOf(dt);
    const newVel = vel0.xyz.add(at(io.scratch[0], c).xyz).mul(drag).toVar();
    const newPos = pos0.xyz.add(newVel.mul(dt)).toVar();
    pos.assign(vec4(newPos, 0));
    vel.assign(vec4(newVel, 0));
    old.assign(vec4(newPos.sub(newVel.mul(dt)), dt));
    acc.assign(vec4(0, 0, 0, 0));
  });

  const partials = (value: (c: Ivec2) => Float) => kernel(['out'], (c) => {
    const base = c.y.mul(int(WG)).add(c.x).mul(int(WG)).toVar();
    const values: Float[] = [];
    for (let k = 0; k < WG; k++) {
      const idx = base.add(int(k));
      const ok = idx.lessThan(io.count);
      values.push(select(ok, value(texel(select(ok, idx, int(0)))), float(0)));
    }
    return [vec4(groupSum(values), 0, 0, 0)];
  });

  const cgPartials = partials((c) => at(io.red, c).w);
  const finitePartials = partials((c) => {
    const p = at(io.state[0], c);
    return select(
        nonFinite(p.x).or(nonFinite(p.y)).or(nonFinite(p.z)), float(1.0),
        float(0.0));
  });

  const laneSums = kernel(['out'], (c) => {
    const s = float(0).toVar();
    Loop(
        {type: 'int', start: c.x, end: io.groups, condition: '<', update: WG},
        ({i}) => {
          const row = i.div(int(WG));
          s.assign(
              s.add(at(io.partials, ivec2(i.sub(row.mul(int(WG))), row)).x));
        });
    return [vec4(s, 0, 0, 0)];
  });

  const laneTotal = () =>
      groupSum(Array.from({length: WG}, (_, l) => at(io.lanes, ivec2(l, 0)).x));

  const cgInit = kernel(SCALAR_TEXTURES, () => {
    const d = laneTotal().toVar();
    const a = cgA().toVar();
    const active = select(
        d.greaterThan(float(1e-6).mul(d)).and(d.greaterThan(1e-12)), float(1.0),
        float(0.0));
    return [vec4(d, d, a.z, 0), vec4(active, 0, 0, 0)];
  });

  const cgAlpha = kernel(SCALAR_TEXTURES, () => {
    const pq = laneTotal().toVar();
    const a = cgA().toVar();
    const active = cgB().x.toVar();
    const on = active.greaterThan(0.5).toVar();
    const stop = pq.lessThan(1e-12).toVar();
    return [
      vec4(a.x, a.y, select(on.and(stop.not()), a.x.div(pq), a.z), a.w),
      vec4(select(on.and(stop), float(0.0), active), 0, 0, 0)
    ];
  });

  const cgBeta = kernel(SCALAR_TEXTURES, () => {
    const d = laneTotal().toVar();
    const a = cgA().toVar();
    const active = cgB().x.toVar();
    const on = active.greaterThan(0.5).toVar();
    const next = select(
        d.greaterThan(float(1e-6).mul(a.y)).and(d.greaterThan(1e-12)),
        float(1.0), float(0.0));
    return [
      vec4(select(on, d, a.x), a.y, a.z, select(on, d.div(a.x), a.w)),
      vec4(select(on, next, active), 0, 0, 0)
    ];
  });

  const finiteReduce = kernel(
      ['out'],
      () => [vec4(
          select(laneTotal().greaterThan(0.5), float(1.0), float(0.0)), 0, 0,
          0)]);

  const editGather = kernel(EDIT_TEXTURES, (c) => {
    const out = [0, 1, 2, 3].map(() => vec4(0, 0, 0, 0).toVar());
    If(c.y.mul(int(EDITS_PER_ROW)).add(c.x).lessThan(io.editCount), () => {
      const info = at(io.editInfo, c).toVar();
      const flags = int(info.y).toVar();
      const t = texel(int(info.x)).toVar();
      const p = at(io.state[0], t).toVar();
      If(flags.bitAnd(int(EDIT_POS)).notEqual(int(0)), () => {
        p.assign(vec4(at(io.editPos, c).xyz, p.w));
      });
      If(flags.bitAnd(int(EDIT_PIN)).notEqual(int(0)), () => {
        p.assign(vec4(p.xyz, info.z));
      });
      out[0].assign(p);
      out[1].assign(vec4(0, 0, 0, at(io.state[1], t).w));
      out[2].assign(vec4(p.xyz, at(io.state[2], t).w));
      out[3].assign(vec4(0, 0, 0, at(io.state[3], t).w));
    });
    return out;
  });

  const editScatter = (() => {
    const e = int(instanceIndex);
    const t = texel(int(at(io.editInfo, editTexel(e)).x));
    const x = float(t.x).add(0.5).add(positionGeometry.x);
    const y = float(t.y).add(0.5).add(positionGeometry.y);
    const record = editTexel(varying(e));
    const outputs: Record<string, Node> = {};
    STATE_TEXTURES.forEach((name, i) => {
      outputs[name] = at(io.edit[i], record);
    });
    const m = material(mrt(outputs));
    m.vertexNode = vec4(
        x.mul(2.0).div(float(W)).sub(1.0),
        float(1.0).sub(y.mul(2.0).div(float(H))), 0, 1);
    m.side = THREE.DoubleSide;
    return m;
  })();

  const copy = kernel(STATE_TEXTURES, (c) => io.src.map((t) => at(t, c)));

  return {
    cxextra,
    vvPass1,
    vvPass2,
    vvPrime,
    rkStage1: rkStage('state', 0.5, 0.0),
    rk4Stage2: rkStage('scratch', 0.5, 2.0),
    rk4Stage3: rkStage('scratch', 1.0, 2.0),
    rk4Final,
    rk2Final,
    implicitSetup,
    cgMatvec,
    cgUpdate,
    implicitApply,
    cgPartials,
    finitePartials,
    laneSums,
    cgInit,
    cgAlpha,
    cgBeta,
    finiteReduce,
    editGather,
    editScatter,
    copy
  };
};

export type GlKernels = ReturnType<typeof glKernels>;