// TypeScript bindings for emscripten-generated code.  Automatically generated at compile time.
declare namespace RuntimeExports {
    let HEAPF32: any;
    let HEAP32: any;
}
interface WasmModule {
  ___set_stack_limits(_0: number, _1: number): void;
}

export interface ClassHandle {
  isAliasOf(other: ClassHandle): boolean;
  delete(): void;
  deleteLater(): this;
  isDeleted(): boolean;
  // @ts-ignore - If targeting lower than ESNext, this symbol might not exist.
  [Symbol.dispose](): void;
  clone(): this;
}
export interface PhysicsWorld extends ClassHandle {
  update(_0: number, _1: number): void;
  createCloth(_0: number, _1: number, _2: number, _3: number, _4: number, _5: number, _6: number, _7: number): void;
  setSolver(_0: number): void;
  isPinned(_0: number): boolean;
  getPPtr(): number;
  getSPtr(): number;
  getPCount(): number;
  getSCount(): number;
  setParticlePos(_0: number, _1: number, _2: number, _3: number): void;
  setGravity(_0: number, _1: number, _2: number): void;
  setWind(_0: number, _1: number, _2: number): void;
  setDamping(_0: number): void;
  setSubSteps(_0: number): void;
  setSpringParams(_0: number, _1: number): void;
  setPinned(_0: number, _1: boolean): void;
  setMass(_0: number): void;
  set_use_ticks(_0: boolean): void;
  setSimDt(_0: number): void;
  step(_0: number): void;
  copyStateFrom(_0: PhysicsWorld): boolean;
}

interface EmbindModule {
  PhysicsWorld: {
    new(): PhysicsWorld;
  };
}

export type MainModule = WasmModule & typeof RuntimeExports & EmbindModule;
export default function MainModuleFactory (options?: unknown): Promise<MainModule>;
