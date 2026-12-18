/// <reference types="emscripten" />
import type {MainModule} from './sim.auto';
export type SimModule = MainModule & Pick<EmscriptenModule, 'HEAPF32' | 'HEAP32'>;
export default function createSimModule(moduleOverrides?: any): Promise<SimModule>;
