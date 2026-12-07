



import type * as THREE from 'three';

export type PickHit = {
  index: number; distance: number; depth: number;
};


let candIndex = new Int32Array(0);
let candDepth = new Float64Array(0);
let candDist2 = new Float64Array(0);



export const pickParticle =
    (heap: Float32Array, base: number, count: number, stride: number,
     ray: THREE.Ray, pickRadius: number, drawnRadius: number): PickHit|null => {
      if (candIndex.length < count) {
        candIndex = new Int32Array(count);
        candDepth = new Float64Array(count);
        candDist2 = new Float64Array(count);
      }
      const {x: ox, y: oy, z: oz} = ray.origin;
      const {x: dx, y: dy, z: dz} = ray.direction;
      const pick2 = pickRadius * pickRadius;
      const drawn2 = drawnRadius * drawnRadius;
      let firstSurface = Infinity;
      let n = 0;

      for (let i = 0; i < count; i++) {
        const k = base + i * stride;
        const px = heap[k] - ox, py = heap[k + 1] - oy, pz = heap[k + 2] - oz;
        const t = px * dx + py * dy + pz * dz;
        if (t <= 0) continue;
        const d2 = Math.max(0, px * px + py * py + pz * pz - t * t);
        if (d2 <= drawn2)
          firstSurface = Math.min(firstSurface, t - Math.sqrt(drawn2 - d2));
        if (d2 <= pick2) {
          candIndex[n] = i;
          candDepth[n] = t;
          candDist2[n] = d2;
          n++;
        }
      }


      const maxDepth = firstSurface + Math.max(pickRadius, drawnRadius);
      let best = -1;
      let bestD2 = Infinity;
      let bestT = Infinity;
      for (let j = 0; j < n; j++) {
        const t = candDepth[j], d2 = candDist2[j];
        if (t > maxDepth) continue;
        if (d2 < bestD2 || (d2 === bestD2 && t < bestT)) {
          best = candIndex[j];
          bestD2 = d2;
          bestT = t;
        }
      }
      return best < 0 ?
          null :
          {index: best, distance: Math.sqrt(bestD2), depth: bestT};
    };