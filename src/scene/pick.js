import * as THREE from "three";
import { NeuronSize } from "./neurons.js";

const MinRadiusPx = 5;
const matrix = new THREE.Matrix4();

// The nearest neuron whose disc (at least MinRadiusPx) covers the pixel, or -1. `hidden(n)` skips cut sheets.
export function pickNeuron(positions, camera, width, height, px, py, hidden) {
  matrix.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
  const e = matrix.elements;
  const focal = camera.projectionMatrix.elements[5] * height / 2;
  let best = -1;
  let best_w = Infinity;
  const count = positions.length / 3;
  for (let n = 0; n < count; n++) {
    const x = positions[n * 3];
    const y = positions[n * 3 + 1];
    const z = positions[n * 3 + 2];
    const w = e[3] * x + e[7] * y + e[11] * z + e[15];
    if (w <= 0 || w >= best_w) continue;
    const sx = ((e[0] * x + e[4] * y + e[8] * z + e[12]) / w + 1) * width / 2;
    const sy = (1 - (e[1] * x + e[5] * y + e[9] * z + e[13]) / w) * height / 2;
    const radius = Math.max(MinRadiusPx, NeuronSize / 2 * focal / w);
    if ((sx - px) ** 2 + (sy - py) ** 2 > radius * radius || hidden(n)) continue;
    best = n;
    best_w = w;
  }
  return best;
}

export function screenOf(position, camera, width, height) {
  const v = new THREE.Vector3(...position).project(camera);
  return { x: (v.x + 1) * width / 2, y: (1 - v.y) * height / 2, visible: v.z < 1 };
}
