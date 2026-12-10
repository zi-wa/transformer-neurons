import * as THREE from "three";
import { SheetFog } from "./uniforms.js";

export const NeuronSize = 0.86;

const Vertex = /* glsl */ `
attribute float aFill;
attribute float aSheet;
attribute float aLit;
attribute float aPresent;
uniform float uSize;
uniform float uSelected;
uniform float uCut;
uniform float uFront;
uniform float uSweepFrom;
uniform float uBand;
uniform float uDim;
uniform float uTrace;
varying vec2 vUv;
varying float vFill;
varying float vStrength;
${SheetFog}
void main() {
  vec4 center = modelMatrix * instanceMatrix * vec4(0.0, 0.0, 0.0, 1.0);
  if (aSheet > uCut + 0.5 || aPresent < 0.5) {
    gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
    return;
  }
  vec4 mvPosition = viewMatrix * center;
  mvPosition.xy += position.xy * uSize;
  gl_Position = projectionMatrix * mvPosition;
  vUv = position.xy * 2.0;

  // sheets before uSweepFrom were computed at an earlier step and do not sweep again
  bool swept = aSheet > uSweepFrom - 0.5;
  bool reached = !swept || center.y <= uFront + 0.01;
  float band = swept && reached ? 1.0 - smoothstep(0.0, uBand, uFront - center.y) : 0.0;
  float focus = abs(aSheet - uSelected) < 0.5 ? 1.0 : uDim;
  focus = max(focus, band);
  if (uTrace >= 0.0) focus = aLit > 0.5 ? 1.0 : uDim * 0.5;
  vStrength = focus * sheetFog(center.z);
  vFill = reached ? aFill : 0.0;
}
`;

const Fragment = /* glsl */ `
uniform vec3 uPaper;
uniform vec3 uInk;
uniform vec3 uRed;
varying vec2 vUv;
varying float vFill;
varying float vStrength;

void main() {
  float r = length(vUv);
  float aa = fwidth(r);
  float coverage = 1.0 - smoothstep(1.0 - aa, 1.0, r);
  if (coverage <= 0.0) discard;
  float ring = max(0.18, 1.3 * aa);
  vec3 tone = mix(uPaper, vFill < 0.0 ? uRed : uInk, abs(vFill));
  vec3 color = mix(tone, uInk, smoothstep(1.0 - ring - aa, 1.0 - ring, r));
  float alpha = coverage * vStrength;
  if (alpha < 0.004) discard;
  gl_FragColor = vec4(color, alpha);
}
`;

// One billboard per neuron, drawn after the lines so a disc covers the lines that end at it; dimmed sheets are
// translucent rather than paper-filled, so they do not punch holes in the lines behind them.
// Positions are kept for picking; `aLit` marks the neurons of a trace.
export function createNeurons(graph, layout, shared) {
  const { neurons } = graph;
  const geometry = new THREE.PlaneGeometry(1, 1);
  const material = new THREE.ShaderMaterial({
    vertexShader: Vertex,
    fragmentShader: Fragment,
    uniforms: { ...shared, uSize: { value: NeuronSize } },
    transparent: true,
  });
  const mesh = new THREE.InstancedMesh(geometry, material, neurons.count);
  mesh.frustumCulled = false;
  mesh.renderOrder = 2;
  const positions = new Float32Array(neurons.count * 3);
  const matrix = new THREE.Matrix4();
  for (let n = 0; n < neurons.count; n++) {
    const [x, y, z] = layout.position(neurons.sheet[n], neurons.row[n], neurons.unit[n]);
    positions.set([x, y, z], n * 3);
    mesh.setMatrixAt(n, matrix.makeTranslation(x, y, z));
  }
  const lit = new THREE.InstancedBufferAttribute(new Float32Array(neurons.count), 1);
  geometry.setAttribute("aFill", new THREE.InstancedBufferAttribute(Float32Array.from(neurons.fill), 1));
  geometry.setAttribute("aSheet", new THREE.InstancedBufferAttribute(Float32Array.from(neurons.sheet), 1));
  geometry.setAttribute("aLit", lit);
  geometry.setAttribute("aPresent", new THREE.InstancedBufferAttribute(Float32Array.from(neurons.present), 1));

  const setLit = (ids) => {
    lit.array.fill(0);
    for (const n of ids) lit.array[n] = 1;
    lit.needsUpdate = true;
  };
  const dispose = () => {
    geometry.dispose();
    material.dispose();
    mesh.dispose();
  };
  return { mesh, positions, setLit, dispose };
}
