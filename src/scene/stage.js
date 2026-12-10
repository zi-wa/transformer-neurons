import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { Palette } from "./palette.js";
import { SheetFog } from "./uniforms.js";

const Fov = 14;
// Screen bands the page's text, legend and step slider cover; the scene is framed into the rest.
const Margin = { top: 132, bottom: 76, side: 250 };
const MoveMs = 900;
const FloorStep = 2;
const FloorDrop = 4;

const ease = (t) => (t < 0.5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2);

const FloorVertex = /* glsl */ `
varying float vZ;
void main() {
  vZ = position.z;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}
`;

const FloorFragment = /* glsl */ `
uniform vec3 uRule;
uniform float uCutZ;
varying float vZ;
${SheetFog}
void main() {
  if (vZ > uCutZ) discard;
  gl_FragColor = vec4(uRule, sheetFog(vZ));
}
`;

// Renderer, camera, orbit controls, the floor and the three framed views. Writes the fog uniforms in `shared`.
export function createStage(container, shared) {
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.outputColorSpace = THREE.LinearSRGBColorSpace;
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setClearColor(Palette.paper);
  container.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(Fov, 1, 1, 5000);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;

  let move = null;
  let floor = null;

  // A taller virtual image cut at the bottom moves the projection center down into the free band.
  const resize = () => {
    const { clientWidth: w, clientHeight: h } = container;
    renderer.setSize(w, h);
    camera.setViewOffset(w, h + Margin.top - Margin.bottom, 0, 0, w, h);
    camera.updateProjectionMatrix();
  };

  const setFloor = (layout) => {
    if (floor) {
      scene.remove(floor);
      floor.geometry.dispose();
      floor.material.dispose();
    }
    const { min, max } = layout.bounds;
    const x0 = Math.floor(min[0] / FloorStep) * FloorStep - 8;
    const x1 = Math.ceil(max[0] / FloorStep) * FloorStep + 8;
    const z0 = -4 * FloorStep;
    const z1 = Math.ceil(max[2] / FloorStep) * FloorStep + 4 * FloorStep;
    const y = min[1] - FloorDrop;
    const points = [];
    for (let x = x0; x <= x1; x += FloorStep) points.push(x, y, z0, x, y, z1);
    for (let z = z0; z <= z1; z += FloorStep) points.push(x0, y, z, x1, y, z);
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.Float32BufferAttribute(points, 3));
    const material = new THREE.ShaderMaterial({
      vertexShader: FloorVertex, fragmentShader: FloorFragment, uniforms: shared, transparent: true, depthWrite: false,
    });
    floor = new THREE.LineSegments(geometry, material);
    scene.add(floor);
  };

  // Camera position and target that fit a box seen from `direction`, inside the free part of the screen.
  const fitBox = (min, max, direction) => {
    const half_tan = Math.tan(THREE.MathUtils.degToRad(Fov / 2));
    const frame = camera.view;
    const free_h = (frame.height - Margin.top - Margin.bottom) / frame.fullHeight;
    const free_w = (frame.width - 2 * Margin.side) / frame.fullWidth;
    const target = new THREE.Vector3(...min).add(new THREE.Vector3(...max)).multiplyScalar(0.5);
    const back = direction.clone().normalize();
    const right = new THREE.Vector3().crossVectors(back.clone().negate(), new THREE.Vector3(0, 1, 0)).normalize();
    const up = new THREE.Vector3().crossVectors(right, back.clone().negate());
    const extent = { right: 0, up: 0, back: 0 };
    for (let corner = 0; corner < 8; corner++) {
      const p = new THREE.Vector3(corner & 1 ? max[0] : min[0], corner & 2 ? max[1] : min[1], corner & 4 ? max[2] : min[2]).sub(target);
      extent.right = Math.max(extent.right, Math.abs(p.dot(right)));
      extent.up = Math.max(extent.up, Math.abs(p.dot(up)));
      extent.back = Math.max(extent.back, p.dot(back));
    }
    const dist = Math.max(extent.up / free_h, extent.right / free_w / camera.aspect) / half_tan + extent.back;
    return { target, position: target.clone().addScaledVector(back, dist), back };
  };

  // Camera and fog for a view of the first `shown` sheets; fog counts in world z behind the selected sheet.
  const framing = (view, layout, selected, shown) => {
    const { min, max } = layout.bounds;
    const front = layout.sheetZ(shown - 1);
    const pad = [3, 4, 0];
    const lo = min.map((v, a) => v - pad[a]);
    const hi = [max[0] + pad[0], max[1] + pad[1], front];
    const depth = front - min[2];
    const sheet_gap = layout.sheetZ(1) - layout.sheetZ(0);
    if (view === "diagram") {
      const z = layout.sheetZ(selected);
      return { ...fitBox([lo[0], lo[1], z], [hi[0], hi[1], z], new THREE.Vector3(0, 0, 1)), fog: [0, 1.6 * sheet_gap] };
    }
    if (view === "tokens") return { ...fitBox(lo, hi, new THREE.Vector3(-1, 0.05, 0)), fog: [1e4, 2e4] };
    // the stack is framed down to where the fog has taken it
    const fog = [0.3 * sheet_gap, 0.32 * depth + 1.5 * sheet_gap];
    const back_z = Math.max(min[2], layout.sheetZ(selected) - 0.8 * fog[1]);
    return { ...fitBox([lo[0], lo[1], back_z], hi, new THREE.Vector3(0.62, 0.32, 0.8)), fog };
  };

  const goTo = (view, layout, selected, shown, instant = false) => {
    const to = framing(view, layout, selected, shown);
    if (instant) {
      camera.position.copy(to.position);
      controls.target.copy(to.target);
      [shared.uFogNear.value, shared.uFogFar.value] = to.fog;
      move = null;
      return;
    }
    move = {
      start: performance.now(),
      from: { position: camera.position.clone(), target: controls.target.clone(), fog: [shared.uFogNear.value, shared.uFogFar.value] },
      to,
    };
  };

  const step = (now) => {
    if (move) {
      const t = Math.min(1, (now - move.start) / MoveMs);
      const k = ease(t);
      camera.position.lerpVectors(move.from.position, move.to.position, k);
      controls.target.lerpVectors(move.from.target, move.to.target, k);
      shared.uFogNear.value = THREE.MathUtils.lerp(move.from.fog[0], move.to.fog[0], k);
      shared.uFogFar.value = THREE.MathUtils.lerp(move.from.fog[1], move.to.fog[1], k);
      if (t === 1) move = null;
    }
    controls.update();
    renderer.render(scene, camera);
  };

  window.addEventListener("resize", resize);
  resize();
  return { renderer, scene, camera, controls, setFloor, goTo, step, moving: () => move !== null };
}
