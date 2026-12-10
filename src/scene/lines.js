import * as THREE from "three";
import { Kind } from "../graph.js";
import { SheetFog } from "./uniforms.js";

// Opacity = peak * strength^gamma; dense maps are many and overlap, so they start fainter, and the key lines, which
// cross sheets in the hundreds, fainter still.
const Opacity = {
  [Kind.embed]: { peak: 0.75, gamma: 1 },
  [Kind.dense]: { peak: 0.42, gamma: 1.8 },
  [Kind.attn]: { peak: 0.85, gamma: 1 },
  [Kind.skip]: { peak: 0.6, gamma: 1 },
  [Kind.norm]: { peak: 0.45, gamma: 1 },
  [Kind.query]: { peak: 0.5, gamma: 1.8 },
  [Kind.key]: { peak: 0.35, gamma: 2.2 },
  [Kind.gate]: { peak: 0.7, gamma: 1 },
};
const Dashed = new Set([Kind.query, Kind.key]);
const Blue = new Set([Kind.attn, Kind.gate]);
export const MinOpacity = 0.04;
const Style = { ink: 0, red: 1, blue: 2, graphite: 3 };

const Vertex = /* glsl */ `
attribute float aStyle;
attribute float aAlpha;
attribute float aSheet;
attribute float aTopY;
attribute vec2 aEnds;
attribute float aDash;
uniform vec3 uInk;
uniform vec3 uRed;
uniform vec3 uBlue;
uniform vec3 uGraphite;
uniform float uSelected;
uniform float uCut;
uniform float uFront;
uniform float uSweepFrom;
uniform float uBand;
uniform float uDim;
uniform float uTrace;
varying vec3 vColor;
varying float vAlpha;
varying float vDash;
varying float vZ;
void main() {
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  bool selected = abs(aSheet - uSelected) < 0.5;
  bool swept = aSheet > uSweepFrom - 0.5;
  bool shown = aSheet <= uCut + 0.5 && (!swept || aTopY <= uFront + 0.01);
  float band = swept ? 1.0 - smoothstep(0.0, uBand, uFront - aTopY) : 0.0;
  // the fed-back curves (graphite) carry the generation itself and stay at full strength on every sheet
  bool fed_back = aStyle > 2.5;
  float alpha = aAlpha * (selected || fed_back ? 1.0 : uDim) * (1.0 + 1.5 * band);
  if (uTrace >= 0.0) {
    bool touches = abs(aEnds.x - uTrace) < 0.5 || abs(aEnds.y - uTrace) < 0.5;
    alpha = touches ? min(1.0, 0.2 + 1.6 * aAlpha) : aAlpha * 0.06;
  }
  // a dimmed line too faint to see is left out, like the faint lines left out of the geometry
  vAlpha = shown && alpha >= MIN_OPACITY ? min(alpha, 1.0) : 0.0;
  vZ = position.z;
  vColor = aStyle < 0.5 ? uInk : aStyle < 1.5 ? uRed : aStyle < 2.5 ? uBlue : uGraphite;
  vDash = aDash;
}
`;

const Fragment = /* glsl */ `
varying vec3 vColor;
varying float vAlpha;
varying float vDash;
varying float vZ;
${SheetFog}
void main() {
#ifdef DASHED
  if (fract(vDash / 0.9) > 0.55) discard;
#endif
  float alpha = vAlpha * sheetFog(vZ);
  if (alpha < 0.004) discard;
  gl_FragColor = vec4(vColor, alpha);
}
`;

function segments(shared, list, defines) {
  const n = list.length;
  const position = new Float32Array(n * 6);
  const ends = new Float32Array(n * 4);
  const style = new Float32Array(n * 2);
  const alpha = new Float32Array(n * 2);
  const sheet = new Float32Array(n * 2);
  const top = new Float32Array(n * 2);
  const dash = new Float32Array(n * 2);
  list.forEach((seg, s) => {
    position.set(seg.a, s * 6);
    position.set(seg.b, s * 6 + 3);
    ends.set([seg.from, seg.to, seg.from, seg.to], s * 4);
    style.fill(seg.style, s * 2, s * 2 + 2);
    alpha.fill(seg.alpha, s * 2, s * 2 + 2);
    sheet.fill(seg.sheet, s * 2, s * 2 + 2);
    top.fill(seg.top ?? Math.max(seg.a[1], seg.b[1]), s * 2, s * 2 + 2);
    dash[s * 2] = seg.dash ?? 0;
    dash[s * 2 + 1] = dash[s * 2] + Math.hypot(seg.b[0] - seg.a[0], seg.b[1] - seg.a[1], seg.b[2] - seg.a[2]);
  });
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(position, 3));
  geometry.setAttribute("aEnds", new THREE.BufferAttribute(ends, 2));
  geometry.setAttribute("aStyle", new THREE.BufferAttribute(style, 1));
  geometry.setAttribute("aAlpha", new THREE.BufferAttribute(alpha, 1));
  geometry.setAttribute("aSheet", new THREE.BufferAttribute(sheet, 1));
  geometry.setAttribute("aTopY", new THREE.BufferAttribute(top, 1));
  geometry.setAttribute("aDash", new THREE.BufferAttribute(dash, 1));
  const material = new THREE.ShaderMaterial({
    vertexShader: Vertex,
    fragmentShader: Fragment,
    uniforms: shared,
    defines: { ...defines, MIN_OPACITY: MinOpacity.toFixed(3) },
    transparent: true,
    depthWrite: false,
  });
  const object = new THREE.LineSegments(geometry, material);
  object.frustumCulled = false;
  object.renderOrder = 1;
  return object;
}

const opacityOf = ({ peak, gamma }, strength) => peak * strength ** gamma;

// The generated word fed back, as the classic recurrent loop around the outside of the sheet: up from the winning
// next-word neuron, out past the left edge (and the row names there) at `left`, down to below the input row while
// moving from the sheet to the next one, then in under the input row and up into the token neuron.
const FedBack = { rise: 2, corner: 1.4, margin: 15, steps: 8, opacity: 0.9 };

function fedBack(a, b, left) {
  const [xa, ya, za] = a;
  const [xb, yb, zb] = b;
  const corners = [
    [xa, ya, za], [xa, ya + FedBack.rise, za], [left, ya + FedBack.rise, za],
    [left, yb - FedBack.rise, zb], [xb, yb - FedBack.rise, zb], [xb, yb, zb],
  ].map((p) => new THREE.Vector3(...p));
  const path = new THREE.CurvePath();
  let from = corners[0];
  for (let k = 1; k < corners.length - 1; k++) {
    const corner = corners[k];
    const r = Math.min(FedBack.corner, corner.distanceTo(from) / 2, corner.distanceTo(corners[k + 1]) / 2);
    const enter = corner.clone().lerp(from, r / corner.distanceTo(from));
    const leave = corner.clone().lerp(corners[k + 1], r / corner.distanceTo(corners[k + 1]));
    path.add(new THREE.LineCurve3(from, enter));
    path.add(new THREE.QuadraticBezierCurve3(enter, corner, leave));
    from = leave;
  }
  path.add(new THREE.LineCurve3(from, corners.at(-1)));
  return path.getPoints(FedBack.steps).map((p) => p.toArray());
}

// Every line of the graph bright enough to see (the two factor lines of each q.k term dashed) and the fed-back
// curve of every generated token, from `prompt_length` on.
export function createLines(graph, fwd, positions, shared, prompt_length) {
  const { lines, neurons } = graph;
  const at = (n) => [positions[n * 3], positions[n * 3 + 1], positions[n * 3 + 2]];
  const solid = [];
  const dashed = [];
  const drawn_by_sheet = new Array(graph.n_tok).fill(0);
  for (let n = 0; n < lines.count; n++) {
    const kind = lines.kind[n];
    const alpha = opacityOf(Opacity[kind], lines.strength[n]);
    if (alpha < MinOpacity) continue;
    const from = lines.from[n];
    const to = lines.to[n];
    drawn_by_sheet[neurons.sheet[to]] += 1;
    (Dashed.has(kind) ? dashed : solid).push({
      a: at(from), b: at(to), from, to, alpha,
      sheet: neurons.sheet[to],
      style: Blue.has(kind) ? Style.blue : lines.value[n] < 0 ? Style.red : Style.ink,
    });
  }
  const tok = graph.rows.find((row) => row.key === "tok");
  const logits = graph.rows.find((row) => row.key === "logits");
  let left = Infinity;
  for (let n = 0; n < graph.perSheet; n++) left = Math.min(left, positions[n * 3]);
  left -= FedBack.margin;
  for (let p = prompt_length; p < graph.n_tok; p++) {
    const word = fwd.ids[p];
    const from = graph.id(p - 1, logits.index, word);
    const to = graph.id(p, tok.index, word);
    const points = fedBack(at(from), at(to), left);
    const top = at(to)[1];
    for (let k = 1; k < points.length; k++) {
      solid.push({ a: points[k - 1], b: points[k], from, to, alpha: FedBack.opacity, sheet: p, style: Style.graphite, top });
    }
  }
  const group = new THREE.Group();
  group.add(segments(shared, solid, {}), segments(shared, dashed, { DASHED: "" }));
  const dispose = () => group.children.forEach((child) => {
    child.geometry.dispose();
    child.material.dispose();
  });
  return { group, drawnBySheet: drawn_by_sheet, dispose };
}
