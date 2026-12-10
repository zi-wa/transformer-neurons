import * as THREE from "three";
import { Palette } from "./palette.js";

// Uniforms every material reads, shared by reference so one write reaches all of them.
export function sharedUniforms() {
  const color = (hex) => ({ value: new THREE.Color(hex) });
  return {
    uPaper: color(Palette.paper),
    uInk: color(Palette.ink),
    uRed: color(Palette.red),
    uBlue: color(Palette.blue),
    uRule: color(Palette.rule),
    uGraphite: color(Palette.graphite),
    uSelected: { value: 0 },
    uCut: { value: 1e6 },
    uCutZ: { value: 1e6 },
    uFront: { value: 1e6 },
    uSweepFrom: { value: 0 },
    uBand: { value: 8 },
    uDim: { value: 0.33 },
    uTrace: { value: -1 },
    uFogZ: { value: 0 },
    uFogNear: { value: 1e4 },
    uFogFar: { value: 2e4 },
  };
}

// Fog by depth behind the focused sheet (uFogZ), not by distance to the eye: a sheet seen at an angle is deeper
// on one side than the next sheet is on the other, and whole sheets should fade together.
export const SheetFog = /* glsl */ `
uniform float uFogZ;
uniform float uFogNear;
uniform float uFogFar;
float sheetFog(float z) {
  return 1.0 - smoothstep(uFogNear, uFogFar, uFogZ - z);
}
`;

export const sheetFog = (shared, z) => {
  const t = THREE.MathUtils.clamp((shared.uFogZ.value - z - shared.uFogNear.value) / (shared.uFogFar.value - shared.uFogNear.value), 0, 1);
  return 1 - t * t * (3 - 2 * t);
};
