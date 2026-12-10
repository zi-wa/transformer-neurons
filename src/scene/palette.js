import * as THREE from "three";

// The hex values reach the screen as written: no sRGB-to-linear round trip on the way.
THREE.ColorManagement.enabled = false;

export const Palette = {
  paper: "#f2eee3",
  ink: "#1c2230",
  red: "#b8402a",
  blue: "#2f5d9e",
  graphite: "#8a8676",
  rule: "#d9d3c3",
};
