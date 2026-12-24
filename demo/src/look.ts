import type { V3 } from "./engine";
/** The colours of the scene and of the page. over = above the expected use, under = below it: red and blue mean nothing else. */
export const LOOK = {
  bg: "#F5BE1D",
  ink: "#1C1808",
  soft: "#4A3D0A",
  card: "#FFFBEF",
  rest: "#3A3728",
  line: "#C9A94A",
  over: "#DB2412",
  under: "#1F55C7",
  wrong: "#80620A",
  sun: [-0.5, 0.72, 0.5] as V3,
  dusk: 0.3,
};
/** How far each step of the story is moved aside for the words, on a wide screen. */
export const SHIFT = [0, 0.3, 0.33, 0.26, 0.34, 0.34],
  RISE = [-0.44, -0.1, -0.02, -0.04, -0.06, 0];
