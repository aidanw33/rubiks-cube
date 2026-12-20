/*
 * Cube math for the viewer, mirroring rubiks/cube.py exactly.
 *
 * Axes: x points to R, y points to U, z points to F (same as three.js, so the
 * 3D scene uses these coordinates directly). A state is 54 color letters in
 * URFDLB order, each face read row by row as you look at it.
 *
 * Works in the browser (global `CubeCore`) and in Node (`require`).
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.CubeCore = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  const FACES = "URFDLB";
  const SOLVED_COLORS = { U: "W", R: "R", F: "G", D: "Y", L: "O", B: "B" };
  const NORMAL = {
    U: [0, 1, 0], R: [1, 0, 0], F: [0, 0, 1],
    D: [0, -1, 0], L: [-1, 0, 0], B: [0, 0, -1],
  };
  // (right, down) screen directions for each face when looking straight at it.
  const SCREEN = {
    U: [[1, 0, 0], [0, 0, 1]],
    R: [[0, 0, -1], [0, -1, 0]],
    F: [[1, 0, 0], [0, -1, 0]],
    D: [[1, 0, 0], [0, 0, -1]],
    L: [[0, 0, 1], [0, -1, 0]],
    B: [[-1, 0, 0], [0, -1, 0]],
  };
  // Base moves: [face whose clockwise direction it follows, layers that turn].
  const BASE = {
    U: ["U", [1]], D: ["D", [1]], R: ["R", [1]], L: ["L", [1]], F: ["F", [1]], B: ["B", [1]],
    M: ["L", [0]], E: ["D", [0]], S: ["F", [0]],
    u: ["U", [1, 0]], d: ["D", [1, 0]], r: ["R", [1, 0]],
    l: ["L", [1, 0]], f: ["F", [1, 0]], b: ["B", [1, 0]],
    x: ["R", [1, 0, -1]], y: ["U", [1, 0, -1]], z: ["F", [1, 0, -1]],
  };
  const ROTATIONS = ["x", "y", "z"];
  const MOVE_RE = /^([UDLRFB]w|[UDLRFBMESudlrfbxyz])(2'|2|'|)$/;

  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const key = (p, n) => p.join(",") + "|" + n.join(",");

  // Sticker geometry: position of the cubie it sits on, and its outward normal.
  const POSITIONS = [];
  const NORMALS = [];
  for (const f of FACES) {
    const n = NORMAL[f];
    const [right, down] = SCREEN[f];
    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 3; c++) {
        POSITIONS.push([0, 1, 2].map((k) => n[k] + (c - 1) * right[k] + (r - 1) * down[k]));
        NORMALS.push(n.slice());
      }
    }
  }
  const INDEX = new Map();
  POSITIONS.forEach((p, i) => INDEX.set(key(p, NORMALS[i]), i));

  /** Integer rotation matrix (rows) for quarterTurns * 90 deg about axis. */
  function rotationMatrix(axis, quarterTurns) {
    const k = ((quarterTurns % 4) + 4) % 4;
    const cos = [1, 0, -1, 0][k];
    const sin = [0, 1, 0, -1][k];
    const [x, y, z] = axis;
    const K = [[0, -z, y], [z, 0, -x], [-y, x, 0]];
    const m = [];
    for (let i = 0; i < 3; i++) {
      m.push([]);
      for (let j = 0; j < 3; j++) {
        m[i].push((i === j ? cos : 0) + sin * K[i][j] + (1 - cos) * axis[i] * axis[j]);
      }
    }
    return m;
  }
  const matVec = (m, v) => m.map((row) => dot(row, v));

  function parseMove(token) {
    const m = MOVE_RE.exec(token);
    if (!m) throw new Error("Unknown move: " + JSON.stringify(token));
    let base = m[1];
    if (base.endsWith("w")) base = base[0].toLowerCase();
    const turns = { "": 1, "'": 3, "2": 2, "2'": 2 }[m[2]];
    return { base, turns };
  }

  function formatMove(base, turns) {
    turns = ((turns % 4) + 4) % 4;
    if (turns === 0) return "";
    return base + { 1: "", 2: "2", 3: "'" }[turns];
  }

  function parseAlg(alg) {
    if (typeof alg === "string") {
      alg = alg.replace(/[()]/g, " ").replace(/\u2019/g, "'").split(/\s+/).filter(Boolean);
    }
    return alg.map((t) => {
      const { base, turns } = parseMove(t);
      return formatMove(base, turns);
    });
  }

  function invertMove(token) {
    const { base, turns } = parseMove(token);
    return formatMove(base, -turns);
  }

  const isRotation = (token) => ROTATIONS.includes(parseMove(token).base);

  /**
   * What a move does in 3D: the axis it turns about, which layers (values of
   * position . axis) turn, and the signed number of quarter turns about the
   * axis (right-hand rule). Clockwise looking at a face is -1 about its normal.
   */
  function moveGeometry(token) {
    const { base, turns } = parseMove(token);
    const [face, layers] = BASE[base];
    const signed = turns === 3 ? 1 : -turns; // ' is +90, 2 is -180, plain is -90
    return { axis: NORMAL[face], layers, quarterTurns: signed };
  }

  const permCache = new Map();
  /** perm such that newState[i] = oldState[perm[i]]. */
  function movePermutation(token) {
    if (permCache.has(token)) return permCache.get(token);
    const { axis, layers, quarterTurns } = moveGeometry(token);
    const rot = rotationMatrix(axis, quarterTurns);
    const perm = Array.from({ length: 54 }, (_, i) => i);
    POSITIONS.forEach((p, i) => {
      if (layers.includes(dot(p, axis))) {
        perm[INDEX.get(key(matVec(rot, p), matVec(rot, NORMALS[i])))] = i;
      }
    });
    permCache.set(token, perm);
    return perm;
  }

  function solvedState(scheme) {
    scheme = scheme || SOLVED_COLORS;
    return [...FACES].map((f) => scheme[f].repeat(9)).join("");
  }

  function applyAlg(state, alg) {
    let s = state;
    for (const tok of parseAlg(alg)) {
      const perm = movePermutation(tok);
      s = perm.map((j) => s[j]).join("");
    }
    return s;
  }

  function stickerIndex(pos, normal) {
    return INDEX.get(key(pos, normal));
  }

  return {
    FACES, SOLVED_COLORS, NORMAL, POSITIONS, NORMALS, ROTATIONS,
    parseMove, formatMove, parseAlg, invertMove, isRotation,
    moveGeometry, rotationMatrix, matVec, movePermutation,
    solvedState, applyAlg, stickerIndex,
  };
});
