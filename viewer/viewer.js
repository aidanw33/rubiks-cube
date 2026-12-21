/*
 * Solve replay viewer: shows a solve file (see rubiks/solvefile.py) as an
 * animated 3D cube, one move at a time.
 *
 * The scene uses the simulator's axes directly (x to R, y to U, z to F), so a
 * move turns the cubies whose position . axis is in the move's layers, and
 * the facelet state can be read back from the cubies at any time.
 */
(function () {
  "use strict";
  const C = window.CubeCore;
  const $ = (id) => document.getElementById(id);

  const COLOR_HEX = {
    W: "#f4f4f2", Y: "#ffd500", G: "#009b48", B: "#0046ad", R: "#c41e3a", O: "#ff5800",
  };
  const UNKNOWN_HEX = "#555a63";
  const BASE_TURN_MS = 320;
  const UNSURE_BELOW = 0.5;

  // ---------------------------------------------------------------- scene

  const canvas = $("cube");
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true });
  renderer.setPixelRatio(window.devicePixelRatio || 1);
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x15171c);
  const camera = new THREE.PerspectiveCamera(32, 1, 0.1, 100);
  scene.add(new THREE.AmbientLight(0xffffff, 0.65));
  const key = new THREE.DirectionalLight(0xffffff, 0.55);
  key.position.set(4, 8, 6);
  scene.add(key);
  const fill = new THREE.DirectionalLight(0xffffff, 0.25);
  fill.position.set(-6, -3, -4);
  scene.add(fill);

  const cubeRoot = new THREE.Group();
  scene.add(cubeRoot);
  const pivot = new THREE.Group();
  cubeRoot.add(pivot);

  function roundedSquare(size, radius) {
    const s = size / 2;
    const shape = new THREE.Shape();
    shape.moveTo(-s + radius, -s);
    shape.lineTo(s - radius, -s);
    shape.quadraticCurveTo(s, -s, s, -s + radius);
    shape.lineTo(s, s - radius);
    shape.quadraticCurveTo(s, s, s - radius, s);
    shape.lineTo(-s + radius, s);
    shape.quadraticCurveTo(-s, s, -s, s - radius);
    shape.lineTo(-s, -s + radius);
    shape.quadraticCurveTo(-s, -s, -s + radius, -s);
    return new THREE.ShapeGeometry(shape, 4);
  }

  const bodyGeom = new THREE.BoxGeometry(0.97, 0.97, 0.97);
  const bodyMat = new THREE.MeshLambertMaterial({ color: 0x111214 });
  const stickerGeom = roundedSquare(0.84, 0.1);
  const materials = {};
  function stickerMaterial(letter) {
    const hex = COLOR_HEX[letter] || UNKNOWN_HEX;
    if (!materials[hex]) materials[hex] = new THREE.MeshLambertMaterial({ color: hex, side: THREE.DoubleSide });
    return materials[hex];
  }

  // 26 cubies. Each keeps an integer position and rotation (rows of a 3x3
  // matrix) so turns never drift, and its stickers keep their home normal.
  const cubies = [];
  const zAxis = new THREE.Vector3(0, 0, 1);
  for (let x = -1; x <= 1; x++) {
    for (let y = -1; y <= 1; y++) {
      for (let z = -1; z <= 1; z++) {
        if (!x && !y && !z) continue;
        const home = [x, y, z];
        const obj = new THREE.Group();
        obj.add(new THREE.Mesh(bodyGeom, bodyMat));
        const stickers = [];
        for (let k = 0; k < 3; k++) {
          if (!home[k]) continue;
          const n = [0, 0, 0];
          n[k] = home[k];
          const mesh = new THREE.Mesh(stickerGeom, stickerMaterial("?"));
          const nv = new THREE.Vector3(...n);
          mesh.position.copy(nv.clone().multiplyScalar(0.487));
          mesh.quaternion.setFromUnitVectors(zAxis, nv);
          obj.add(mesh);
          stickers.push({ normal: n, mesh, letter: "?" });
        }
        cubeRoot.add(obj);
        cubies.push({ home, pos: home.slice(), rot: identity(), obj, stickers });
      }
    }
  }

  function identity() {
    return [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  }
  function matMul(a, b) {
    return a.map((row) => [0, 1, 2].map((j) => row[0] * b[0][j] + row[1] * b[1][j] + row[2] * b[2][j]));
  }
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const tmpMat = new THREE.Matrix4();

  function syncObject(c) {
    const r = c.rot;
    tmpMat.set(
      r[0][0], r[0][1], r[0][2], 0,
      r[1][0], r[1][1], r[1][2], 0,
      r[2][0], r[2][1], r[2][2], 0,
      0, 0, 0, 1
    );
    c.obj.quaternion.setFromRotationMatrix(tmpMat);
    c.obj.position.set(c.pos[0], c.pos[1], c.pos[2]);
  }

  /** Put every cubie home and paint it from a 54-letter state. */
  function paint(state) {
    for (const c of cubies) {
      c.pos = c.home.slice();
      c.rot = identity();
      for (const s of c.stickers) {
        s.letter = state[C.stickerIndex(c.home, s.normal)];
        s.mesh.material = stickerMaterial(s.letter);
      }
      syncObject(c);
    }
  }

  function movingCubies(geom) {
    return cubies.filter((c) => geom.layers.includes(dot(c.pos, geom.axis)));
  }

  function applyLogical(token) {
    const geom = C.moveGeometry(token);
    const m = C.rotationMatrix(geom.axis, geom.quarterTurns);
    for (const c of movingCubies(geom)) {
      c.pos = C.matVec(m, c.pos);
      c.rot = matMul(m, c.rot);
      syncObject(c);
    }
  }

  /** Read the facelet state back from the 3D cubies (used by tests). */
  function stateFrom3D() {
    const out = new Array(54).fill("?");
    for (const c of cubies) {
      for (const s of c.stickers) out[C.stickerIndex(c.pos, C.matVec(c.rot, s.normal))] = s.letter;
    }
    return out.join("");
  }

  // ---------------------------------------------------------------- camera

  const view = { az: 0.62, el: 0.5, dist: 10.5 };
  const DEFAULT_VIEW = { ...view };
  let filmed = false;
  function placeCamera() {
    const { az, el, dist } = view;
    camera.position.set(dist * Math.cos(el) * Math.sin(az), dist * Math.sin(el), dist * Math.cos(el) * Math.cos(az));
    camera.lookAt(0, 0, 0);
    // Keep "up" sensible when looking from far above or below.
    camera.up.set(0, 1, 0);
    needsRender = true;
  }
  let drag = null;
  canvas.addEventListener("pointerdown", (e) => {
    drag = { x: e.clientX, y: e.clientY };
    canvas.setPointerCapture(e.pointerId);
    canvas.classList.add("dragging");
  });
  canvas.addEventListener("pointermove", (e) => {
    if (!drag) return;
    view.az -= (e.clientX - drag.x) * 0.008;
    view.el = Math.max(-1.45, Math.min(1.45, view.el + (e.clientY - drag.y) * 0.008));
    drag = { x: e.clientX, y: e.clientY };
    placeCamera();
  });
  const endDrag = () => {
    drag = null;
    canvas.classList.remove("dragging");
  };
  canvas.addEventListener("pointerup", endDrag);
  canvas.addEventListener("pointercancel", endDrag);
  canvas.addEventListener("dblclick", () => {
    Object.assign(view, DEFAULT_VIEW);
    if (filmed) view.az += Math.PI;
    placeCamera();
  });
  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    view.dist = Math.max(6, Math.min(18, view.dist * Math.exp(e.deltaY * 0.001)));
    placeCamera();
  }, { passive: false });

  // The solve file is in the solver's hands: F faces the solver. A camera
  // facing the solver sees the cube from the other side.
  $("view-btn").addEventListener("click", () => {
    filmed = !filmed;
    view.az += Math.PI;
    $("view-btn").textContent = filmed ? "View: as filmed" : "View: as the solver";
    placeCamera();
  });

  function resize() {
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    needsRender = true;
  }
  new ResizeObserver(resize).observe(canvas);

  // ---------------------------------------------------------------- playback

  const solve = {
    name: "", moves: [], tokens: [], phases: [], states: [], startState: "", source: {}, notes: "",
  };
  let index = 0; // number of moves applied
  let anim = null;
  let playing = false;
  let nextAt = 0;
  let needsRender = true;

  const speed = () => parseFloat($("speed").value);
  const recordedTiming = () => $("real-time").checked && solve.hasTimes;

  function turnDuration(token, i) {
    let ms = (BASE_TURN_MS * (C.parseMove(token).turns === 2 ? 1.4 : 1)) / speed();
    if (playing && recordedTiming()) {
      const own = solve.moves[i].duration;
      if (typeof own === "number") ms = (own * 1000) / speed();
      const gap = recordedGap(i);
      if (gap !== null) ms = Math.min(ms, Math.max(60, gap * 0.85));
    }
    return ms;
  }

  /** ms between move i and move i+1 in the recording, at the current speed. */
  function recordedGap(i) {
    const a = solve.moves[i] && solve.moves[i].t;
    const b = solve.moves[i + 1] && solve.moves[i + 1].t;
    if (typeof a !== "number" || typeof b !== "number") return null;
    return (Math.max(0, b - a) * 1000) / speed();
  }

  function startTurn(token, durMs) {
    const geom = C.moveGeometry(token);
    const moving = movingCubies(geom);
    pivot.quaternion.identity();
    for (const c of moving) pivot.attach(c.obj);
    anim = {
      token, moving,
      axis: new THREE.Vector3(...geom.axis),
      angle: (geom.quarterTurns * Math.PI) / 2,
      start: performance.now(),
      dur: durMs,
    };
  }

  function finishTurn() {
    if (!anim) return;
    for (const c of anim.moving) cubeRoot.attach(c.obj);
    pivot.quaternion.identity();
    applyLogical(anim.token);
    anim = null;
    needsRender = true;
  }

  function stepForward() {
    finishTurn();
    if (index >= solve.tokens.length) return false;
    const i = index;
    index++;
    startTurn(solve.tokens[i], turnDuration(solve.tokens[i], i));
    updateUI();
    return true;
  }

  function stepBack() {
    finishTurn();
    if (index <= 0) return;
    index--;
    startTurn(C.invertMove(solve.tokens[index]), BASE_TURN_MS / speed());
    updateUI();
  }

  function seek(k) {
    finishTurn();
    k = Math.max(0, Math.min(solve.tokens.length, k));
    paint(solve.startState);
    for (let i = 0; i < k; i++) applyLogical(solve.tokens[i]);
    index = k;
    needsRender = true;
    updateUI();
  }

  function setPlaying(on) {
    playing = on && solve.tokens.length > 0;
    if (playing && index >= solve.tokens.length) seek(0);
    nextAt = performance.now();
    $("play-btn").innerHTML = playing ? "&#x23F8;" : "&#x25B6;";
  }

  function tick(now) {
    if (anim) {
      const p = Math.min(1, (now - anim.start) / anim.dur);
      const eased = p < 0.5 ? 2 * p * p : 1 - Math.pow(-2 * p + 2, 2) / 2;
      pivot.quaternion.setFromAxisAngle(anim.axis, anim.angle * eased);
      needsRender = true;
      if (p >= 1) {
        const startedAt = anim.start;
        finishTurn();
        if (playing) {
          const gap = recordedTiming() ? recordedGap(index - 1) : null;
          nextAt = gap === null ? now + 90 / speed() : startedAt + gap;
        }
      }
    }
    if (playing && !anim && now >= nextAt) {
      if (!stepForward()) setPlaying(false);
    }
    if (needsRender) {
      renderer.render(scene, camera);
      needsRender = false;
    }
    requestAnimationFrame(tick);
  }

  // ---------------------------------------------------------------- loading

  function loadSolve(data, name) {
    const warnings = [];
    if (!data || data.format !== "rubiks-solve") throw new Error("This is not a rubiks-solve file.");
    if ((data.version || 1) > 1) warnings.push(`File is version ${data.version}; this viewer knows version 1.`);
    const moves = (data.moves || []).map((m) => (typeof m === "string" ? { move: m } : m));
    const tokens = [];
    moves.forEach((m, i) => {
      try {
        tokens.push(C.parseAlg([m.move])[0]);
      } catch (e) {
        throw new Error(`Move ${i + 1}: ${e.message}`);
      }
    });
    const ok = (s) => typeof s === "string" && s.replace(/\s/g, "").length === 54;
    let start = ok(data.start_state) ? data.start_state.replace(/\s/g, "") : null;
    const end = ok(data.end_state) ? data.end_state.replace(/\s/g, "") : null;
    if (!start && end) {
      start = C.applyAlg(end, tokens.slice().reverse().map(C.invertMove));
    } else if (!start) {
      start = C.solvedState();
      warnings.push("The file has no start or end state, so the replay starts from a solved cube.");
    }
    const states = [start];
    for (const t of tokens) states.push(C.applyAlg(states[states.length - 1], [t]));
    if (end && states[states.length - 1] !== end) {
      warnings.push("Replaying the moves from the start state does not give the file's end state.");
    }

    finishTurn();
    setPlaying(false);
    Object.assign(solve, {
      name, moves, tokens, states, startState: start,
      phases: data.phases || [], source: data.source || {}, notes: data.notes || "",
      hasTimes: moves.length > 1 && moves.every((m) => typeof m.t === "number"),
    });
    $("real-time").disabled = !solve.hasTimes;
    $("real-time").checked = solve.hasTimes;
    $("file-name").textContent = name;
    $("file-name").classList.remove("muted");
    const w = $("warnings");
    w.hidden = !warnings.length;
    w.textContent = warnings.join(" ");
    buildMoveList();
    buildFacts();
    $("scrubber").max = String(tokens.length);
    seek(0);
  }

  function showError(msg) {
    const w = $("warnings");
    w.hidden = false;
    w.textContent = msg;
  }

  function loadText(text, name) {
    try {
      loadSolve(JSON.parse(text), name);
    } catch (e) {
      showError(`Could not load ${name}: ${e.message}`);
    }
  }

  function loadFile(file) {
    file.text().then((t) => loadText(t, file.name));
  }

  $("file-input").addEventListener("change", (e) => {
    if (e.target.files[0]) loadFile(e.target.files[0]);
    e.target.value = "";
  });
  $("sample-btn").addEventListener("click", () => {
    if (window.SAMPLE_SOLVE) loadSolve(window.SAMPLE_SOLVE, "Example solve");
  });

  let dragDepth = 0;
  window.addEventListener("dragenter", (e) => {
    e.preventDefault();
    dragDepth++;
    $("drop-overlay").hidden = false;
  });
  window.addEventListener("dragleave", () => {
    dragDepth = Math.max(0, dragDepth - 1);
    if (!dragDepth) $("drop-overlay").hidden = true;
  });
  window.addEventListener("dragover", (e) => e.preventDefault());
  window.addEventListener("drop", (e) => {
    e.preventDefault();
    dragDepth = 0;
    $("drop-overlay").hidden = true;
    const f = e.dataTransfer.files[0];
    if (f) loadFile(f);
  });

  // ---------------------------------------------------------------- side panel

  function phaseOf(i) {
    return solve.phases.find((p) => i >= p.start_move && i <= p.end_move);
  }

  function buildMoveList() {
    const box = $("moves");
    box.textContent = "";
    // Group consecutive moves by phase; moves outside any phase get no header.
    let group = null;
    solve.tokens.forEach((tok, i) => {
      const ph = phaseOf(i) || null;
      if (!group || group.phase !== ph) {
        const el = document.createElement("div");
        el.className = "phase";
        if (ph) {
          const h = document.createElement("div");
          h.className = "phase-name";
          h.textContent = ph.name;
          el.appendChild(h);
        }
        const list = document.createElement("div");
        list.className = "phase-moves";
        el.appendChild(list);
        box.appendChild(el);
        group = { phase: ph, list };
      }
      const chip = document.createElement("span");
      chip.className = "move";
      chip.textContent = tok;
      if (C.isRotation(tok)) chip.classList.add("rotation");
      const conf = solve.moves[i].confidence;
      if (typeof conf === "number" && conf < UNSURE_BELOW) chip.classList.add("unsure");
      chip.title = moveDetail(i) || tok;
      chip.addEventListener("click", () => {
        setPlaying(false);
        seek(i + 1);
      });
      group.list.appendChild(chip);
    });
    $("move-count").textContent = `${solve.tokens.filter((t) => !C.isRotation(t)).length} turns`;
  }

  function moveDetail(i) {
    const m = solve.moves[i];
    const parts = [];
    if (typeof m.t === "number") parts.push(`${m.t.toFixed(2)}s`);
    if (typeof m.frame === "number") parts.push(`frame ${m.frame}`);
    if (typeof m.confidence === "number") parts.push(`confidence ${Math.round(m.confidence * 100)}%`);
    if (m.source) parts.push(m.source);
    if (C.isRotation(solve.tokens[i])) parts.push("whole-cube rotation");
    return parts.join(" · ");
  }

  function buildFacts() {
    const dl = $("facts");
    dl.textContent = "";
    const add = (k, v) => {
      if (v === undefined || v === null || v === "") return;
      const dt = document.createElement("dt");
      dt.textContent = k;
      const dd = document.createElement("dd");
      dd.textContent = String(v);
      dl.append(dt, dd);
    };
    const tokens = solve.tokens;
    add("Turns", tokens.filter((t) => !C.isRotation(t)).length);
    add("Rotations", tokens.filter((t) => C.isRotation(t)).length);
    if (solve.hasTimes) add("Duration", `${(solve.moves[solve.moves.length - 1].t - solve.moves[0].t).toFixed(2)}s`);
    add("Video", solve.source.video);
    add("Notes", solve.notes);
  }

  // Net: 12 x 9 grid, U above F, then L F R B, then D.
  const NET_ORIGIN = { U: [0, 3], L: [3, 0], F: [3, 3], R: [3, 6], B: [3, 9], D: [6, 3] };
  const netCells = [];
  (function buildNet() {
    const net = $("net");
    const grid = Array.from({ length: 9 }, () => new Array(12).fill(null));
    for (const f of C.FACES) {
      const [r0, c0] = NET_ORIGIN[f];
      for (let k = 0; k < 9; k++) grid[r0 + Math.floor(k / 3)][c0 + (k % 3)] = { f, k };
    }
    for (const row of grid) {
      for (const cell of row) {
        const el = document.createElement("div");
        el.className = "cell";
        if (cell) {
          el.classList.add("sticker");
          if (cell.k === 4) {
            el.classList.add("label");
            el.textContent = cell.f;
          }
          netCells[C.FACES.indexOf(cell.f) * 9 + cell.k] = el;
        }
        net.appendChild(el);
      }
    }
  })();

  function updateUI() {
    const n = solve.tokens.length;
    $("scrubber").value = String(index);
    $("position").textContent = `${index} / ${n}`;
    const state = solve.states[index] || "";
    netCells.forEach((el, i) => (el.style.background = COLOR_HEX[state[i]] || UNKNOWN_HEX));

    document.querySelectorAll("#moves .move").forEach((el, i) => {
      el.classList.toggle("done", i < index - 1);
      el.classList.toggle("current", i === index - 1);
    });
    const cur = document.querySelector("#moves .move.current");
    if (cur) cur.scrollIntoView({ block: "nearest" });

    if (index === 0) {
      $("now-move").innerHTML = "&nbsp;";
      $("now-detail").textContent = n ? "Start position" : "";
    } else {
      $("now-move").textContent = solve.tokens[index - 1];
      const ph = phaseOf(index - 1);
      $("now-detail").textContent = [`Move ${index} of ${n}`, ph && ph.name, moveDetail(index - 1)]
        .filter(Boolean).join(" · ");
    }
    $("first-btn").disabled = $("prev-btn").disabled = index === 0;
    $("last-btn").disabled = $("next-btn").disabled = index >= n;
    $("play-btn").disabled = !n;
  }

  // ---------------------------------------------------------------- controls

  $("play-btn").addEventListener("click", () => setPlaying(!playing));
  $("next-btn").addEventListener("click", () => {
    setPlaying(false);
    stepForward();
  });
  $("prev-btn").addEventListener("click", () => {
    setPlaying(false);
    stepBack();
  });
  $("first-btn").addEventListener("click", () => {
    setPlaying(false);
    seek(0);
  });
  $("last-btn").addEventListener("click", () => {
    setPlaying(false);
    seek(solve.tokens.length);
  });
  $("scrubber").addEventListener("input", (e) => {
    setPlaying(false);
    seek(parseInt(e.target.value, 10));
  });
  window.addEventListener("keydown", (e) => {
    if (e.target.tagName === "INPUT" && e.target.type !== "range" && e.target.type !== "checkbox") return;
    if (e.target.tagName === "SELECT") return;
    const keys = {
      " ": () => setPlaying(!playing),
      ArrowRight: () => { setPlaying(false); stepForward(); },
      ArrowLeft: () => { setPlaying(false); stepBack(); },
      Home: () => { setPlaying(false); seek(0); },
      End: () => { setPlaying(false); seek(solve.tokens.length); },
    };
    if (keys[e.key]) {
      e.preventDefault();
      keys[e.key]();
    }
  });

  // ---------------------------------------------------------------- start

  // Test and scripting hooks.
  window.viewer = {
    loadSolve, seek, stepForward, stepBack, setPlaying, stateFrom3D, finishTurn,
    get index() { return index; },
    get states() { return solve.states; },
    get animating() { return !!anim; },
    render: () => renderer.render(scene, camera),
  };

  placeCamera();
  resize();
  paint(C.solvedState());
  updateUI();
  if (window.EMBEDDED_SOLVE) {
    loadSolve(window.EMBEDDED_SOLVE, window.EMBEDDED_SOLVE_NAME || "Solve");
  } else {
    const src = new URLSearchParams(location.search).get("src");
    if (src) {
      fetch(src)
        .then((r) => (r.ok ? r.text() : Promise.reject(new Error(r.statusText))))
        .then((t) => loadText(t, src.split("/").pop()))
        .catch((e) => showError(`Could not load ${src}: ${e.message}`));
    } else if (window.SAMPLE_SOLVE) {
      loadSolve(window.SAMPLE_SOLVE, "Example solve");
    }
  }
  requestAnimationFrame(tick);
})();
