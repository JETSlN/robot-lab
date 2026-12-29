import { ROBOTS } from "../robots/index.js";
import { PARTS, ofKind } from "../parts/parts.js";
import { Net } from "../core/net.js";
import { Episode } from "../core/sim.js";
import { Trainer } from "../core/train.js";
import { exam } from "../core/exam.js";
import { toC, toPython } from "../core/export.js";
import { random } from "../core/random.js";
import { Scene } from "./scene.js";
import { WORDS } from "./words.js";

const $ = (id) => document.getElementById(id);
const store = { get(k) { try { return JSON.parse(localStorage.getItem("robotlab:" + k)); } catch { return null; } }, set(k, v) { try { localStorage.setItem("robotlab:" + k, JSON.stringify(v)); } catch { /* private window */ } } };
const PRESETS = ["balancer", "balancer-dc", "drone", "levitator", "arm"], GOAL = 150;
const LAYERS = ["", "4", "8", "16", "8,8"];

let lang = store.get("lang") ?? (navigator.language?.startsWith("ro") ? "ro" : "en");
let robot, picks, hidden, net, history, age, trainer = null, training = false, trainedFor = "";
let life, seed = 1, playing = !matchMedia("(prefers-reduced-motion: reduce)").matches, slow = false, fallen = 0, notice = "", picked = null, off = new Set(), samples = null, ask = 0, file = 0, presets = [];
const scene = new Scene($("scene"));
const say = (key, ...values) => values.reduce((text, v, i) => text.replace(`{${i}}`, v), WORDS[lang][key]);
const el = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e; };
const theta = () => history[age].theta;
const signature = () => JSON.stringify([picks, hidden]);

function setBrain(entries, at = entries.length - 1) { history = entries; age = at; trainedFor = signature(); samples = null; }
function makeNet() { net = new Net([robot.sensors.length, ...hidden, robot.outputs.length]); off.clear(); picked = null; }
function newLife() { life = new Episode(robot, picks, 700_000_000 + seed++, { varied: true }); fallen = 0; if (notice) { notice = ""; tell(); } }

function open(id) {
  stopTraining(); trainer = null;
  robot = ROBOTS.find((r) => r.id === id) ?? ROBOTS[0];
  const saved = store.get("brain:" + robot.id), usable = saved && saved.history?.length && Object.keys(robot.slots).every((s) => PARTS[saved.picks?.[s]]) && fits(saved);
  load(usable ? saved : presets.find((p) => p.robot === robot.id) ?? untrained());
  $("size").max = robot.push.max; $("size").min = robot.push.step; $("size").step = robot.push.step; $("size").value = robot.push.start;
  paint();
}
const weights = (layers) => new Net([robot.sensors.length, ...layers, robot.outputs.length]);
// A brain saved before the robot's sensors or outputs changed would only give NaN.
function fits(brain) { return Array.isArray(brain.hidden) && brain.history.every((h) => h.theta?.length === weights(brain.hidden).length); }
function untrained() {
  const first = Object.fromEntries(Object.entries(robot.slots).map(([slot, s]) => [slot, s.default]));
  return { picks: first, hidden: [8], history: [{ generation: 0, theta: weights([8]).start(random(1)), score: 0 }] };
}
function load(brain) { picks = { ...brain.picks }; hidden = [...brain.hidden]; makeNet(); setBrain(brain.history); newLife(); }

// ---------- training
function stopTraining() {
  if (!training) return;
  training = false;
  setBrain(trainer.history, trainer.best.generation);
  if (!trainer.best.generation) return;             // nothing learnt yet: keep the brain saved before
  const keep = trainer.history.filter((h) => h.generation <= trainer.best.generation), step = Math.max(1, Math.floor(keep.length / 14));
  store.set("brain:" + robot.id, { robot: robot.id, picks, hidden, history: keep.filter((h, i) => i % step === 0 || h === trainer.best).map((h) => ({ ...h, theta: Array.from(h.theta) })) });
}
function startTraining(fresh) {
  if (fresh || !trainer) { makeNet(); trainer = new Trainer(robot, picks, new Net(net.sizes), { seed: Math.floor(Math.random() * 1e9) }); trainer.goal = GOAL; } else trainer.goal = trainer.generation + GOAL;
  training = true; setBrain(trainer.history); newLife(); paint();
}

// ---------- what neurons do
function record() {
  const own = new Net(net.sizes), rows = [];
  for (let k = 0; k < 6; k++) { const e = new Episode(robot, picks, 800_000_000 + k, { push: robot.push.start }); for (let i = 0; i < 300 && e.step(own, theta()); i++) if (i % 3 === 0) rows.push(Float64Array.from(own.out)); }
  return Array.from(own.out, (_, k) => { const mean = rows.reduce((a, r) => a + r[k], 0) / rows.length; return Math.sqrt(rows.reduce((a, r) => a + (r[k] - mean) ** 2, 0) / rows.length); });
}
const nameOf = (l, i) => (l === 0 ? robot.sensors[i].label[lang] : `${i + 1}`);
function tell() {
  $("cut").hidden = picked === null;
  if (picked === null) { $("told").textContent = notice || (training ? say("training", trainer.directions * 2 * trainer.robots) : say("hint")); return; }
  $("cut").textContent = say(off.has(picked) ? "mend" : "cut");
  const l = net.at.findLastIndex((a) => a <= picked && a < net.out.length), layer = Math.min(l, net.sizes.length - 1), i = picked - net.at[layer];
  if (layer === 0) { const s = robot.sensors[i]; $("told").textContent = say("sensor", s.label[lang], ((life.seen?.[i] ?? 0) / s.scale).toFixed(2), s.unit); return; }
  samples ??= record();
  const pull = Array.from({ length: net.sizes[layer - 1] }, (_, a) => ({ a, size: Math.abs(net.weight(theta(), layer - 1, a, i)) * samples[net.at[layer - 1] + a] })).sort((p, q) => q.size - p.size);
  const total = pull.reduce((s, p) => s + p.size, 0) || 1;
  const hears = pull.slice(0, 2).map((p) => `${nameOf(layer - 1, p.a)} (${Math.round((100 * p.size) / total)}%)`).join(", ");
  if (layer === net.sizes.length - 1) { $("told").textContent = say("output", robot.outputs[i].label[lang], hears); return; }
  if (layer < net.sizes.length - 2) { const next = Array.from({ length: net.sizes[layer + 1] }, (_, b) => [b, net.weight(theta(), layer, i, b)]).sort((p, q) => Math.abs(q[1]) - Math.abs(p[1]))[0]; $("told").textContent = say("neuron", i + 1, hears, next[0] + 1, say(next[1] > 0 ? "plus" : "minus")); return; }
  const drives = robot.outputs.map((o, b) => [o, net.weight(theta(), layer, i, b)]).sort((p, q) => Math.abs(q[1]) - Math.abs(p[1]))[0];
  $("told").textContent = Math.abs(drives[1]) * samples[picked] < 0.02 ? say("quiet", i + 1) : say("neuron", i + 1, hears, drives[0].label[lang], say(drives[1] > 0 ? "plus" : "minus"));
}
function toggle(k) { off.has(k) ? off.delete(k) : off.add(k); if (robot.failed(life.body, life.state)) newLife(); tell(); bars(); test(); }

// ---------- exams, run between frames
let relied = {}, scores = {};
const rest = () => new Promise((r) => setTimeout(r, 0));
async function test() {
  const mine = ++ask, own = new Net(net.sizes), t = theta(), cut = [...off], cancelled = () => mine !== ask;
  const options = { pause: rest, cancelled };
  scores = {}; relied = {}; bars();                  // the old results belong to another brain
  await new Promise((r) => setTimeout(r, 250));
  if (cancelled() || training) return;
  for (let k = 1; k <= 6; k++) { const push = (robot.push.max * k) / 6, r = await exam(robot, picks, own, t, push, { ...options, off: cut }); if (r === null) return; scores[k] = r; bars(); }
  for (let s = -1; s < robot.sensors.length; s++) { const r = await exam(robot, picks, own, t, robot.push.start, { ...options, off: s < 0 ? cut : [...cut, s] }); if (r === null) return; relied[s] = r; bars(); }
}
function bar(name, share, button) {
  const text = share === undefined ? "…" : `${Math.round(share * 100)}%`, fill = el("b"); fill.style.width = `${(share ?? 0) * 100}%`;
  return el("div", { className: "bar" }, button ?? el("div", { textContent: name }), el("span", { textContent: text }), el("i", {}, fill));
}
function bars() {
  const focus = document.activeElement?.dataset?.sensor;
  $("exam").replaceChildren(...[1, 2, 3, 4, 5, 6].map((k) => bar(`${+((robot.push.max * k) / 6).toFixed(1)} ${robot.push.unit}`, scores[k])));
  $("rely").replaceChildren(bar(say("all"), relied[-1]), ...robot.sensors.map((s, i) => {
    const b = el("button", { textContent: s.label[lang], onclick: () => toggle(i) }); b.dataset.sensor = i; b.setAttribute("aria-pressed", off.has(i));
    const row = bar("", relied[i], b); row.classList.toggle("cut", off.has(i)); return row;
  }));
  if (focus !== undefined) document.querySelector(`[data-sensor="${focus}"]`)?.focus();
}

// ---------- the decision map
const mapNet = () => new Net(net.sizes);
let mapImage = null, mapFor = "";
function drawMap() {
  const canvas = $("map"), w = canvas.clientWidth, h = canvas.clientHeight, d = devicePixelRatio || 1, c = canvas.getContext("2d"), a = +$("ax").value, b = +$("ay").value, N = 45;
  if (!w) return;
  const output = +$("output").value;
  const key = [robot.id, age, history.length, a, b, output, [...off], theta()[0]].join();
  if (key !== mapFor) {
    mapFor = key; const n = mapNet(); for (const k of off) n.off[k] = 1;
    mapImage = new OffscreenCanvas(N, N); const m = mapImage.getContext("2d"), image = m.createImageData(N, N), input = new Float64Array(net.sizes[0]);
    for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
      input.fill(0); input[b] = 1 - (2 * y) / (N - 1); input[a] = (2 * x) / (N - 1) - 1;
      const v = n.run(theta(), input)[output], k = Math.abs(v), to = v > 0 ? [201, 36, 27] : [23, 70, 199];
      image.data.set([...to.map((t) => 255 + (t - 255) * k), 255], (y * N + x) * 4);
    }
    m.putImageData(image, 0, 0);
  }
  if (canvas.width !== Math.round(w * d)) { canvas.width = Math.round(w * d); canvas.height = Math.round(h * d); }
  c.setTransform(d, 0, 0, d, 0, 0); c.drawImage(mapImage, 0, 0, w, h);
  c.strokeStyle = "#1a181455"; c.lineWidth = 1; c.beginPath(); c.moveTo(w / 2, 0); c.lineTo(w / 2, h); c.moveTo(0, h / 2); c.lineTo(w, h / 2); c.stroke();
  if (life.seen) { const x = (Math.max(-1, Math.min(1, life.seen[a])) + 1) / 2 * w, y = (1 - Math.max(-1, Math.min(1, life.seen[b]))) / 2 * h; c.fillStyle = "#ffcb2e"; c.strokeStyle = "#1a1814"; c.lineWidth = 3; c.beginPath(); c.arc(x, y, 8, 0, 7); c.fill(); c.stroke(); }
}

// ---------- files to take away
function files() {
  return [["policy.h", () => toC(robot, net, theta())], ["brain.py", () => toPython(robot, net, theta())]];
}
function showFiles() {
  const list = files(); file = Math.min(file, list.length - 1);
  $("files").replaceChildren(...list.map(([name], i) => { const b = el("button", { textContent: name, onclick: () => { file = i; showFiles(); } }); b.setAttribute("aria-pressed", i === file); return b; }));
  $("code").textContent = list[file][1]();
  $("p-out").textContent = say("outText");
}

// ---------- words and controls
function paint() {
  document.documentElement.lang = lang;
  $("lang").textContent = say("other"); $("about").textContent = robot.about[lang]; $("scene").setAttribute("aria-label", say("scene"));
  $("robots").replaceChildren(...ROBOTS.map((r) => { const b = el("button", { textContent: r.name[lang], onclick: () => { store.set("robot", r.id); open(r.id); } }); b.setAttribute("aria-pressed", r === robot); return b; }));
  for (const [id, key] of [["slow", "slow"], ["left", robot.push.vertical ? "down" : "left"], ["right", robot.push.vertical ? "up" : "right"], ["other", "another"], ["h-rely", "rely"], ["p-rely", "relyText"], ["h-map", "map"], ["p-map", "mapText"], ["h-exam", "exam"], ["h-parts", "parts"], ["p-parts", "partsText"], ["h-out", "out"], ["copy", "copy"], ["save", "save"]]) $(id).textContent = say(key);
  $("p-exam").textContent = say(robot.id === "levitator" ? "examNone" : "examText"); $("map").setAttribute("aria-label", say("mapText"));
  $("map-output").hidden = robot.outputs.length === 1;
  $("l-output").textContent = say("mapOutput");
  const output = $("output");
  output.replaceChildren(...robot.outputs.map((o, i) => el("option", { value: i, textContent: o.label[lang], selected: i === output.selectedIndex })));
  const axes = (id, chosen) => $(id).replaceChildren(...robot.sensors.map((s, i) => el("option", { value: i, textContent: s.label[lang], selected: i === chosen })));
  axes("ax", 0); axes("ay", 1); ranges();
  $("parts").replaceChildren(...Object.entries(robot.slots).map(([slot, { label, default: first, type }]) => {
    const select = el("select", { id: "part-" + slot, onchange: () => { stopTraining(); trainer = null; picks[slot] = select.value; samples = null; const preset = presets.find((p) => p.robot === robot.id && JSON.stringify(p.picks) === JSON.stringify(picks)); preset ? load(preset) : newLife(); paint(); } });
    select.append(...ofKind(PARTS[first].kind, type).map((id) => el("option", { value: id, textContent: PARTS[id].name, selected: id === picks[slot] })));
    return el("label", {}, label[lang], select);
  }), (() => {
    const select = el("select", { id: "hidden", onchange: () => { stopTraining(); hidden = select.value ? select.value.split(",").map(Number) : []; startTraining(true); } });
    select.append(...LAYERS.map((v) => el("option", { value: v, textContent: v ? v.replace(",", " + ") : say("none"), selected: v === hidden.join() })));
    return el("label", {}, say("brain"), select);
  })());
  status(); tell(); bars(); showFiles(); test();
}
function ranges() {
  for (const [label, select, key] of [["l-x", "ax", "x"], ["l-y", "ay", "y"]]) { const s = robot.sensors[$(select).value]; $(label).textContent = say(key, +(1 / s.scale).toFixed(2), s.unit); }
}
function status() {
  $("train").textContent = training ? say("stop") : trainer && signature() === trainedFor ? say("more") : say("train");
  $("pause").textContent = say(playing ? "pause" : "play"); $("slow").setAttribute("aria-pressed", slow); $("slow").style.background = slow ? "#fff" : "";
  $("age").max = history.length - 1; $("age").value = age; $("age").disabled = training;
  $("agelabel").textContent = say("age", history[age].generation, Math.round(history[age].score * 100));
  $("pushlabel").textContent = say("push", $("size").value, robot.push.unit);
  $("stale").textContent = signature() === trainedFor ? "" : say("stale");
}

$("lang").onclick = () => { lang = lang === "en" ? "ro" : "en"; store.set("lang", lang); paint(); };
$("train").onclick = () => { if (training) { stopTraining(); paint(); } else startTraining(!(trainer && signature() === trainedFor)); };
$("pause").onclick = () => { playing = !playing; status(); };
$("slow").onclick = () => { slow = !slow; status(); };
$("other").onclick = () => { newLife(); };
$("age").oninput = () => { age = +$("age").value; samples = null; newLife(); status(); tell(); showFiles(); };
$("output").onchange = drawMap;
$("age").onchange = () => test();
$("size").oninput = status;
$("ax").onchange = $("ay").onchange = () => { ranges(); drawMap(); };
const shove = (d) => { life.shove(d * $("size").value); if (!playing) { playing = true; status(); } };
$("left").onclick = () => shove(-1); $("right").onclick = () => shove(1);
$("cut").onclick = () => toggle(picked);
$("scene").onclick = (e) => { const r = $("scene").getBoundingClientRect(), n = scene.hit(e.clientX - r.left, e.clientY - r.top); picked = n && n.k !== picked ? n.k : null; tell(); };
$("scene").onkeydown = (e) => {
  const step = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key];
  if (step) { picked = picked === null ? 0 : (picked + step + net.out.length) % net.out.length; tell(); e.preventDefault(); }
  if (e.key === "Enter" && picked !== null) { toggle(picked); e.preventDefault(); }
  if (e.key === "Escape") { picked = null; tell(); }
};
$("copy").onclick = async () => { try { await navigator.clipboard.writeText($("code").textContent); $("copy").textContent = say("copied"); } catch { $("copy").textContent = say("failed"); } setTimeout(() => { $("copy").textContent = say("copy"); }, 2000); };

(async () => {
  const claude = globalThis.claude;
  if (claude?.use) {
    const downloads = await claude.use("downloads");
    if (!downloads) return;
    $("save").onclick = async () => { try { await downloads.save({ filename: files()[file][0], data: $("code").textContent }); } catch { /* the viewer said no */ } };
  } else $("save").onclick = () => { const a = el("a", { download: files()[file][0], href: URL.createObjectURL(new Blob([$("code").textContent])) }); a.click(); };
  $("save").hidden = false;
})();

// ---------- the clock
let before = performance.now(), owed = 0, told = 0;
function frame(now) {
  requestAnimationFrame(frame);
  const passed = Math.min(0.05, (now - before) / 1000); before = now;
  if (training) {
    if (trainer.work(9)) {
      age = trainer.history.length - 1; samples = null; status();
      if (trainer.generation >= trainer.goal) { stopTraining(); paint(); }
    }
  }
  net.off.fill(0); for (const k of off) net.off[k] = 1;   // also while paused, so a cut shows at once
  if (playing) {
    owed += passed * (slow ? 0.15 : 1);
    while (owed >= robot.dt) {
      owed -= robot.dt;
      if (fallen) { if ((fallen -= robot.dt) <= 0) newLife(); continue; }
      robot.live?.(life.state, life.rng);
      if (!life.step(net, theta())) { fallen = training ? 0.35 : 1.2; if (!training) { notice = say("fell"); tell(); } }
    }
  }
  scene.ground = getComputedStyle(document.querySelector(".stage")).backgroundColor;
  scene.draw({ robot, life, net, theta: theta(), picked, lang, push: life.time < life.pushUntil + 0.15 ? life.push : 0 });
  if (now - told > 200) { told = now; drawMap(); if (picked !== null && picked < net.sizes[0]) tell(); }
}

presets = await Promise.all(PRESETS.map(async (name) => (await fetch(`brains/${name}.json`)).json()));
open(store.get("robot"));
requestAnimationFrame(frame);
