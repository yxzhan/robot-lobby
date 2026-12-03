// CRAM's world following the lobby, and CRAM's plans played back here.
//
// The mirror (mirror): one CRAM world in the cram kernel (lobby_cram.py's
// mirror_sync), kept while the page lives, that has whatever is spawned here:
// each environment (its drawers and their handles found), each object (a free
// body; a semantic annotation by its model: a bowl, a spoon…), the robots CRAM
// drives (GARMI) and every other robot (one a person teleoperates: CRAM keeps
// clear of it), where the lobby has them. start() sends the lobby's things
// and state to it about every PERIOD ms (a cell once the last one's reply is
// in: none piles up while CRAM plans); what was spawned or removed goes with
// it once the world has stayed so for SETTLE ms (a tree spawning six things:
// one change, not six). stop() stops sending; the world stays in the kernel.
//
// A replay (play(robot, plan)): a plan of lobby_cram.mirror_plan played back
// on the robot here: every tick the actuators' targets of the step its time
// has come to (ramped to), the base's too (its planar joints' targets: the
// plan has them). The clock stops while the base is BASE_LAG from the plan's
// pose of the step, before a step where a gripper closes or opens till the
// base and the arms are ARRIVED (a handle grasped where CRAM grasps it), and
// after it till the fingers are still (GRIP), at most LAG_WAIT s at a time.
// While it plays the mirror leaves what CRAM's hand holds as CRAM has it.

import { every } from '../app/ticker.js';

const PERIOD = 200;          // ms (wall): the lobby's state sent this often at most
const SETTLE = 1000;         // ms: the things spawned stay so this long before the mirror takes them
const TICK = 50;             // ms (wall): a replay looks at the simulation this often
const RAMP = 0.15;           // s (simulated): each step's targets reached over this
const BASE_LAG = [0.03, 0.05];        // m, rad
const ARRIVED = [0.01, 0.02, 0.02];   // m, rad (the base's), rad or m (a joint's)
const LAG_WAIT = 3.0;        // s (simulated)
const GRIP = 0.5;            // s (simulated): after a gripper moved, at least this long, and till
const FINGERS_STILL = 0.0003;  // its fingers move less than this a look
const GRIPPER_STEP = 0.003;  // a gripper's joint changing more than this from one step to the next: it closes or opens

const T = (app) => app.mujoco.mjtObj;
const nameOf = (app, type, i) => app.mujoco.mj_id2name(app.model, T(app)[type].value, i) ?? '';
const yawOf = (q) => Math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] * q[2] + q[3] * q[3]));
const wrap = (a) => Math.atan2(Math.sin(a), Math.cos(a));
const round = (v, n = 5) => +(+v).toFixed(n);

// What the mirror has of spawned thing `r`: {name, model, kind, at}, its kind
// "robot" (one with controllers), "object" (its first body on a free joint) or
// "environment"; at: where it was put [x, y, z, yaw].
function thingOf(app, r) {
  const m = app.model, b = r.bodyOffset;
  const free = m.body_jntnum[b] > 0 && m.jnt_type[m.body_jntadr[b]] === 0;
  const kind = r.use ? 'robot' : free ? 'object' : 'environment';
  return { name: r.prefix.slice(0, -1), model: r.visual.rel, kind, at: [...(r.pos ?? [0, 0, 0]), r.yaw ?? 0].map((v) => round(v)) };
}

// Its state: {pose: its first body's [x, y, z, qw, qx, qy, qz], joints: {name: position}
// (its joints of one degree of freedom, their names without its prefix)}.
function stateOf(app, r) {
  const { model: m, data: d } = app, b = r.bodyOffset, end = b + r.visual.inertia.nbody - 1;
  const joints = {};
  for (let i = b; i < end; i++) {
    for (let j = m.body_jntadr[i]; j >= 0 && j < m.body_jntadr[i] + m.body_jntnum[i]; j++) {
      if (m.jnt_type[j] < 2) continue;  // (free, ball)
      joints[nameOf(app, 'mjOBJ_JOINT', j).slice(r.prefix.length)] = round(d.qpos[m.jnt_qposadr[j]]);
    }
  }
  return { pose: [...d.xpos.subarray(3 * b, 3 * b + 3), ...d.xquat.subarray(4 * b, 4 * b + 4)].map((v) => round(v)), joints };
}

class Mirror {
  constructor() {
    this.app = null;
    this.cram = null;
    this.on = false;
    this.busy = false;
    this.sent = '';           // the things the kernel has (their key)
    this.seen = { key: '', since: 0 };
    this.playing = new Map(); // robot name -> Replay
    this.n = 0;
    this.last = null;         // the kernel's last reply
    this.error = null;
    this.t0 = 0;
  }

  // The lobby's things and state now: lobby_cram.mirror_sync's argument.
  snapshot(withThings = true) {
    const app = this.app, list = window.lobby?.robots() ?? [];
    const out = { state: {}, playing: [...this.playing.keys()] };
    if (!app?.model || !app.data) return out;
    if (withThings) out.things = list.map((r) => thingOf(app, r));
    for (const r of list) out.state[r.prefix.slice(0, -1)] = stateOf(app, r);
    return out;
  }

  // The things now, once they have stayed so SETTLE ms (else the ones sent last).
  settled(now) {
    const list = window.lobby?.robots() ?? [];
    const key = list.map((r) => `${r.prefix}${r.visual.rel}`).join('|');
    if (key !== this.seen.key) this.seen = { key, since: now };
    return now - this.seen.since >= SETTLE ? key : null;
  }

  start(app, cram) {
    this.app = app;
    this.cram = cram;
    if (this.on) return;
    this.on = true;
    this.t0 = performance.now();
    this.n = 0;
    this.stopTimer = every(PERIOD, () => this.tick());
  }

  stop() {
    this.on = false;
    this.stopTimer?.();
    this.stopTimer = null;
  }

  tick() {
    if (!this.on || this.busy || !this.app?.model) return;
    const key = this.settled(performance.now());
    const things = key !== null && key !== this.sent;
    if (key === null && !this.sent) return;  // (nothing taken yet: wait till it settles)
    const snap = this.snapshot(things);
    this.busy = true;
    this.cram.run(`mirror_sync(${JSON.stringify(JSON.stringify(snap))})`).then((r) => {
      const v = r.value && typeof r.value === 'object' ? r.value : null;
      if (r.ok && v?.ok) {
        if (things) this.sent = key;
        else if (Object.keys(v.things ?? {}).length !== Object.keys(snap.state).length) this.sent = '';  // (a kernel
        // restarted, its mirror gone: the things sent again)
        this.n += 1;
        this.last = v;
        this.error = null;
      } else {
        this.error = (v?.error ?? r.error ?? 'no reply').toString().slice(0, 500);
        if (things) this.sent = '';  // (taken again)
      }
    }, (err) => { this.error = err.message; }).finally(() => { this.busy = false; });
  }

  state() {
    const secs = (performance.now() - this.t0) / 1000;
    return {
      on: this.on, syncs: this.n, rate: this.on ? round(this.n / Math.max(secs, 1e-6), 1) : 0,
      things: this.last?.things ?? null, live: this.last?.live ?? null, ms: this.last?.ms ?? null,
      notes: this.last?.notes ?? null, error: this.error, playing: [...this.playing.keys()],
    };
  }

  // Plays `plan` (lobby_cram.mirror_plan's reply) on robot `r`: a Replay, running.
  play(r, plan) {
    const name = r.prefix.slice(0, -1);
    this.playing.get(name)?.stop();
    const rep = new Replay(this.app, r, plan, () => { if (this.playing.get(name) === rep) this.playing.delete(name); });
    this.playing.set(name, rep);
    rep.run();
    return rep;
  }
}

export class Replay {
  constructor(app, r, plan, done) {
    this.app = app;
    this.r = r;
    this.t = plan;
    this.done = done;
    this.phase = 'running';
    this.message = '';
    this.error = null;
    this.k = 0;
    const { mujoco, model } = app;
    const id = (type, n) => mujoco.mj_name2id(model, mujoco.mjtObj[type].value, r.prefix + n);
    this.acts = plan.actuators.map((a) => {
      const i = id('mjOBJ_ACTUATOR', a);
      if (i < 0) throw new Error(`${r.prefix.slice(0, -1)} has no actuator ${a}`);
      return i;
    });
    this.qadr = plan.joints.map(([j]) => { const i = id('mjOBJ_JOINT', j); return i < 0 ? -1 : model.jnt_qposadr[i]; });
    this.scale = plan.joints.map(([, s]) => s || 1);
    this.grippers = (plan.grippers ?? []).map((a) => plan.actuators.indexOf(a)).filter((i) => i >= 0);
    this.checked = plan.actuators.map((a, i) => i).filter((i) => !this.grippers.includes(i) && !(plan.base_actuators ?? []).includes(plan.actuators[i]) && this.qadr[i] >= 0);
    this.model = model;
  }

  q(i) { return this.app.data.qpos[this.qadr[i]]; }

  state() {
    return { phase: this.phase, step: this.k + 1, steps: this.t.ctrl.length, message: this.message, error: this.error };
  }

  stop() {
    if (this.phase === 'running') this.phase = 'stopped';
    this.finish();
  }

  finish() {
    this.stopTimer?.();
    this.stopTimer = null;
    this.done?.();
  }

  async run() {
    const { app, r } = this;
    try {
      for (const kind of ['ik', 'base']) {  // (the plan's targets: no IK, no base controller to fight them)
        if (r.use?.[kind]) await window.lobby.setController(r, kind, false);
      }
    } catch (err) {
      this.error = `controllers: ${err.message}`;
    }
    this.clock = 0;
    this.prev = app.data.time;
    this.since = app.data.time;
    this.grip = null;
    this.sentK = -1;
    this.stopTimer = every(TICK, () => {
      try {
        this.update();
      } catch (err) {
        this.error = err.message;
        this.phase = 'failed';
        this.finish();
      }
    });
  }

  update() {
    const { app, r, t } = this;
    if (this.phase !== 'running') return;
    if (app.model !== this.model) throw new Error('the world changed');
    const d = app.data, n = t.ctrl.length, dt = t.dt, now = d.time;
    const step = Math.max(0, now - this.prev);
    this.prev = now;
    let k = Math.min(Math.floor(this.clock / dt), n - 1);
    const b = r.bodyOffset, pos = d.xpos.subarray(3 * b, 3 * b + 3), yaw = yawOf(d.xquat.subarray(4 * b, 4 * b + 4));
    const [bx, by, byaw] = t.base?.[k] ?? [pos[0], pos[1], yaw];
    const off = Math.hypot(pos[0] - bx, pos[1] - by), turn = Math.abs(wrap(yaw - byaw));
    const fingers = () => this.grippers.map((i) => this.q(i));
    if (this.grip) {  // a gripper moved: on once its fingers are still
      const f = fingers(), moving = Math.max(0, ...f.map((v, i) => Math.abs(v - this.grip.f[i]))) > FINGERS_STILL;
      if ((moving || now - this.grip.t < GRIP) && now - this.grip.t < LAG_WAIT) {
        this.grip.f = f;
        this.since = now;
        this.message = `step ${k + 1} of ${n}: the fingers`;
        return;
      }
      this.grip = null;
    }
    const gate = k + 1 < n && this.grippers.some((i) => Math.abs(t.ctrl[k + 1][i] - t.ctrl[k][i]) / this.scale[i] > GRIPPER_STEP);
    let arm = 0, behind;
    if (gate) {
      for (const i of this.checked) arm = Math.max(arm, Math.abs(this.q(i) - t.ctrl[k][i] / this.scale[i]));
      behind = off > ARRIVED[0] || turn > ARRIVED[1] || arm > ARRIVED[2];
    } else {
      behind = off > BASE_LAG[0] || turn > BASE_LAG[1];
    }
    if (!behind || now - this.since > LAG_WAIT) {
      this.clock += step;
      this.since = now;
    }
    const k0 = k;
    k = Math.min(Math.floor(this.clock / dt), n - 1);
    if (gate && k > k0) this.grip = { t: now, f: fingers() };
    this.k = k;
    if (k !== this.sentK) {  // (each step's targets once: a server's world gets one command a step)
      app.drive.ramp(r, this.acts.map((a, i) => [a, t.ctrl[k][i]]), RAMP);
      this.sentK = k;
    }
    this.message = `step ${k + 1} of ${n} (${(k * dt).toFixed(0)} s)` + (behind
      ? `: the base ${(off * 100).toFixed(1)} cm, ${(turn * 180 / Math.PI).toFixed(1)} deg, the arm ${arm.toFixed(3)} off the plan${gate ? ' (a gripper next)' : ''}`
      : '');
    if (k >= n - 1 && (!behind || now - this.since > LAG_WAIT)) {
      this.phase = 'done';
      this.finish();
    }
  }
}

export const mirror = new Mirror();
