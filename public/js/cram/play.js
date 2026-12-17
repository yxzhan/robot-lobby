// CRAM's plans for the lobby (lobby.CramPlan in behavior/lobby.py): the
// lobby's things and state sent with each plan (snapshot: lobby_cram.plan
// builds CRAM's world from it, or brings the one it has to it), and the plan
// played back on its robot here (Replay): every tick the actuators' targets
// of the step its time has come to (ramped to), the base's too. The clock
// stops while the base is BASE_LAG from the plan's pose of the step, before a
// step where a gripper closes or opens till the base and the arms are ARRIVED,
// and after it till the fingers are still (GRIP), at most LAG_WAIT s at a time.

import { every } from '../app/ticker.js';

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

// Spawned thing `r`: {name, model, kind, at}, its kind "robot" (one with
// controllers), "object" (its first body on a free joint) or "environment";
// at: where it was put [x, y, z, yaw].
function thingOf(app, r) {
  const m = app.model, b = r.bodyOffset;
  const free = m.body_jntnum[b] > 0 && m.jnt_type[m.body_jntadr[b]] === 0;
  const kind = r.use ? 'robot' : free ? 'object' : 'environment';
  return { name: r.prefix.slice(0, -1), model: r.visual.rel, kind, at: [...(r.pos ?? [0, 0, 0]), r.yaw ?? 0].map((v) => round(v)) };
}

// Its state: {pose: its first body's [x, y, z, qw, qx, qy, qz], joints: {name: position}
// (its joints of one degree of freedom, their names without its prefix), free: {body:
// pose} (its other bodies on a free joint, an environment's ball: their names without its
// prefix, their poses in the world)}.
function stateOf(app, r) {
  const { model: m, data: d } = app, b = r.bodyOffset, end = b + r.visual.inertia.nbody - 1;
  const joints = {}, free = {};
  const poseOf = (i) => [...d.xpos.subarray(3 * i, 3 * i + 3), ...d.xquat.subarray(4 * i, 4 * i + 4)].map((v) => round(v));
  for (let i = b; i < end; i++) {
    for (let j = m.body_jntadr[i]; j >= 0 && j < m.body_jntadr[i] + m.body_jntnum[i]; j++) {
      if (m.jnt_type[j] === 0 && i !== b) free[nameOf(app, 'mjOBJ_BODY', i).slice(r.prefix.length)] = poseOf(i);
      if (m.jnt_type[j] < 2) continue;  // (free, ball)
      joints[nameOf(app, 'mjOBJ_JOINT', j).slice(r.prefix.length)] = round(d.qpos[m.jnt_qposadr[j]]);
    }
  }
  return { pose: poseOf(b), joints, free };
}

// The lobby's things and state now: lobby_cram.plan's snapshot.
export function snapshot(app) {
  const list = window.lobby?.robots() ?? [], state = {};
  if (!app?.model || !app.data) return { things: [], state };
  for (const r of list) state[r.prefix.slice(0, -1)] = stateOf(app, r);
  return { things: list.map((r) => thingOf(app, r)), state };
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
