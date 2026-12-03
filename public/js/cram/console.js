// The CRAM console, below the Behavior panel's tree: the mirror (mirror.js:
// CRAM's one world kept as the lobby's) switched on and off, what it has, and
// Python run straight in the CRAM kernel against that world (lobby_cram.py's
// names: MIRROR, plan, info, body…). A cell whose value is a plan
// (mirror_plan's, e.g. plan("r5", "pick", "r4")) is played on its robot here
// (unless "Play plans" is off). Ctrl+Enter runs the cell; the text is kept in
// this browser.

import { cram } from './cram.js';
import { mirror } from './mirror.js';

const TEXT = 'mujoco-filament/cram-console';
const OPEN = 'mujoco-filament/cram-console-open';
const EXAMPLE = `# Python in the CRAM kernel; the mirror's world: MIRROR.world
info()                                   # what CRAM's world has of the lobby
# plan("r5", "park")                     # GARMI (r5) parks its arms; played here
# plan("r5", "open", "r1/l_kitchen_appliances_b4_top_drawer")
# plan("r5", "pick", "r4")
# plan("r5", "place", "r4", target=[0, -4.76, 0.77], place_above=0.2, place_yaw="as_held")
`;

const el = (tag, props = {}, ...children) => {
  const e = Object.assign(document.createElement(tag), props);
  e.append(...children);
  return e;
};

// What a cell's value says, short: a plan by its steps, else as JSON.
function summary(v) {
  if (v && typeof v === 'object' && v.lobby_play) {
    return `a plan for ${v.robot}: ${v.action}${v.obj ? ` ${v.obj}` : ''}, ${v.steps} steps of ${v.dt} s, planned in ${v.secs} s`
      + `${v.ok ? '' : `; failed part way: ${v.error}`}; holds ${JSON.stringify(v.held ?? [])}`;
  }
  if (v && typeof v === 'object') return JSON.stringify(v, null, 1).slice(0, 4000);
  return v == null ? '' : String(v).slice(0, 4000);
}

export class CramConsole {
  constructor(app, parent) {
    this.app = app;
    this.replay = null;
    let open = false;
    try { open = localStorage.getItem(OPEN) === '1'; } catch { /* no storage */ }
    this.root = el('details', { className: 'bt-list cram-console', open });
    this.root.ontoggle = () => { try { localStorage.setItem(OPEN, this.root.open ? '1' : ''); } catch { /* */ } };
    this.sync = el('input', { type: 'checkbox', title: 'Keep CRAM\'s world as the lobby\'s: whatever is spawned, where it is' });
    this.sync.onchange = () => (this.sync.checked ? mirror.start(app, cram) : mirror.stop());
    this.playPlans = el('input', { type: 'checkbox', checked: true, title: 'A cell whose value is a plan: played on its robot here' });
    this.status = el('span', { className: 'note' });
    this.live = el('a', { textContent: 'cramera', target: '_blank', rel: 'noopener', title: 'CRAM\'s world live in the session\'s cramera viewer', hidden: true });
    let text = EXAMPLE;
    try { text = localStorage.getItem(TEXT) ?? EXAMPLE; } catch { /* no storage */ }
    this.code = el('textarea', { rows: 7, spellcheck: false, value: text });
    this.code.oninput = () => { try { localStorage.setItem(TEXT, this.code.value); } catch { /* */ } };
    this.code.onkeydown = (e) => {
      if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) { e.preventDefault(); this.run(); }
    };
    this.runButton = el('button', { type: 'button', className: 'primary', textContent: 'Run in CRAM', title: 'Run the cell in the CRAM kernel (Ctrl+Enter)' });
    this.runButton.onclick = () => this.run();
    this.stopButton = el('button', { type: 'button', textContent: 'Stop replay', title: 'Stop the plan playing; the robot stays where it is' });
    this.stopButton.onclick = () => { this.replay?.stop(); };
    this.out = el('pre', { className: 'cram-out' });
    this.root.append(
      el('summary', {}, 'CRAM'),
      el('div', { className: 'bar' }, el('label', {}, this.sync, ' Mirror the lobby'), el('label', {}, this.playPlans, ' Play plans'), this.live),
      el('div', { className: 'bar' }, this.status),
      this.code,
      el('div', { className: 'bar' }, this.runButton, this.stopButton),
      this.out);
    parent.append(this.root);
    setInterval(() => this.show(), 500);
  }

  show() {
    if (!this.root.open) return;
    const s = mirror.state(), c = cram.state();
    this.sync.checked = s.on;
    const things = s.things ? Object.entries(s.things).map(([n, r]) => `${n} ${r}`).join(', ') : '';
    const rp = this.replay?.state();
    this.status.textContent = [
      c.phase !== 'ready' ? `CRAM: ${c.phase}${c.message ? ` (${c.message.slice(0, 80)})` : ''}` : '',
      s.on ? `mirror: ${s.rate}/s${s.ms != null ? `, ${s.ms} ms` : ''}${things ? `; ${things}` : '; waiting for the things to settle'}` : 'mirror off',
      s.error ? `error: ${s.error.slice(0, 200)}` : '',
      s.notes ? `not mirrored: ${JSON.stringify(s.notes)}` : '',
      rp ? `replay: ${rp.phase} ${rp.message || ''}${rp.error ? ` (${rp.error})` : ''}` : '',
    ].filter(Boolean).join(' · ');
    this.status.classList.toggle('bad', !!s.error);
    this.live.hidden = !(c.url && s.live);
    if (c.url) this.live.href = `${c.url.replace(/\/$/, '')}/cramera/?live=${encodeURIComponent('http://127.0.0.1:8765')}`;
    this.stopButton.disabled = !(rp && rp.phase === 'running');
  }

  async run() {
    const code = this.code.value;
    this.runButton.disabled = true;
    this.out.textContent = 'running…';
    const t0 = performance.now();
    try {
      const r = await cram.run(code);
      const secs = ((performance.now() - t0) / 1000).toFixed(1);
      const v = r.value;
      this.out.textContent = [`(${secs} s)`, r.stdout?.trim(), r.error, summary(v)].filter(Boolean).join('\n');
      if (v && typeof v === 'object' && v.lobby_play && v.ctrl?.length && this.playPlans.checked) this.play(v);
    } finally {
      this.runButton.disabled = false;
    }
  }

  play(plan) {
    const r = window.lobby.robots().find((x) => x.prefix === `${plan.robot}/`);
    if (!r) { this.out.textContent += `\nno robot ${plan.robot} here to play it on`; return; }
    try {
      this.replay = mirror.play(r, plan);
    } catch (err) {
      this.out.textContent += `\nthe replay: ${err.message}`;
    }
  }
}
