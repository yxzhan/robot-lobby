"""The lobby's robots for py_trees trees run in the Behavior panel (Pyodide,
public/js/behavior/pybt.js): behaviours that drive robots by their goal markers, the
same as the text form's leaves (public/js/behavior/bt.js runs them), and what the
world looks like, for conditions of one's own.

    import py_trees
    from lobby import GoTo, Move, Wait

    root = py_trees.composites.Sequence("Patrol", memory=True, children=[
        GoTo("r1", x=1, y=0),
        Wait(2),
        Move("all", forward=0.5),
    ])

The script defines `root` (a behaviour) or `tree` (a
py_trees.trees.BehaviourTree); the panel ticks it every 0.1 s of simulated
time while the simulation runs (alike at any speed of the Physics panel).

Behaviours (each also takes name=...):
  GoTo(robot, x, y, yaw=None)            to a pose on the floor (m, rad)
  Move(robot, forward=0, left=0, turn=0) relative to where each robot is
  Approach(robot, target, distance=0.4)  to `distance` from any spawned thing
  Follow(robot, target, distance=0.4)    the same, and keeps following (RUNNING)
  Stop(robot)                            clears the goals
  Wait(seconds)                          simulated time (py_trees.timers.Timer
                                         counts wall time: not paused, not sped up)
  Spawn(name, things, near=0.1)          the tree's things in the world: those
                                         there reset, the others spawned
robot: a name ('r1'), a label (every robot of it), 'all', or a list. A move
succeeds when its goals are reached, fails when one is taken from it, and
clears its goals when interrupted. Angles in rad, or a string '90deg'.

The world: robots() lists {name, label, model, drives, pose: {x, y, yaw},
spawned (where Reset puts it: {x, y, yaw}), goal, arrived} of every spawned
thing, pose(name) one's pose, distance(a, b) between two, body(name) any
body of the world ('r1/ball', or 'ball': the first so named) as {x, y, z, yaw, up, quat}, upright(robot) the z of its trunk's
up axis (1 standing, 0 lying on its side), time() the simulated time (s).
view(name, distance, azim, elev, up) turns the window's camera to a robot or
a body.
Acting outside the behaviours: set_goal(robot, x, y, yaw) and stop(robot)
(its goal marker, as GoTo / Stop do), use_skill(robot, skill, duration=None)
(a policy skill, e.g. the Microduck's 'kick_right'), reset_world() (the
toolbar's Reset: everything back to where it was spawned, time back to 0),
reset(robot) (only those back where they were spawned; time goes on),
remove(robot) and clear_world() (removed: those, or everything spawned;
names start again at r1 once nothing is left), pause() (the simulation,
and with it this tree: only the Pause button or the Agent resumes it),
place(robot, x, y, yaw) (a robot on a free joint moved there at once, at
rest; Reset still puts it where it was spawned, unless spawn=True; with
pitch=+-pi/2 and z: lying on its face / back), set_policy(robot, id)
(its walking policy, as the Teleop panel's Model; policy(robot) the one
on), set_controller(robot, kind, on, policy=None) (kind 'policy', 'base'
or 'ik', as the Teleop panel's chips), controllers(robot) ({policy, base,
ik, skills}), inspect(robot, bodies=None) (what it is made of: bodies as a
tree with poses, masses, joints and their positions, geom sizes; its
actuators; its bounds in the world), active_skill(robot) (the policy skill running, e.g. 'walk'),
place_body(name, x, y) (a body on a free joint of its own, e.g. a ball in
an environment's model, moved there at rest), spawn(model, x, y, yaw, z=0) (a
model of the library, by name or path, at height z: it appears a moment
later, its default controllers on), models(query='', category=None) (the
library: [{rel, name, category, source, group}] whose names have the
words), physics(**changes) (the Physics panel's options: gravity=[0, 0,
-1.6], speed=2, timestep, wind…; returns them).
Arms (IK, its controller on): ik_chains(robot) ([{name, tip, gripper,
target, tip_pose, err}]: poses in the world as {pos, quat (w, x, y, z)}),
set_ik_target(robot, chain, pos, quat=None) (where the chain's tip is to
go; no quat: its orientation kept), set_gripper(robot, chain, amount) (0
open, 1 closed); chain: a name, an index, or None for a robot with one.
Joints directly: set_actuators(robot, {actuator: target}, ramp=0) (the IK
off; ramp: reached linearly over that many s).
CRAM (a kernel in a cramera Binder session, public/js/cram/): Cram(restart=False,
on_ready=None, load=()) (the link ready: RUNNING while the session starts; restart:
its kernel restarted first; load: files of the site run in it, a demo's CRAM side),
CramPlan(name, robot, make, *args, **kwargs) (CRAM plans for `robot` from the
lobby's state then: the function `make` of the kernel gives the plan; played
here), CramSync(name, period=0.2) (CRAM's world kept as the lobby's, for the
cramera viewer; always RUNNING), CramRun(name, code, on_result=None) (a cell; its value in .result),
cram_call(function, *args, **kwargs) (such a cell's code), cram_run(code) /
cram_result(id) (a cell without a behaviour: None until it is done),
cram_state(), cram_live_url() (the session's cramera viewer following CRAM's
world live).
Removing and resetting ask the user first in a tree the Agent runs (while
its "Ask before removing or resetting" is on); declined, the tree fails.
"""

import collections
import json
import math
import time as _clock  # (time() here is the simulated one)
from urllib.parse import quote

import py_trees
from py_trees.common import Status

import lobby_js  # registered by pybt.js

try:
  from pyodide.ffi import jsnull  # a JS null (Pyodide maps it to jsnull, not None)
except ImportError:
  jsnull = None


def _py(v):
  """A JS value as Python: None for null (or undefined)."""
  return None if v is None or v is jsnull else v.to_py() if hasattr(v, 'to_py') else v


__all__ = ['GoTo', 'Move', 'Approach', 'Follow', 'Stop', 'Wait', 'robots', 'pose', 'time', 'networked', 'distance', 'view',
           'body', 'upright', 'set_goal', 'stop', 'use_skill', 'reset_world', 'reset', 'Spawn', 'place', 'set_policy', 'policy',
           'active_skill', 'place_body', 'spawn', 'models', 'remove', 'clear_world', 'pause', 'physics',
           'set_controller', 'controllers', 'inspect', 'ik_chains', 'ik_target', 'set_ik_target', 'set_gripper',
           'set_actuators', 'cram_state', 'cram_live_url', 'cram_call', 'cram_run', 'cram_result', 'Cram', 'CramRun', 'CramPlan', 'CramSync']

_STATUS = {'running': Status.RUNNING, 'success': Status.SUCCESS, 'failure': Status.FAILURE}


def _robots_arg(robot):
  return ','.join(robot) if isinstance(robot, (list, tuple, set)) else str(robot)


class _Leaf(py_trees.behaviour.Behaviour):
  """Runs bt.js's leaf TYPE with these parameters."""
  TYPE = None

  def __init__(self, name, **params):
    super().__init__(name)
    self._params = {k: v for k, v in params.items() if v is not None}
    lobby_js.check(self.TYPE, self._params)  # a wrong parameter fails here, at the line making it
    self._leaf = None

  def initialise(self):
    if self._leaf is not None:
      self._leaf.halt()
    self._leaf = lobby_js.leaf(self.TYPE, self._params)

  def update(self):
    status = _STATUS[self._leaf.tick()]
    self.feedback_message = self._leaf.info
    return status

  def terminate(self, new_status):
    if new_status == Status.INVALID and self._leaf is not None:  # interrupted: its goals go
      self._leaf.halt()
    if new_status == Status.INVALID:
      self._leaf = None


def _label(*parts):
  return ' '.join(str(p) for p in parts if p)  # (the parts not given: None, False, 0)


class GoTo(_Leaf):
  TYPE = 'GoTo'

  def __init__(self, robot, x, y, yaw=None, name=None):
    super().__init__(name or _label('GoTo', _robots_arg(robot), f'x={x}', f'y={y}', yaw is not None and f'yaw={yaw}'),
                     robot=_robots_arg(robot), x=x, y=y, yaw=yaw)


class Move(_Leaf):
  TYPE = 'Move'

  def __init__(self, robot, forward=0, left=0, turn=0, name=None):
    super().__init__(name or _label('Move', _robots_arg(robot), forward and f'forward={forward}', left and f'left={left}',
                                    turn and f'turn={turn}'),
                     robot=_robots_arg(robot), forward=forward, left=left, turn=turn)


class Approach(_Leaf):
  TYPE = 'Approach'

  def __init__(self, robot, target, distance=0.4, name=None):
    super().__init__(name or _label('Approach', _robots_arg(robot), target, f'distance={distance}'),
                     robot=_robots_arg(robot), target=str(target), distance=distance)


class Follow(_Leaf):
  TYPE = 'Follow'

  def __init__(self, robot, target, distance=0.4, name=None):
    super().__init__(name or _label('Follow', _robots_arg(robot), target, f'distance={distance}'),
                     robot=_robots_arg(robot), target=str(target), distance=distance)


class Stop(_Leaf):
  TYPE = 'Stop'

  def __init__(self, robot, name=None):
    super().__init__(name or _label('Stop', _robots_arg(robot)), robot=_robots_arg(robot))


class Wait(_Leaf):
  TYPE = 'Wait'

  def __init__(self, seconds, name=None):
    super().__init__(name or f'Wait {seconds}', seconds=seconds)


def robots():
  return lobby_js.robots().to_py()


def pose(name):
  """{x, y, yaw} of a spawned thing: a name, a label or a part of one ('ball')."""
  p = _py(lobby_js.pose(str(name)))
  if p is None:
    raise KeyError(f'no {name}')
  return p


def distance(a, b):
  """Between two spawned things on the floor (m)."""
  pa, pb = pose(a), pose(b)
  return math.hypot(pa['x'] - pb['x'], pa['y'] - pb['y'])


def time():
  return lobby_js.time()


def networked():
  """Whether the world is a server's (shared): its physics there, its state
  here some way behind (physics()['stateHz'] states a second, and the
  network), commands there some way later."""
  return bool(lobby_js.networked())


def body(name):
  """{x, y, z, yaw, up, quat (w, x, y, z)} of a body by its name ('r1/ball', or 'ball'), or None."""
  return _py(lobby_js.body(str(name)))


def view(name, distance=None, azim=None, elev=None, up=0.0):
  """Turns the window's camera to a robot (its base: a name or a label) or a
  body ('r1/ball', or 'ball'), `up` m over it, once: from `distance` m, `azim`
  (rad: the camera's direction from it about z, 0 along +x) and `elev` (rad
  over the horizon), each kept as it is if None."""
  lobby_js.view(str(name), distance, azim, elev, float(up))


def upright(robot):
  """The z of `robot`'s trunk up axis: 1 standing, 0 lying on its side (None: no such robot)."""
  return lobby_js.upright(str(robot))


def set_goal(robot, x, y, yaw=None):
  """Sends `robot` (a name or a label) to a pose, as its goal marker; yaw: facing the way there if None."""
  if yaw is None:
    p = pose(robot)
    yaw = math.atan2(y - p['y'], x - p['x'])
  lobby_js.set_goal(str(robot), float(x), float(y), float(yaw))


def stop(robot):
  """Clears `robot`'s goal: it stops where it is."""
  lobby_js.stop(str(robot))


def use_skill(robot, skill, duration=None):
  """Runs a skill of `robot`'s policy (e.g. 'kick_right'), for `duration` s if given."""
  lobby_js.skill(str(robot), str(skill), None if duration is None else float(duration))


def reset_world():
  """The toolbar's Reset: every spawned thing back where it was spawned, time back to 0."""
  lobby_js.reset()


def reset(robot):
  """Spawned things back where they were spawned, at rest, their controllers
  reset (as the Inspect panel's Reset): a name ('r3'), a label (every one of
  it) or a list. The others and time go on."""
  names = robot if isinstance(robot, (list, tuple, set)) else [robot]
  rows = robots()
  picked = [r['name'] for r in rows if any(r['name'] == str(n) or r['label'] == str(n) for n in names)]
  missing = [str(n) for n in names if not any(r['name'] == str(n) or r['label'] == str(n) for r in rows)]
  if missing:
    raise KeyError(f'no {", ".join(missing)}')
  if picked:
    lobby_js.reset_robots(','.join(picked))


class Spawn(py_trees.behaviour.Behaviour):
  """Sees that the world has `things`, [(model, x, y, yaw, z)] (z: the base's
  height, 0 on the floor), or a function returning them (called as it
  starts): one already there (a spawned thing of that model whose spawn pose
  is within `near` m of x, y; near=None: anywhere) is reset (reset()), the
  others are spawned, one at a time (a spawn while another one is still
  being added can lose it; one not seen in `wait` s of wall time is asked
  for again). Nothing else in the world is touched. Once it succeeds,
  `names` has the name of each of `things`, in their order: what the tree
  spawned, to reset again next time."""

  def __init__(self, name, things, near=0.1, wait=60.0, settle=1.0):
    super().__init__(name)
    self.things, self.near, self.wait, self.settle = things, near, wait, settle
    self.names = []

  def initialise(self):
    things = self.things() if callable(self.things) else self.things
    self.todo = [(i, lobby_js.rel(str(t[0])) or str(t[0]), *t[1:]) for i, t in enumerate(things)]
    self.names = [None] * len(self.todo)
    rows, taken, old = robots(), set(), []
    for i, rel, x, y, *_ in self.todo:
      r = next((r for r in rows if r['name'] not in taken and r.get('model') == rel and r.get('spawned')
                and (self.near is None or math.hypot(r['spawned']['x'] - x, r['spawned']['y'] - y) <= self.near)), None)
      if r:
        self.names[i] = r['name']
        taken.add(r['name'])
        old.append(r['name'])
    self.todo = [t for t in self.todo if self.names[t[0]] is None]
    if old:
      reset(old)
    self.pending = None  # (index, model, the names before it, wall time): a spawn on its way
    self.until = _clock.monotonic() + self.settle  # (the reset's poses first)

  def update(self):
    now = _clock.monotonic()
    if self.pending is not None:
      i, rel, before, t0 = self.pending
      new = [r['name'] for r in robots() if r['name'] not in before and r.get('model') == rel]
      if not new:
        if now - t0 < self.wait:
          self.feedback_message = f'spawning {rel.split("/")[-1]}'
          return Status.RUNNING
        self.todo.insert(0, self.pending_thing)  # lost: again
      else:
        self.names[i] = new[0]
      self.pending = None
      self.until = now + self.settle  # (its pose arriving)
    if now < self.until:
      return Status.RUNNING
    if self.todo:
      self.pending_thing = t = self.todo.pop(0)
      i, rel, x, y, yaw, z = (list(t) + [0.0, 0.0])[:6]
      self.pending = (i, rel, {r['name'] for r in robots()}, now)
      spawn(rel, x, y, yaw, z)
      self.feedback_message = f'spawning {rel.split("/")[-1]}'
      return Status.RUNNING
    self.feedback_message = ', '.join(self.names)
    return Status.SUCCESS


def place(robot, x, y, yaw, spawn=False, pitch=None, z=None):
  """Moves `robot` (on a free joint: a walking robot, a ball) to x, y facing
  yaw, at once and at rest, keeping its height and tilt; with `pitch` (rad,
  about its own y axis: +pi/2 on its face, -pi/2 on its back) upright no
  more, and at height `z` if given. Reset still puts it where it was
  spawned; with spawn=True this is its spawn pose from then on (as the
  Stage panel's Pose sets it)."""
  lobby_js.place(str(robot), float(x), float(y), float(yaw), bool(spawn),
                 None if pitch is None else float(pitch), None if z is None else float(z))


def place_body(name, x, y, z=None):
  """Moves a body on a free joint of its own ('r1/ball', or 'ball': as body()
  finds it; e.g. the ball of a pitch's model) to x, y (and z, else its
  height), at rest, its orientation kept. Not its spawn pose: Reset puts it
  back."""
  lobby_js.place_body(str(name), float(x), float(y), None if z is None else float(z))


def spawn(model, x, y, yaw=0.0, z=0.0):
  """Spawns a model of the library (its name, 'microduck_graphite', or its path)
  at x, y, turned yaw: standing on the floor, or its base at height z (m). It takes a moment (the world is
  rebuilt): wait until robots() lists it."""
  lobby_js.spawn(str(model), float(x), float(y), float(yaw), float(z))


def models(query='', category=None):
  """Library models whose name, group, source or path has every word of
  `query` (case-insensitive; '': all), of `category` ('robot', 'object',
  'environment') if given: [{rel (what spawn takes), name, category, source, group}]."""
  return lobby_js.search(str(query), category and str(category)).to_py()


def remove(robot):
  """Removes spawned things: a name ('r3'), a label (every one of it) or a
  list. It takes a moment (the world is rebuilt): robots() lists them
  until then."""
  lobby_js.remove(_robots_arg(robot))


def clear_world():
  """Removes everything spawned (the toolbar's Clear); names start again at r1."""
  lobby_js.clear()


def pause():
  """Pauses the simulation; this tree stops being ticked with it (only the
  Pause button or the Agent resumes it)."""
  lobby_js.pause()


def physics(**changes):
  """The Physics panel's options, changed by `changes` if any (gravity=[x, y, z]
  m/s^2, wind=[x, y, z], timestep (s), speed (simulated s per wall s; 0: as
  fast as it goes), integrator ('Euler', 'RK4', 'implicit',
  'implicitfast'), density, viscosity, noslip_iterations…, stateHz (a server's world: the
  states it sends each page a second, 1-120, for everyone); a new timestep
  or integrator rebuilds the world). Returns them."""
  out = lobby_js.physics(changes)
  return out.to_py() if hasattr(out, 'to_py') else out


def set_controller(robot, kind, on=True, policy=None):
  """Switches a controller of `robot` on or off, as the Teleop panel's chips:
  kind 'policy' (on: `policy`, an id, else the robot's own), 'base' (a
  mobile base) or 'ik' (IK chains for arms). It takes a moment."""
  lobby_js.set_controller(str(robot), str(kind), bool(on), None if policy is None else str(policy))


def controllers(robot):
  """{policy (its id, or None), base, ik (on or not), skills (the policy's,
  for use_skill)} of `robot`, or None (no such robot)."""
  return _py(lobby_js.controllers(str(robot)))


def inspect(robot, bodies=None):
  """What `robot` (any spawned thing) is made of: {name, label, mass,
  body_count, bounds: {min, max} (its collision geoms in the world),
  bodies: [{name, parent, pos, rpy (world), mass, joints: [{name, type,
  qpos, qvel (None on a server), range}], size, center (its collision
  geoms' extent in its own frame), geoms: [{type, size}]}], actuators:
  [{name, ctrl, range}]};
  `bodies`: only bodies whose name has this text."""
  return json.loads(lobby_js.inspect(str(robot), bodies and str(bodies)))


def ik_chains(robot):
  """The IK chains of `robot` (as the Teleop panel has them): [{name, tip
  (its body), gripper (whether it has one), target and tip_pose (where its
  tip is to go and is: {pos: [x, y, z], quat: [w, x, y, z]} in the world;
  None until known), err ({pos (m), rot (rad)}: how far the tip is from
  the target), error (why the chain does not work, if it does not)}].
  Empty without chains."""
  return json.loads(lobby_js.ik_chains(str(robot)))


def ik_target(robot, chain=None):
  """{pos, quat} where the tip of `robot`'s IK chain `chain` (a name, an
  index, or None for its only one) is to go, or None."""
  chains = ik_chains(robot)
  c = (chains[chain] if isinstance(chain, int) else next((x for x in chains if x['name'] == chain), None)
       if chain is not None else chains[0] if len(chains) == 1 else None)
  return c and c.get('target')


def set_ik_target(robot, chain, pos, quat=None, free=False):
  """The tip of `robot`'s IK chain `chain` (a name, an index, or None for
  its only one) to go to `pos` ([x, y, z], m, in the world), turned to
  `quat` ([w, x, y, z]) or, without, keeping its orientation. The IK
  controller must be on (set_controller(robot, 'ik', True)). free=True: the
  position only, the IK turning the tip however it reaches it best (quat
  ignored; the next target without it fixes the orientation again). The arm
  moves there at its own pace: for a path, set targets along it."""
  lobby_js.set_ik_target(str(robot), chain, [float(v) for v in pos], None if quat is None else [float(v) for v in quat], bool(free))


def set_gripper(robot, chain, amount):
  """The gripper of `robot`'s IK chain `chain`: 0 open, 1 closed, or in
  between."""
  lobby_js.set_gripper(str(robot), chain, float(amount))


def set_actuators(robot, targets, ramp=0.0):
  """Targets of `robot`'s actuators by name, {actuator: ctrl} (the names in
  its model, without the 'r1/' prefix; a position actuator's target is its
  joint's position), as ROS joint commands write them: not on the joints a
  switched-on policy, base or IK drives (switch those off first). ramp > 0:
  each target reached linearly over that many simulated seconds, from where
  it is now (a path played back by setting its next point every tick moves
  smoothly so). Returns how many of them such a controller keeps."""
  return lobby_js.set_actuators(str(robot), {str(k): float(v) for k, v in targets.items()}, float(ramp))


# ---- CRAM (public/js/cram/cram.js: a kernel in a cramera Binder session) ----

def cram_state():
  """The CRAM link: {phase ('off', 'launching', 'connecting', 'loading',
  'ready', 'failed'), message, error, url (the session's)}."""
  return json.loads(lobby_js.cram_state())


def cram_live_url():
  """The address of the session's cramera viewer following CRAM's world live
  (lobby_cram serves the world it plans in), or None while there is no
  session."""
  url = (cram_state().get('url') or '').rstrip('/')
  return f"{url}/cramera/?live={quote('http://127.0.0.1:8765', safe='')}" if url else None


def open_url(url, popup=False, width=1280, height=800, once=False):
  """Opens the http(s) address `url` in a new browser tab, or with `popup` in a
  popup window (no tabs or toolbars) `width` x `height` px. Returns False if the
  browser blocked it (a popup long after a click: allow popups for this page);
  with `once`, None if this page has opened `url` before (not again)."""
  r = lobby_js.open_url(str(url), bool(popup), int(width), int(height), bool(once))
  return None if r is None else bool(r)


def _live_note(value, name):
  """Prints where CRAM's world is followed live, if `value` (a lobby_cram
  start's) says it is served, or why it is not."""
  if not isinstance(value, dict):
    return
  if value.get('live'):
    print(f"{name}: CRAM's world live in cramera: {cram_live_url()}")
  elif value.get('live_error'):
    print(f"{name}: CRAM's world not live in cramera: {value['live_error']}")


def cram_call(function, *args, **kwargs):
  """A cell calling `function` (a name in the CRAM kernel, e.g. lobby_cram.py's
  'plan') with these arguments (numbers, strings, lists, dicts…)."""
  parts = [repr(a) for a in args] + [f'{k}={v!r}' for k, v in kwargs.items()]
  return f'{function}({", ".join(parts)})'


def cram_run(code):
  """Starts a cell in the CRAM kernel (the link started if it is not):
  returns its id, for cram_result."""
  return lobby_js.cram_run(str(code))


def cram_result(job):
  """None while cram_run's cell `job` runs, then (once) {ok, value (the
  cell's application/json value, else its text), stdout, error}."""
  out = lobby_js.cram_result(job)
  return None if out is None or out is jsnull else json.loads(out)


class Cram(py_trees.behaviour.Behaviour):
  """Sees that the CRAM link is ready: RUNNING while it starts (a new Binder
  session: about a minute; loading CRAM in its kernel: some 12 s), FAILURE
  if it cannot. restart: the CRAM kernel restarted first (a fresh process:
  the worlds earlier runs built, and the memory they hold, go; CRAM loaded
  again). load: files of the site run in the kernel then, in turn (a demo's
  CRAM side, e.g. 'behaviors/cram_garmi_tray.cram.py'). on_ready(state), if
  given, is called once it is ready (cram_state(); its return value False:
  FAILURE)."""

  def __init__(self, name='CRAM', restart=False, on_ready=None, load=()):
    super().__init__(name)
    self.restart, self.on_ready = restart, on_ready
    self.load = [load] if isinstance(load, str) else list(load)

  def initialise(self):
    self.restarts = cram_state().get('restarts', 0) if self.restart else None  # (done before this one's)
    self.loading, self.job = list(self.load), None
    lobby_js.cram_start(bool(self.restart))

  def update(self):
    s = cram_state()
    if self.restarts is not None and s.get('restarts', 0) <= self.restarts:
      self.feedback_message = s['message'] or 'restarting the CRAM kernel'
      return Status.RUNNING
    if s['phase'] == 'ready':
      if self.job is not None:
        r = cram_result(self.job)
        if r is None:
          return Status.RUNNING
        if not r.get('ok'):
          self.feedback_message = f"{self.loading[0]}: {r.get('error')}"[:300]
          print(f'{self.name}: {self.feedback_message}')
          return Status.FAILURE
        self.loading.pop(0)
        self.job = None
      if self.loading:
        self.job = lobby_js.cram_load(self.loading[0])
        self.feedback_message = f'loading {self.loading[0]}'
        return Status.RUNNING
      self.feedback_message = s['url'] or ''
      if self.on_ready is not None and self.on_ready(s) is False:
        return Status.FAILURE
      return Status.SUCCESS
    self.feedback_message = s['error'] or s['message'] or s['phase']
    if s['phase'] == 'failed':
      return Status.FAILURE
    if s['phase'] == 'off':
      lobby_js.cram_start()
    return Status.RUNNING


class CramRun(py_trees.behaviour.Behaviour):
  """Runs a cell in the CRAM kernel: `code`, or a function returning it
  (called as it starts, e.g. with cram_call). RUNNING until it is done;
  SUCCESS when it raised nothing and its value (application/json, else its
  text) is not a dict with ok False. `result` holds {ok, value, stdout,
  error}; `on_result(result)`, if given, is called with it (its return value
  False fails the behaviour)."""

  def __init__(self, name, code, on_result=None):
    super().__init__(name)
    self.code, self.on_result = code, on_result
    self.result = None

  def initialise(self):
    self.result = None
    self.job = cram_run(self.code() if callable(self.code) else self.code)
    self.t0 = _clock.monotonic()

  def update(self):
    r = cram_result(self.job)
    if r is None:
      self.feedback_message = f'running in CRAM ({_clock.monotonic() - self.t0:.0f} s)'
      return Status.RUNNING
    self.result = r
    v = r.get('value')
    if r.get('ok') and isinstance(v, dict) and v.get('ok') is False:
      r['ok'], r['error'] = False, v.get('error')
    ok = bool(r.get('ok'))
    if ok:
      _live_note(v, self.name)
    if ok and self.on_result is not None and self.on_result(r) is False:
      ok = False
    self.feedback_message = 'done' if ok else (r.get('error') or 'failed').splitlines()[0][:200]
    return Status.SUCCESS if ok else Status.FAILURE


# ---- plans (public/js/cram/play.js) ----

def cram_snapshot():
  """The lobby's things and state now, as lobby_cram.plan takes them (JSON)."""
  return str(lobby_js.cram_snapshot())


_planning = set()  # the CramPlans' cells running (CramSync waits)


class CramPlan(py_trees.behaviour.Behaviour):
  """CRAM plans for `robot` (one CRAM drives, e.g. GARMI's 'r5') from the
  lobby's state of this moment (lobby_cram.plan): the function `make` of the
  CRAM kernel (e.g. of a demo's .cram.py) gives the plan, called with `args`
  and `kwargs` (one that is a function here: called as it starts, its value
  sent), then it is played here (play=False: only planned). RUNNING
  meanwhile; SUCCESS once it has played, FAILURE if CRAM finds no plan (what
  it did till a plan failed part way is played, then FAILURE). .result: the
  plan (held: what the robot holds after, in CRAM's world); on_result(result),
  if given, is called with it. held: the objects (the lobby's names; or a function
  giving them) the robot holds in the lobby: CRAM's holds them too
  (lobby_cram.plan's held)."""

  def __init__(self, name, robot, make, *args, play=True, on_result=None, held=None, **kwargs):
    super().__init__(name)
    self.robot, self.make, self.args, self.kwargs, self.held = robot, make, args, kwargs, held
    self.play, self.on_result = play, on_result
    self.result, self.replay = None, None

  def initialise(self):
    val = lambda v: v() if callable(v) else v
    robot = val(self.robot)
    code = cram_call('plan', cram_snapshot(), robot, self.make, [val(a) for a in self.args],
                     {k: val(v) for k, v in self.kwargs.items()}, held=list(val(self.held) or []))
    self.job, self.result, self.replay, self.t0, self.robot_now = cram_run(code), None, None, _clock.monotonic(), robot
    _planning.add(self.job)

  def update(self):
    if self.replay is None:
      r = cram_result(self.job)
      secs = _clock.monotonic() - self.t0
      if r is None:
        self.feedback_message = f'CRAM plans ({secs:.0f} s)'
        return Status.RUNNING
      _planning.discard(self.job)
      v = r.get('value') if isinstance(r.get('value'), dict) else {}
      if not (r.get('ok') and v.get('ctrl')):
        self.feedback_message = f'CRAM, after {secs:.0f} s: ' + str(v.get('error') or r.get('error')).strip()[:300]
        print(f'{self.name}: {self.feedback_message}')
        return Status.FAILURE
      self.result = v
      print(f"{self.name}: planned in {secs:.1f} s, {len(v['ctrl'])} steps of {v['dt']} s"
            + ('' if v.get('ok') else f" (failed part way: {v.get('error')})"))
      if self.on_result is not None:
        self.on_result(v)
      if not self.play:
        return Status.SUCCESS if v.get('ok') else Status.FAILURE
      self.replay = lobby_js.cram_play(str(self.robot_now), json.dumps(v))
    s = json.loads(lobby_js.cram_play_state(self.replay))
    self.feedback_message = s.get('message') or s['phase']
    if s['phase'] == 'running':
      return Status.RUNNING
    lobby_js.cram_play_stop(self.replay)
    self.replay = -1  # (played)
    if s['phase'] != 'done':
      self.feedback_message = f"the replay {s['phase']}: {s.get('error')}"
      return Status.FAILURE
    return Status.SUCCESS if self.result.get('ok') else Status.FAILURE

  def terminate(self, new_status):
    _planning.discard(getattr(self, 'job', None))
    if self.replay not in (None, -1) and new_status == Status.INVALID:
      lobby_js.cram_play_stop(self.replay)
      self.replay = None


class CramSync(py_trees.behaviour.Behaviour):
  """CRAM's world kept as the lobby's (lobby_cram.sync), for the cramera viewer
  following it: a snapshot sent every `period` s (wall) at most, once the last
  one's reply is in, none while a CramPlan plans (it goes on as the plan plays: held
  objects CRAM loses meanwhile its next plan's held gives back). Always RUNNING (run it in a
  Parallel beside the steps).

  Each sync's times (ms) are kept in .timings (the last `keep`), their means over the
  last `mean` shown as its feedback and printed every `report` s (None: not printed):
  cycle (from one sync's start to the next's), snapshot (the lobby's state taken, in
  the page), net (the kernel's round trip but CRAM's part: the network to the Binder
  session and back, Jupyter's messages), cram (lobby_cram.sync, its parts: parse,
  build, joints, free, bases, objects, notify), wait (its reply in till the tree's next
  tick looks; the tree ticks every 0.1 s of simulated time), held (from then till the
  next sync is sent: `period` not over yet, a CramPlan planning)."""

  def __init__(self, name='CRAM sync', period=0.2, report=10.0, mean=20, keep=10000):
    super().__init__(name)
    self.period, self.report, self.mean = period, report, mean
    self.timings = collections.deque(maxlen=keep)

  def initialise(self):
    self.job, self.t, self.n, self.t0, self.ms = None, 0.0, 0, _clock.monotonic(), None
    self.sent, self.snap_ms, self.reported = None, 0.0, _clock.monotonic()

  def means(self, last=None):
    """The mean of each time over the last `last` syncs (all kept: None): {name: ms}."""
    rows = list(self.timings)[-last:] if last else list(self.timings)
    keys = dict.fromkeys(k for r in rows for k in r if k != 'read')
    return {k: sum(r[k] for r in rows if k in r) / sum(k in r for r in rows) for k in keys}

  def summary(self, last=None):
    m = self.means(last)
    if not m:
      return 'no sync yet'
    parts = ', '.join(f'{k[5:]} {v:.0f}' for k, v in m.items() if k.startswith('cram.') and v >= 0.5)
    return (f'{1000 / m["cycle"]:.1f}/s: cycle {m["cycle"]:.0f} ms = snapshot {m["snapshot"]:.0f}'
            f' + net {m["net"]:.0f} + CRAM {m["cram"]:.0f}' + (f' ({parts})' if parts else '')
            + f' + tick wait {m["wait"]:.0f} + held {m.get("held", 0):.0f}' if 'cycle' in m else
            f'snapshot {m["snapshot"]:.0f} + net {m["net"]:.0f} + CRAM {m["cram"]:.0f} + tick wait {m["wait"]:.0f} ms')

  def update(self):
    now = _clock.monotonic()
    if self.job is not None:
      r = cram_result(self.job)
      if r is None:
        return Status.RUNNING
      self.job = None
      v = r.get('value') if isinstance(r.get('value'), dict) else {}
      if r.get('ok') and v.get('ok'):
        self.n, self.ms = self.n + 1, v.get('ms')
        tm, cram = r.get('timing') or {}, float(v.get('ms') or 0.0)
        row = {'snapshot': self.snap_ms, 'net': tm.get('run', 0.0) - cram, 'cram': cram, 'wait': tm.get('wait', 0.0)}
        row.update({f'cram.{k}': float(x) for k, x in (v.get('parts') or {}).items()})
        row['read'] = now
        if 'cram.build' not in row:  # (a world built anew: not a sync's usual time)
          self.timings.append(row)
        notes = v.get('notes') or {}
        if notes != getattr(self, 'last_notes', {}):  # (what CRAM's world left out: each new set once)
          self.last_notes = notes
          for k, why in notes.items():
            print(f'{self.name}: {k} not in CRAM\'s world: {why}')
      else:
        self.feedback_message = 'failed: ' + str(v.get('error') or r.get('error'))[:200]
        err = (str(v.get('error') or r.get('error')), v.get('where'))
        if err != getattr(self, 'last_error', None):  # (each new error once: the sync goes on every period)
          self.last_error = err
          print(f'{self.name} failed: {err[0]}' + (f'\n{err[1]}' if err[1] else ''))
    if _planning or now - self.t < self.period:
      return Status.RUNNING
    if self.sent is not None and self.timings and 'cycle' not in self.timings[-1]:
      last = self.timings[-1]
      last['cycle'] = 1000 * (now - self.sent)  # (the last sync's start to this one's)
      last['held'] = 1000 * (now - last.pop('read', now))
    t0 = _clock.perf_counter()
    snap = cram_snapshot()
    self.snap_ms = 1000 * (_clock.perf_counter() - t0)
    self.job, self.t, self.sent = cram_run(cram_call('sync', snap)), now, now
    if self.timings:
      self.feedback_message = self.summary(self.mean)
    if self.report and now - self.reported >= self.report and self.timings:
      self.reported = now
      print(f'{self.name}: {self.summary(self.mean)}')
    return Status.RUNNING

  def terminate(self, new_status):
    self.job = None


def set_policy(robot, policy_id):
  """Switches `robot`'s walking policy (as the Teleop panel's Model), e.g.
  'microduck-official'; '' switches it off. It takes a moment (loading)."""
  lobby_js.set_policy(str(robot), str(policy_id or ''))


def policy(robot):
  """The id of `robot`'s policy that is on, or None."""
  return lobby_js.policy(str(robot))


def active_skill(robot):
  """The skill of `robot`'s policy running now ('walk', 'kick_right'...), or None."""
  return lobby_js.active_skill(str(robot))


# ---- for pybt.js ----

def _rows(root):
  """The tree view's rows: (depth, class, name, status, feedback) depth first."""
  out = []

  def walk(b, depth):
    out.append((depth, type(b).__name__, b.name, b.status.value.lower(), b.feedback_message or ''))
    for c in b.children:
      walk(c, depth + 1)
  walk(root, 0)
  return out


def _check(source):
  """A syntax error of `source`: (line, column, message), or None."""
  try:
    compile(source, '<tree>', 'exec')
  except SyntaxError as err:
    return (err.lineno or 1, err.offset or 1, err.msg)
  return None
