# CRAM plans for GARMI, a person teleoperates a G1 (in VR): in an L-shaped kitchen, a
# coraplex bowl lies in the top drawer of the drawer stack at its long side's right end; a
# wooden tray with a hand hole in each end lies on a white table some way off. At the
# table's other side stands AICOR's TIAGo, teleoperated (in VR) too. The person, as the
# G1, lifts the tray off the table and carries it to the kitchen, beside GARMI; GARMI,
# by CRAM, opens the drawer, takes the bowl out, puts it on the tray the G1 holds and
# shuts the drawer. First, though, GARMI picks a second bowl, dropped onto the worktop over
# the drawer stack as it is spawned, with its left hand, and holds it meanwhile.
# (ROBOT = "pr2": the PR2 does it in GARMI's place.)
#
# Each of GARMI's steps is a lobby.CramPlan: CRAM's world brought to the lobby's state of
# that moment (whatever is spawned: the G1 and TIAGo too, kept clear of), the plan made
# by this demo's CRAM side (cram_actions.cram.py: park, open_container, close_container,
# pick, place; each one-armed one by the hand its arm="left"/"right" names), played back here. Its outcome is checked here (Opened, Check, OnTray),
# a step tried again if it fails (TRIES); the arms parked only before the drawer's steps and at the end. Every pose is in the world's
# frame; the kitchen's things (the drawer, the bowl in it) follow KITCHEN.
import math
import time as _clock
import py_trees
from py_trees.common import Status
import lobby

KITCHEN_MODEL = "mjcf_assets/objects/private_meshes/l_kitchen_appliances/l_kitchen_appliances.xml"  # (2.6 m along x, its front its -y
# side; its return, 1.72 m, at its -x end, out towards -y)
TABLE = "mjcf_assets/environments/custom/white_table/white_table.xml"  # (80 x 80 cm)
TRAY = "mjcf_assets/objects/custom/wooden_tray/wooden_tray.xml"  # (32 x 44 cm, the hand holes in its ends: its y axis;
                             # its long sides at -x, +x: CRAM's robots come at an object from its -x side)
BOWL = "mjcf_assets/objects/aicor/coraplex_bowl/coraplex_bowl.xml"  # (14 cm across, 6.7 cm high, its origin its bottom)
GARMI = "mjcf_assets/robots/aicor/garmi_planar/garmi_planar.xml"  # (its base on planar joints: no wheel slip; two FR3 arms)
PR2 = "mjcf_assets/robots/aicor/pr2/pr2.xml"  # (IAI's PR2, its base planar)
G1 = "unitree_g1_with_hands"  # (menagerie's, Dex3 hands)
TIAGO = "mjcf_assets/robots/aicor/tiago/tiago.xml"  # (AICOR's TIAGo, its base planar; teleoperated in VR)
TOP = 0.725                  # the white table's top (m)

KITCHEN = (0.0, 0.0, 0.0)    # the kitchen: x, y, yaw (its front, the drawers' fronts, towards its -y)
# in the kitchen's frame: the drawer stack's top drawer (its slide along -y, 0 to 34.5 cm out), its floor's top
# (m over the floor), what is inside it (across x: +-15.7 cm; along y, shut: 28.6 to 74.6 cm), its handle
DRAWER = "l_kitchen_appliances_b4_top_drawer_joint"
DRAWER_X, DRAWER_FLOOR = 1.1, 0.6961
# the bowl in the drawer (kitchen frame, the drawer shut): at its front, so with the drawer out (34.5 cm) all of
# it is clear of the worktop's front (y 0.2475) and can be lifted out (the worktop over the drawer 5.5 cm above
# the bowl's rim)
BOWL_IN_DRAWER = (DRAWER_X, 0.45)
WORKTOP = 0.86               # the worktop's top (kitchen frame: y 0.2475 to 0.8475 over the drawer stack)
BOWL2_ON_WORKTOP = (DRAWER_X, 0.35)  # the second bowl (kitchen frame), spawned DROP over the worktop: it falls onto it
DROP = 0.35                  # m
BOWL2_PUT = (-0.8, 0.0, 0.86)  # where GARMI puts the worktop's bowl down after the pick (world: x, y, the surface's height)
PUT_NEAR = (0.08, 0.03)      # m: a bowl put down this near there (across, its bottom over the surface)
GARMI_AT = (1.1, -1.05, math.pi / 2)  # x, y, yaw: before the drawer stack, facing it (the drawer out to y -0.08; its
                                       # base 0.8 x 0.6 m, its front some 40 cm before its origin; its hands, as spawned, 85 cm: 12 cm short of the drawer out)
TABLE_AT = (0, -5, 0.0)          # the white table, some 4 m from GARMI
TRAY_AT = (TABLE_AT[0], TABLE_AT[1] + 0.24, math.pi / 2)  # on the table, turned: its handles along x (the G1's left and
                                                          # right), its -x side (where GARMI comes from) at -y
G1_AT = (TABLE_AT[0], TABLE_AT[1] + 0.85, -math.pi / 2)  # before the table's +y edge, facing it (-y)
TIAGO_AT = (TABLE_AT[0] - 1, TABLE_AT[1], 0.0)  # before the table's -x edge, facing it (+x)
# the robots people teleoperate (in VR), CRAM's GARMI keeping clear of them: the lobby's name, model, where it stands
TELEOP = (("g1", G1, G1_AT), ("tiago", TIAGO, TIAGO_AT))
NOSLIP = 10                  # the noslip post-pass's iterations (a held thing slips less)
TIMESTEP = 0.005             # s: the physics' step
CONE = "pyramidal"           # the friction cone
SYNC = 60                    # a server's world: its states a second
DRAWER_BODY = DRAWER.removesuffix("_joint")

# DOOR = "l_kitchen_appliances_w3_glass_door_joint"  # the wall cabinet's door over the drawer stack (a hinge, 0 to 1.92 rad; its handle 1.45 m up)
DOOR = "l_kitchen_appliances_w4_door_joint"  # the wall cabinet's door over the drawer stack (a hinge, 0 to 1.92 rad; its handle 1.45 m up)
DOOR_OPENED = 1.0            # rad: the door open this far (CRAM opens it to its upper limit)  # (CRAM's body of the drawer: what the bowl lies in)
TRIES = 5                    # an opening, a pick, a place at most this many times
TRAVEL = 0.345               # m: the drawer's travel
CLOSED = 0.03                # m: the drawer out no more than this: shut (CRAM's CloseAction pushes it to 1 cm out)
OPENED = 0.7                 # the drawer out this share of its travel: open
LIFTED = 0.05                # m: an object in a hand (ROBOTS' held near it) and this much over where it lay at first (checked right after the pick:
                             # CRAM's pick lifts it only some 3 cm, the bowl hanging tilted from its rim, its middle less)
WAIT_FOR_G1 = True          # False: no waiting for the G1 to bring the tray: GARMI drives to it where it lies (on the
                             # white table, some 4 m off) and puts the bowl on it there (to try the place alone)
TRAY_NEAR = 1.5              # m: the tray this near GARMI's base (across the floor) for the place
TRAY_STILL = 1.0             # s (simulated): and still this long (moving less than TRAY_REST a tick)
TRAY_REST = 0.003            # m
TRAY_FLOOR = 0.012           # m: the tray's floor over its body's origin (its board's top)
BOWL_ORIGIN = 0.0325         # m: the bowl's free body over its bottom
PICK_LIFT = 0.2              # m: the pick's hand rises this much with the object after the grasp (cram_actions.cram.py pick's lift; CRAM's default 0.1)
PLACE_ABOVE = 0.2            # m: the place's pre-place, GARMI's TCP this far over where it lets the bowl go (clear of the
                             # tray's 11 cm end boards and the G1's hands), coming straight down from there (coraplex's: 0.1)
ON_TRAY = (0.09, 0.15, 0.03)  # m: the bowl on the tray, its middle this near the tray's (along its x, its y) and its bottom
                             # this near the tray's floor
CHECK_WAIT = 3.0             # s (simulated): the tree waits this long after each check (its log seen)
LIVE_SYNC = 0.05              # s (wall): CRAM's world taken to the lobby's state this often at most (lobby.CramSync: the
                             # cramera viewer following the lobby); None: only as each step is planned
ROBOT = "garmi"               # the robot CRAM drives: "garmi" or "pr2" (where GARMI stands: GARMI_AT)
# each: its model, its hands' bodies {hand: its finger's joint}, how far a finger is out closed on something (GARMI's:
# m, 0 closed on nothing, 0.04 open; the PR2's: rad, 0.548 open), an object this near a hand's body held
ROBOTS = {
    "garmi": dict(model=GARMI, hands={"left_fr3_hand": "left_fr3_finger_joint1", "right_fr3_hand": "right_fr3_finger_joint1"},
                  gripping=(0.0005, 0.036), held=0.25),
    "pr2": dict(model=PR2, hands={"r_gripper_palm_link": "r_gripper_l_finger_joint", "l_gripper_palm_link": "l_gripper_l_finger_joint"},
                gripping=(0.005, 0.5), held=0.35),  # (its palm 18 cm behind its tool frame)
}

SAVE_AS = f"{ROBOT}_handover"       # the live recording saved as this scene and the time (garmi_tray_1203_154210) once GARMI's
                             # last step is done, or one failed for good (garmi_tray_failed_<time>); None: not saved

plan = {}                    # the lobby's names: "kitchen", "table", "tray", "bowl", "bowl2" (the worktop's), "robot" (ROBOT), "g1", "tiago"
state = {}                   # "lay": where each lay at first


def kitchen(x, y, z=0.0):
    """A point (x, y, z) of the kitchen's frame in the world's."""
    kx, ky, kyaw = KITCHEN
    c, s = math.cos(kyaw), math.sin(kyaw)
    return kx + c * x - s * y, ky + s * x + c * y, z


def things():
    bx, by, _ = kitchen(*BOWL_IN_DRAWER)
    return [(KITCHEN_MODEL, *KITCHEN, 0.0),
            (TABLE, *TABLE_AT, 0.0),
            (TRAY, *TRAY_AT, TOP),
            (BOWL, bx, by, KITCHEN[2], DRAWER_FLOOR + 0.002),
            (BOWL, *kitchen(*BOWL2_ON_WORKTOP)[:2], KITCHEN[2], WORKTOP + DROP),
            (ROBOTS[ROBOT]["model"], *GARMI_AT, 0.0),
            *[(model, *at, 0.0) for _, model, at in TELEOP]]


def obj_pose(name):
    b = lobby.body(f"{plan[name]}/{'root' if name.startswith('bowl') else 'wooden_tray'}")  # (a library object's free body)
    return [b["x"], b["y"], b["z"], *b["quat"]]


def joints(of, bodies=None):
    return {j["name"].split("/")[-1]: j["qpos"] for bd in lobby.inspect(plan[of], bodies)["bodies"]
            for j in bd.get("joints", []) if isinstance(j.get("qpos"), (int, float))}  # (1-DoF joints)


def hand_off(name):
    """How far the object `name` is from GARMI's nearer hand (m)."""
    p = obj_pose(name)[:3]
    return min(math.dist(p, [b["x"], b["y"], b["z"]]) for b in (lobby.body(f"{plan['robot']}/{h}") for h in ROBOTS[ROBOT]["hands"]) if b)


def in_hand(name):
    """Whether the object `name` is in a hand here: a hand `held` of it closed on something
    (its finger `gripping` out), however high (CRAM's pick lifts it only some 3 cm)."""
    p, q, R = obj_pose(name)[:3], joints("robot"), ROBOTS[ROBOT]
    for h, fj in R["hands"].items():
        b = lobby.body(f"{plan['robot']}/{h}")
        f = q.get(fj, 0.0)
        if b and math.dist(p, [b["x"], b["y"], b["z"]]) <= R["held"] and R["gripping"][0] < f < R["gripping"][1]:
            return True
    return False


def tray_frame():
    """The tray as the lobby has it: its middle (x, y), its floor's height and its yaw."""
    t = obj_pose("tray")
    qw, qx, qy, qz = t[3:7]
    return t[0], t[1], t[2] + TRAY_FLOOR, math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))


def on_tray():
    """Where the bowl goes on the tray now (its free body's x, y, z): the tray's middle, on its floor."""
    x, y, floor, _ = tray_frame()
    return x, y, floor + BOWL_ORIGIN


def drawer():
    """The drawer's body, by the lobby's name ("r1/<its body>")."""
    return f"{plan['kitchen']}/{DRAWER_BODY}"


def step(name, make, *args, **kwargs):
    """A step: CRAM plans it from the lobby's state now (`make`: cram_actions.cram.py's), the lobby plays it back."""
    return lobby.CramPlan(name, lambda: plan["robot"], make, *args,
                          held=lambda: [plan[o] for o in ("bowl", "bowl2") if in_hand(o)], **kwargs)


def save(failed=False):
    """The live recording saved (lobby_cram.save) as SAVE_AS and the time; a failed save only its message."""
    def cell():
        at = _clock.strftime('%m%d_%H%M%S')
        return lobby.cram_call("save", f"{SAVE_AS}_{'failed_' if failed else ''}{at}", task=f"handover_{'failed_' if failed else ''}{at}", robot=ROBOT)

    def saved(r):
        v = r.get("value") or {}
        print(f"the recording saved as the scene {v.get('scene')} ({v.get('frames')} frames)")
    return py_trees.decorators.FailureIsSuccess(
        "save the recording (a failed save: its message)",
        lobby.CramRun("save the recording" + (" (a step failed)" if failed else ""), cell, on_result=saved))


def open_viewer(_state):
    """The session's cramera viewer (following CRAM's world live) in a popup, once per page."""
    url = lobby.cram_live_url()
    if url and lobby.open_url(url, popup=True, once=True) is False:
        print(f"the browser blocked the popup (allow popups for this page): {url}")


class Ready(py_trees.behaviour.Behaviour):
    """Notes the names, sets noslip, the cone and the timestep (a server's world:
    the sync rate too, for everyone there), switches GARMI's IK off (its joints are
    CRAM's) and its base controller off (CRAM's plans set its base's joints' targets). The teleoperated robots' (G1, TIAGo) controllers are left as they are (the people's, in VR)."""

    def update(self):
        plan.update(zip(("kitchen", "table", "tray", "bowl", "bowl2", "robot", *(t[0] for t in TELEOP)), spawn.names))
        ph = lobby.physics()
        want = dict(noslip_iterations=NOSLIP, cone=CONE, timestep=TIMESTEP, **({"stateHz": SYNC} if lobby.networked() else {}))
        if any(ph.get(k) != v if isinstance(v, str) else abs((ph.get(k) or 0) - v) > 1e-9 for k, v in want.items()):
            lobby.physics(**want)
            self.feedback_message = "physics…"
            return Status.RUNNING  # (a new timestep rebuilds the world: looked at again next tick)
        g = plan["robot"]
        c = lobby.controllers(g) or {}
        todo = [(k, on) for k, on in (("ik", False), ("base", False)) if bool(c.get(k)) != on]
        for k, on in todo:
            lobby.set_controller(g, k, on)
        if todo:
            self.feedback_message = ", ".join(f"{k} {'on' if on else 'off'}" for k, on in todo) + "…"
            return Status.RUNNING
        state["lay"] = {n: obj_pose(n) for n in ("bowl", "bowl2", "tray")}  # (where they lie: Check's)
        print("the scene:", ", ".join(f"{k} {v}" for k, v in plan.items()))
        return Status.SUCCESS


class Check(py_trees.behaviour.Behaviour):
    """A pick's outcome in the lobby, right after it (the hand lifted PICK_LIFT): `obj` in a hand
    (ROBOTS' held of it, `lifted` over where it lay at first), and the drawer how far out. FAILURE
    else. Its outcome held CHECK_WAIT s (simulated) before it is given (its log seen)."""

    def __init__(self, name, obj, lifted=LIFTED):
        super().__init__(name)
        self.obj, self.lifted = obj, lifted

    def initialise(self):
        self.outcome = self.t = None

    def update(self):
        if self.outcome is None:
            self.outcome, self.t = self.check(), lobby.time()
        if lobby.time() - self.t < CHECK_WAIT:
            return Status.RUNNING
        return self.outcome

    def check(self):
        o = obj_pose(self.obj)
        off, up = hand_off(self.obj), o[2] - state["lay"][self.obj][2]
        ok = in_hand(self.obj) and up >= self.lifted
        self.feedback_message = (f"the {self.obj} {off * 100:.0f} cm from the hand, {up * 100:+.0f} cm; "
                                 f"the drawer {joints('kitchen').get(DRAWER, 0) * 100:.0f} cm out")
        print(f"{self.name}: {'ok' if ok else 'failed'}: {self.feedback_message}")
        return Status.SUCCESS if ok else Status.FAILURE


class Opened(py_trees.behaviour.Behaviour):
    """Whether the drawer is out OPENED of its travel here (shut: out no more than CLOSED):
    SUCCESS so, else FAILURE. Its outcome held CHECK_WAIT s (simulated) when it is a check
    (its log seen)."""

    def __init__(self, name, wait=0.0, shut=False):
        super().__init__(name)
        self.wait, self.shut = wait, shut

    def initialise(self):
        self.outcome = self.t = None

    def update(self):
        if self.outcome is None:
            d = joints("kitchen").get(DRAWER, 0.0)
            ok = d <= CLOSED if self.shut else d >= OPENED * TRAVEL
            self.outcome, self.t = Status.SUCCESS if ok else Status.FAILURE, lobby.time()
            self.feedback_message = f"the drawer {d * 100:.0f} cm out"
            if self.wait:
                print(f"{self.name}: {'ok' if self.outcome == Status.SUCCESS else 'failed'}: {self.feedback_message}")
        if lobby.time() - self.t < self.wait:
            return Status.RUNNING
        return self.outcome


class DoorOpened(py_trees.behaviour.Behaviour):
    """Whether the door (DOOR) is open DOOR_OPENED here: SUCCESS so, else FAILURE. Its
    outcome held `wait` s (simulated) when it is a check (its log seen)."""

    def __init__(self, name, wait=0.0):
        super().__init__(name)
        self.wait = wait

    def initialise(self):
        self.outcome = self.t = None

    def update(self):
        if self.outcome is None:
            a = joints("kitchen").get(DOOR, 0.0)
            self.outcome, self.t = Status.SUCCESS if a >= DOOR_OPENED else Status.FAILURE, lobby.time()
            self.feedback_message = f"the door open {math.degrees(a):.0f}°"
            if self.wait:
                print(f"{self.name}: {'ok' if self.outcome == Status.SUCCESS else 'failed'}: {self.feedback_message}")
        if lobby.time() - self.t < self.wait:
            return Status.RUNNING
        return self.outcome


class WaitForTray(py_trees.behaviour.Behaviour):
    """Waits, as long as it takes, for the tray (the G1's, teleoperated) off the table,
    within TRAY_NEAR of GARMI's base (across the floor) and still for TRAY_STILL s."""

    def initialise(self):
        self.last, self.since = None, None

    def update(self):
        now, t, g = lobby.time(), obj_pose("tray"), lobby.pose(plan["robot"])
        tb = lobby.pose(plan["table"])
        off_table = t[2] > TOP + 0.03 or max(abs(t[0] - tb["x"]), abs(t[1] - tb["y"])) > 0.45
        d = math.hypot(t[0] - g["x"], t[1] - g["y"])
        still = self.last is not None and math.dist(t[:3], self.last[:3]) < TRAY_REST
        self.last = t
        if not (off_table and d <= TRAY_NEAR and still):
            self.since = None
            self.feedback_message = (f"the tray {d:.1f} m from GARMI" + ("" if off_table else ", on the table")
                                     + ("" if still or not off_table else ", moving"))
            return Status.RUNNING
        self.since = self.since if self.since is not None else now
        if now - self.since < TRAY_STILL:
            self.feedback_message = f"the tray {d:.2f} m from GARMI, still {now - self.since:.1f} s"
            return Status.RUNNING
        print(f"the tray {d:.2f} m from GARMI, at {[round(v, 3) for v in t[:3]]}: the bowl goes on it")
        return Status.SUCCESS


class OnTray(py_trees.behaviour.Behaviour):
    """A place's outcome in the lobby, right after it (the hand gone up, open): the bowl on the
    tray (its middle ON_TRAY of the tray's, along its x and its y; its bottom on the
    tray's floor: not hanging from a hand parked). FAILURE else. Its outcome held CHECK_WAIT s."""

    def initialise(self):
        self.outcome = self.t = None

    def update(self):
        if self.outcome is None:
            self.outcome, self.t = self.check(), lobby.time()
        if lobby.time() - self.t < CHECK_WAIT:
            return Status.RUNNING
        return self.outcome

    def check(self):
        b = obj_pose("bowl")
        x, y, floor, yaw = tray_frame()
        c, s_ = math.cos(yaw), math.sin(yaw)
        ax, ay = c * (b[0] - x) + s_ * (b[1] - y), -s_ * (b[0] - x) + c * (b[1] - y)
        up = b[2] - BOWL_ORIGIN - floor
        ok = abs(ax) <= ON_TRAY[0] and abs(ay) <= ON_TRAY[1] and abs(up) <= ON_TRAY[2]
        self.feedback_message = (f"the bowl {ax * 100:+.0f}, {ay * 100:+.0f} cm from the tray's middle, its bottom "
                                 f"{up * 100:+.1f} cm over its floor")
        print(f"{self.name}: {'ok' if ok else 'failed'}: {self.feedback_message}")
        return Status.SUCCESS if ok else Status.FAILURE


class Placed(py_trees.behaviour.Behaviour):
    """A place's outcome in the lobby, right after it: `obj` out of the hands, its middle
    PUT_NEAR[0] of `at` across, its bottom PUT_NEAR[1] of `at`'s height. FAILURE else.
    Its outcome held CHECK_WAIT s."""

    def __init__(self, name, obj, at):
        super().__init__(name)
        self.obj, self.at = obj, at

    def initialise(self):
        self.outcome = self.t = None

    def update(self):
        if self.outcome is None:
            self.outcome, self.t = self.check(), lobby.time()
        if lobby.time() - self.t < CHECK_WAIT:
            return Status.RUNNING
        return self.outcome

    def check(self):
        b, (x, y, z) = obj_pose(self.obj), self.at
        off, up = math.hypot(b[0] - x, b[1] - y), b[2] - BOWL_ORIGIN - z
        ok = not in_hand(self.obj) and off <= PUT_NEAR[0] and abs(up) <= PUT_NEAR[1]
        self.feedback_message = f"the {self.obj} {off * 100:.0f} cm from there, its bottom {up * 100:+.1f} cm over it"
        print(f"{self.name}: {'ok' if ok else 'failed'}: {self.feedback_message}")
        return Status.SUCCESS if ok else Status.FAILURE


class Held(py_trees.behaviour.Behaviour):
    """Whether `obj` is picked up already, by the lobby (in_hand; CRAM's hand made to hold
    it too as each step is planned: step's held): SUCCESS so (not picked again, from
    the hand: a pick whose check failed only by its height), else FAILURE."""

    def __init__(self, obj):
        super().__init__(f"{obj} held already?")
        self.obj = obj

    def update(self):
        held = in_hand(self.obj)  # (the lobby's say: a step's plan has CRAM's hand hold it too, step's held)
        self.feedback_message = "yes" if held else "no"
        print(f"{self.name} {self.feedback_message}")  # (kept in the log: the tree moves on at once)
        return Status.SUCCESS if held else Status.FAILURE


def open_drawer(arm="right"):
    """The drawer opened (CRAM's MoveAndOpenAction) by the `arm` hand, parked first, again if
    it is not out OPENED of its travel (TRIES); nothing done if it is already."""
    return py_trees.composites.Selector("the drawer open", memory=True, children=[
        Opened("the drawer open already?"),
        py_trees.decorators.Retry(f"open the drawer ({arm} hand), again if it fails", py_trees.composites.Sequence(
            "park, open the drawer", memory=True, children=[
                step("park", "park"), step("open the drawer", "open_container", drawer, arm=arm), Opened("open the drawer: check", wait=CHECK_WAIT)]), TRIES)])


def open_door(arm="right"):
    """The door (DOOR) opened (CRAM's MoveAndOpenAction by its handle) by the `arm` hand
    ("left", "right"), again if it is not out DOOR_OPENED (TRIES); nothing done if it is already."""
    door = lambda: f"{plan['kitchen']}/{DOOR.removesuffix('_joint')}"
    return py_trees.composites.Selector("the door open", memory=True, children=[
        DoorOpened("the door open already?"),
        py_trees.decorators.Retry(f"open the door ({arm} hand), again if it fails", py_trees.composites.Sequence(
            "open the door, check", memory=True, children=[
                step("open the door", "open_container", door, arm=arm), DoorOpened("open the door: check", wait=CHECK_WAIT)]), TRIES)])


def close_drawer(arm="right"):
    """The drawer pushed shut (CRAM's CloseAction by its handle) by the `arm` hand,
    parked first, again if it is still out more than CLOSED (TRIES); then parked."""
    return py_trees.composites.Sequence("the drawer shut, parked", memory=True, children=[
        py_trees.composites.Selector("the drawer shut", memory=True, children=[
            Opened("the drawer shut already?", shut=True),
            py_trees.decorators.Retry(f"close the drawer ({arm} hand), again if it fails", py_trees.composites.Sequence(
                "park, close the drawer", memory=True, children=[
                    step("park", "park"), step("close the drawer", "close_container", drawer, arm=arm),
                    Opened("close the drawer: check", wait=CHECK_WAIT, shut=True)]), TRIES)]),
        step("park", "park")])


def take_out(obj, arm="right", lifted=LIFTED):
    """`obj` picked up by the `arm` hand (not if it is held already: Held), then checked
    (Check: `lifted` over where it lay), again if it fails (TRIES): each try looks whether
    it is held already first. No park before or after (the next step's plan starts from
    the arms as they are)."""
    return py_trees.decorators.Retry(f"take {obj} ({arm} hand), again if it fails", py_trees.composites.Sequence(
        f"pick {obj}, check", memory=True, children=[
            py_trees.composites.Selector(f"{obj} picked up", memory=True, children=[
                Held(obj), step(f"pick {obj}", "pick", lambda: plan[obj], lift=PICK_LIFT, arm=arm)]),
            Check(f"pick {obj}: check", obj, lifted)]), TRIES)


def onto_tray(obj, arm="right"):
    """`obj` (held in the `arm` hand) put on the tray once the G1 holds it near and still
    (WaitForTray), then checked (OnTray), again if it fails (TRIES). No park after."""
    return py_trees.decorators.Retry(f"{obj} onto the tray ({arm} hand), again if it fails", py_trees.composites.Sequence(
        f"wait for the tray, place {obj}, check", memory=True, children=[
            py_trees.composites.Selector(f"{obj} put down", memory=True, children=[
                py_trees.decorators.Inverter(f"{obj} not held?", Held(obj)),  # (put down already: checked again)
                py_trees.composites.Sequence(f"wait for the tray, place {obj}", memory=True, children=[
                    *([WaitForTray("wait for the tray (the G1's)")] if WAIT_FOR_G1 else []), step(f"place {obj}", "place", lambda: plan[obj], on_tray, above=PLACE_ABOVE, arm=arm)])]),
            OnTray(f"place {obj}: check")]), TRIES)


def put_down(obj, at, arm="right"):
    """`obj` (held in the `arm` hand) put down at `at` (x, y, the surface's height), then
    checked (Placed), again if it fails (TRIES). No park after."""
    target = (at[0], at[1], at[2] + BOWL_ORIGIN)  # (its free body's)
    return py_trees.decorators.Retry(f"{obj} put down ({arm} hand), again if it fails", py_trees.composites.Sequence(
        f"place {obj}, check", memory=True, children=[
            py_trees.composites.Selector(f"{obj} put down", memory=True, children=[
                py_trees.decorators.Inverter(f"{obj} not held?", Held(obj)),  # (put down already: checked again)
                step(f"place {obj}", "place", lambda: plan[obj], target, above=PLACE_ABOVE, arm=arm)]),
            Placed(f"place {obj}: check", obj, at)]), TRIES)


tasks = py_trees.composites.Sequence("GARMI's steps", memory=True, children=[
    # open_door(arm="left"),       # (opens the wall cabinet's door over the drawer stack)
    open_door(arm="right"),       # (opens the wall cabinet's door over the drawer stack)
    take_out("bowl2", "left"),  # (GARMI picks the worktop's bowl)
    put_down("bowl2", BOWL2_PUT, "left"),  # (and puts it down at BOWL2_PUT)
    open_drawer(),     # (GARMI opens the drawer)
    take_out("bowl"),  # (and takes the bowl out)
    onto_tray("bowl"),  # (and puts it on the tray the G1 holds)
    close_drawer(),     # (and shuts the drawer)
])
# the recording saved after the last step, and also when a step fails for good (the tree then fails)
steps = py_trees.composites.Selector("GARMI's steps, the recording saved", memory=True, children=[
    py_trees.composites.Sequence("GARMI's steps, save", memory=True, children=[tasks, save()]),
    # py_trees.composites.Sequence("a step failed: save, fail", memory=True, children=[
    #     save(failed=True), py_trees.behaviours.Failure("a step failed")]),
]) if SAVE_AS else tasks
spawn = lobby.Spawn("kitchen, table, tray, two bowls, GARMI, G1 and TIAGo", things)
root = py_trees.composites.Sequence("GARMI (CRAM); G1, TIAGo (teleoperated): the bowl onto the tray", memory=True, children=[
    spawn,
    lobby.Cram(restart=True, on_ready=open_viewer, load="behaviors/cram_actions.cram.py"),  # (a fresh CRAM kernel)
    Ready("Ready"),
    lobby.Wait(1.0),  # (the bowl and the tray settled)
    # (the sync goes on after GARMI's steps are done, until the tree is stopped: the Parallel stays RUNNING)
    py_trees.composites.Parallel("GARMI's steps, CRAM world sync", policy=py_trees.common.ParallelPolicy.SuccessOnAll(synchronise=True),
                                 children=[steps, lobby.CramSync("CRAM world sync", LIVE_SYNC)]) if LIVE_SYNC else steps,
])
