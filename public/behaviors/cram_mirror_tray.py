# GARMI by CRAM through the mirror: CRAM's one world kept as the lobby's (lobby.cram_mirror:
# whatever is spawned, where it is, some 5 times a second), each step planned in it from
# the lobby's state of that moment and played here (lobby.CramPlan). Nothing of the scene
# is told to CRAM by hand: spawn something else (a robot, a table) while it runs and CRAM's
# world has it too, GARMI keeping clear of it. The Behavior panel's CRAM console (below the
# tree) runs Python in the same world: plan("r5", "pick", "r4"), info().
#
# The scene: the L-shaped kitchen, a coraplex bowl in its top drawer, a white table with a
# wooden tray on it, GARMI before the drawer stack, a G1 (teleoperated) at the table. GARMI
# opens the drawer, takes the bowl out, puts it on the tray (where it is then: the G1 may
# have carried it near), closes the drawer; the live recording is saved after.

import math
import py_trees
import lobby

KITCHEN = "mjcf_assets/objects/private_meshes/l_kitchen_appliances/l_kitchen_appliances.xml"
TABLE = "mjcf_assets/environments/custom/white_table/white_table.xml"
TRAY = "mjcf_assets/objects/custom/wooden_tray/wooden_tray.xml"
BOWL = "mjcf_assets/objects/aicor/coraplex_bowl/coraplex_bowl.xml"
GARMI = "mjcf_assets/robots/aicor/garmi_planar/garmi_planar.xml"
G1 = "unitree_g1_with_hands"
DRAWER = "l_kitchen_appliances_b4_top_drawer"  # the kitchen's top drawer's body
TOP = 0.725                  # the white table's top (m)
TRAY_FLOOR = 0.012           # m: the tray's floor over its body's origin
BOWL_ORIGIN = 0.0325         # m: the bowl's free body over its bottom
PLACE_ABOVE = 0.2            # m: the place's pre-place over where it lets go
TRIES = 3
THINGS = [(KITCHEN, 0.0, 0.0, 0.0, 0.0),
          (TABLE, 0.0, -5.0, 0.0, 0.0),
          (TRAY, 0.0, -4.76, math.pi / 2, TOP),
          (BOWL, 1.1, 0.45, 0.0, 0.6981),
          (GARMI, 1.1, -1.05, math.pi / 2, 0.0),
          (G1, 0.0, -4.15, -math.pi / 2, 0.0)]
names = {}


def on_tray():
    """The bowl's free body on the tray's floor, its middle (as the lobby has the tray now)."""
    t = lobby.body(f"{names['tray']}/wooden_tray")
    return [t["x"], t["y"], t["z"] + TRAY_FLOOR + BOWL_ORIGIN]


class Names(py_trees.behaviour.Behaviour):
    """Notes the lobby's names of what was spawned, sets noslip and the cone."""

    def update(self):
        names.update(zip(("kitchen", "table", "tray", "bowl", "garmi", "g1"), spawn.names))
        lobby.physics(noslip_iterations=10, cone="pyramidal")
        print("the scene:", names)
        return py_trees.common.Status.SUCCESS


def step(label, action, obj=None, target=None, **kw):
    """A step CRAM plans and the lobby plays, after GARMI's arms are parked; again if it fails."""
    g = lambda: names["garmi"]  # noqa: E731 (the name, once spawned)
    return py_trees.decorators.Retry(f"{label}, again if it fails", py_trees.composites.Sequence(label, memory=True, children=[
        Lazy(f"park ({label})", lambda: lobby.CramPlan("park", g(), "park")),
        Lazy(label, lambda: lobby.CramPlan(label, g(), action, obj and obj(), target, **kw)),
    ]), TRIES)


class Lazy(py_trees.behaviour.Behaviour):
    """The behaviour `make()` gives, made as this one starts (it needs the lobby's names)."""

    def __init__(self, name, make):
        super().__init__(name)
        self.make, self.inner = make, None

    def initialise(self):
        self.inner = self.make()
        self.inner.initialise()

    def update(self):
        s = self.inner.update()
        self.feedback_message = self.inner.feedback_message
        return s

    def terminate(self, new_status):
        if self.inner is not None:
            self.inner.terminate(new_status)


spawn = lobby.Spawn("the kitchen, table, tray, bowl, GARMI and G1", THINGS)
root = py_trees.composites.Sequence("GARMI by CRAM, through the mirror", memory=True, children=[
    spawn,
    Names("names"),
    lobby.Cram(),
    lobby.Wait(1.0),
    lobby.CramMirror("CRAM's world as the lobby's"),
    step("open the drawer", "open", lambda: f"{names['kitchen']}/{DRAWER}"),
    step("pick the bowl", "pick", lambda: names["bowl"]),
    step("the bowl onto the tray", "place", lambda: names["bowl"], on_tray, place_above=PLACE_ABOVE, place_yaw="as_held"),
    step("close the drawer", "close", lambda: f"{names['kitchen']}/{DRAWER}"),
    lobby.CramRun("save the recording", lambda: lobby.cram_call("live_save", "garmi_mirror_tray")),
])
