# CRAM plans for the PR2 in the IAI apartment's kitchen: it opens and shuts the fridge's
# door, then a drawer of the wall row beside it. Each step is a lobby.CramPlan (CRAM's
# world brought to the lobby's state, the plan made by cram_actions.cram.py, played back
# here), checked here by the joint's position and tried again if it fails (TRIES).
import py_trees
from py_trees.common import Status
import lobby

APARTMENT = "mjcf_assets/environments/aicor/iai_apartment/iai_apartment.xml"  # (its wall row along y at x -1.2, its fronts towards +x)
PR2 = "mjcf_assets/robots/aicor/pr2/pr2.xml"
PR2_AT = (0.0, 0.0, 3.1416)  # x, y, yaw: before the wall row, facing it (the floor free from x -0.6 to 0.6)
ARM = "left"                # the hand that opens and shuts them
TRIES = 10
PHYSICS = dict(noslip_iterations=10)  # lobby.physics(): the noslip post-pass's iterations (a held handle slips less)
LIVE_SYNC = 0.05             # s (wall): CRAM's world taken to the lobby's state this often at most (lobby.CramSync: the
                             # cramera viewer following the lobby); None: only as each step is planned
# LIVE_SYNC = None
# what it opens and shuts: (its body, its joint, open at least, shut at most) (rad or m)
FRIDGE_DOOR = ("SM_Fridge_Door_01", "SM_Fridge_Door_01_joint", 1.0, 0.1)  # (a hinge, 0 to 90°)
DRAWER = ("SM_Kitchen_05_Base_Drawer_02", "SM_Kitchen_05_Base_Drawer_02_joint", 0.28, 0.03)  # (a slide, 0 to 40 cm)

names = {}  # the lobby's names: "apartment", "pr2"


def open_viewer(_state):
    """The session's cramera viewer (following CRAM's world live) in a popup, once per page."""
    url = lobby.cram_live_url()
    if url and lobby.open_url(url, popup=True, once=True) is False:
        print(f"the browser blocked the popup (allow popups for this page): {url}")


class Ready(py_trees.behaviour.Behaviour):
    """Notes the names; the physics set (PHYSICS); the PR2's IK and base controllers off (CRAM's plans set its joints' targets)."""

    def update(self):
        names.update(zip(("apartment", "pr2"), spawn.names))
        ph = lobby.physics()
        if any(ph.get(k) != v for k, v in PHYSICS.items()):
            lobby.physics(**PHYSICS)
            return Status.RUNNING  # (looked at again next tick)
        c = lobby.controllers(names["pr2"]) or {}
        todo = [k for k in ("ik", "base") if c.get(k)]
        for k in todo:
            lobby.set_controller(names["pr2"], k, False)
        return Status.RUNNING if todo else Status.SUCCESS


class At(py_trees.behaviour.Behaviour):
    """SUCCESS once `part`'s joint is open (at least its open) or, shut=True, shut (at most its shut); else FAILURE."""

    def __init__(self, name, part, shut=False):
        super().__init__(name)
        self.part, self.shut = part, shut

    def update(self):
        body, joint, opened, closed = self.part
        q = next((j["qpos"] for b in lobby.inspect(names["apartment"], body)["bodies"] for j in b.get("joints", [])
                  if j["name"].split("/")[-1] == joint), 0.0)
        ok = q <= closed if self.shut else q >= opened
        self.feedback_message = f"{joint} at {q:.2f}"
        print(f"{self.name}: {'ok' if ok else 'failed'}: {self.feedback_message}")
        return Status.SUCCESS if ok else Status.FAILURE


def move(part, shut=False):
    """`part` opened (or shut) by CRAM's open_container (close_container), by ARM, checked, again if it fails."""
    verb = "shut" if shut else "open"
    return py_trees.decorators.Retry(f"{verb} {part[0]}", py_trees.composites.Sequence(f"{verb} {part[0]}, check", memory=True, children=[
        lobby.CramPlan(f"{verb} {part[0]}", lambda: names["pr2"], "close_container" if shut else "open_container",
                       lambda: f"{names['apartment']}/{part[0]}", arm=ARM),
        At(f"{verb} {part[0]}: check", part, shut)]), TRIES)


steps = py_trees.composites.Sequence("park, the fridge's door, a drawer", memory=True, children=[
    lobby.CramPlan("park", lambda: names["pr2"], "park"),
    move(FRIDGE_DOOR), move(FRIDGE_DOOR, shut=True),
    move(DRAWER), move(DRAWER, shut=True),
])
spawn = lobby.Spawn("apartment, PR2", [(APARTMENT, 0, 0, 0, 0), (PR2, *PR2_AT, 0)])
root = py_trees.composites.Sequence("PR2 (CRAM): the fridge's door, a drawer", memory=True, children=[
    spawn,
    lobby.Cram(restart=True, on_ready=open_viewer, load="behaviors/cram_actions.cram.py"),  # (a fresh CRAM kernel)
    Ready("Ready"),
    # (the sync goes on after the steps are done, until the tree is stopped: the Parallel stays RUNNING)
    py_trees.composites.Parallel("the PR2's steps, CRAM world sync", policy=py_trees.common.ParallelPolicy.SuccessOnAll(synchronise=True),
                                 children=[steps, lobby.CramSync("CRAM world sync", LIVE_SYNC)]) if LIVE_SYNC else steps,
])
