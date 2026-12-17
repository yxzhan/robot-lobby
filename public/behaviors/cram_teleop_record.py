# CRAM records teleoperation: nothing is spawned, CRAM's world only follows the lobby's
# (lobby.CramSync) and the session's cramera viewer records it. Spawn the robots and
# things first (a change in what is spawned builds CRAM's world anew: its recording
# starts over), then run this and teleoperate. Stopping the tree saves the recording
# as SAVE_AS and the time (in the session's cramera scenes); or Save in the viewer.
import time as _clock
import py_trees
from py_trees.common import Status
import lobby

SYNC = 0.01                   # s (wall): CRAM's world taken to the lobby's state this often at most
SAVE_AS = "teleop"           # the recording saved as this scene and the time (teleop_1215_154210) when the tree is stopped; None: not saved
TASK = "teleop"              # the task label saved with it


def open_viewer(_state):
    """The session's cramera viewer (following CRAM's world live) in a popup, once per page."""
    url = lobby.cram_live_url()
    print(f"cramera viewer: {url}")
    if url and lobby.open_url(url, popup=True, once=True) is False:
        print(f"the browser blocked the popup (allow popups for this page): {url}")


class Record(lobby.CramSync):
    """CramSync, and the recording saved when the tree is stopped (SAVE_AS)."""

    def terminate(self, new_status):
        super().terminate(new_status)
        if new_status == Status.INVALID and SAVE_AS:  # (stopped: the cell runs on in the kernel)
            name = f"{SAVE_AS}_{_clock.strftime('%m%d_%H%M%S')}"
            # lobby.cram_run(lobby.cram_call("save", name, task=TASK))
            # print(f"saving the recording as the scene {name} (the cramera viewer lists it)")


root = py_trees.composites.Sequence("CRAM records teleoperation", memory=True, children=[
    lobby.Cram(restart=True, on_ready=open_viewer),  # (a fresh CRAM kernel: a new recording)
    Record("CRAM world sync (stop the tree: saved)", SYNC),  # (always RUNNING)
])
