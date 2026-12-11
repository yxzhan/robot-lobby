# CRAM in the lobby

A Behavior tree drives a lobby robot with CRAM's plans. CRAM runs in a Jupyter kernel of a
cramera Binder session; the page talks to it over the session's REST API and the kernel's
WebSocket.

## Files

| File | What it does |
| --- | --- |
| `public/js/cram/cram.js` | Starts or reuses the Binder session and its `cram` kernel; runs `lobby_cram.py`, then `robots/*.py`, in it. |
| `public/js/cram/lobby_cram.py` | The kernel side: CRAM's world from the lobby's snapshot, `plan()`, `save()`, `info()`. Nothing robot specific. |
| `public/js/cram/robots/<robot>.py` | A robot profile: CRAM's robot from the lobby's MJCF, and which lobby actuator each CRAM joint drives. |
| `public/js/cram/play.js` | The lobby's snapshot, and a plan played back on its robot. |
| `public/behaviors/<demo>.cram.py` | A demo's CRAM side: the functions that make its plans, loaded with `lobby.Cram(load=...)`. |

## A plan

`lobby.CramPlan(name, robot, make, *args, **kwargs)`:

1. Takes a snapshot of the lobby: what is spawned (`{name, model, kind, at}`) and its
   state (poses, joints).
2. `lobby_cram.plan(snapshot, robot, make, args, kwargs)` in the kernel:
   - builds CRAM's world on the first call, and again when what is spawned changes; then
     only takes the state;
   - calls `make(p, *args, **kwargs)`, a function of the kernel (`p`: `world`, `robot`,
     `context`, `body(name)`, `annotation(name)`), which returns the plan's nodes;
   - runs them in CRAM's kinematic simulation and returns the robot's actuator targets
     every `dt`, with its base poses.
3. Plays the plan back: the base and arm targets, waiting at gripper changes until the
   robot is there.

Trees name things by their lobby names. In CRAM, an object's body is named after its
asset (`r4` is `coraplex_bowl`; a second one `coraplex_bowl_2`), and that is the label
cramera shows. An environment's bodies are prefixed: `r1/top_drawer` is `r1_top_drawer`.

## What CRAM's world has

- **Environment:** its MJCF, with drawers found by CRAM's `WorldReasoner`; each drawer
  gets a handle body.
- **Object:** one mesh, annotated by its model's name (`Bowl`, `Spoon`…; `OBJECT_KINDS`).
- **Robot with a profile:** CRAM's robot (`ROBOTS`).
- **Any other robot:** bodies CRAM keeps clear of.

An object CRAM holds stays in its hand while the lobby has it near (`HELD_KEEP`). An object
CRAM put down stays where CRAM put it while the lobby has it within `PUT_TOL`. Objects are
not parented to drawers: the next snapshot brings them to where the lobby has them.

The world is served to the session's cramera viewer (`lobby.cram_live_url()`).
`lobby_cram.save(name)` keeps the recording.

## A new robot

Add `public/js/cram/robots/<robot>.py`, which registers
`ROBOTS[<model path>] = Robot(cls, ctrl, grippers, base, skip)`, and list the file in
`cram.js`'s `ROBOTS`. `cls` is CRAM's own robot class (read from its URDF, whose link and
joint names the lobby's model must share; `pr2.py`), or a function of the lobby's model
giving a class read from it (`garmi.py`: CRAM's Garmi from the lobby's MJCF, its TCP there).

## Example

`public/behaviors/cram_garmi_tray.py` with `cram_garmi_tray.cram.py` (`ROBOT = "pr2"`: the PR2
instead of GARMI).
