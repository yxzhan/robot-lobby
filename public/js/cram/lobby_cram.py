"""The CRAM side of the lobby's CRAM link (public/js/cram/cram.js): run in a Jupyter
kernel of a cramera Binder session (CRAM's venv, ROS sourced), once as the kernel's
first cell. The Behavior panel's trees then call pick_and_place(...) in cells of their
own (lobby.CramRun).

start() builds CRAM's world (semantic digital twin) from what the lobby has (a robot
of ROBOTS at its pose in the lobby, an object at its pose). act() then plans and runs
one action (park, pick, place) in CRAM's kinematic simulation, from the lobby's state
of that moment (joints, the object's pose, whether the lobby's robot holds it), and
gives back what the lobby's robot has to do: its actuators' targets every `dt` s. The
lobby plays them back in its physics, watches how it goes and asks for the next action
(or the same again): the loop is closed per action. pick_and_place() is the open loop
in one go (park, pick, place, park from one state).

The robot's CRAM class is made from ROBOTS' data (arm root and tip, TCP, the two
fingers (a jaw that does not move: no joint), the gripper's joints when open and
closed, approach and closing axes in the TCP frame; its park pose: the model's own), not
hand written. Models are read from /shared/mjcf_assets,
the lobby's library, mounted in every session of the hub."""

from __future__ import annotations

import dataclasses
import math
import time
from collections import defaultdict
from dataclasses import dataclass

import mujoco
import numpy as np

from semantic_digital_twin.adapters.mjcf import MJCFParser
from semantic_digital_twin.datastructures.definitions import GripperState, StaticJointState
from semantic_digital_twin.datastructures.joint_state import JointState
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.robots.robot_part_mixins import HasOneArm, HasTwoFingers
from semantic_digital_twin.robots.robot_parts import AbstractRobot, Arm, EndEffector, Finger
from semantic_digital_twin.semantic_annotations.semantic_annotations import ShapeSortingPiece
from semantic_digital_twin.world_description.connections import FixedConnection
from semantic_digital_twin.world_description.geometry import Box, Scale
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix, Point3, Pose, Vector3
from coraplex.plans.context_extensions import RobotAccess
from coraplex.plans.executors import KinematicallySimulatedPlanExecutor
from coraplex.robot_plans import mixins as _mixins
from coraplex.robot_plans.mixins import HasApproachesGraspPoses, MovesToolCenterPoint
from coraplex.robot_plans.actions.core.pick_up import PickUpAction
from coraplex.robot_plans.actions.core.placing import PlaceAction
from coraplex.robot_plans.actions.core.robot_body import MoveManipulatorAction, ParkArmsAction
from cramph.composites import Sequence
from giskardpy.motion_statechart.tasks.align_planes import AlignPlanes
from giskardpy.motion_statechart.tasks.cartesian_tasks import CartesianPosition
from cramph.context import StatechartContext
from cramph.statechart import Statechart

import os
import shutil
ASSETS = os.environ.get("LOBBY_ASSETS", "/shared/mjcf_assets/")  # (the lobby's library; elsewhere: LOBBY_ASSETS)


def _shared_cramera(home=os.path.expanduser("~/.cramera"), shared="/shared/.cramera"):
    """~/.cramera (cramera's scenes, recordings) a link to `shared` on the hub's shared
    volume, what it held merged into it (a file there already: left, no link)."""
    if not os.path.isdir(os.path.dirname(shared)) or os.path.islink(home):
        return
    os.makedirs(shared, exist_ok=True)

    def merge(src, dst):
        for n in os.listdir(src):
            s, d = os.path.join(src, n), os.path.join(dst, n)
            if os.path.isdir(s) and not os.path.islink(s) and os.path.isdir(d):
                merge(s, d)
            elif not os.path.lexists(d):
                shutil.move(s, d)
        if not os.listdir(src):
            os.rmdir(src)

    if os.path.isdir(home):
        merge(home, shared)
        if os.path.exists(home):
            print(f"~/.cramera not linked to {shared}: files in both")
            return
    os.symlink(shared, home)


_shared_cramera()


# SDT's MJCF parser has no capsules (the SO-ARM101's fixed jaw has one, 1 mm thick):
# read as cylinders of the same radius and half length (their rounded ends left out).
def _capsules_as_cylinders(parse_geom):
    def parse(self, mujoco_geom):
        if mujoco_geom.type == mujoco.mjtGeom.mjGEOM_CAPSULE:
            mujoco_geom.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        return parse_geom(self, mujoco_geom=mujoco_geom)
    parse.lobby = True
    return parse


if not getattr(MJCFParser.parse_geom, "lobby", False):
    MJCFParser.parse_geom = _capsules_as_cylinders(MJCFParser.parse_geom)

# CRAM's retreat pose (where a pick lifts the TCP to, and a place comes down from) is the grasp
# point lifted, turned as the TCP: the TCP is sent where the fingers meet, not where it is. A
# gripper whose fingers meet off its TCP (the SO-ARM101's, at its fixed jaw, 2.7 cm off) moves
# the object that much aside as it lifts it, and an arm of 5 joints cannot get there at all
# turned some ways (level, its jaws closing across). Here: the TCP's goal, lifted.
def _retreat_from_the_tool(retreat_pose):
    def retreat(self, reference_T_grasp, tool_goal):
        target = reference_T_grasp.reference_frame
        world = target._world
        world_T_tool = world.transform(tool_goal, world.root).to_np()
        world_T_tool[2, 3] += self.retreat_distance
        lifted = HomogeneousTransformationMatrix.from_xyz_quaternion(
            *world_T_tool[:3, 3], 0.0, 0.0, 0.0, 1.0, reference_frame=world.root)
        return Pose(world.transform(lifted.position, target), tool_goal.quaternion, reference_frame=target)
    retreat.original = retreat_pose
    return retreat


_r = HasApproachesGraspPoses._retreat_pose  # (this file run again: patched anew, from CRAM's own)
HasApproachesGraspPoses._retreat_pose = _retreat_from_the_tool(getattr(_r, "original", _r))


# A place that does not mind how the TCP is turned: each of its TCP goals (over the target,
# down onto it, held there while the gripper opens, drawn back) only where the TCP is
# (giskard's CartesianPosition), the wrist turned however the arm gets there (an arm of 5
# joints: some way it can). Where the TCP goes is still worked out from the object as the
# place's target_location turns it, so the object ends up off its target by about as far as
# its grasp point is from the TCP (Panda: 0; SO-ARM101: 2.7 cm), turned however it was let go.
@dataclass(eq=False, repr=False, kw_only=True)
class PlaceAnyTurn(PlaceAction):
    def _reach_target(self, target, root, tip):
        return CartesianPosition(root_link=root, tip_link=tip, goal_point=target.position,
                                 threshold=self.position_threshold)


# A place with the object level (Scene.node's tcp "level"): while the object is held, giskard's
# goals are where the object itself goes (the TCP's goal of each step, PlaceAction's, turned
# back into the object's by the grasp it is held by) and that its axis most upright now stands
# upright (AlignPlanes on the object: 3 + 2 constraints, as many as an arm of 5 joints has; the
# hand pitched however that takes). A cube lands flat on a face, where it was meant to. Once it
# is let go (the retract), only where the TCP goes. An arm of 5 joints keeps its jaws level:
# the object level only where the hand pitches as it did at the pick (or a quarter turn off).
class PlaceLevel(PlaceAnyTurn):
    def create_steps(self):
        self._lobby_held, self._lobby_last = True, None  # (the steps before the retract: the object held)
        return super().create_steps()

    def _retract_steps(self, arm, retract_pose):
        self._lobby_held = False
        return super()._retract_steps(arm, retract_pose)

    def _reach_target(self, target, root, tip):
        if not getattr(self, "_lobby_held", False):  # the retract: straight up from where it let go, as far as PlaceAction
            last = getattr(self, "_lobby_last", None)  # draws back (its way back is the grasp's as if the object were
            if last is None:  # turned as the base is, not as the hand holds it: off to a side, the jaws dragging it along)
                return super()._reach_target(target, root, tip)
            p = last.to_np()[:3, 3]
            p[2] += float(np.linalg.norm(target.to_np()[:3, 3] - last.to_np()[:3, 3]))
            return CartesianPosition(root_link=root, tip_link=tip, goal_point=Point3(*p, reference_frame=last.reference_frame),
                                     threshold=self.position_threshold)
        self._lobby_last = target
        body = self.object_designator.root
        ee = self._holding_arm_and_grasp()[0].end_effector
        obj_T_tool = self.world.transform(ee.tool_frame_goal_for_grasp(ee.held_body_T_grasp), body).to_np()
        p = (target.to_np() @ np.linalg.inv(obj_T_tool))[:3, 3]  # (the object's place, the TCP at `target`)
        R = body.global_pose.to_np()[:3, :3]
        i = int(np.argmax(np.abs(R[2])))
        e = np.eye(3)[i] * (1.0 if R[2, i] > 0 else -1.0)  # (in the object's frame)
        return _mixins.Parallel(nodes=[
            CartesianPosition(root_link=root, tip_link=body, goal_point=Point3(*p, reference_frame=target.reference_frame),
                              threshold=self.position_threshold),
            AlignPlanes(root_link=root, tip_link=body, goal_normal=Vector3(0.0, 0.0, 1.0, reference_frame=target.reference_frame),
                        tip_normal=Vector3(*e, reference_frame=body), threshold=self.orientation_threshold),
        ], name="CartesianPositionAndObjectLevel")

# A pick turned by Scene.pick_grasp_turned (its grasp marked lobby_free_approach): each of
# its TCP goals (over the grasp, onto it, held there while the gripper closes, lifted) only
# where the TCP is and how its closing axis lies (giskard's CartesianPosition and
# AlignPlanes: 5 constraints, as many as an arm of 5 joints has), the approach however
# the arm gets there. A full pose it can seldom get to exactly, and giskard stops short of
# one it cannot (MotionMadeNoProgress).
def _reach_closing_axis(reach_target):
    def reach(self, target, root, tip):
        grasp = getattr(self, "grasp", None)
        if not getattr(grasp, "lobby_free_approach", False):
            return reach_target(self, target, root, tip)
        ee = self.arm.end_effector
        k_tip = ee.closing_axis.to_np()[:3]
        k_goal = target.to_np()[:3, :3] @ k_tip
        return _mixins.Parallel(nodes=[
            CartesianPosition(root_link=root, tip_link=tip, goal_point=target.position, threshold=self.position_threshold),
            AlignPlanes(root_link=root, tip_link=tip, goal_normal=Vector3(*k_goal, reference_frame=target.reference_frame),
                        tip_normal=Vector3(*k_tip, reference_frame=tip), threshold=self.orientation_threshold),
        ], name="CartesianPositionAndClosingAxis")
    reach.original = reach_target
    return reach


_rt = MovesToolCenterPoint._reach_target  # (this file run again: patched anew, from CRAM's own)
MovesToolCenterPoint._reach_target = _reach_closing_axis(getattr(_rt, "original", _rt))


# A place whose object no gripper holds in CRAM's world model, where a pick of an earlier
# action has it: in lockstep with the lobby's physics nothing is put under the gripper
# (contact carries it) and each action is a statechart of its own, so the place finds no
# pick before it in its own (coraplex's: a pick and its place in one plan). It holds the
# object by that pick's grasp (pick_grasp: (arm, grasp), Task.node's), as coraplex's
# place does by the pick it finds before it.
@dataclass(eq=False, repr=False, kw_only=True)
class PlaceAfterPick(PlaceAction):
    pick_grasp: object = None

    def _holding_arm_and_grasp(self):
        try:
            return super()._holding_arm_and_grasp()
        except Exception as e:
            if type(e).__name__ != "ObjectIsNotHeld" or self.pick_grasp is None:
                raise
            return self.pick_grasp


DT = 0.05  # s: the kinematic executor's control step, if it does not say

# The robots CRAM can drive here, by the lobby's model path. tcp: a body made for the
# tool frame (CRAM's is a body), at `offset` from `hand` and turned by `quat` (w, x, y,
# z; none: not turned). fingers: [root body, tip body, joint (None: a jaw that does not
# move)]; tips: bodies made for fingertips, [name, parent, offset] (CRAM measures the
# gripper's width between its fingers' tip bodies: a jaw's own body, at its hinge, does
# not move away as it opens); open, closed: the gripper's joints then. ctrl: the lobby's actuators, each the
# target of one CRAM joint, times `scale` (the Panda's gripper actuator: 0..255 for
# 0..0.04 m of each finger); gripper: the one of them that opens and closes it.
# fixed_jaw: one jaw does not move (the first finger): CRAM, which brings the point its
# fingers meet (here: at that jaw) to the middle of what it grasps, is given the grasp
# half the object's width over towards that jaw, and this much more: the jaw comes down
# beside it, the other pushes it against it. park: the arm's joints when parked (none:
# the model's initial state, as the lobby spawns it; within the joints' ranges:
# park_pose). max_velocity: of every joint in CRAM's plans (rad/s, m/s). tuning:
# PickUpAction's and PlaceAction's parameters (approach_clearance, retreat_distance: 0.1 m
# by default, how far over the grasp it comes from and lifts to).
ROBOTS = {
    "mjcf_assets/robots/mujoco_menagerie/franka_emika_panda/panda.xml": {
        "root": "link0", "arm_root": "link0", "arm_tip": "link7", "hand": "hand",
        "tcp": "lobby_tcp", "offset": [0, 0, 0.1034],
        "fingers": [["hand", "left_finger", "finger_joint1"], ["hand", "right_finger", "finger_joint2"]],
        "open": {"finger_joint1": 0.04, "finger_joint2": 0.04}, "closed": {"finger_joint1": 0.0, "finger_joint2": 0.0},
        "approach": "z", "closing": "y",
        "ctrl": {**{f"actuator{i}": [f"joint{i}", 1.0] for i in range(1, 8)},
                 "actuator8": ["finger_joint1", 255 / 0.04]},
        "gripper": "actuator8",
    },
    # The SO-ARM101: 5 joints, one jaw that moves (the joint "gripper", a hinge: 0.8 rad
    # opens it 7.4 cm, -0.17 shuts it). Its TCP: the site gripperframe (at the jaws'
    # tips, x out of them, z the way they open), 5 mm on along z: halfway across a 5 cm
    # cube held against the fixed jaw (2 cm on the site's -z side).
    "mjcf_assets/robots/mujoco_menagerie/robotstudio_so101/so101.xml": {
        "root": "base", "arm_root": "base", "arm_tip": "gripper", "hand": "gripper",
        "tcp": "lobby_tcp", "offset": [0.017, -0.000218, -0.098127], "quat": [0.7071068, 0, 0.7071068, 0],
        "fingers": [["gripper", "lobby_fixed_tip", None], ["moving_jaw_so101_v1", "lobby_moving_tip", "gripper"]],
        "tips": [["lobby_fixed_tip", "gripper", [-0.0081, 0, -0.101]],  # (the jaws' tip spheres)
                 ["lobby_moving_tip", "moving_jaw_so101_v1", [-0.012, -0.078, 0.0192]]],
        "fixed_jaw": 0.002,
        "open": {"gripper": 1.5}, "closed": {"gripper": -0.17},
        "approach": "x", "closing": "z",
        "ctrl": {j: [j, 1.0] for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")},
        "gripper": "gripper",
        "max_velocity": 1.0,
        # (pointing down, its TCP gets no higher than some 9 cm: the wrist's limit)
        "tuning": {"approach_clearance": 0.03, "retreat_distance": 0.04},
        # its pan's axis (m, x, y in the base's frame; the joint shoulder_pan), and, pointing level, its TCP's
        # line passes this far (m) beside that axis, towards the closing axis (its links are beside it):
        # Scene.tcp_goal_turn's "out"
        "pan_axis": [0.0388353, 0.0], "aside": 0.017,
    },
}
# aicor's: menagerie's with a stiffer hand (the same ctrl) and Franka's ready pose as home
ROBOTS["mjcf_assets/robots/aicor/franka_emika_panda/franka_emika_panda.xml"] = \
    ROBOTS["mjcf_assets/robots/mujoco_menagerie/franka_emika_panda/panda.xml"]
# custom/soarm101: menagerie's with a keyframe (its park pose)
ROBOTS["mjcf_assets/robots/custom/soarm101/soarm101.xml"] = \
    ROBOTS["mjcf_assets/robots/mujoco_menagerie/robotstudio_so101/so101.xml"]

# Objects that look the same turned by any of these rotations of their own frame (a
# cube: the 24 that put its faces on its faces): not held, CRAM is told the one of
# those poses that stands most upright and is turned least about the vertical, so its
# one grasp of them fits however it lies.
_CUBE_TURNS = [P for P in (np.array([[sx if c == r else 0 for c in range(3)] for r, sx in zip(perm, signs)], float).T
                           for perm in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0))
                           for signs in ((a, b, c) for a in (1, -1) for b in (1, -1) for c in (1, -1)))
               if round(np.linalg.det(P)) == 1]
SYMMETRY = {"mjcf_assets/objects/custom/cube/cube.xml": _CUBE_TURNS}


def _grasp_nearest_hand(world, S, model, body, g):
    """Grasp `g` (of `body`, an object of `model`) turned about the object's vertical
    by one of its SYMMETRY's turns (a cube: a quarter) so that its closing axis lies
    nearest the TCP's as it is now (S: ROBOTS' entry): the hand turns least getting
    there. The object's one grasp otherwise always closes along the same of its axes,
    a cube's straight out from the base: the hand of an arm that closes across turned
    a quarter on the way. (The same way round: CRAM's goal is the TCP's whole turn,
    a parallel gripper's closing axis the other way round a half turn of the hand.)"""
    turns = [P for P in SYMMETRY.get(model, ()) if abs(P[2, 2] - 1) < 1e-9]  # (about its own z: upright, about the vertical)
    if len(turns) < 2:
        return g
    tcp = next(b for b in world.bodies if b.name.name == S["tcp"])
    k_now = tcp.global_pose.to_np()[:3, "xyz".index(S["closing"])]
    W, G = body.global_pose.to_np()[:3, :3], g.grasp_pose.to_np()

    P = max(turns, key=lambda P: float(k_now @ (W @ P @ G[:3, 1])))  # (the grasp frame's y: its closing axis)
    if np.allclose(P, np.eye(3)):
        return g
    M = np.eye(4)
    M[:3, :3] = P @ G[:3, :3]
    M[:3, 3] = P @ G[:3, 3]
    w_, x_, y_, z_ = _mat_to_quat(M[:3, :3])
    rf = g.grasp_pose.reference_frame
    pose = HomogeneousTransformationMatrix.from_xyz_quaternion(*M[:3, 3], x_, y_, z_, w_, reference_frame=rf).pose
    return dataclasses.replace(g, grasp_pose=pose)


def _quat_to_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _mat_to_quat(m):
    t = m[0, 0] + m[1, 1] + m[2, 2]
    if t > 0:
        s = 2 * math.sqrt(t + 1)
        q = [s / 4, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2 * math.sqrt(1 + m[0, 0] - m[1, 1] - m[2, 2])
        q = [(m[2, 1] - m[1, 2]) / s, s / 4, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = 2 * math.sqrt(1 + m[1, 1] - m[0, 0] - m[2, 2])
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, s / 4, (m[1, 2] + m[2, 1]) / s]
    else:
        s = 2 * math.sqrt(1 + m[2, 2] - m[0, 0] - m[1, 1])
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, s / 4]
    return [float(v) for v in q]


def _canonical(q, turns):
    """Of the poses `q` turned by `turns` (in its own frame), the most upright, then
    the one turned least about the vertical."""
    R = _quat_to_mat(q)

    def score(P):
        M = R @ P
        return (round(M[2, 2], 3), -abs(math.atan2(M[1, 0], M[0, 0])))
    return _mat_to_quat(R @ max(turns, key=score))


FLOOR = """<mujoco model="lobby_floor"><worldbody>
  <body name="lobby_floor" pos="0 0 -0.05"><geom name="lobby_floor" type="box" size="3 3 0.05"/></body>
</worldbody></mujoco>"""

AXES = {"x": Vector3.X, "y": Vector3.Y, "z": Vector3.Z}


class Reply(dict):
    """A cell's value the lobby reads (as application/json)."""

    def _repr_json_(self):
        return dict(self)


def _tf(x, y, z, yaw):
    return HomogeneousTransformationMatrix.from_xyz_rpy(float(x), float(y), float(z), 0.0, 0.0, float(yaw))


def add_tcp_body(world, parent, name, offset, quat=None, size=None):
    """The TCP as a body fixed to `parent` at `offset`, turned by `quat` (w, x, y, z):
    CRAM's tool frame is a body (fingertips too: a cube `size` m across for their
    collision shape, which CRAM finds a fingertip's face by)."""
    w, x, y, z = quat or (1.0, 0.0, 0.0, 0.0)
    with world.modify_world():
        b = Body(name=PrefixedName(name))
        if size:
            b.collision = ShapeCollection(shapes=[Box(origin=HomogeneousTransformationMatrix.from_xyz_quaternion(
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, reference_frame=b), scale=Scale(size, size, size))], reference_frame=b)
        world.add_kinematic_structure_entity(b)
        world.add_connection(FixedConnection(parent=world.get_body_by_name(parent), child=b,
                                             parent_T_connection_expression=HomogeneousTransformationMatrix.from_xyz_quaternion(
                                                 *[float(v) for v in offset], float(x), float(y), float(z), float(w))))
    return b


def park_pose(path, S):
    """The park pose, {joint: position} of the model's 1-DoF joints, not the gripper's:
    ROBOTS' park if it has one, else the model's initial state, as the lobby spawns it
    (its first keyframe, else its qpos0); within each joint's range (a plan cannot get
    beyond it)."""
    m = mujoco.MjModel.from_xml_path(path)
    qpos = m.key_qpos.reshape(m.nkey, m.nq)[0] if m.nkey else m.qpos0
    out = {}
    for j in range(m.njnt):
        name = m.joint(j).name
        if m.jnt_type[j] not in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE) or name in S["open"]:
            continue
        q = float(S["park"][name]) if name in S.get("park", {}) else float(qpos[m.jnt_qposadr[j]])
        if m.jnt_limited[j]:
            q = min(max(q, float(m.jnt_range[j][0])), float(m.jnt_range[j][1]))
        out[name] = q
    return out


def make_robot_class(S: dict, park: dict) -> type[AbstractRobot]:
    """A CRAM robot class from ROBOTS' data: one arm, a two-finger gripper (a finger
    may be a jaw that does not move)."""

    def body(r, n):
        return r._world.get_body_in_branch_by_name(r, n)

    def finger_cls(i):
        @dataclass(eq=False)
        class F(Finger):
            def setup_hardware_interfaces(self):
                pass

            def setup_joint_states(self):
                return []

            @classmethod
            def setup_default_configuration_in_world_below_robot_root(cls, r):
                return cls(root=body(r, S["fingers"][i][0]), tip=body(r, S["fingers"][i][1]))
        F.__name__ = F.__qualname__ = f"LobbyFinger{i}"
        return F
    F0, F1 = finger_cls(0), finger_cls(1)

    @dataclass(eq=False)
    class LobbyGripper(EndEffector, HasTwoFingers[F0, F1]):
        def setup_hardware_interfaces(self):
            self._setup_hardware_interfaces_for_active_connections()

        def setup_joint_states(self):
            def mapping(values):
                return {self._world.get_connection_by_name(j): v for j, v in values.items()}
            return [JointState.from_mapping(name=PrefixedName("open", prefix=self.name.name), mapping=mapping(S["open"]),
                                            state_type=GripperState.OPEN),
                    JointState.from_mapping(name=PrefixedName("close", prefix=self.name.name), mapping=mapping(S["closed"]),
                                            state_type=GripperState.CLOSE)]

        @property
        def approach_axis(self):
            return AXES[S["approach"]](reference_frame=self.tool_frame)

        @property
        def closing_axis(self):
            return AXES[S["closing"]](reference_frame=self.tool_frame)

        @classmethod
        def setup_default_configuration_in_world_below_robot_root(cls, r):
            return cls(root=body(r, S["hand"]), tool_frame=body(r, S["tcp"]))

    @dataclass(eq=False)
    class LobbyArm(Arm[LobbyGripper]):
        def setup_hardware_interfaces(self):
            self._setup_hardware_interfaces_for_active_connections()

        def setup_joint_states(self):
            return [JointState.from_mapping(name=PrefixedName("park", prefix=self.name.name),
                                            mapping={self._world.get_connection_by_name(j): v for j, v in park.items()},
                                            state_type=StaticJointState.PARK)]

        @classmethod
        def setup_default_configuration_in_world_below_robot_root(cls, r):
            return cls(root=body(r, S["arm_root"]), tip=body(r, S["arm_tip"]))

    @dataclass(eq=False)
    class LobbyRobot(AbstractRobot, HasOneArm[LobbyArm]):
        @classmethod
        def get_ros_file_path(cls):
            return ""

        @classmethod
        def _get_root_body_name(cls):
            return S["root"]

        def _setup_collision_rules(self):
            pass

        def _setup_velocity_limits(self):
            self.tighten_dof_velocity_limits_of_1dof_connections(new_limits=defaultdict(lambda: S.get("max_velocity", 0.5)))
    return LobbyRobot


_classes = {}


def _qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return [w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2]


class Task:
    """One robot and one object in a CRAM world built from the lobby's: the robot's
    model with its base at the world's origin, the object's model; poses from the
    lobby are turned into the base's frame. The world stays between actions (what
    CRAM holds stays held); each action first takes the lobby's joints and the
    object's pose."""

    def __init__(self, robot, base, obj, grasp_height=0.025, env=()):
        if robot not in ROBOTS:
            raise KeyError(f"CRAM has no robot class for {robot} (lobby_cram.ROBOTS: {', '.join(ROBOTS)})")
        self.robot, self.base, self.obj, self.grasp_height = robot, [float(v) for v in base], obj, grasp_height
        self.env = [(m, [float(v) for v in pose]) for m, *pose in env or ()]
        self.S = ROBOTS[robot]

    def build(self, joints, obj_pose):
        S = self.S
        world = MJCFParser.from_file(ASSETS + self.robot.removeprefix("mjcf_assets/")).create_world()
        add_tcp_body(world, S["hand"], S["tcp"], S["offset"], S.get("quat"))
        for name, parent, offset in S.get("tips", []):
            add_tcp_body(world, parent, name, offset, size=0.0015)
        if self.robot not in _classes:
            path = ASSETS + self.robot.removeprefix("mjcf_assets/")
            _classes[self.robot] = make_robot_class(S, park_pose(path, S))
        self.world, self.r = world, _classes[self.robot].from_world(world)
        self.pick_grasp = None  # (the last pick's arm and grasp, in this world)
        # the lobby's floor (z 0), for CRAM's collision avoidance: without it, a plan may
        # put the hand where the floor is
        floor = MJCFParser.from_xml_string(FLOOR).create_world()
        world.merge_world_at_pose(floor, _tf(0, 0, -self.base[2], 0))
        for model, (x, y, z, yaw) in self.env:  # (what stands around, fixed: a table the robot is on)
            world.merge_world_at_pose(MJCFParser.from_file(ASSETS + model.removeprefix("mjcf_assets/")).create_world(),
                                      _tf(*self.to_base(x, y, z), yaw - self.base[3]))
        ow = MJCFParser.from_file(ASSETS + self.obj.removeprefix("mjcf_assets/")).create_world()
        name = next(b for b in ow.bodies if b is not ow.root).name.name  # (e.g. cube.xml's "cube")
        world.merge_world_at_pose(ow, _tf(0, 0, 0, 0))
        self.body = next(b for b in world.bodies if b.name.name == name)
        self.free_parent = self.body.parent_connection.parent  # (its model's world body, on CRAM's world)
        with world.modify_world():
            self.piece = ShapeSortingPiece(root=self.body, grasp_height=self.grasp_height)
            world.add_semantic_annotations([self.piece])
        self.r.arm.end_effector.get_joint_state_by_type(GripperState.OPEN).apply_to(world)  # (nothing held)
        self.sync(joints, obj_pose)

    def sync(self, joints, obj_pose):
        """The lobby's joints {name: position} (not the fingers') and the object's pose [x, y, z, yaw] or
        [x, y, z, qw, qx, qy, qz] (its body's, in the lobby's world; held: its position only)."""
        w = self.world
        fingers = set(self.S["open"])
        with w.modify_world():
            for name, q in (joints or {}).items():
                if name in fingers:
                    continue  # CRAM's are the gripper's command (open, closed); the lobby's, how far a held object lets it close
                try:
                    w.state[w.get_connection_by_name(name).raw_dof.id].position = float(q)
                except Exception:
                    pass  # a joint CRAM does not know (or one without a single DoF)
        w.notify_state_change()
        if obj_pose is not None:
            bx, by, bz, byaw = self.base
            x, y, z, *rest = [float(v) for v in obj_pose]
            q = [math.cos(rest[0] / 2), 0, 0, math.sin(rest[0] / 2)] if len(rest) == 1 else rest
            self.lobby_q = _qmul([math.cos(byaw / 2), 0, 0, -math.sin(byaw / 2)], q)  # (the lobby's, in the base's frame)
            turns = SYMMETRY.get(self.obj)
            if turns and not self.attached():
                q = _canonical(_qmul([math.cos(byaw / 2), 0, 0, -math.sin(byaw / 2)], q), turns)  # (in the base's frame)
                q = _qmul([math.cos(byaw / 2), 0, 0, math.sin(byaw / 2)], q)
            c, s = math.cos(byaw), math.sin(byaw)
            dx, dy = x - bx, y - by
            qb = _qmul([math.cos(byaw / 2), 0, 0, -math.sin(byaw / 2)], q)
            if self.attached():  # held: where the lobby has it, turned as CRAM has had it since the grasp (a few
                qb = _mat_to_quat(self.body.global_pose.to_np()[:3, :3])  # degrees off in the fingers: an arm of 5 joints
                # could not turn it upright to put it down, and on the floor it settles upright anyway)
            with w.modify_world():  # (a pose in the world's frame: below the gripper too, once held)
                self.body.parent_connection.origin = HomogeneousTransformationMatrix.from_xyz_quaternion(
                    c * dx + s * dy, -s * dx + c * dy, z - bz, qb[1], qb[2], qb[3], qb[0], reference_frame=w.root)

    def lobby_rotation(self):
        """The object's rotation as the lobby had it at the last sync, in the base's frame."""
        return _quat_to_mat(self.lobby_q)

    def follow(self, obj_pose, turn):
        """The object's pose from the lobby's physics ([x, y, z, qw, qx, qy, qz], its
        body's), turned by `turn` (in its own frame), written into the world's state
        as MujocoSim writes a free body's (no change of the world's model)."""
        w, byaw = self.world, self.base[3]
        x, y, z, *q = [float(v) for v in obj_pose]
        M = np.eye(4)
        M[:3, :3] = _quat_to_mat(_qmul([math.cos(byaw / 2), 0, 0, -math.sin(byaw / 2)], q)) @ turn
        M[:3, 3] = self.to_base(x, y, z)
        c = self.body.parent_connection
        T = np.linalg.inv(c.parent.global_pose.to_np() @ c.parent_T_connection_expression.to_np()) @ M
        qw, qx, qy, qz = _mat_to_quat(T[:3, :3])
        st = w.state
        for dof, v in ((c.x, T[0, 3]), (c.y, T[1, 3]), (c.z, T[2, 3]), (c.qw, qw), (c.qx, qx), (c.qy, qy), (c.qz, qz)):
            st[dof.id].position = float(v)
        w.notify_state_change()

    def gripper(self, acts):
        """The gripper's actuator: {index (in acts), open, closed (its targets then)}."""
        a = self.S["gripper"]
        j, k = self.S["ctrl"][a]
        return {"index": acts.index(a), "open": self.S["open"][j] * k, "closed": self.S["closed"][j] * k}

    def to_base(self, x, y, z):
        """A point of the lobby's world in the base's frame (CRAM's world's)."""
        bx, by, bz, byaw = self.base
        c, s = math.cos(byaw), math.sin(byaw)
        return c * (x - bx) + s * (y - by), -s * (x - bx) + c * (y - by), z - bz

    def release(self):
        """The object let go of in CRAM's world (the lobby's robot does not hold it): back
        under the parent it was built with, the world kept (the cramera viewer goes on
        with it, no reload)."""
        if self.attached():
            self.world.move_branch(self.body, self.free_parent)

    def attached(self):
        """Whether CRAM's world has the object held (not where it was put)."""
        return self.body.parent_connection.parent not in (self.free_parent, self.world.root)  # (a place puts it on the root)

    def joints(self):
        """{name: position} of the robot's 1-DoF joints in CRAM's world."""
        out = {}
        for c in self.world.connections:
            try:
                out[c.name.name] = float(self.world.state[c.raw_dof.id].position)
            except Exception:
                pass
        return out

    def obj_in_lobby(self):
        p = self.body.global_pose.to_np()[:3, 3]
        bx, by, bz, byaw = self.base
        c, s = math.cos(byaw), math.sin(byaw)
        return [round(float(v), 4) for v in (bx + c * p[0] - s * p[1], by + s * p[0] + c * p[1], bz + p[2])]

    def node(self, action, target=None):
        r = self.r
        if action == "park":
            return ParkArmsAction(arms=r.all_arms)
        if action == "pick":
            [g] = self.piece.grasp_candidates()
            g = _grasp_nearest_hand(self.world, self.S, self.obj, self.body, g)  # (the hand turned least)
            if "fixed_jaw" in self.S:  # (the grasp frame's y: the closing axis, the fixed jaw on its -y side)
                d = g.width_along_closing_axis / 2 + self.S["fixed_jaw"]
                M = g.grasp_pose.to_np() @ np.array([[1, 0, 0, 0], [0, 1, 0, -d], [0, 0, 1, 0], [0, 0, 0, 1.0]])
                rf = g.grasp_pose.reference_frame
                g = dataclasses.replace(g, grasp_pose=Pose(position=Point3(*M[:3, 3], reference_frame=rf),
                                                           orientation=g.grasp_pose.orientation, reference_frame=rf))
            self.pick_grasp = (r.arm, g)  # (a place in lockstep holds the object by it: PlaceAfterPick)
            return PickUpAction(grasp=g, arm=r.arm, **self.S.get("tuning", {}))
        if action == "place":
            bx, by, bz, byaw = self.base
            c, s = math.cos(byaw), math.sin(byaw)
            dx, dy = target[0] - bx, target[1] - by
            p = Point3(c * dx + s * dy, -s * dx + c * dy, target[2] - bz, reference_frame=self.world.root)
            node = PlaceAfterPick(object_designator=self.piece, target_location=Pose(position=p, reference_frame=self.world.root),
                                  pick_grasp=self.pick_grasp, **self.S.get("tuning", {}))
            return node
        raise ValueError(f"no action {action} (park, pick, place)")

    def run(self, nodes):
        """Runs `nodes` in sequence in CRAM's kinematic simulation: the lobby's
        actuators and their targets after every control step (the world's state
        changes in between too, as the plan tries things), and the step (s)."""
        S, world = self.S, self.world
        acts = list(S["ctrl"])
        dofs = [world.get_connection_by_name(S["ctrl"][a][0]).raw_dof.id for a in acts]
        scale = [S["ctrl"][a][1] for a in acts]
        ctrl = []

        def sample():
            ctrl.append([round(float(world.state[d].position) * k, 5) for d, k in zip(dofs, scale)])
        sample()
        ex = KinematicallySimulatedPlanExecutor(StatechartContext.with_extensions(world, [RobotAccess(self.r)]),
                                                extensions=_live_extensions(world))
        tick = ex.tick

        def ticked(*a, **kw):
            out = tick(*a, **kw)
            sample()
            return out
        ex.tick = ticked
        try:
            sc = Statechart(context=ex.context)
            sc.add_node(Sequence(nodes=nodes))
            ex.compile(sc)
            ex.execute()
            dt = float(ex.time) / max(1, len(ctrl) - 1) if getattr(ex, "time", None) else DT
        finally:
            ex.close()
        sample()  # (where it came to rest)
        return acts, ctrl, round(dt, 4)


def _live_running():
    """The LiveVisualization this kernel runs already, or None: the module run again in
    the kernel (the lobby connecting to it anew) keeps serving with it, as its port is
    taken while it runs."""
    import gc
    return next((o for o in gc.get_objects() if type(o).__name__ == "LiveVisualization"
                 and getattr(o, "publisher", None) is not None), None)


LIVE = globals().get("LIVE") or _live_running()  # cramera-bridge's LiveVisualization serving the world planned in last, or None
LIVE_WANTED = globals().get("LIVE_WANTED", False)  # whether to serve it (start, scene_start, garmi_start: live, by default True)
LIVE_ERROR = None    # why it could not be served, or None


def _live_visualization(world):
    """cramera-bridge's LiveVisualization serving `world`, started. The image's
    cramera-bridge imports giskardpy's InFieldOfView, which the CRAM it is pinned to
    has not (yet): a stand-in, as only the viewer's plan builder compiles it."""
    import giskardpy.motion_statechart.monitors.cartesian_monitors as monitors
    if not hasattr(monitors, "InFieldOfView"):
        class InFieldOfView:  # (cramera_bridge.live.constraints: a constraint the plan builder makes only)
            def __init__(self, *a, **kw):
                raise NotImplementedError("InFieldOfView: not in this CRAM's giskardpy")
        monitors.InFieldOfView = InFieldOfView
    from cramera_bridge.visualization import LiveVisualization
    return LiveVisualization(world=world).start()


def live_stop():
    """Stops serving CRAM's world to the cramera viewer, which writes its recording as a
    bundle (in ~/.cramera/scenes). Returns Reply {ok, live}."""
    global LIVE
    if LIVE is not None:
        try:
            LIVE.stop()
        finally:
            LIVE = None
    return Reply(ok=True, live=False)


garmi_live_stop = live_stop  # (its earlier name)


def live_save(name, task=None, robot=None, environment=None):
    """The live recording so far ended and saved as the scene bundle `name` (in the
    session's local scenes, ~/.cramera/scenes: the cramera viewer lists it), as the
    viewer's Save does, but here in the kernel (the publisher's own calls: no HTTP, so
    none of the viewer's checks of where a page is). A taken name gets _2, _3, …;
    `name` is cut to the letters, digits, _ and - a bundle's name may have. The world
    goes on being served: a new recording begins with its next change. task, robot,
    environment: the labels saved with it (None: the recorded ones, no task). Returns
    Reply {ok, scene, frames} or {ok False, error}."""
    import re
    from cramera_bridge.exceptions import SceneNameTaken
    from cramera_protocol.live_messages import RecordingSaveRequest, RecordingState
    pub = getattr(LIVE, "publisher", None)
    if pub is None:
        return Reply(ok=False, error="no live recording: CRAM's world is not served (live off, or it failed: "
                                     f"{LIVE_ERROR})")
    status = pub.recording_status()
    frames = status.frame_count
    if status.state is not RecordingState.FINALIZED:
        if status.state is not RecordingState.RECORDING or not frames:
            return Reply(ok=False, error=f"nothing recorded ({status.state.value}, {frames} frames)")
        status = pub.finish_recording()
    base = re.sub(r"[^A-Za-z0-9_-]", "_", str(name))[:58] or "recording"
    for k in range(1, 100):
        scene = base if k == 1 else f"{base}_{k}"
        try:
            run = pub.save_recording(RecordingSaveRequest(name=scene, task=task, robot=robot, environment=environment))
            return Reply(ok=True, scene=run.scene, frames=status.frame_count)
        except SceneNameTaken:
            continue
    return Reply(ok=False, error=f"every name {base}, {base}_2 … {base}_99 taken")


def _live_serve(world, wanted=None):
    """`world` served to the cramera viewer as it changes (cramera-bridge's
    LiveVisualization, at 127.0.0.1:8765 in the session: its page /cramera/?live=
    http://127.0.0.1:8765 follows it), if LIVE_WANTED (`wanted`: set it first); the
    world served before stopped first, one built anew served instead. A world that
    cannot be served is planned in all the same (LIVE_ERROR: why). Returns
    {live, live_error} for a Reply."""
    global LIVE, LIVE_WANTED, LIVE_ERROR
    if wanted is not None:
        LIVE_WANTED = bool(wanted)
    if not LIVE_WANTED:
        live_stop()
    elif LIVE is None or LIVE.world is not world:
        live_stop()
        try:
            LIVE, LIVE_ERROR = _live_visualization(world), None
        except Exception as e:
            LIVE_ERROR = f"{type(e).__name__}: {e}"
    if LIVE is not None:
        try:
            _keep_selection(LIVE)
        except Exception:
            pass  # (a cramera-bridge without these: it reloads as before)
    return {"live": LIVE is not None, "live_error": LIVE_ERROR if LIVE_WANTED else None}


def _keep_selection(live):
    """The robot selected in the cramera viewer kept while plans of other robots run:
    cramera-bridge's publisher selects each plan's robot as it begins (begin_plan), and
    the live bundle's signature has the selected robot in it, so a world of several
    robots taking turns (scene_act) was written anew, and the viewer loaded every mesh
    again, at every change of robot. A plan's robot is selected only while none is;
    one chosen in the viewer still is (select_robot)."""
    pub = getattr(live, "publisher", None)
    if pub is None or getattr(pub, "_lobby_keeps_selection", False):
        return
    begin = pub.begin_plan

    def begin_plan(executor):
        if pub.selected_robot is not None:
            pub.select = lambda robot: None  # (for this call only: the class's select again after it)
        try:
            begin(executor)
        finally:
            pub.__dict__.pop("select", None)
    pub.begin_plan = begin_plan
    pub._lobby_keeps_selection = True


def _live_extensions(world):
    """The executor extensions publishing a plan run in `world` to the cramera viewer
    (the world served first if it is not yet: _live_serve)."""
    _live_serve(world)
    return [LIVE.progress()] if LIVE is not None and LIVE.world is world else []


TASK = None  # start()'s, for act()


def _failed(e):
    import traceback
    return Reply(ok=False, error=f"{type(e).__name__}: {e}"[:600], where=traceback.format_exc()[-1500:])


def start(robot, base, joints, obj, obj_pose, grasp_height=0.025, env=(), live=True):
    """CRAM's world for act(): `robot` (a model of ROBOTS) with its base at `base`
    [x, y, z, yaw] in the lobby, its joints {name: position}, the object `obj` (a
    model path) at `obj_pose` ([x, y, z, yaw] or [x, y, z, qw, qx, qy, qz]: its
    body's), and `env`: [[model, x, y, z, yaw]] that stand around, fixed (the
    table the robot is on), each at its origin's pose in the lobby. live: the world
    served to the cramera viewer, each plan published with it (_live_serve)."""
    global TASK
    t0 = time.time()
    try:
        TASK = Task(robot, base, obj, grasp_height, env)
        TASK.build(joints, obj_pose)
        return Reply(ok=True, secs=round(time.time() - t0, 2), obj=TASK.obj_in_lobby(), **_live_serve(TASK.world, live))
    except Exception as e:
        TASK = None
        return _failed(e)


def act(action, joints, obj_pose, held=None, target=None):
    """One action, 'park', 'pick' or 'place' (at `target` [x, y, z]: where the
    object's body goes, in the lobby's world), planned from the lobby's state now:
    its joints {name: position}, the object's pose (as start's) and whether the
    lobby sees it `held` (None: as CRAM has it). CRAM's world holding the object
    while the lobby's robot does not (a grasp that missed, the object dropped): CRAM
    lets go of it (Task.release), then it is where the lobby has it. Returns Reply {ok, actuators, joints
    ([joint, scale] each actuator's target is of), dt, ctrl: [[target per actuator]
    every dt s], gripper ({index, open, closed}: its actuator's), held (CRAM's, after it), obj (where
    CRAM has the object after it, in the lobby's world), released (CRAM let go of it
    first), secs} or {ok: False, error}."""
    t0 = time.time()
    if TASK is None:
        return Reply(ok=False, error="no task: start(...) first")
    try:
        released = held is False and TASK.attached()
        if released:
            if obj_pose is None:
                return Reply(ok=False, error="the object's pose is needed (CRAM holds it, the lobby does not)")
            TASK.release()
        TASK.sync(joints, obj_pose)
        acts, ctrl, dt = TASK.run([TASK.node(action, target)])
        return Reply(ok=True, actuators=acts, joints=[TASK.S["ctrl"][a] for a in acts], dt=dt, ctrl=ctrl, gripper=TASK.gripper(acts),
                     held=TASK.attached(), obj=TASK.obj_in_lobby(), released=released, secs=round(time.time() - t0, 2))
    except Exception as e:
        return _failed(e)


def pick_and_place(robot, base, joints, obj, obj_pose, target, grasp_height=0.025):
    """Open loop, in one go: park, pick up `obj`, place it at `target`, park, all
    planned from the state given (as start's and act's). Returns Reply {ok,
    actuators, dt, ctrl, secs, end (the object's body at the end, in the lobby's
    world)} or {ok: False, error}."""
    t0 = time.time()
    try:
        t = Task(robot, base, obj, grasp_height)
        t.build(joints, obj_pose)
        acts, ctrl, dt = t.run([t.node("park"), t.node("pick"), t.node("place", target), t.node("park")])
        return Reply(ok=True, actuators=acts, dt=dt, ctrl=ctrl, secs=round(time.time() - t0, 2), end=t.obj_in_lobby())
    except Exception as e:
        return _failed(e)


# ---- One action in lockstep with the lobby's physics (step_start, step_tick) ----
#
# As coraplex's PhysicallySimulatedPlanExecutor runs a plan against MuJoCo (its
# montessori demo's mujoco_demo.py), with the lobby's physics as the MuJoCo: one tick
# of CRAM's controller, its command (the actuated joints' positions in CRAM's world)
# the lobby's servos' set points, one control period of the lobby's physics, the next
# tick (the lobby's page drives it: cram/lockstep.js). What the physics does comes
# back as the bodies no servo moves (the object, every tick): the robot's joints stay
# where CRAM commands them, its servos get them there (as MujocoSim has it); nothing
# is put under the gripper (LetContactCarryTheBodies): contact carries the object, a
# grasp that misses drops it, CRAM's goals follow the object where it goes.

from coraplex.plans.executors import SimulatedPlanExecutor
from coraplex.robot_plans.plan_transformations import LetContactCarryTheBodies
from giskardpy.motion_control import MotionControl
from giskardpy.qp.qp_controller_config import QPControllerConfig
from datetime import timedelta


@dataclass(kw_only=True)
class LobbyPhysicsPlanExecutor(SimulatedPlanExecutor):
    """A plan ticked against the lobby's physics, one tick at a time (step_tick): the
    controller's rate `hz` (coraplex's physical simulation default: 100), contact
    carrying the bodies."""

    hz: float = 100.0
    plan_adaptations: list = dataclasses.field(default_factory=lambda: [LetContactCarryTheBodies()])

    def create_qp_controller_config(self):
        return QPControllerConfig(target_frequency=self.hz, braking_time=timedelta(seconds=0.1), verbose=False)


class Lockstep:
    """One action of TASK's ticked against the lobby's physics."""

    def __init__(self, task, action, target=None, hz=100.0):
        self.task, self.action, self.ticks, self.over, self.failure = task, action, 0, False, None
        world, S = task.world, task.S
        self.acts = list(S["ctrl"])
        self.dofs = [world.get_connection_by_name(S["ctrl"][a][0]).raw_dof.id for a in self.acts]
        self.scale = [S["ctrl"][a][1] for a in self.acts]
        # the object as the lobby has it, turned the way CRAM has it now (its symmetry
        # turn chosen by sync: kept for the action, every tick)
        self.turn = task.lobby_rotation().T @ task.body.global_pose.to_np()[:3, :3]
        self.ex = LobbyPhysicsPlanExecutor(context=StatechartContext.with_extensions(world, [RobotAccess(task.r)]),
                                           extensions=_live_extensions(world), hz=hz)
        sc = Statechart(context=self.ex.context)
        sc.add_node(Sequence(nodes=[task.node(action, target)]))
        self.ex.compile(sc)
        self.dt = 1.0 / hz

    def ctrl(self):
        """The lobby's actuators' targets: CRAM's command, scaled."""
        st = self.task.world.state
        return [round(float(st[d].position) * k, 6) for d, k in zip(self.dofs, self.scale)]

    def tick(self, obj_pose):
        """The object's pose from the lobby's physics in, one tick of CRAM's controller,
        its command out. Returns {ctrl, over, failure}."""
        ex = self.ex
        if not self.over:
            self.task.follow(obj_pose, self.turn)
            try:
                if timedelta(seconds=ex.time) >= ex.simulation_time_limit:
                    raise RuntimeError(f"longer than {ex.simulation_time_limit.total_seconds():.0f} s")
                ex.tick()
                self.ticks += 1
                if ex._is_over():
                    ex._raise_if_plan_failed()  # (MotionDidNotFinish, a candidate shortage…)
                    self.end(None)
            except Exception as e:  # (NoProgressError: it stopped getting closer to its goal; a candidate rejected…)
                self.end(e)
        return {"ctrl": self.ctrl(), "over": self.over, "failure": self.failure}

    def end(self, failure):
        self.over = True
        self.failure = None if failure is None else f"{type(failure).__name__}: {failure}"[:600]
        try:
            MotionControl.set_velocity_acceleration_jerk_to_zero(self.task.world)
            self.ex.finish_run()
        except Exception:
            pass
        try:
            self.ex.close()
        except Exception:
            pass


STEP = None  # step_start's, for step_tick


def step_start(action, joints, obj_pose, target=None, hz=100.0):
    """One action ('park', 'pick', 'place' at `target`, as act's) set up to run in
    lockstep with the lobby's physics (step_tick), from the lobby's state now (its
    joints, the object's pose, as act's). Returns Reply {ok, actuators, joints, dt
    (the control period, s), gripper, ctrl (the targets now), secs} or {ok: False,
    error}."""
    global STEP
    t0 = time.time()
    if TASK is None:
        return Reply(ok=False, error="no task: start(...) first")
    try:
        if STEP is not None and not STEP.over:
            STEP.end(RuntimeError("superseded"))
        STEP = None
        TASK.sync(joints, obj_pose)
        STEP = Lockstep(TASK, action, target, hz)
        return Reply(ok=True, actuators=STEP.acts, joints=[TASK.S["ctrl"][a] for a in STEP.acts], dt=STEP.dt,
                     gripper=TASK.gripper(STEP.acts), ctrl=STEP.ctrl(), secs=round(time.time() - t0, 2))
    except Exception as e:
        return _failed(e)


def step_tick(obj_pose):
    """One tick of step_start's action: the object's pose (its body's, [x, y, z, qw,
    qx, qy, qz] in the lobby's world) after the lobby's physics ran one control period.
    Returns Reply {ok, ctrl (the actuators' targets for the next period), over,
    failure (why CRAM's plan failed, once over; None: it succeeded), ticks}."""
    if STEP is None:
        return Reply(ok=False, error="no action: step_start(...) first")
    try:
        return Reply(ok=True, ticks=STEP.ticks, **STEP.tick(obj_pose))
    except Exception as e:
        return _failed(e)


# ---- More than one robot in one CRAM world (scene_start, scene_act) ----

def _renamed(S, tag):
    """ROBOTS' data with the bodies made for it (TCP, fingertips) named for robot `tag`:
    two robots in one world (CRAM finds bodies by name)."""
    made = {S["tcp"], *(n for n, _, _ in S.get("tips", []))}

    def r(n):
        return f"{n}_{tag}" if n in made else n
    return {**S, "tcp": r(S["tcp"]), "tips": [[r(n), p, o] for n, p, o in S.get("tips", [])],
            "fingers": [[a, r(b), j] for a, b, j in S["fingers"]]}


def _prefix_names(top, prefix, joints=True):
    """`prefix` before the names of the bodies (and the joints, if `joints`) of the MJCF
    `top` (its root element), and where they are named (excludes, welds, cameras,
    equalities, tendons, actuators)."""
    bodies = {b.get("name") for b in top.iter("body") if b.get("name")}
    jnames = {j.get("name") for t in ("joint", "freejoint") for j in top.iter(t) if j.get("name")} if joints else set()
    for e in top.iter():
        for k in ("name", "body1", "body2", "body", "targetbody"):
            if e.get(k) in bodies and (k != "name" or e.tag == "body"):
                e.set(k, prefix + e.get(k))
        for k in ("name", "joint", "joint1", "joint2", "jointinparent"):
            if e.get(k) in jnames and (k != "name" or e.tag in ("joint", "freejoint")):
                e.set(k, prefix + e.get(k))


def _passive_xml(path, tmp, prefix="", joints=False):
    """A robot CRAM does not control (`path`: its MJCF), as CRAM's world takes it in (a
    copy in `tmp`, the lobby's unchanged): the joints of its root bodies a free joint
    instead (a planar base's x, y and yaw: CRAM's MJCF reader takes several joints in one
    body for one; Scene.sync puts the base where the lobby's joints have it; a free joint, a
    walking robot's, kept, named <root>_pose: its pose set as a whole), its actuators and
    keyframes taken out; `prefix` before each of its bodies' names (and where they are named:
    excludes, welds, cameras), so two robots' bodies of one name (TIAGo's and GARMI's base_link)
    are two in CRAM's world (its joints keep theirs: the lobby's state is taken by them;
    joints: theirs prefixed too, the mirror's: two of one model).
    Returns the copy's path and the joints taken out, {root body: [(name, type, axis)]} (a
    free one's: [])."""
    import xml.etree.ElementTree as ET
    tree = ET.parse(path)
    top = tree.getroot()
    here = os.path.dirname(os.path.abspath(path))
    for c in top.iter("compiler"):
        for k in ("meshdir", "texturedir", "assetdir"):
            if c.get(k) is not None:
                c.set(k, os.path.normpath(os.path.join(here, c.get(k))))
    if prefix:
        _prefix_names(top, prefix, joints)
    gone = {}
    for b in top.find("worldbody").findall("body"):
        for j in [j for j in b if j.tag in ("joint", "freejoint")]:
            if j.tag == "freejoint" or j.get("type") == "free":
                j.set("name", f"{b.get('name')}_pose")
                gone.setdefault(b.get("name"), [])
                continue
            gone.setdefault(b.get("name"), []).append(
                (j.get("name"), j.get("type") or "hinge", [float(v) for v in (j.get("axis") or "0 0 1").split()]))
            b.remove(j)
        if gone.get(b.get("name")):  # (a free joint instead: CRAM's 6-DoF connection, its pose set as an object's)
            b.insert(0, ET.Element("freejoint", name=f"{b.get('name')}_pose"))
    for t in ("actuator", "keyframe"):
        for e in list(top.iter(t)):
            top.remove(e)
    out = os.path.join(tmp, os.path.basename(path))
    tree.write(out)
    return out, gone


class Scene:
    """Robots and objects in one CRAM world, in the lobby's frame (its origin, its z):
    each robot of ROBOTS at its base's pose, the objects at theirs, what stands around
    (fixed), the floor. An action is one robot's, planned with the others where they
    are (in its way: CRAM's world has them); what one has put down another picks up.
    The world stays between actions, as Task's."""

    def __init__(self, robots, objects, env=(), passive=None, avoid=None):
        """robots: {name: [model, x, y, z, yaw]} (the lobby's names), objects: {name:
        model}, env: [[model, x, y, z, yaw]], passive: robots CRAM does not control
        {name: [model, x, y, z, yaw]} (their spawn poses: their joints, a planar base's
        too, are synced as the others', from the lobby), avoid: None (no collision
        avoidance) or the distance (m) the robots' links keep from everything else
        (CRAM's AvoidExternalCollisions; the links that stand on what they are on
        excepted)."""
        for model, *_ in robots.values():
            if model not in ROBOTS:
                raise KeyError(f"CRAM has no robot class for {model} (lobby_cram.ROBOTS: {', '.join(ROBOTS)})")
        self.robots = {n: (m, [float(v) for v in base]) for n, (m, *base) in robots.items()}
        self.objects = dict(objects)
        self.env = [(m, [float(v) for v in pose]) for m, *pose in env or ()]
        self.passive = {n: (m, [float(v) for v in pose]) for n, (m, *pose) in (passive or {}).items()}
        self.avoid = avoid
        self.S = {n: _renamed(ROBOTS[m], n) for n, (m, _) in self.robots.items()}
        self.fingers = {j for S in self.S.values() for j in S["open"]}

    def build(self, joints, poses):
        world = MJCFParser.from_xml_string(FLOOR).create_world()  # (the lobby's floor, z 0)
        for model, (x, y, z, yaw) in self.env:
            world.merge_world_at_pose(MJCFParser.from_file(ASSETS + model.removeprefix("mjcf_assets/")).create_world(),
                                      _tf(x, y, z, yaw))
        self.r = {}
        for n, (model, (x, y, z, yaw)) in self.robots.items():
            S, path = self.S[n], ASSETS + model.removeprefix("mjcf_assets/")
            rw = MJCFParser.from_file(path).create_world()
            add_tcp_body(rw, S["hand"], S["tcp"], S["offset"], S.get("quat"))
            for name, parent, offset in S.get("tips", []):
                add_tcp_body(rw, parent, name, offset, size=0.0015)
            world.merge_world_at_pose(rw, _tf(x, y, z, yaw))
            key = (model, n)
            if key not in _classes:
                _classes[key] = make_robot_class(S, park_pose(path, S))
            self.r[n] = _classes[key].from_world(world)
            self.r[n].arm.end_effector.get_joint_state_by_type(GripperState.OPEN).apply_to(world)  # (nothing held)
        self.passive_root = {}  # name: (its root body, the joints taken out of it, its spawn pose)
        for n, (model, (x, y, z, yaw)) in self.passive.items():
            import tempfile
            path, gone = _passive_xml(ASSETS + model.removeprefix("mjcf_assets/"), tempfile.mkdtemp(prefix="lobby_passive_"))
            pw = MJCFParser.from_file(path).create_world()
            [(root_name, base_joints)] = gone.items() if gone else [(next(b for b in pw.bodies if b is not pw.root).name.name, [])]
            world.merge_world_at_pose(pw, _tf(x, y, z, yaw))
            body = next(b for b in world.bodies if b.name.name == root_name)
            self.passive_root[n] = (body, base_joints, (x, y, z, yaw))
        if self.avoid is not None:
            from semantic_digital_twin.collision_checking.collision_rules import AvoidExternalCollisions
            for n, r in self.r.items():  # (not its root and the link on it: they stand on the table)
                S = self.S[n]
                skip = {S["root"]} | {c.child.name.name for c in world.connections if c.parent.name.name == S["root"]}
                links = {b for b in r.bodies if b.name.name not in skip} if hasattr(r, "bodies") else None
                with world.modify_world():
                    world.collision_manager.add_default_rule(AvoidExternalCollisions(
                        buffer_zone_distance=float(self.avoid), violated_distance=0.0, robot=r,
                        **({"body_subset": links} if links else {})))
        self.world, self.body, self.free_parent, self.piece = world, {}, {}, {}
        for o, model in self.objects.items():
            ow = MJCFParser.from_file(ASSETS + model.removeprefix("mjcf_assets/")).create_world()
            name = next(b for b in ow.bodies if b is not ow.root).name.name
            world.merge_world_at_pose(ow, _tf(0, 0, 0, 0))
            self.body[o] = b = next(b for b in world.bodies if b.name.name == name and b not in self.body.values())
            self.free_parent[o] = b.parent_connection.parent
            with world.modify_world():
                self.piece[o] = ShapeSortingPiece(root=b, grasp_height=0.025)
                world.add_semantic_annotations([self.piece[o]])
        self.sync(joints, poses)

    def sync(self, joints, poses, robot=None):
        """The lobby's joints {robot: {name: position}} (not the fingers') and the
        objects' poses {name: [x, y, z, yaw] or [x, y, z, qw, qx, qy, qz]} (held: their
        position only); `robot`: the one about to act (a symmetric object's pose is
        told as it looks from its base)."""
        w = self.world
        with w.modify_world():
            for q in (joints or {}).values():
                for name, v in (q or {}).items():
                    if name in self.fingers:
                        continue  # (as Task.sync)
                    try:
                        w.state[w.get_connection_by_name(name).raw_dof.id].position = float(v)
                    except Exception:
                        pass
        w.notify_state_change()
        for n, (body, gone, (x, y, z, yaw)) in self.passive_root.items():  # (a passive robot's base: where its joints have it)
            q = (joints or {}).get(n) or {}
            if not gone or not q:
                continue
            T = _tf(x, y, z, yaw).to_np()
            for name, kind, axis in gone:
                v, a = float(q.get(name, 0.0)), np.array(axis) / np.linalg.norm(axis)
                M = np.eye(4)
                if kind == "slide":
                    M[:3, 3] = a * v
                else:
                    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
                    M[:3, :3] = np.eye(3) + math.sin(v) * K + (1 - math.cos(v)) * K @ K
                T = T @ M
            qw, qx, qy, qz = _mat_to_quat(T[:3, :3])
            with w.modify_world():
                body.parent_connection.origin = HomogeneousTransformationMatrix.from_xyz_quaternion(
                    *T[:3, 3], qx, qy, qz, qw, reference_frame=w.root)
        yaw = self.robots[robot][1][3] if robot else 0.0
        for o, pose in (poses or {}).items():
            if pose is None or o not in self.body:
                continue
            x, y, z, *rest = [float(v) for v in pose]
            q = [math.cos(rest[0] / 2), 0, 0, math.sin(rest[0] / 2)] if len(rest) == 1 else rest
            turns = SYMMETRY.get(self.objects[o])
            if self.holder(o):
                q = _mat_to_quat(self.body[o].global_pose.to_np()[:3, :3])  # (as Task.sync)
            elif turns:
                q = _qmul([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)],
                          _canonical(_qmul([math.cos(yaw / 2), 0, 0, -math.sin(yaw / 2)], q), turns))
            with w.modify_world():
                self.body[o].parent_connection.origin = HomogeneousTransformationMatrix.from_xyz_quaternion(
                    x, y, z, q[1], q[2], q[3], q[0], reference_frame=w.root)

    def release(self, o):
        """Object `o` let go of in CRAM's world: back under the parent it was built with,
        the world kept (as Task.release)."""
        if self.holder(o) is not None:
            self.world.move_branch(self.body[o], self.free_parent[o])

    def holder(self, o):
        """The robot CRAM's world has object `o` held by (None: none)."""
        p = self.body[o].parent_connection.parent
        if p in (self.free_parent[o], self.world.root):
            return None
        roots = {id(r.root): n for n, r in self.r.items()}
        while p is not None and id(p) not in roots:  # (up to a robot's root)
            c = getattr(p, "parent_connection", None)
            p = c.parent if c is not None else None
        return roots.get(id(p)) if p is not None else None

    def obj_in_lobby(self, o):
        return [round(float(v), 4) for v in self.body[o].global_pose.to_np()[:3, 3]]

    def tcp_goal_turn(self, robot, obj, target, tcp):
        """The turn (3x3, the world's frame) of object `obj` put at `target` that has
        the TCP holding it as `tcp` says: [approach, closing], each a direction in the
        robot's base frame ([x, y, z]), or approach "out" (level, from the base towards
        the target) and closing "side" (level, across that: to the base's left), "up",
        "down"; "-side" etc.: the other way."""
        _, (bx, by, bz, byaw) = self.robots[robot]
        c, s = math.cos(byaw), math.sin(byaw)
        Rb = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
        S = self.S[robot]
        px, py = S.get("pan_axis", [0.0, 0.0])
        bx, by = bx + c * px - s * py, by + s * px + c * py  # ("out": from the pan's axis)
        ia, ik = "xyz".index(S["approach"]), "xyz".index(S["closing"])
        ee, body = self.r[robot].arm.end_effector, self.body[obj]
        # where a place puts the TCP, from the object (CRAM's: its grasp of it, the point the fingers meet when
        # closed on it; held against a fixed jaw, that is not where the TCP is now)
        obj_T_tool = self.world.transform(ee.tool_frame_goal_for_grasp(ee.held_body_T_grasp), body).to_np()
        p_tool = np.array([float(v) for v in target[:3]])  # (the TCP's place there: first guess, the target)
        side = 0.0  # (how much the closing axis is towards the left of "out", level, the last time round)
        for _ in range(8):  # "out": towards the TCP itself (an arm of 5 joints points it only along a line through
            r = np.array([p_tool[0] - bx, p_tool[1] - by])  # its base's axis, or ROBOTS' aside beside it; the TCP,
            phi = math.atan2(r[1], r[0])  # held against a fixed jaw, is beside the object's centre)
            phi -= math.asin(max(-1.0, min(1.0, S.get("aside", 0.0) * side / (np.linalg.norm(r) or 1))))
            out = np.array([math.cos(phi), math.sin(phi), 0.0])

            def vec(v):
                if isinstance(v, str) and v.startswith("-"):  # (the other way: "-side", the base's right)
                    return -vec(v[1:])
                if isinstance(v, str):
                    return {"out": out, "side": np.cross([0, 0, 1.0], out), "up": np.array([0, 0, 1.0]),
                            "down": np.array([0, 0, -1.0])}[v]
                return Rb @ np.array(v, float)
            a, k = vec(tcp[0]), vec(tcp[1])
            a = a / np.linalg.norm(a)
            k = k - a * (k @ a)
            k = k / np.linalg.norm(k)
            R = np.zeros((3, 3))
            R[:, ia], R[:, ik] = a, k
            i3 = 3 - ia - ik  # (the third axis: right handed)
            R[:, i3] = np.cross(R[:, (i3 + 1) % 3], R[:, (i3 + 2) % 3])
            R_obj = R @ obj_T_tool[:3, :3].T
            p_tool = np.array([float(v) for v in target[:3]]) + R_obj @ obj_T_tool[:3, 3]
            side = float(k @ np.cross([0, 0, 1.0], out))
        return R_obj, R, p_tool  # (the object turned so: the TCP holding it turned as asked; the TCP's turn, place)

    def pick_grasp_turned(self, robot, obj, g, tcp):
        """Grasp `g` (the object's own, from above) turned as a pick's `tcp` says:
        ["out:<pitch>", "side" or "-side", <tilt>] -- the approach <pitch> degrees down
        (0: level, 90: from above, as `g`) along the arm's own line (from its base,
        its pan's axis, out: ROBOTS' aside), the fingers closing to the base's left
        ("side") or right ("-side") of it. An arm of 5 joints closes square on an
        object's faces from above only, or with one of them facing it: otherwise its
        roll turns the closing axis till it is square to the face nearest it seen from
        above, the jaws tilted out of level so, and the approach steeper till they are
        tilted no more than <tilt> degrees (10 if not given). The grasp is marked
        lobby_free_approach: CRAM's goals for it only where the TCP is and how its
        closing axis lies (_reach_closing_axis), the approach however the arm gets
        there (near <pitch>; 5 joints: a turn worked out here is seldom one it can get
        to exactly). Returns the grasp and its pitch (deg)."""
        name, _, deg = str(tcp[0]).partition(":")
        sign = {"side": 1.0, "-side": -1.0}.get(tcp[1] if len(tcp) > 1 else "side")
        if name != "out" or sign is None:
            raise ValueError(f"a pick's tcp: ['out:<pitch>', 'side' or '-side', <tilt>], not {tcp}")
        pitch, max_tilt = math.radians(float(deg or 0)), math.radians(float(tcp[2]) if len(tcp) > 2 else 10.0)
        _, (bx, by, bz, byaw) = self.robots[robot]
        c, s = math.cos(byaw), math.sin(byaw)
        S = self.S[robot]
        px, py = S.get("pan_axis", [0.0, 0.0])
        bx, by = bx + c * px - s * py, by + s * px + c * py
        W = self.body[obj].global_pose.to_np()
        G = g.grasp_pose.to_np()
        p = W[:3, :3] @ G[:3, 3] + W[:3, 3]  # (the grasp's point, in the world)
        ext = [2 * e for e in self._half_extents(obj)]
        up = np.array([0, 0, 1.0])
        # the object's horizontal axes, from above (it stands upright: SYMMETRY's canonical turn)
        axes = [v / np.linalg.norm(v) for v in (np.array([*W[:2, i], 0.0]) for i in (0, 1)) if np.linalg.norm(v) > 0.5]
        p_tcp, k = p.copy(), None
        for _ in range(6):  # ("out" towards the TCP, held against a fixed jaw beside the grasp's point)
            r = p_tcp[:2] - [bx, by]
            side = sign if k is None else float(k @ np.cross(up, out))
            phi = math.atan2(r[1], r[0]) - math.asin(max(-1.0, min(1.0, S.get("aside", 0.0) * side / (np.linalg.norm(r) or 1))))
            out = np.array([math.cos(phi), math.sin(phi), 0.0])
            ss = sign * np.cross(up, out)  # (the way the fingers close, level)
            ax = max((v * f for v in axes for f in (1, -1)), key=lambda v: v @ ss)  # (the face's normal nearest it)
            beta = math.atan2(ax @ out, ax @ ss)  # (how far it is turned from ss, towards out: within 45 degrees)
            th = pitch
            while True:  # (steeper till the jaws are tilted little enough)
                alpha = math.atan2(math.sin(beta), math.cos(beta) * math.sin(th))
                if math.asin(min(1.0, abs(math.sin(alpha)) * math.cos(th))) <= max_tilt + 1e-9 or th >= math.pi / 2:
                    break
                th = min(math.pi / 2, th + math.radians(5))
            a = math.cos(th) * out - math.sin(th) * up
            u = math.sin(th) * out + math.cos(th) * up
            k = math.cos(alpha) * ss + math.sin(alpha) * u
            d = float(np.abs(W[:3, :3].T @ k) @ ext) / 2 + S["fixed_jaw"] if "fixed_jaw" in S else 0.0
            p_tcp = p - d * k  # (Scene.node's shift)
        if th >= math.pi / 2 - 1e-9:
            return g, 90.0  # (from above: the object's own grasp, turned about the vertical as it is)
        R = W[:3, :3].T @ np.column_stack([a, k, np.cross(a, k)])  # (the grasp's frame, in the object's)
        w_, x_, y_, z_ = _mat_to_quat(R)
        rf = g.grasp_pose.reference_frame
        pose = HomogeneousTransformationMatrix.from_xyz_quaternion(*G[:3, 3], x_, y_, z_, w_, reference_frame=rf).pose
        g = dataclasses.replace(g, grasp_pose=pose)
        return g, math.degrees(th)

    def _half_extents(self, obj):
        bb = self.body[obj].collision.as_bounding_box_collection_in_frame(self.body[obj]).bounding_box()
        return [(i.upper - i.lower) / 2 for i in (bb.x_interval, bb.y_interval, bb.z_interval)]

    def node(self, robot, action, obj=None, target=None, grasp_height=None, tuning=None, params=None, tcp=None):
        r, S = self.r[robot], self.S[robot]

        def kwargs(cls, strict=True):  # ROBOTS' tuning, then the call's (of them, cls's own), then params (all cls's own)
            own = {f.name for f in dataclasses.fields(cls) if f.init}
            bad = sorted(set(params or {}) - own)
            if bad and strict:
                raise TypeError(f"{cls.__name__} has no parameter {', '.join(bad)} (it has: {', '.join(sorted(own))})")
            return {k: v for k, v in {**S.get("tuning", {}), **(tuning or {}), **(params or {})}.items() if k in own}
        if action == "park":
            return ParkArmsAction(**{**kwargs(ParkArmsAction), "arms": r.all_arms})
        if action == "pick":
            piece = self.piece[obj]
            if grasp_height is not None:
                piece.grasp_height = grasp_height
            [g] = piece.grasp_candidates()
            self.pick_pitch = None
            if tcp:  # (turned: pick_grasp_turned's)
                g, self.pick_pitch = self.pick_grasp_turned(robot, obj, g, tcp)
            else:  # (from above: the hand turned least)
                g = _grasp_nearest_hand(self.world, S, self.objects[obj], self.body[obj], g)
            if "fixed_jaw" in S:  # (as Task.node)
                d = g.width_along_closing_axis / 2 + S["fixed_jaw"]
                M = g.grasp_pose.to_np() @ np.array([[1, 0, 0, 0], [0, 1, 0, -d], [0, 0, 1, 0], [0, 0, 0, 1.0]])
                rf = g.grasp_pose.reference_frame
                g = dataclasses.replace(g, grasp_pose=Pose(position=Point3(*M[:3, 3], reference_frame=rf),
                                                           orientation=g.grasp_pose.orientation, reference_frame=rf))
            if self.pick_pitch is not None and self.pick_pitch < 90:
                g.lobby_free_approach = True  # (_reach_closing_axis)
            return PickUpAction(**{**kwargs(PickUpAction), "grasp": g, "arm": r.arm})
        if action == "place":
            # (turned as the robot's base is: in Task's world, the base's frame, no turn; tcp: so the TCP is so)
            yaw = self.robots[robot][1][3]
            via = None
            if tcp in ("any", "level"):  # (any turn: PlaceAnyTurn; where the TCP goes: as if the object were turned as the base
                # is; "level": the object level too, PlaceLevel)
                goal = HomogeneousTransformationMatrix.from_xyz_rpy(*[float(v) for v in target[:3]], 0.0, 0.0, yaw,
                                                                    reference_frame=self.world.root).pose
                return (PlaceLevel if tcp == "level" else PlaceAnyTurn)(**{**kwargs(PlaceAction), "object_designator": self.piece[obj], "target_location": goal})
            if tcp:
                R, Rt, p_tool = self.tcp_goal_turn(robot, obj, target, tcp)
                w_, x_, y_, z_ = _mat_to_quat(R)
                goal = HomogeneousTransformationMatrix.from_xyz_quaternion(*[float(v) for v in target[:3]], x_, y_, z_, w_,
                                                                           reference_frame=self.world.root).pose
                if len(tcp) > 2 and tcp[2]:  # via: [back, up] (m): the TCP turned so first, that far back along its
                    a = Rt[:, "xyz".index(S["approach"])]  # approach from its place there, and up (on the line it can be on)
                    p = p_tool - a * tcp[2][0] + np.array([0, 0, tcp[2][1]])
                    w_, x_, y_, z_ = _mat_to_quat(Rt)
                    via = MoveManipulatorAction(**{**kwargs(MoveManipulatorAction, False), "end_effector": r.arm.end_effector,
                                                   "allow_gripper_collision": False,
                                                   "target_pose": HomogeneousTransformationMatrix.from_xyz_quaternion(
                                                       *p, x_, y_, z_, w_, reference_frame=self.world.root).pose})
            else:
                goal = HomogeneousTransformationMatrix.from_xyz_rpy(*[float(v) for v in target[:3]], 0.0, 0.0, yaw,
                                                                    reference_frame=self.world.root).pose
            place = PlaceAction(**{**kwargs(PlaceAction), "object_designator": self.piece[obj], "target_location": goal})
            return [via, place] if via else place
        raise ValueError(f"no action {action} (park, pick, place)")

    def run(self, robot, nodes):
        """As Task.run, robot `robot`'s."""
        S, world = self.S[robot], self.world
        acts = list(S["ctrl"])
        dofs = [world.get_connection_by_name(S["ctrl"][a][0]).raw_dof.id for a in acts]
        scale = [S["ctrl"][a][1] for a in acts]
        ctrl = []

        def sample():
            ctrl.append([round(float(world.state[d].position) * k, 5) for d, k in zip(dofs, scale)])
        sample()
        ex = KinematicallySimulatedPlanExecutor(StatechartContext.with_extensions(world, [RobotAccess(self.r[robot])]),
                                                extensions=_live_extensions(world), collision_avoidance=self.avoid is not None)
        tick = ex.tick

        def ticked(*a, **kw):
            out = tick(*a, **kw)
            sample()
            return out
        ex.tick = ticked
        try:
            sc = Statechart(context=ex.context)
            sc.add_node(Sequence(nodes=nodes))
            ex.compile(sc)
            ex.execute()
            dt = float(ex.time) / max(1, len(ctrl) - 1) if getattr(ex, "time", None) else DT
        finally:
            ex.close()
        sample()
        return acts, ctrl, round(dt, 4)

    def gripper(self, robot, acts):
        S = self.S[robot]
        j, k = S["ctrl"][S["gripper"]]
        return {"index": acts.index(S["gripper"]), "open": S["open"][j] * k, "closed": S["closed"][j] * k}


SCENE = None  # scene_start()'s, for scene_act()


def _listed(n):
    return n if isinstance(n, list) else [n]


def scene_start(robots, joints, objects, poses, env=(), live=True, passive=None, avoid=None):
    """CRAM's world for scene_act(): `robots` {name: [model, x, y, z, yaw]} (each a
    model of ROBOTS, its base's pose in the lobby), their `joints` {name: {joint:
    position}} (a passive robot's too), `objects` {name: model} at `poses` {name: pose}
    (as start's), `env` (as start's), `live` (as start's), `passive` and `avoid`
    (Scene's: robots CRAM does not control, at their spawn poses; collision avoidance,
    the distance kept)."""
    global SCENE
    t0 = time.time()
    try:
        SCENE = Scene(robots, objects, env, passive, avoid)
        SCENE.build(joints, poses)
        return Reply(ok=True, secs=round(time.time() - t0, 2), objects={o: SCENE.obj_in_lobby(o) for o in SCENE.objects},
                     **_live_serve(SCENE.world, live))
    except Exception as e:
        SCENE = None
        return _failed(e)


def scene_act(robot, action, joints, poses, obj=None, held=None, target=None, grasp_height=None, tuning=None, params=None,
              tcp=None):
    """One action of robot `robot`, as act()'s: 'park', 'pick' (object `obj`, its
    grasp `grasp_height` m over its bottom) or 'place' (`obj` at `target`), planned
    from the lobby's state: every robot's joints {name: {joint: position}}, the
    objects' poses {name: pose}, and whether the lobby sees `obj` `held` by `robot`
    (None: as CRAM has it). CRAM's world holding it while the lobby's robot does not:
    let go of (Scene.release), then where the lobby has it. tuning: PickUpAction's and PlaceAction's
    parameters over ROBOTS' (e.g. {"retreat_distance": 0.2}: lifted 20 cm, clear of
    the other robot; each action takes those it has), params: this action's own
    (PickUpAction's, PlaceAction's, ParkArmsAction's fields, e.g. {"lift_linear_velocity":
    0.05}; over tuning; one it does not have: an error). tcp: a place's, how the TCP
    holding the object is turned there (Scene.tcp_goal_turn: e.g. ["out", "side"]: level,
    pointing away from the base, the jaws closing across; "any": however the arm gets
    there, only the TCP's position a goal (PlaceAnyTurn); "level": the object put down
    level, where it goes and its axis most upright now upright its goals (PlaceLevel: an arm
    of 5 joints gets there only pitched as at the pick); none: as it held it, the
    object turned as the base is); a pick's, how its grasp is turned
    (Scene.pick_grasp_turned: e.g. ["out:45", "side"], from the base 45 degrees
    down; none: the object's own, from above; a list of them, e.g. [["out:30", "side"],
    None]: each tried in turn, the first CRAM plans; a place's too, e.g. ["level", "any"]). Returns act()'s Reply (obj: where CRAM has
    `obj` after it; pitch: a turned pick's, in degrees down; tcp: the one planned)."""
    t0 = time.time()
    if SCENE is None:
        return Reply(ok=False, error="no scene: scene_start(...) first")
    try:
        released = bool(obj) and held is False and SCENE.holder(obj) == robot
        if released:
            SCENE.release(obj)
        # a pick's or a place's tcp: one, or several to try in turn ([[...], [...], None], ["level", "any"]: the first CRAM plans)
        several = all(t is None or isinstance(t, list) or (action == "place" and t in ("any", "level")) for t in tcp or [0])
        tries = tcp if action in ("pick", "place") and isinstance(tcp, list) and tcp and several else [tcp]
        for n, t in enumerate(tries):
            SCENE.sync(joints, poses, robot)  # (anew: a failed plan leaves CRAM's robot where it stopped)
            SCENE.pick_pitch = None
            try:
                acts, ctrl, dt = SCENE.run(robot, [*_listed(SCENE.node(robot, action, obj, target, grasp_height, tuning, params, t))])
                break
            except Exception:
                if n == len(tries) - 1:
                    raise
        S = SCENE.S[robot]
        return Reply(ok=True, actuators=acts, joints=[S["ctrl"][a] for a in acts], dt=dt, ctrl=ctrl,
                     gripper=SCENE.gripper(robot, acts), held=bool(obj) and SCENE.holder(obj) == robot,
                     obj=obj and SCENE.obj_in_lobby(obj), released=released, secs=round(time.time() - t0, 2),
                     pitch=SCENE.pick_pitch and round(SCENE.pick_pitch), tcp=t)
    except Exception as e:
        return _failed(e)


# ---- GARMI's transport, open loop: coraplex's GARMI apartment demo in the lobby's world ----
#
# coraplex's demo (coraplex/demos/coraplex_garmi_demo, the workshop's garmi_lobby_demo.py):
# park, carry a bowl to the table, carry a spoon out of a drawer (opened first:
# OpenDrawerBeforeMoveAndPickUp) to the table. Here all of it planned at once in CRAM's
# kinematic simulation, in this kernel (giskard in-process: no world kept in step with
# another process over ROS, which loses updates), in the lobby's apartment, with the
# lobby's objects at their poses there, GARMI where the lobby has it; the lobby plays it
# back. GARMI is CRAM's own (semantic_digital_twin.robots.garmi.Garmi, from
# garmi_description's URDF: the class finds links the lobby's MJCF has not), its joints
# named as the lobby's.

# the lobby's GARMI's actuators, each the target of one CRAM joint, times a scale (a
# hand's: 0..255 for 0..0.04 m of each finger, as the Panda's)
GARMI_CTRL = {**{f"{s}_fr3_joint{i}": [f"{s}_fr3_joint{i}", 1.0] for s in ("left", "right") for i in range(1, 8)},
              "left_gripper": ["left_fr3_finger_joint1", 255 / 0.04], "right_gripper": ["right_fr3_finger_joint1", 255 / 0.04],
              "head_pan": ["o1_motor_1", 1.0], "head_tilt": ["o1_motor_2", 1.0], "lift": ["lift_0_lower_joint", 1.0]}


def _object_mesh(model, out):
    """An object of the library as one mesh file (`out`, .stl) in its free body's frame,
    as MuJoCo has it (its visual meshes, recentred and scaled as MuJoCo does): CRAM's
    body of it, the same shape where the lobby has it."""
    import trimesh
    m = mujoco.MjModel.from_xml_path(ASSETS + model.removeprefix("mjcf_assets/"))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    free = next(j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE)
    b = m.jnt_bodyid[free]
    R0, p0 = d.xmat[b].reshape(3, 3), d.xpos[b]
    meshes = []
    for g in range(m.ngeom):
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or m.geom_contype[g] or m.geom_conaffinity[g]:
            continue  # (the visual meshes: no contacts)
        k = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
        f = m.mesh_face[m.mesh_faceadr[k]:m.mesh_faceadr[k] + m.mesh_facenum[k]]
        R, p = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g]
        meshes.append(trimesh.Trimesh(((v @ R.T + p) - p0) @ R0, f, process=False))
    if not meshes:  # (no visual mesh: one made of boxes, e.g. the wooden tray: its colliding boxes)
        for g in range(m.ngeom):
            if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_BOX or not (m.geom_contype[g] or m.geom_conaffinity[g]):
                continue
            T = np.eye(4)
            T[:3, :3] = R0.T @ d.geom_xmat[g].reshape(3, 3)
            T[:3, 3] = R0.T @ (d.geom_xpos[g] - p0)
            meshes.append(trimesh.creation.box(extents=2 * m.geom_size[g], transform=T))
    trimesh.util.concatenate(meshes).export(out)
    return out


def _pose_matrix(pose):
    x, y, z, w, qx, qy, qz = [float(v) for v in pose]
    return HomogeneousTransformationMatrix.from_xyz_quaternion(x, y, z, qx, qy, qz, w)


def _xy_yaw(M):
    return [round(float(M[0, 3]), 4), round(float(M[1, 3]), 4), round(math.atan2(M[1, 0], M[0, 0]), 4)]


TURNED = set()  # the drawers' joints _cram_env turned the other way (CRAM's position: the lobby's negated)


def _cram_env(path, tmp):
    """The environment at `path` as CRAM is to read it (a copy in `tmp`, the lobby's
    model unchanged): each drawer (a body with a slide joint whose range goes below 0
    to 0, or from 0 up) with its handle in a body of its own, <drawer>_handle (CRAM opens a
    drawer by its handle), and, one whose range goes below 0, its joint turned the other way
    (CRAM has a drawer closed at its lower limit; one from 0 up is so already: it opens along
    its axis): the drawer's own handle, its collision geoms farthest out the way it opens (the
    bar, and what is within 3 cm of it: its posts), moved into that body at the bar's centre;
    a bar 14 cm wide 2.5 cm before its front only where it has none (a flat front)."""
    import xml.etree.ElementTree as ET
    m = mujoco.MjModel.from_xml_path(path)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    tree = ET.parse(path)
    top = tree.getroot()
    base = os.path.dirname(os.path.abspath(path))
    for c in top.iter("compiler"):
        for k in ("meshdir", "texturedir", "assetdir"):
            if c.get(k) is not None:
                c.set(k, os.path.join(base, c.get(k)))
    bodies = {b.get("name"): b for b in top.iter("body")}
    for j in range(m.njnt):
        lo, hi = m.jnt_range[j]
        below, above = lo < 0 and abs(hi) < 1e-9, abs(lo) < 1e-9 and hi > 0  # (closed at 0: opening the other way, along its axis)
        if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_SLIDE or not (below or above):
            continue
        b = m.jnt_bodyid[j]
        name = m.body(b).name
        el = next(e for e in bodies[name].iter("joint") if e.get("name") == m.joint(j).name)
        axis = np.array([float(v) for v in (el.get("axis") or "0 0 1").split()])
        if below:
            el.set("axis", " ".join(f"{-v:g}" for v in axis))
            el.set("range", f"0 {-lo:g}")
            TURNED.add(m.joint(j).name)
        out = (-axis if below else axis) / np.linalg.norm(axis)
        # its own handle: its small collision geoms farthest out (the bar), with those near it
        els = [e for e in bodies[name] if e.tag == "geom"]
        gs = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b]
        coll = [g for g in gs if m.geom_contype[g] or m.geom_conaffinity[g]]
        small = [g for g in coll if np.max(m.geom_size[g]) < 0.12]
        if small and len(els) == len(gs):
            bar = max(small, key=lambda g: m.geom_pos[g] @ out)
            if (m.geom_pos[bar] @ out) > max((m.geom_pos[g] @ out for g in coll if g not in small), default=-1e9):
                at = m.geom_pos[bar].copy()
                hb = ET.SubElement(bodies[name], "body", name=f"{name}_handle", pos=" ".join(f"{v:.6g}" for v in at))
                for g in small:
                    if (m.geom_pos[bar] - m.geom_pos[g]) @ out < 0.03:
                        el_g = els[gs.index(g)]
                        bodies[name].remove(el_g)
                        el_g.set("pos", " ".join(f"{v:.6g}" for v in m.geom_pos[g] - at))
                        el_g.set("quat", " ".join(f"{v:.6g}" for v in m.geom_quat[g]))
                        hb.append(el_g)
                continue
        # none: a bar before its front, its collision geoms' farthest along the way it opens, in its frame
        R0, p0 = d.xmat[b].reshape(3, 3), d.xpos[b]
        pts = []
        for g in coll:
            c, h = m.geom_aabb[g][:3], m.geom_aabb[g][3:]
            R = d.geom_xmat[g].reshape(3, 3)
            for sx in (-1, 1):
                for sy in (-1, 1):
                    for sz in (-1, 1):
                        pts.append(R0.T @ (d.geom_xpos[g] + R @ (c + h * [sx, sy, sz]) - p0))
        if not pts:
            continue
        pts = np.array(pts)
        front = pts[np.argmax(pts @ out)] @ out
        centre = (pts.min(0) + pts.max(0)) / 2
        at = centre - (centre @ out) * out + (front + 0.025) * out
        along = np.cross([0, 0, 1.0], out)
        ET.SubElement(bodies[name], "body", name=f"{name}_handle", pos=" ".join(f"{v:.4f}" for v in at)).append(
            ET.Element("geom", type="box", size=" ".join(f"{v:.4f}" for v in np.abs(along) * 0.07 + np.abs(out) * 0.012 + [0, 0, 0.01]),
                       contype="1", conaffinity="1", group="3"))
    out_path = os.path.join(tmp, os.path.basename(path))
    tree.write(out_path)
    return out_path


def _lobby_garmi_xml(path, tmp):
    """The lobby's GARMI (`path`: garmi.xml, or garmi_planar.xml) as CRAM's Garmi class
    reads it (a copy in `tmp`, the lobby's unchanged), in the shape of its URDF: the
    root <worldbody> (renamed base_link once parsed: LobbyGarmi.from_description; CRAM's
    drive moves it), base_link's contents in chassis_link on it at base_link's pose (the
    mobile base's root; base_link's free or planar joints gone), the lift's lift_0_base and lift_0_mount_rotated named lift_0_base_link and
    lift_0_mount_rotated_link, neck_1 over neck_2 (the neck's root: the pan joint below
    it), <side>_fr3_link8 between link7 and the hand (the arms' tip, FR3's flange, 10.7 cm
    on), the TCP sites <side>_fr3_hand_tcp bodies (the grippers' tool frames)."""
    import xml.etree.ElementTree as ET
    tree = ET.parse(path)
    top = tree.getroot()
    here = os.path.dirname(os.path.abspath(path))
    for c in top.iter("compiler"):
        for k in ("meshdir", "texturedir", "assetdir"):
            if c.get(k) is not None:
                c.set(k, os.path.normpath(os.path.join(here, c.get(k))))
    parent = {c: p for p in top.iter() for c in p}
    bodies = {b.get("name"): b for b in top.iter("body")}
    world, base = top.find("worldbody"), bodies["base_link"]
    off = np.array([float(v) for v in (base.get("pos") or "0 0 0").split()])
    if (base.get("quat") or "1 0 0 0").split() != ["1", "0", "0", "0"]:
        raise ValueError("base_link turned: not moved onto the worldbody")
    base_joints = {j.get("name") for j in base if j.tag in ("joint", "freejoint")}
    # (base_link's contents into chassis_link, at base_link's pose: the mobile base's root,
    # the lift below it, as the URDF has them)
    chassis = ET.SubElement(world, "body", name="chassis_link", pos=" ".join(f"{x:g}" for x in off))
    if base.get("childclass"):
        chassis.set("childclass", base.get("childclass"))
    for child in list(base):
        base.remove(child)
        if child.tag not in ("joint", "freejoint"):
            chassis.append(child)
    parent[base].remove(base)
    for e in top.iter():  # (what referred to base_link: chassis_link now)
        for k in ("body1", "body2", "body"):
            if e.get(k) == "base_link":
                e.set(k, "chassis_link")
    for act in top.iter("actuator"):
        for a in list(act):
            if a.get("joint") in base_joints:
                act.remove(a)
    for k in list(top.iter("keyframe")):
        top.remove(k)
    renames = {"lift_0_base": "lift_0_base_link", "lift_0_mount_rotated": "lift_0_mount_rotated_link"}
    for e in top.iter():
        for k in ("name", "body1", "body2", "body"):
            if e.tag in ("body", "exclude", "weld", "connect") and e.get(k) in renames:
                e.set(k, renames[e.get(k)])
    neck = bodies["neck_2"]
    up = parent[neck]
    i = list(up).index(neck)
    up.remove(neck)
    neck1 = ET.Element("body", name="neck_1")
    neck1.append(neck)
    up.insert(i, neck1)
    for side in ("left", "right"):
        link7 = bodies[f"{side}_fr3_link7"]
        link8 = ET.Element("body", name=f"{side}_fr3_link8", pos="0 0 0.107")
        for b in [b for b in link7 if b.tag == "body" and (b.get("pos") or "").split() == ["0", "0", "0.107"]]:
            link7.remove(b)
            b.attrib.pop("pos")
            link8.append(b)
        link7.append(link8)
        for site in top.iter("site"):
            if site.get("name") == f"{side}_fr3_hand_tcp":
                site.tag = "body"
                site.attrib.pop("size", None)
                if GARMI_TCP is not None:
                    site.set("pos", f"0 0 {GARMI_TCP}")
    out = os.path.join(tmp, "lobby_garmi.xml")
    tree.write(out)
    return out


GARMI_TCP = 0.15  # m: CRAM's GARMI's TCP this far out from its hand (the asset's site: 0.1295, the middle of its 7 cm
                  # long fingertips, 9.45-16.45 cm out: a handle grasped there, the hand went 3.5 cm past it; here 1.45 cm
                  # in from the tips' ends: the fingers closing on it nearer their tips); None: the asset's
GARMI_SELF_BUFFER = 0.03  # m: GARMI's links keep this far from each other (CRAM's Garmi's AvoidSelfCollisions)
GARMI_SELF_SAMPLES = 200  # random poses _self_collision_allowed tries
GARMI_SELF_ALWAYS = 0.95  # a pair this near in this share of them: neighbours the joints cannot part


def _self_collision_allowed(xml, buffer, samples=GARMI_SELF_SAMPLES, always=GARMI_SELF_ALWAYS, seed=0):
    """The pairs of the MJCF `xml`'s colliding bodies a self-collision avoidance keeping
    `buffer` m between its links leaves out, as MoveIt's setup assistant would: those
    MuJoCo never collides (a body and its parent, welded together or not; its
    <exclude>s), those within `buffer` of each other in `always` of `samples` random
    poses (its joints within their ranges: neighbours that cannot be parted), and those
    of one hand (its fingers close on each other). {(name, name)}: MuJoCo's body names."""
    import itertools
    m = mujoco.MjModel.from_xml_path(xml)
    d = mujoco.MjData(m)
    geoms = defaultdict(list)
    for g in range(m.ngeom):
        if m.geom_contype[g] or m.geom_conaffinity[g]:
            geoms[int(m.geom_bodyid[g])].append(g)
    weld, parent = m.body_weldid, m.body_parentid
    excluded = {int(x) for x in m.exclude_signature}

    def never(a, b):
        wa, wb = weld[a], weld[b]
        return (wa == wb or (parent[wa] and weld[parent[wa]] == wb) or (parent[wb] and weld[parent[wb]] == wa)
                or ((a << 16) + b) in excluded or ((b << 16) + a) in excluded)

    def hand(b):  # (the <side>_fr3_hand a body is in, if any)
        while b:
            if m.body(b).name.endswith("_hand"):
                return b
            b = parent[b]
        return None
    fromto = np.zeros(6)

    def near(a, b):
        return min(mujoco.mj_geomDistance(m, d, g1, g2, buffer, fromto) for g1 in geoms[a] for g2 in geoms[b]) < buffer
    pairs = list(itertools.combinations(sorted(geoms), 2))
    allowed = {(a, b) for a, b in pairs if never(a, b) or (hand(a) and hand(a) == hand(b))}
    joints = [j for j in range(m.njnt) if m.jnt_type[j] in (mujoco.mjtJoint.mjJNT_SLIDE, mujoco.mjtJoint.mjJNT_HINGE)]
    rng, count = np.random.default_rng(seed), defaultdict(int)
    checked = [p for p in pairs if p not in allowed]
    for _ in range(samples):
        for j in joints:
            lo, hi = m.jnt_range[j] if m.jnt_limited[j] else (-math.pi, math.pi)
            d.qpos[m.jnt_qposadr[j]] = rng.uniform(lo, hi)
        mujoco.mj_kinematics(m, d)
        for p in checked:
            if near(*p):
                count[p] += 1
    allowed |= {p for p, k in count.items() if k >= always * samples}
    return {(m.body(a).name, m.body(b).name) for a, b in allowed}


_LOBBY_GARMI = {}  # LobbyGarmi's class, the model it is read from (set by garmi_world), and CRAM's copy of it (xml)


def _lobby_garmi_class():
    """Garmi read from the lobby's MJCF (_lobby_garmi_xml) instead of its URDF. Its
    collision rules: Garmi's, its links kept GARMI_SELF_BUFFER from each other but for the
    pairs _self_collision_allowed finds in the lobby's model (Garmi's are its SRDF's, of
    the URDF's collision links: the lobby's model has others)."""
    if "cls" in _LOBBY_GARMI:
        return _LOBBY_GARMI["cls"]
    from semantic_digital_twin.collision_checking.collision_matrix import CollisionCheck
    from semantic_digital_twin.collision_checking.collision_rules import AvoidExternalCollisions, AvoidSelfCollisions, SelfCollisionMatrixRule
    from semantic_digital_twin.robots.garmi import Garmi

    @dataclass(eq=False)
    class LobbyGarmi(Garmi):
        @classmethod
        def from_description(cls):
            import tempfile
            _LOBBY_GARMI["xml"] = _lobby_garmi_xml(_LOBBY_GARMI["path"], tempfile.mkdtemp(prefix="lobby_garmi_"))
            world = MJCFParser.from_file(_LOBBY_GARMI["xml"]).create_world()
            with world.modify_world():
                world.root.name = PrefixedName("base_link")
            return cls.from_world(world)

        def _setup_collision_rules(self):
            cm = self._world.collision_manager
            cm.add_default_rule(AvoidExternalCollisions(buffer_zone_distance=0.05, violated_distance=0.0, robot=self))
            # (the base's shell keeps a wider berth, as Garmi's: its covers, here the chassis)
            cm.add_default_rule(AvoidExternalCollisions(buffer_zone_distance=0.2, violated_distance=0.05, robot=self,
                                                        body_subset={self._world.get_body_in_branch_by_name(self.root, "chassis_link")}))
            # (its links clear of each other: an arm not through its body, nor through the other arm)
            allowed = set()
            for a, b in _self_collision_allowed(_LOBBY_GARMI["xml"], GARMI_SELF_BUFFER):
                try:
                    ba, bb = (self._world.get_body_in_branch_by_name(self.root, n) for n in (a, b))
                except Exception:
                    continue  # (a body CRAM's world has not: none of GARMI's)
                if ba.has_collision() and bb.has_collision():
                    allowed.add(CollisionCheck.create_for_bodies_with_collision(ba, bb))
            cm.add_ignore_collision_rule(SelfCollisionMatrixRule(allowed_collision_pairs=allowed))
            cm.add_default_rule(AvoidSelfCollisions(buffer_zone_distance=GARMI_SELF_BUFFER, violated_distance=0.0, robot=self))
    # (CRAM names a semantic annotation's type by its module and finds it by importing
    # that, merging worlds: this kernel's namespace is no module. Kept with Garmi's own.)
    import semantic_digital_twin.robots.garmi as garmi_module
    LobbyGarmi.__module__, LobbyGarmi.__qualname__ = garmi_module.__name__, "LobbyGarmi"
    garmi_module.LobbyGarmi = LobbyGarmi
    _LOBBY_GARMI["cls"] = LobbyGarmi
    return LobbyGarmi


def garmi_world(base, joints, objects, env, drive=(0.1, 0.1), robot=None, passive=None):
    """garmi_transport's CRAM world: the apartment, the objects, GARMI (as its
    arguments; `robot`: the lobby's model of it, e.g. "mjcf_assets/robots/aicor/
    garmi_planar/garmi_planar.xml", read as _lobby_garmi_xml has it: CRAM plans with the
    lobby's GARMI, its links and its TCP; None: CRAM's own, from garmi_description's
    URDF). An object named neither "bowl" nor "spoon" is a body of no semantic
    annotation (e.g. a tray: what CRAM's GARMI keeps clear of and puts things on).
    passive: robots CRAM does not control {name: [model, x, y, z, yaw]} (e.g. a G1 a
    person teleoperates: _passive_xml's, its base a free joint), where the lobby has them
    (_garmi_passive_sync). Returns (world, robot, kinds); world._lobby_passive {name: its
    root body}."""
    import tempfile
    from semantic_digital_twin.reasoning.world_reasoner import WorldReasoner
    from semantic_digital_twin.robots.garmi import Garmi
    from semantic_digital_twin.semantic_annotations.semantic_annotations import Bowl, Drawer, Handle, Spoon
    from semantic_digital_twin.specifications.connections import Connection6DoFSpecification
    from semantic_digital_twin.specifications.kinematic_structure_entities import BodySpecification
    from semantic_digital_twin.specifications.robots import RobotSpecification
    from semantic_digital_twin.specifications.worlds import WorldSpecification
    kinds = {"bowl": Bowl, "spoon": Spoon}
    # (no floor: the base stands on it, its covers a few mm over it, closer than collision
    # avoidance lets anything be; the apartment's own collision geoms, as the lobby has
    # them: its floor, ceiling and plants have none)
    tmp = tempfile.mkdtemp(prefix="lobby_garmi_")
    world = None
    for model, x, y, z, yaw in env:
        ew = WorldSpecification.from_mjcf(_cram_env(ASSETS + model.removeprefix("mjcf_assets/"), tmp)).create_world()
        if world is None and not (x or y or z or yaw):
            world = ew
        else:
            world = world or MJCFParser.from_xml_string('<mujoco model="lobby"/>').create_world()
            world.merge_world_at_pose(ew, _tf(x, y, z, yaw))
    inferred = WorldReasoner(world).infer_semantic_annotations()  # (the drawers, ...)
    with world.modify_world():
        world.add_semantic_annotations(inferred)
    handles = []
    for drawer in world.get_semantic_annotations_by_type(Drawer):  # (their handles: _cram_env's)
        if drawer.handle is None and world.is_kinematic_structure_entity_in_world_by_name(f"{drawer.root.name.name}_handle"):
            drawer.handle = Handle(root=world.get_body_by_name(f"{drawer.root.name.name}_handle"))
            handles.append(drawer.handle)
    with world.modify_world():
        world.add_semantic_annotations(handles)
    import trimesh
    levels = {}  # {name: its mesh's vertices}: the objects told level (_object_pose)
    for name, (model, pose, parent, *level) in objects.items():
        p = world.get_body_by_name(parent) if parent else world.root
        mesh = _object_mesh(model, f"{tmp}/{name}.stl")
        if level and level[0]:
            levels[name] = trimesh.load(mesh).vertices
        M = _object_pose(pose, levels.get(name))
        parent_T = np.linalg.inv(p.global_pose.to_np()) @ M
        spec = BodySpecification.mesh(name, mesh,
                                      parent_T_self=HomogeneousTransformationMatrix(data=parent_T))
        if name in kinds:
            kinds[name].get_annotation_specification(name, spec, parent_connection_specification=Connection6DoFSpecification()
                                                     ).spawn(world, parent=p)
        else:  # (no annotation: a body on a 6-DoF connection, its pose the lobby's)
            spec.connection_specification = Connection6DoFSpecification()
            spec.spawn(world, parent=p)
    world._lobby_passive = {}
    for n, (model, *at) in (passive or {}).items():
        path, gone = _passive_xml(ASSETS + model.removeprefix("mjcf_assets/"), tempfile.mkdtemp(prefix="lobby_passive_"),
                                  prefix=f"{n}_")  # (its bodies' names its own: no clash with GARMI's or another's)
        pw = MJCFParser.from_file(path).create_world()
        [root_name] = list(gone) if gone else [next(b for b in pw.bodies if b is not pw.root).name.name]
        world.merge_world_at_pose(pw, _tf(*[float(v) for v in at]))
        world._lobby_passive[n] = world.get_body_by_name(root_name)
    x, y, yaw = [float(v) for v in base]
    kind = Garmi
    if robot:
        _LOBBY_GARMI["path"] = ASSETS + robot.removeprefix("mjcf_assets/")
        kind = _lobby_garmi_class()
    robot = RobotSpecification(semantic_annotation_type=kind, odom_T_robot_start=_tf(x, y, 0, yaw),
                               drive_translation_velocity_limits=drive[0],
                               drive_rotation_velocity_limits=drive[1]).spawn(world)
    _garmi_sync(world, robot, None, joints)
    world._lobby_levels = levels
    return world, robot, kinds


def _object_pose(pose, level=None):
    """The 4x4 of an object's free body at `pose` (the lobby's [x, y, z, qw, qx, qy, qz]); `level`:
    its mesh's vertices, the object told level (turned only about the vertical as it is, as
    low as its lowest point is)."""
    M = _pose_matrix(pose).to_np()
    if level is not None:
        low = (level @ M[:3, :3].T + M[:3, 3])[:, 2].min()
        x_axis = M[:3, 0] if abs(M[2, 0]) < 0.9 else M[:3, 1]
        yaw = math.atan2(x_axis[1], x_axis[0]) - (0 if abs(M[2, 0]) < 0.9 else math.pi / 2)
        M = _tf(M[0, 3], M[1, 3], low - level[:, 2].min(), yaw).to_np()
    return M


SYNC_TOL = (0.10, 0.15, 0.05)  # m, rad (the base's), rad (a joint's): the lobby's state taken only this far off CRAM's


def _garmi_sync(world, robot, base, joints, poses=None, tol=(0.0, 0.0, 0.0)):
    """The lobby's state in CRAM's world: GARMI's base at `base` [x, y, yaw] (None: as it is),
    its `joints` {name: position} (not the fingers': CRAM's are what it commands), and the
    objects at `poses` {name: pose} that lie free (on the world, not held, not in a drawer:
    those stay where CRAM has them). tol: the base's (m, rad) and a joint's (rad) state is
    taken only when it is farther than this from CRAM's (closer, CRAM's own is kept: the
    lobby's base stops some cm off its goal, and an arm reaching into a drawer would be
    put into the counter by so much). Returns {base: taken, joints: how many taken}."""
    out = {"base": False, "joints": 0}
    if base is not None:
        x, y, yaw = [float(v) for v in base]
        cx, cy, cyaw = _xy_yaw(robot.root.global_pose.to_np())
        if math.hypot(x - cx, y - cy) > tol[0] or abs(math.atan2(math.sin(yaw - cyaw), math.cos(yaw - cyaw))) > tol[1]:
            robot.root.parent_connection.origin = _tf(x, y, 0, yaw)  # (odom: the world's origin)
            out["base"] = True
    with world.modify_world():
        for j, q in (joints or {}).items():
            if "finger" in j:
                continue
            try:
                dof = world.get_connection_by_name(j).raw_dof.id
            except Exception:
                continue  # (a joint CRAM does not know)
            if abs(float(world.state[dof].position) - float(q)) > tol[2]:
                world.state[dof].position = float(q)
                out["joints"] += 1
    world.notify_state_change()
    for name, pose in (poses or {}).items():
        if not world.is_kinematic_structure_entity_in_world_by_name(name):
            continue
        body = world.get_body_by_name(name)
        if body.parent_connection.parent is not world.root:
            continue
        M = _object_pose(pose, getattr(world, "_lobby_levels", {}).get(name))
        with world.modify_world():
            body.parent_connection.origin = HomogeneousTransformationMatrix(data=M, reference_frame=world.root)
    return out


def _garmi_passive_sync(world, state):
    """The robots CRAM does not control (garmi_world's passive) where the lobby has them:
    `state` {name: {"pose": [x, y, z, qw, qx, qy, qz] (its root body's), "joints": {name:
    position}}}. Returns how many joints were taken."""
    k = 0
    for n, s in (state or {}).items():  # (its pose and its joints: the world's state, no change of the world's model)
        body = getattr(world, "_lobby_passive", {}).get(n)
        if body is None:
            continue
        if s.get("pose"):
            body.parent_connection.origin = HomogeneousTransformationMatrix(data=_pose_matrix(s["pose"]).to_np(),
                                                                            reference_frame=world.root)
        for j, q in (s.get("joints") or {}).items():
            try:
                world.state[world.get_connection_by_name(j).raw_dof.id].position = float(q)
                k += 1
            except Exception:
                pass  # (a joint CRAM does not know: its base's, a free one)
    world.notify_state_change()
    return k


OPEN_ENOUGH = 0.7  # a drawer pulled out this share of its travel is open (OpenDrawerBeforeMoveAndPickUp's minimum_opening_ratio,
                  # 0.9 by default: the lobby's drawer, pulled by a grasp that slips some, may stop short of that, and is opened again)


def _garmi_context(world, robot):
    from coraplex.plans.context_extensions import StatementGrounding
    from coraplex.plans.plan_transformation import PlanRewriting
    from coraplex.robot_plans.plan_transformations import OpenDrawerBeforeMoveAndPickUp
    return StatechartContext.with_extensions(world, [
        RobotAccess(robot=robot), StatementGrounding(),
        PlanRewriting(transformations=[OpenDrawerBeforeMoveAndPickUp(minimum_opening_ratio=OPEN_ENOUGH)])])


def _garmi_run(world, robot, make_nodes, objects, collision_avoidance=True, stride=1, drive_base=True):
    """Runs the nodes `make_nodes(context)` gives in CRAM's kinematic simulation of
    `world`: the lobby's GARMI's actuators' targets, its base's pose and the `objects`'
    poses after every control step. drive_base: the base driven (giskard's holonomic
    goal, collision avoidance on) to where an action stands, not put there at once (the
    kinematic executor's default, WriteTheOdometryInsteadOfCommandingAPose: a path that
    jumps). Returns a Reply as garmi_transport's."""
    t0 = time.time()
    kw = {}
    if drive_base:
        from coraplex.robot_plans.plan_transformations import WriteTheOdometryInsteadOfDriving
        ex0 = KinematicallySimulatedPlanExecutor  # (its adaptations, but the one writing the odometry)
        kw["plan_adaptations"] = [a for a in ex0.__dataclass_fields__["plan_adaptations"].default_factory()
                                  if not isinstance(a, WriteTheOdometryInsteadOfDriving)]
    kw["extensions"] = _live_extensions(world)  # (the plan published to the cramera viewer too)
    ex = KinematicallySimulatedPlanExecutor(_garmi_context(world, robot), collision_avoidance=collision_avoidance, **kw)
    nodes = make_nodes(ex.context)
    acts = list(GARMI_CTRL)
    dofs = [world.get_connection_by_name(GARMI_CTRL[a][0]).raw_dof.id for a in acts]
    scale = [GARMI_CTRL[a][1] for a in acts]
    bodies = {n: world.get_body_by_name(n) for n in objects}
    ctrl, base_t, obj_t = [], [], {n: [] for n in objects}

    def sample():
        ctrl.append([round(float(world.state[d].position) * k, 5) for d, k in zip(dofs, scale)])
        base_t.append(_xy_yaw(robot.root.global_pose.to_np()))
        for n, b in bodies.items():
            M = b.global_pose.to_np()
            obj_t[n].append([round(float(v), 4) for v in (*M[:3, 3], *_mat_to_quat(M[:3, :3]))])
    sample()
    tick = ex.tick

    def ticked(*a, **kw):
        out = tick(*a, **kw)
        sample()
        return out
    ex.tick = ticked
    failed = None
    try:
        sc = Statechart(context=ex.context)
        sc.add_node(Sequence(nodes=nodes))
        ex.compile(sc)
        ex.execute()
    except Exception as e:  # (what it did till then is given back too: it can be played back)
        failed = _failed(e)
    finally:
        dt = float(ex.time) / max(1, len(ctrl) - 1) if getattr(ex, "time", None) else DT
        ex.close()
    sample()
    k = max(1, int(stride))
    out = Reply(ok=failed is None, actuators=acts, joints=[GARMI_CTRL[a] for a in acts], dt=round(dt * k, 4),
                ctrl=ctrl[::k], base=base_t[::k], objects={n: v[::k] for n, v in obj_t.items()}, steps=len(ctrl[::k]),
                secs=round(time.time() - t0, 2))
    if failed is not None:
        out.update(error=failed["error"], where=failed["where"])
    return out


def garmi_transport(base, joints, objects, targets, env, drive=(0.1, 0.1), collision_avoidance=True, stride=1, drive_base=True):
    """The GARMI demo, open loop: `base` [x, y, yaw] (the lobby's GARMI, its base_link),
    its `joints` {name: position}, `objects` {name: [model, pose, parent, level]} ("bowl",
    "spoon"; pose [x, y, z, qw, qx, qy, qz]: its free body's, in the lobby; parent: the
    body it lies in, e.g. "cabinet_0000_drawer_1": it moves with it, None: the world;
    level (optional): CRAM is told it lies level, turned only about the vertical as it is,
    as low as its lowest point is: a spoon settles tilted on its bowl and the end of its
    handle, some 25 degrees, and CRAM finds no grasp of it so, each of 50 tried in vain),
    carried to `targets` {name: [x, y, z]} in turn (the bowl first), `env` [[model, x, y,
    z, yaw]] (the apartment; its drawers found by CRAM's WorldReasoner). drive: the base's
    speed limits (m/s, rad/s). stride: every how many of CRAM's control steps one is given
    back. drive_base: the base driven to where it stands for each action (giskard's
    holonomic base goal, at drive's speeds, collision avoidance on: a path the lobby's
    base controller can follow); False: put there at once, as CRAM's kinematic
    executor does by default (its WriteTheOdometryInsteadOfCommandingAPose: the base's
    path jumps). Returns Reply {ok, actuators, joints, dt, ctrl, base ([x, y, yaw] every dt),
    objects ({name: [[x, y, z, qw, qx, qy, qz]] every dt}), secs, steps}; the plan failing
    part way: ok False, error, and what it did till then (as with ok); else {ok: False,
    error}."""
    from coraplex.plans.context_extensions import StatementGrounding
    from coraplex.plans.plan_transformation import PlanRewriting
    from coraplex.robot_plans.actions.composite.transporting import TransportAction
    from coraplex.robot_plans.plan_transformations import OpenDrawerBeforeMoveAndPickUp
    t0 = time.time()
    try:
        world, robot, kinds = garmi_world(base, joints, objects, env, drive)
        right = robot.get_right_arm_if_specified()

        def nodes(context):
            out = [ParkArmsAction(arms=robot.all_arms)]
            for name in objects:
                [thing] = [a for a in world.get_semantic_annotations_by_type(kinds[name]) if a.root.name.name == name]
                out.append(TransportAction.from_graspable_by_closest_grasps(
                    thing, Pose(position=Point3(*[float(v) for v in targets[name]], reference_frame=world.root),
                                reference_frame=world.root), right, context))
            return out
        out = _garmi_run(world, robot, nodes, list(objects), collision_avoidance, stride, drive_base)
        out["secs"] = round(time.time() - t0, 2)
        return out
    except Exception as e:
        return _failed(e)


# One step at a time: garmi_start once (CRAM's world, kept), then garmi_act per step, each
# planned from the lobby's state of that moment and played back there before the next.
GARMI = None  # garmi_start's {world, robot, kinds, objects, parents}


def garmi_start(base, joints, objects, env, drive=(0.1, 0.1), robot=None, live=True, passive=None, passive_state=None, env_joints=None):
    """CRAM's world for garmi_act (as garmi_transport's: `objects` {name: [model, pose,
    parent, level]}, `env` the apartment; `robot` and `passive`: garmi_world's;
    passive_state: where the lobby has those, _garmi_passive_sync's; env_joints: the
    environment's joints as the lobby has them, a drawer as open), kept between the steps.
    live: the world served to the cramera viewer, each step's plan published with it
    (_live_serve). Returns Reply {ok, secs, live, live_error, drawers (those CRAM found,
    with their handles: {drawer: handle or None})} or {ok: False, error}."""
    global GARMI
    t0 = time.time()
    try:
        world, robot, kinds = garmi_world(base, joints, objects, env, drive, robot, passive)
        GARMI = {"world": world, "robot": robot, "kinds": kinds, "objects": list(objects),
                 "parents": {n: o[2] for n, o in objects.items()}}
        if env_joints:
            _garmi_reset(world, [], {}, env_joints)
        _garmi_passive_sync(world, passive_state)
        from semantic_digital_twin.semantic_annotations.semantic_annotations import Drawer
        drawers = {d.root.name.name: d.handle and d.handle.root.name.name for d in world.get_semantic_annotations_by_type(Drawer)}
        return Reply(ok=True, secs=round(time.time() - t0, 2), drawers=drawers, passive=sorted(world._lobby_passive),
                     **_live_serve(world, live))
    except Exception as e:
        GARMI = None
        return _failed(e)


def _garmi_reset(world, names, poses, env_joints, obj_tol=0.0):
    """Before a step tried again: the objects `names` back where the lobby has them
    (`poses`), let go of by CRAM's hands, under the parent garmi_start gave them (the
    world, a drawer); the apartment's joints `env_joints` {name: lobby's position} (a
    drawer as open as the lobby's). obj_tol (m): an object CRAM has put down (under the
    world, its first parent another: a drawer) left where CRAM has it if the lobby's is this
    near (the lobby's, some mm off, may put CRAM's fingers, still at it, into it; one where it
    lay at first is always the lobby's: a pick plans with it to the mm). Returns what was reset: {objects, joints}."""
    out = {"objects": [], "joints": 0}
    with world.modify_world():
        for j, q in (env_joints or {}).items():
            try:
                dof = world.get_connection_by_name(j).raw_dof
            except Exception:
                continue  # (not CRAM's, or no joint of one degree of freedom)
            world.state[dof.id].position = -float(q) if j in TURNED else float(q)
            out["joints"] += 1
    world.notify_state_change()
    for name in names or []:
        if name not in (poses or {}) or not world.is_kinematic_structure_entity_in_world_by_name(name):
            continue
        body = world.get_body_by_name(name)
        M = _object_pose(poses[name], getattr(world, "_lobby_levels", {}).get(name))
        parent_name = GARMI["parents"].get(name)
        parent = world.get_body_by_name(parent_name) if parent_name else world.root
        if obj_tol and body.parent_connection.parent is world.root and parent is not world.root \
                and np.linalg.norm(M[:3, 3] - body.global_pose.to_np()[:3, 3]) < obj_tol:
            continue  # (put down by CRAM, off where it lay at first: as CRAM has it)
        if body.parent_connection.parent is not parent:
            world.move_branch(body, parent)
        with world.modify_world():
            body.parent_connection.origin = HomogeneousTransformationMatrix(data=M, reference_frame=world.root)
        out["objects"].append(name)
    return out


def _garmi_held(world, robot):
    """The objects of GARMI's world (garmi_start's) CRAM's GARMI holds: below its root."""
    held = []
    for n in GARMI["objects"]:
        p = world.get_body_by_name(n).parent_connection.parent
        while p is not None and p is not robot.root and p is not world.root:
            c = getattr(p, "parent_connection", None)
            p = c.parent if c is not None else None
        if p is robot.root:
            held.append(n)
    return held


def _garmi_sync_held(world, names, poses):
    """The objects `names` CRAM's GARMI holds, where the lobby has them (`poses`): in the
    hand as they are in the lobby's. Returns {moved: those moved, kept: those whose
    pose CRAM's grasp would not take, with why}."""
    out = {"moved": [], "kept": {}}
    for n in names:
        if n not in (poses or {}):
            continue
        body = world.get_body_by_name(n)
        try:
            with world.modify_world():
                body.parent_connection.origin = HomogeneousTransformationMatrix(data=_object_pose(poses[n], None), reference_frame=world.root)
            out["moved"].append(n)
        except Exception as e:  # (a connection whose origin cannot be set: as CRAM's grasp has it)
            out["kept"][n] = f"{type(e).__name__}: {e}"
    return out


def _garmi_sync_full(world, robot, base, joints, poses, env_joints, held_here, held_pose="lobby", obj_tol=0.0):
    """All of the lobby's state in CRAM's world (garmi_act's sync "full"): GARMI's base and
    joints, the environment's joints (the drawers), every object not in a hand here (not
    in `held_here`) where the lobby has it, out of CRAM's hands, and those CRAM holds and a
    hand here does too, in the hand as here (held_pose "lobby"; "cram": as CRAM's grasp has
    it: the lobby's, some mm off, may put CRAM's fingers into it, and its next plan starts in
    collision); obj_tol: _garmi_reset's. Returns what was taken (garmi_act's synced)."""
    here = set(held_here or [])
    reset_ = _garmi_reset(world, [n for n in GARMI["objects"] if n not in here], poses, env_joints, obj_tol)
    synced = _garmi_sync(world, robot, base, joints, poses, (0.0, 0.0, 0.0))
    held = _garmi_held(world, robot)
    synced["held"] = _garmi_sync_held(world, [n for n in held if n in here], poses) if held_pose == "lobby" else {"moved": [], "kept": {}}
    synced["held"]["not_cram"] = sorted(here - set(held))  # (in a hand here, not CRAM's)
    synced["reset"] = reset_
    return synced


def _garmi_show(world, conn, dofs):
    """CRAM's own positions of `dofs` (of the connection `conn`; None: a finger's joint) kept,
    the first time garmi_sync shows the lobby's instead (GARMI["shown"]: dof id -> (position,
    conn)), for _garmi_unshow to put back before the next plan."""
    shown = GARMI.setdefault("shown", {})
    for d in dofs:
        shown.setdefault(d.id, (float(world.state[d.id].position), conn))


def _garmi_unshow(world):
    """CRAM's own state back where garmi_sync showed the lobby's (_garmi_show): its fingers as
    it commanded them, and an object held on one side only (picked by CRAM, not yet in a hand
    here; put down by CRAM, still in a hand here) where CRAM's plan left it: in its grasp, or
    where it put it. An object whose connection was made anew since (moved under another
    parent) is left as it is. Returns how many degrees of freedom were put back."""
    shown = GARMI.pop("shown", None) or {}
    k = 0
    for dof, (q, conn) in shown.items():
        if conn is not None and conn.child.parent_connection is not conn:
            continue
        world.state[dof].position = q
        k += 1
    if shown:
        world.notify_state_change()
    return k


def garmi_sync(base, joints, poses=None, env_joints=None, held_here=None, passive_state=None, held_pose="lobby", obj_tol=0.0):
    """CRAM's world (garmi_start's) to the lobby's state now, nothing planned: as garmi_act's
    sync "full" and passive_state, between the steps and while they play (the cramera
    viewer following the lobby: it shows CRAM's world as it changes), and what is held on
    one side only (a plan playing: the bowl in CRAM's hand at the end of a pick while the
    lobby's hand still reaches for it; put down at the end of a place while the lobby's hand
    still carries it) and GARMI's fingers shown as the lobby has them, CRAM's own kept
    (_garmi_show) and put back before the next plan (garmi_act: _garmi_unshow); the world's state only, set at once (no
    world.modify_world: some 70 ms each). Returns Reply {ok, ms} or {ok: False, error}."""
    if GARMI is None:
        return Reply(ok=False, error="no GARMI world: garmi_start(...) first")
    t0 = time.time()
    try:
        world, robot = GARMI["world"], GARMI["robot"]
        here, cram_held = set(held_here or []), set(_garmi_held(world, robot))
        # (all of it the world's state: no world.modify_world, some 70 ms each; but an object to go back under
        # its parent, let go of by CRAM's hand: _garmi_reset, which moves it, as garmi_act does)
        for j, q in (env_joints or {}).items():
            try:
                world.state[world.get_connection_by_name(j).raw_dof.id].position = -float(q) if j in TURNED else float(q)
            except Exception:
                continue  # (not CRAM's, or no joint of one degree of freedom)
        levels = getattr(world, "_lobby_levels", {})
        for n in GARMI["objects"]:
            if n not in (poses or {}) or n in here and n in cram_held and held_pose != "lobby":
                continue  # (held on both sides: as CRAM's grasp has it)
            body = world.get_body_by_name(n)
            if (n in here) != (n in cram_held):  # (held on one side only, a plan playing: shown where the lobby has it)
                conn = body.parent_connection
                _garmi_show(world, conn, conn.dofs)
                conn.origin = HomogeneousTransformationMatrix(data=_object_pose(poses[n], None if n in here else levels.get(n)),
                                                              reference_frame=world.root)
                continue
            parent_name = GARMI["parents"].get(n)
            parent = world.get_body_by_name(parent_name) if parent_name else world.root
            M = _object_pose(poses[n], levels.get(n))
            if obj_tol and n not in cram_held and body.parent_connection.parent is world.root and parent is not world.root \
                    and np.linalg.norm(M[:3, 3] - body.global_pose.to_np()[:3, 3]) < obj_tol:
                continue  # (as CRAM has it: _garmi_reset's obj_tol)
            if n not in cram_held and body.parent_connection.parent is not parent:
                _garmi_reset(world, [n], poses, None)
                continue
            body.parent_connection.origin = HomogeneousTransformationMatrix(data=M, reference_frame=world.root)
        if base is not None:
            robot.root.parent_connection.origin = _tf(*[float(v) for v in base[:2]], 0, float(base[2]))
        for j, q in (joints or {}).items():
            try:
                dof = world.get_connection_by_name(j).raw_dof
            except Exception:
                continue
            if "finger" in j:  # (shown as the lobby has them; CRAM's, what it commanded, back before the next plan)
                _garmi_show(world, None, [dof])
            world.state[dof.id].position = float(q)
        _garmi_passive_sync(world, passive_state)  # (its notify_state_change: all of it at once)
        return Reply(ok=True, ms=round(1000 * (time.time() - t0)))
    except Exception as e:
        return _failed(e)


def _move_and_close(drawer_body, arm, context, world=None):
    """The drawer whose body is `drawer_body` closed by its handle: coraplex's
    MoveAndOpenAction.from_handle_by_closest_grasps with CloseAction for its OpenAction
    (coraplex has no MoveAndCloseAction: the drive to where the handle can be worked from,
    the turn to it, the handle grasped by the grasps closest to the robot there, pushed to
    CloseAction's closed_joint_position, 1 cm out, let go)."""
    import inspect
    from coraplex.robot_plans.plan_transformations import MoveAndOpenAction
    from coraplex.robot_plans.actions.core.container import CloseAction
    from coraplex.datastructures.enums import ReachFraction
    P = inspect.getmodule(MoveAndOpenAction)  # (its names: a, variable, flat_variable, GraspsByCloseness, ...)
    from semantic_digital_twin.semantic_annotations.semantic_annotations import Drawer
    world = world or GARMI["world"]
    [drawer] = [d for d in world.get_semantic_annotations_by_type(Drawer) if d.root.name.name == drawer_body]
    handle_pose = Pose(reference_frame=drawer.handle.root)
    standing = P.variable(Pose, domain=P.ReachabilityLocation(target_pose=handle_pose, arm=arm,
                                                              reach_fraction=ReachFraction.ACCESSING, context=context))
    return P.a(P.MoveAndOpenAction)(
        navigate=P.a(P.NavigateAction)(target_location=standing),
        face_and_look_at=P.a(P.FaceAndLookAtAction)(face_at=P.a(P.FaceAtAction)(target=handle_pose),
                                                    look_at=P.a(P.LookAtAction)(target=handle_pose)),
        open_container=P.a(CloseAction)(grasp=P.flat_variable(P.GraspsByCloseness(drawer.handle, standing,
                                                                                    P.GraspsByCloseness.number_of_grasps)),
                                        arm=arm))


def garmi_act(action, base, joints, poses=None, obj=None, target=None, collision_avoidance=True, stride=1, drive_base=True,
              reset=None, env_joints=None, sync="tolerant", held_here=None, passive_state=None, held_pose="lobby", obj_tol=0.0,
              place_above=None, place_yaw=None):
    """One step of the GARMI demo, planned from the lobby's state now (GARMI's `base` [x,
    y, yaw] and `joints`, the objects' `poses` {name: pose}: those lying free; what CRAM
    holds, or has in a drawer, stays as CRAM has it): "park" (both arms), "open" (`obj`: a
    drawer's body, its Drawer's handle grasped and pulled: MoveAndOpenAction by the grasps
    closest to where GARMI stands), "pick" (`obj`:
    MoveAndPickUpAction by the grasps closest to where GARMI stands, a drawer it lies in
    opened first), "close" (`obj`: a drawer's body, pushed shut by its handle: as "open",
    with CloseAction: _move_and_close) or "place" (`obj`, held, at `target` [x, y, z]: TransportAction's
    MoveAndPlaceAction, carried there upright). Returns garmi_transport's Reply (a step
    failing part way: ok False and what it did till then), with held: the objects CRAM's
    GARMI holds after it, and synced: what of the lobby's state was taken (SYNC_TOL).
    reset (a step tried again, its last try failed): the objects to put back where the
    lobby has them, out of CRAM's hands, and the apartment's joints `env_joints` taken
    (_garmi_reset; synced.reset what was). sync "full": all of the lobby's state taken
    before every step: the base and every joint (no SYNC_TOL), the drawers (`env_joints`),
    every object not in a hand here (not in `held_here`) where the lobby has it, out of
    CRAM's hands, and those CRAM holds and a hand here does too, in the hand as here
    (_garmi_sync_held; synced.held); `reset` not used. passive_state: the robots CRAM
    does not control where the lobby has them (_garmi_passive_sync; synced.passive: how
    many of their joints were taken), whatever sync. held_pose, obj_tol: _garmi_sync_full's (sync "full").
    place_above (m): a place's pre-place, the TCP this far over where it lets go (PlaceAction's
    retreat_distance: coraplex's 0.1 when None), from where it comes straight down.
    place_yaw: how the object is turned put down (about the vertical, upright): None, as
    the world (yaw 0, wherever the hand then is on it); a number, that yaw; "as_held", as it
    is held now relative to the robot, the robot facing the target (from where it stands
    now): the hand on the object's side towards the robot, not reaching round it."""
    from coraplex.robot_plans.actions.composite.transporting import MoveAndPickUpAction, TransportAction
    if GARMI is None:
        return Reply(ok=False, error="no GARMI world: garmi_start(...) first")
    t0 = time.time()
    try:
        world, robot, kinds = GARMI["world"], GARMI["robot"], GARMI["kinds"]
        _garmi_unshow(world)  # (CRAM's own fingers and what it holds, or put down, where its last plan left them)
        if sync == "full":
            synced, reset_ = _garmi_sync_full(world, robot, base, joints, poses, env_joints, held_here, held_pose, obj_tol), None
        elif sync == "tolerant":
            reset_ = _garmi_reset(world, reset, poses, env_joints) if (reset or env_joints) else None
            synced = _garmi_sync(world, robot, base, joints, poses, SYNC_TOL)
        else:
            raise ValueError(f"no sync {sync!r} (tolerant, full)")
        if reset_:
            synced["reset"] = reset_
        if passive_state:
            synced["passive"] = _garmi_passive_sync(world, passive_state)
        right = robot.get_right_arm_if_specified()

        def thing():
            [a] = [a for a in world.get_semantic_annotations_by_type(kinds[obj]) if a.root.name.name == obj]
            return a

        def nodes(context):
            if action == "park":
                return [ParkArmsAction(arms=robot.all_arms)]
            if action == "open":
                from coraplex.robot_plans.plan_transformations import MoveAndOpenAction
                from semantic_digital_twin.semantic_annotations.semantic_annotations import Drawer
                [drawer] = [d for d in world.get_semantic_annotations_by_type(Drawer) if d.root.name.name == obj]
                return [MoveAndOpenAction.from_handle_by_closest_grasps(drawer.handle, right, context)]
            if action == "close":
                return [_move_and_close(obj, right, context)]
            if action == "pick":
                return [MoveAndPickUpAction.from_graspable_by_closest_grasps(graspable=thing(), arm=right, context=context)]
            if action == "place":
                import coraplex.robot_plans.actions.composite.transporting as T
                x, y, z = [float(v) for v in target[:3]]
                yaw = place_yaw
                if place_yaw == "as_held":
                    B, R = world.get_body_by_name(obj).global_pose.to_np(), robot.root.global_pose.to_np()
                    xa = B[:3, 0] if abs(B[2, 0]) < 0.9 else B[:3, 1]  # (its x axis across, or its y: as _object_pose)
                    held = math.atan2(xa[1], xa[0]) - (0 if abs(B[2, 0]) < 0.9 else math.pi / 2)
                    yaw = held - math.atan2(R[1, 0], R[0, 0]) + math.atan2(y - R[1, 3], x - R[0, 3])
                goal = (Pose.from_xyz_rpy(x=x, y=y, z=z, yaw=float(yaw), reference_frame=world.root) if yaw is not None
                        else Pose(position=Point3(x, y, z, reference_frame=world.root), reference_frame=world.root))
                # (TransportAction.from_graspable_by_closest_grasps's place, its PlaceAction's retreat_distance place_above)
                return [T.a(T.MoveAndPlaceAction)(
                    carry=T.a(T.CarryAction)(navigate=T.a(T.NavigateAction)(target_location=T.variable(
                        Pose, domain=T.ReachabilityLocation(target_pose=goal, arm=right, context=context)))),
                    face_and_look_at=T.a(T.FaceAndLookAtAction)(face_at=T.a(T.FaceAtAction)(target=goal),
                                                                look_at=T.a(T.LookAtAction)(target=goal)),
                    place=T.a(T.PlaceAction)(object_designator=thing(), target_location=goal,
                                             **({} if place_above is None else {"retreat_distance": float(place_above)})))]
            raise ValueError(f"no action {action} (park, open, close, pick, place)")
        out = _garmi_run(world, robot, nodes, GARMI["objects"], collision_avoidance, stride, drive_base)
        out.update(held=_garmi_held(world, robot), synced=synced, secs=round(time.time() - t0, 2))
        return out
    except Exception as e:
        return _failed(e)


# ---- The mirror: one CRAM world following the lobby (public/js/cram/mirror.js) ----
#
# mirror.js sends the lobby's things and state (mirror_sync) while the page lives; the
# world stays here between the cells, whatever plans for it: mirror_plan from a tree
# (lobby.CramPlan) or from the CRAM console, or any code of one's own (MIRROR.world,
# MIRROR.robot("r5"), body("r1/top_drawer")). The lobby's names: a thing "r3" is CRAM's
# body "r3" (an object), or its bodies and joints "r3_<name>" (an environment, a robot CRAM
# does not drive: two of one model are two), or a robot of CRAM's own names (one CRAM drives,
# CONTROLLED: one of each model; a second is one it does not drive). "r1/top_drawer" in a
# call: CRAM's "r1_top_drawer".

CONTROLLED = {  # the lobby's robots CRAM drives, by model: how (its class here)
    "mjcf_assets/robots/aicor/garmi_planar/garmi_planar.xml": "garmi",
}
OBJECT_KINDS = (("bowl", "Bowl"), ("spoon", "Spoon"), ("cup", "Cup"), ("mug", "Mug"), ("milk", "Milk"),
                ("cereal", "Cereal"), ("knife", "Knife"), ("fork", "Fork"), ("plate", "Plate"))
                # an object's semantic annotation: the first whose word is in its model's name (one CRAM has)
MIRROR_HELD_KEEP = 0.10   # m: an object CRAM's hand holds stays in it while the lobby has it this near (else it fell)
MIRROR_PUT_TOL = 0.015    # m: one CRAM has put down left where CRAM has it while the lobby has it this near
MIRROR_IN_DRAWER = (0.005, 0.01, 0.06)  # m: an object in a drawer's box (its floor and walls, in its frame) by this
                                         # much (across, below, above): it moves with the drawer (in it in CRAM's world)
GARMI_BASE = (("base_x", 1.0), ("base_y", 1.0), ("base_yaw", 1.0))  # the lobby's GARMI's base's planar joints' actuators
GARMI_GRIPPERS = ("left_gripper", "right_gripper")
_KIND_ORDER = {"environment": 0, "object": 1, "robot": 2}


def _cram_name(n):
    """The lobby's "r1/top_drawer" as CRAM's body name "r1_top_drawer"; "r4" as it is."""
    n = str(n)
    return n.replace("/", "_", 1) if "/" in n else n


def _object_kind(model):
    """The semantic annotation class of the object `model` (OBJECT_KINDS), or None."""
    import semantic_digital_twin.semantic_annotations.semantic_annotations as S
    name = os.path.basename(model).lower()
    return next((getattr(S, c) for w, c in OBJECT_KINDS if w in name and hasattr(S, c)), None)


def _prefixed_xml(path, tmp, prefix):
    """A copy of the MJCF `path` in `tmp`, its bodies' and joints' names `prefix`ed
    (_prefix_names), its compiler's directories made absolute."""
    import xml.etree.ElementTree as ET
    tree = ET.parse(path)
    top = tree.getroot()
    here = os.path.dirname(os.path.abspath(path))
    for c in top.iter("compiler"):
        for k in ("meshdir", "texturedir", "assetdir"):
            if c.get(k) is not None:
                c.set(k, os.path.normpath(os.path.join(here, c.get(k))))
    _prefix_names(top, prefix)
    os.makedirs(tmp, exist_ok=True)
    out = os.path.join(tmp, os.path.basename(path))
    tree.write(out)
    return out


def _drawer_boxes(path):
    """{drawer body: (lo, hi)}: each drawer's (as _cram_env finds them) box in its frame, of
    its own collision geoms (its floor and walls)."""
    m = mujoco.MjModel.from_xml_path(path)
    out = {}
    for j in range(m.njnt):
        lo, hi = m.jnt_range[j]
        if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_SLIDE or not ((lo < 0 and abs(hi) < 1e-9) or (abs(lo) < 1e-9 and hi > 0)):
            continue
        b = m.jnt_bodyid[j]
        pts = []
        for g in range(m.ngeom):
            if m.geom_bodyid[g] != b or not (m.geom_contype[g] or m.geom_conaffinity[g]):
                continue
            c, h = m.geom_aabb[g][:3], m.geom_aabb[g][3:]
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, m.geom_quat[g])
            R = R.reshape(3, 3)
            for sx in (-1, 1):
                for sy in (-1, 1):
                    for sz in (-1, 1):
                        pts.append(m.geom_pos[g] + R @ (c + h * [sx, sy, sz]))
        if pts:
            pts = np.array(pts)
            out[m.body(b).name] = (pts.min(0), pts.max(0))
    return out


class Mirror:
    """CRAM's world as the lobby has it (mirror_sync builds it and keeps it so)."""

    def __init__(self):
        import tempfile
        self.tmp = tempfile.mkdtemp(prefix="lobby_mirror_")
        self.world = None
        self.things = {}       # name: {model, kind, at, role ("environment", "object", "garmi", "passive", "none"), ...}
        self.robots = {}       # name: the robot CRAM drives (its semantic annotation)
        self.passive = {}      # name: its root body
        self.boxes = {}        # drawer body: (lo, hi) (_drawer_boxes)
        self.state = {}        # the lobby's state, as last sent
        self.base_frame = {}   # name: the lobby's base then (its pose, its planar joints): mirror_plan's base targets
        self.put_down = set()  # objects CRAM's plans have put down
        self.notes = {}        # name: why it is not in CRAM's world
        self.key = None

    # -- what is in it

    def robot(self, name=None):
        """The robot CRAM drives that is the lobby's `name` (None: the one there is)."""
        if name is None:
            if len(self.robots) != 1:
                raise KeyError(f"robots CRAM drives here: {sorted(self.robots) or 'none'}; name one")
            return next(iter(self.robots.values()))
        return self.robots[str(name)]

    def body(self, name):
        return self.world.get_body_by_name(_cram_name(name))

    def objects(self):
        return [n for n, t in self.things.items() if t["role"] == "object"]

    def annotation(self, name):
        """The semantic annotation whose body is `name`, or None."""
        import semantic_digital_twin.semantic_annotations.semantic_annotations as S
        n = _cram_name(name)
        for cls in {getattr(S, c) for _, c in OBJECT_KINDS if hasattr(S, c)}:
            for a in self.world.get_semantic_annotations_by_type(cls):
                if a.root.name.name == n:
                    return a
        return None

    def holder(self, body):
        """The lobby's name of the robot CRAM drives whose hand has `body`, or None."""
        roots = {r.root: n for n, r in self.robots.items()}
        p = body.parent_connection.parent
        while p is not None and p is not self.world.root:
            if p in roots:
                return roots[p]
            c = getattr(p, "parent_connection", None)
            p = c.parent if c is not None else None
        return None

    def held(self, robot=None):
        return [n for n in self.objects() if (h := self.holder(self.body(n))) is not None and (robot is None or h == robot)]

    def info(self):
        from semantic_digital_twin.semantic_annotations.semantic_annotations import Drawer
        return {"things": {n: t["role"] for n, t in self.things.items()},
                "annotations": {n: t.get("annotation") for n, t in self.things.items() if t["role"] == "object"},
                "drawers": {d.root.name.name: d.handle and d.handle.root.name.name
                            for d in self.world.get_semantic_annotations_by_type(Drawer)} if self.world else {},
                "held": self.held() if self.world else [], "notes": self.notes}

    # -- building it

    def build(self, things):
        """CRAM's world anew, with `things` (mirror.js's: {name, model, kind, at})."""
        self.world = MJCFParser.from_xml_string('<mujoco model="lobby"/>').create_world()
        self.things, self.robots, self.passive, self.boxes, self.put_down, self.notes = {}, {}, {}, {}, set(), {}
        for t in sorted(things, key=lambda t: _KIND_ORDER.get(t["kind"], 3)):
            self.add(t)

    def add(self, t):
        name, model, kind = t["name"], t["model"], t["kind"]
        t = dict(t, role="none")
        self.things[name] = t
        if not str(model).startswith("mjcf_assets/"):
            self.notes[name] = f"{model}: not of the library CRAM's session has (mjcf_assets/)"
            return
        path = ASSETS + model.removeprefix("mjcf_assets/")
        x, y, z, yaw = [float(v) for v in t["at"]]
        here = os.path.join(self.tmp, name)
        os.makedirs(here, exist_ok=True)  # (each thing's copies: _passive_xml and _cram_env write into it)
        try:
            if kind == "environment":
                src = _prefixed_xml(path, here, f"{name}_")
                os.makedirs(os.path.join(here, "env"), exist_ok=True)
                ew = WorldSpecification_from_mjcf(_cram_env(src, os.path.join(here, "env")))
                self.world.merge_world_at_pose(ew, _tf(x, y, z, yaw))
                self._annotate()
                self.boxes.update(_drawer_boxes(src))
                t["role"] = "environment"
            elif kind == "object":
                from semantic_digital_twin.specifications.connections import Connection6DoFSpecification
                from semantic_digital_twin.specifications.kinematic_structure_entities import BodySpecification
                os.makedirs(here, exist_ok=True)
                mesh = _object_mesh(model, os.path.join(here, f"{name}.stl"))
                pose = (self.state.get(name) or {}).get("pose") or [x, y, z, 1, 0, 0, 0]
                spec = BodySpecification.mesh(name, mesh, parent_T_self=HomogeneousTransformationMatrix(data=_pose_matrix(pose).to_np()))
                cls = _object_kind(model)
                if cls is not None:
                    cls.get_annotation_specification(name, spec, parent_connection_specification=Connection6DoFSpecification()
                                                     ).spawn(self.world, parent=self.world.root)
                else:
                    spec.connection_specification = Connection6DoFSpecification()
                    spec.spawn(self.world, parent=self.world.root)
                t["role"], t["annotation"] = "object", cls and cls.__name__
            elif kind == "robot" and CONTROLLED.get(model) == "garmi" and "garmi" not in {u["role"] for u in self.things.values()}:
                from semantic_digital_twin.specifications.robots import RobotSpecification
                _LOBBY_GARMI["path"] = path
                st = self.state.get(name) or {}
                bx, by, byaw = (*st["pose"][:2], _quat_yaw(st["pose"][3:7])) if st.get("pose") else (x, y, yaw)
                robot = RobotSpecification(semantic_annotation_type=_lobby_garmi_class(), odom_T_robot_start=_tf(bx, by, 0, byaw),
                                           drive_translation_velocity_limits=0.1, drive_rotation_velocity_limits=0.1).spawn(self.world)
                _garmi_sync(self.world, robot, None, st.get("joints") or {})
                self.robots[name] = robot
                t["role"] = "garmi"
            elif kind == "robot":
                src, gone = _passive_xml(path, here, prefix=f"{name}_", joints=True)
                pw = MJCFParser.from_file(src).create_world()
                [root] = list(gone) if gone else [next(b for b in pw.bodies if b is not pw.root).name.name]
                self.world.merge_world_at_pose(pw, _tf(x, y, z, yaw))
                self.passive[name] = self.world.get_body_by_name(root)
                t["role"] = "passive"
        except Exception as e:
            self.notes[name] = f"{type(e).__name__}: {e}"[:300]

    def _annotate(self):
        """The drawers (and what else CRAM's WorldReasoner finds) of the environments, and the
        drawers' handles (_cram_env's), each once."""
        from semantic_digital_twin.reasoning.world_reasoner import WorldReasoner
        from semantic_digital_twin.semantic_annotations.semantic_annotations import Drawer, Handle
        w = self.world
        new = []
        for a in WorldReasoner(w).infer_semantic_annotations():
            root = getattr(a, "root", None)
            if not any(getattr(b, "root", None) is root for b in w.get_semantic_annotations_by_type(type(a))):
                new.append(a)
        with w.modify_world():
            w.add_semantic_annotations(new)
        handles = []
        for drawer in w.get_semantic_annotations_by_type(Drawer):
            hn = f"{drawer.root.name.name}_handle"
            if drawer.handle is None and w.is_kinematic_structure_entity_in_world_by_name(hn):
                drawer.handle = Handle(root=w.get_body_by_name(hn))
                handles.append(drawer.handle)
        with w.modify_world():
            w.add_semantic_annotations(handles)

    # -- keeping it so

    def sync(self, snap):
        """The lobby's things (if given: those spawned or removed taken; a thing removed or
        changed: the world built anew) and state (snap: mirror.js's snapshot)."""
        out = {"rebuilt": False, "added": []}
        if "state" in snap:
            self.state = snap["state"]
        if snap.get("things") is not None:
            things = {t["name"]: t for t in snap["things"]}
            gone = [n for n, t in self.things.items() if n not in things or things[n]["model"] != t["model"]]
            if self.world is None or gone:
                self.build(list(things.values()))
                out["rebuilt"] = True
            else:
                for n, t in sorted(things.items(), key=lambda nt: _KIND_ORDER.get(nt[1]["kind"], 3)):
                    if n not in self.things:
                        self.add(t)
                        out["added"].append(n)
        if self.world is not None:
            self.take_state(set(snap.get("playing") or []))
        return out

    def take_state(self, playing=()):
        """The lobby's state (self.state) in CRAM's world, set at once (the world's state: no
        world.modify_world but for an object to go into a drawer or out of it, or out of a
        hand). What a robot playing a plan (`playing`) holds in CRAM's world, and what CRAM has
        put down while one plays, stays as CRAM has it."""
        w = self.world
        for n, t in self.things.items():
            st = self.state.get(n)
            if not st:
                continue
            role, joints = t["role"], st.get("joints") or {}
            if role in ("environment", "passive"):
                for j, q in joints.items():
                    cn = f"{n}_{j}"
                    try:
                        w.state[w.get_connection_by_name(cn).raw_dof.id].position = -float(q) if cn in TURNED else float(q)
                    except Exception:
                        pass  # (not CRAM's: a free joint, a planar base's, taken out)
                if role == "passive" and st.get("pose"):
                    self.passive[n].parent_connection.origin = HomogeneousTransformationMatrix(
                        data=_pose_matrix(st["pose"]).to_np(), reference_frame=w.root)
            elif role == "garmi":
                robot = self.robots[n]
                if st.get("pose"):
                    p = st["pose"]
                    robot.root.parent_connection.origin = _tf(p[0], p[1], 0, _quat_yaw(p[3:7]))
                    self.base_frame[n] = (p[0], p[1], _quat_yaw(p[3:7]), {k: joints.get(k, 0.0) for k, _ in GARMI_BASE})
                for j, q in joints.items():
                    if "finger" in j or j.startswith("base_"):
                        continue
                    try:
                        w.state[w.get_connection_by_name(j).raw_dof.id].position = float(q)
                    except Exception:
                        pass
        w.notify_state_change()
        for n in self.objects():
            st = self.state.get(n)
            if not st or not st.get("pose"):
                continue
            body = self.body(n)
            M = _object_pose(st["pose"])
            near = np.linalg.norm(M[:3, 3] - body.global_pose.to_np()[:3, 3])
            h = self.holder(body)
            if h is not None:
                if h in playing or near < MIRROR_HELD_KEEP:
                    continue  # (in CRAM's hand as its grasp has it)
            elif n in self.put_down:
                if playing or near < MIRROR_PUT_TOL:
                    continue  # (where CRAM put it: the lobby's some mm off would put its fingers into it)
                self.put_down.discard(n)
            parent = self.container(M) or w.root
            if body.parent_connection.parent is not parent:
                w.move_branch(body, parent)
                with w.modify_world():
                    body.parent_connection.origin = HomogeneousTransformationMatrix(data=M, reference_frame=w.root)
            else:
                body.parent_connection.origin = HomogeneousTransformationMatrix(data=M, reference_frame=w.root)
        w.notify_state_change()

    def container(self, M):
        """The drawer body a free body at `M` (4x4, the world's) lies in, or None."""
        a, below, above = MIRROR_IN_DRAWER
        for dn, (lo, hi) in self.boxes.items():
            try:
                D = self.world.get_body_by_name(dn).global_pose.to_np()
            except Exception:
                continue
            p = np.linalg.inv(D) @ np.array([*M[:3, 3], 1.0])
            if np.all(p[:2] >= lo[:2] - a) and np.all(p[:2] <= hi[:2] + a) and lo[2] - below <= p[2] <= hi[2] + above:
                return self.world.get_body_by_name(dn)
        return None

    # -- planning in it

    def plan(self, robot=None, action=None, obj=None, target=None, nodes=None, arm="right", collision_avoidance=True,
             stride=1, drive_base=True, place_above=None, place_yaw=None):
        """CRAM plans for the robot it drives that is the lobby's `robot` (None: the one there
        is): an `action` ("park", "open" / "close" a drawer `obj` by its handle, "pick" `obj`,
        "place" the held `obj` at `target` [x, y, z]: garmi_act's), or `nodes(context, robot)`'s
        coraplex nodes (code of one's own), in its kinematic simulation of the world as the
        lobby has it now. Returns the plan, for mirror.js to play (lobby_play): every step's
        actuators' targets, its base's planar joints' too, its base's pose; held: what it
        holds after."""
        import coraplex.robot_plans.actions.composite.transporting as T
        from coraplex.robot_plans.plan_transformations import MoveAndOpenAction
        from semantic_digital_twin.semantic_annotations.semantic_annotations import Drawer
        w = self.world
        if w is None:
            raise RuntimeError("no mirror yet: start it (lobby.cram_mirror() or the CRAM console's Sync)")
        name = robot if robot is not None else (next(iter(self.robots)) if len(self.robots) == 1 else None)
        rob = self.robot(name)
        hand = rob.get_right_arm_if_specified() if arm == "right" else rob.get_left_arm_if_specified()
        o = obj and _cram_name(obj)

        def thing():
            a = self.annotation(o)
            if a is None:
                raise ValueError(f"{obj}: no semantic annotation CRAM picks by (its model's name has none of "
                                 f"{', '.join(w_ for w_, _ in OBJECT_KINDS)})")
            return a

        def drawer():
            ds = [d for d in w.get_semantic_annotations_by_type(Drawer) if d.root.name.name == o]
            if not ds:
                raise ValueError(f"{obj}: no drawer; the drawers: {sorted(d.root.name.name for d in w.get_semantic_annotations_by_type(Drawer))}")
            return ds[0]

        def make(context):
            if nodes is not None:
                return list(nodes(context, rob))
            if action == "park":
                return [ParkArmsAction(arms=rob.all_arms)]
            if action == "open":
                return [MoveAndOpenAction.from_handle_by_closest_grasps(drawer().handle, hand, context)]
            if action == "close":
                return [_move_and_close(drawer().root.name.name, hand, context, w)]
            if action == "pick":
                return [T.MoveAndPickUpAction.from_graspable_by_closest_grasps(graspable=thing(), arm=hand, context=context)]
            if action == "place":
                x, y, z = [float(v) for v in target[:3]]
                yaw = place_yaw
                if place_yaw == "as_held":
                    B, R = w.get_body_by_name(o).global_pose.to_np(), rob.root.global_pose.to_np()
                    xa = B[:3, 0] if abs(B[2, 0]) < 0.9 else B[:3, 1]
                    yaw = (math.atan2(xa[1], xa[0]) - (0 if abs(B[2, 0]) < 0.9 else math.pi / 2)
                           - math.atan2(R[1, 0], R[0, 0]) + math.atan2(y - R[1, 3], x - R[0, 3]))
                goal = (Pose.from_xyz_rpy(x=x, y=y, z=z, yaw=float(yaw), reference_frame=w.root) if yaw is not None
                        else Pose(position=Point3(x, y, z, reference_frame=w.root), reference_frame=w.root))
                return [T.a(T.MoveAndPlaceAction)(
                    carry=T.a(T.CarryAction)(navigate=T.a(T.NavigateAction)(target_location=T.variable(
                        Pose, domain=T.ReachabilityLocation(target_pose=goal, arm=hand, context=context)))),
                    face_and_look_at=T.a(T.FaceAndLookAtAction)(face_at=T.a(T.FaceAtAction)(target=goal),
                                                                look_at=T.a(T.LookAtAction)(target=goal)),
                    place=T.a(T.PlaceAction)(object_designator=thing(), target_location=goal,
                                             **({} if place_above is None else {"retreat_distance": float(place_above)})))]
            raise ValueError(f"no action {action} (park, open, close, pick, place; or nodes=)")

        before = set(self.held(name))
        out = _garmi_run(w, rob, make, self.objects(), collision_avoidance, stride, drive_base)
        out.pop("objects", None)
        after = set(self.held(name))
        self.put_down |= before - after
        self.put_down -= after
        # the base's planar joints' targets: where the lobby's base is with them at 0 (from its pose and their
        # positions at the last sync), CRAM's base pose of each step in their frame (its yaw unwrapped)
        x0, y0, yaw_now, q = self.base_frame.get(name, (0.0, 0.0, 0.0, {k: 0.0 for k, _ in GARMI_BASE}))
        yaw0 = yaw_now - q["base_yaw"]
        c, s = math.cos(yaw0), math.sin(yaw0)
        p0 = (x0 - (c * q["base_x"] - s * q["base_y"]), y0 - (s * q["base_x"] + c * q["base_y"]))
        qyaw, extra = q["base_yaw"], []
        for bx, by, byaw in out["base"]:
            dx, dy = bx - p0[0], by - p0[1]
            d = byaw - yaw0 - qyaw
            qyaw += math.atan2(math.sin(d), math.cos(d))
            extra.append([round(c * dx + s * dy, 5), round(-s * dx + c * dy, 5), round(qyaw, 5)])
        out["ctrl"] = [row + e for row, e in zip(out["ctrl"], extra)]
        out["actuators"] = out["actuators"] + [a for a, _ in GARMI_BASE]
        out["joints"] = out["joints"] + [[a, k] for a, k in GARMI_BASE]
        out.update(lobby_play=True, robot=name, grippers=list(GARMI_GRIPPERS), base_actuators=[a for a, _ in GARMI_BASE],
                   held=sorted(after), action=action or "nodes", obj=obj)
        return out


def WorldSpecification_from_mjcf(path):
    from semantic_digital_twin.specifications.worlds import WorldSpecification
    return WorldSpecification.from_mjcf(path).create_world()


def _quat_yaw(q):
    w, x, y, z = [float(v) for v in q]
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


MIRROR = globals().get("MIRROR") or Mirror()  # (the module run again in the kernel: the mirror kept,
MIRROR.__class__ = Mirror                       # with this run's methods)
MIRROR_LIVE = True  # the mirror's world served to the cramera viewer


def mirror_sync(snapshot):
    """mirror.js's call: the lobby's things and state (a JSON string: {things (only when
    they changed): [{name, model, kind, at}], state: {name: {pose, joints}}, playing: [the
    robots playing a plan]}) taken into CRAM's world. Returns Reply {ok, ms, things (the
    roles), live, live_error, notes, rebuilt, added}."""
    import json
    t0 = time.time()
    try:
        snap = json.loads(snapshot) if isinstance(snapshot, str) else snapshot
        world = MIRROR.world
        out = MIRROR.sync(snap)
        live = _live_serve(MIRROR.world, MIRROR_LIVE) if MIRROR.world is not world or out["added"] else \
            {"live": LIVE is not None and LIVE.world is MIRROR.world, "live_error": None}
        return Reply(ok=True, ms=round(1000 * (time.time() - t0)), things={n: t["role"] for n, t in MIRROR.things.items()},
                     notes=MIRROR.notes or None, **out, **live)
    except Exception as e:
        return _failed(e)


def mirror_plan(robot=None, action=None, obj=None, target=None, nodes=None, snapshot=None, **kw):
    """Mirror.plan (`snapshot`, if given: mirror_sync's, taken first: the lobby's state of
    this moment). Returns its plan as a Reply (lobby_play: mirror.js plays it), or {ok:
    False, error}; a plan failing part way: ok False, error, and what it did till then."""
    t0 = time.time()
    try:
        if snapshot is not None:
            import json
            MIRROR.sync(json.loads(snapshot) if isinstance(snapshot, str) else snapshot)
        out = MIRROR.plan(robot, action, obj, target, nodes, **kw)
        out["secs"] = round(time.time() - t0, 2)
        return out
    except Exception as e:
        return _failed(e)


def mirror_info():
    """What CRAM's world has of the lobby: {things: {name: role}, annotations, drawers
    (with their handles), held, notes}."""
    return Reply(ok=True, **MIRROR.info())


def mirror_reset():
    """The mirror's world dropped: mirror.js's next sync builds it anew."""
    global MIRROR
    MIRROR = Mirror()
    return Reply(ok=True)


# (for the CRAM console: plan("r5", "pick", "r4"), body("r1/top_drawer"), info())
plan = mirror_plan
info = mirror_info


def body(name):
    """CRAM's body of the lobby's `name` ("r4", "r1/top_drawer")."""
    return MIRROR.body(name)
