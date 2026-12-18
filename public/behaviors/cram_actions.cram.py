"""The CRAM demos' actions (cram_garmi_tray, cram_pr2_apartment): their steps' plans, run in
the CRAM kernel after lobby_cram.py (lobby.Cram(load=...)); lobby.CramPlan calls them by
name, each given a Plan (p.world, p.robot, p.context) and the lobby's names.

Every one-armed step takes arm="left" or "right" (the default). Each goes to where the
robot can do it (ReachabilityLocation), faces and looks at it (_approach), then does it."""

import math

import coraplex.robot_plans.actions.composite.transporting as T
from coraplex.robot_plans.actions.core.container import CloseAction, OpenAction
from coraplex.robot_plans.actions.core.robot_body import ParkArmsAction
from krrood_spatial_math.spatial_types import Pose3Dimensional as Pose
from semantic_digital_twin.semantic_annotations.semantic_annotations import Door, Drawer

CONTAINERS = (Drawer, Door)  # what opens and closes by its handle
SPEED = {Drawer: 0.005, Door: 0.05}  # m/s, rad/s: a drawer's and a door's joint moved no faster (CRAM's MJCF default: 1)


def _arm(p, arm):
    """The robot's arm by its side: "left" or "right"."""
    if arm not in ("left", "right"):
        raise ValueError(f'arm: "left" or "right", not {arm!r}')
    return p.robot.get_left_arm_if_specified() if arm == "left" else p.robot.get_right_arm_if_specified()


def _approach(p, at, arm, **reach):
    """Where the robot stands to reach `at` (a Pose) with `arm` (a variable: chosen as the plan
    is grounded), and the steps there: (standing, navigate, face_and_look_at). reach:
    ReachabilityLocation's more (reach_fraction)."""
    standing = T.variable(T.Pose2Dimensional, domain=T.ReachabilityLocation(target_pose=at, arm=arm, context=p.context, **reach))
    return (standing, T.a(T.NavigateAction)(planar_goal_pose=standing),
            T.a(T.FaceAndLookAtAction)(face_at=T.a(T.FaceAtAction)(look_target=at), look_at=T.a(T.LookAtAction)(look_target=at)))


def _grasps(graspable, standing):
    """The grasps of `graspable` closest to where the robot stands, the closest first."""
    return T.variable_from(T.GraspsByCloseness(graspable=graspable, standing_position=standing,
                                               number_of_grasps=T.GraspsByCloseness.number_of_grasps))


def _by_handle(p, container, arm, action):
    """`container` (a drawer or a door: the lobby's "r1/<its body>") moved by its handle with
    `action` (OpenAction: to its upper limit; CloseAction: to its lower), by the `arm` hand: as
    MoveAndOpenAction.from_handle_by_closest_grasps, which has OpenAction only."""
    c = p.annotation(container, CONTAINERS)
    a, handle = _arm(p, arm), c.handle
    limits = c.root.parent_connection.dof.limits
    speed = next(v for k, v in SPEED.items() if isinstance(c, k))
    limits.lower.velocity, limits.upper.velocity = -speed, speed
    standing, navigate, face = _approach(p, Pose(reference_frame=handle.root), a, reach_fraction=T.ReachFraction.ACCESSING)
    return T.a(T.MoveAndOpenAction)(navigate=navigate, face_and_look_at=face,
                                    open_container=T.a(action)(grasp_candidate=_grasps(handle, standing), arm=a))


def park(p, arm=None):
    """The arms parked: both, or the `arm` one only."""
    return ParkArmsAction(arms=p.robot.all_arms if arm is None else [_arm(p, arm)])


def open_container(p, container, arm="right"):
    """A drawer or a door (the lobby's "r1/<its body>") opened by its handle, to its upper limit."""
    return _by_handle(p, container, arm, OpenAction)


def close_container(p, container, arm="right"):
    """A drawer or a door pushed shut by its handle (coraplex has no MoveAndCloseAction)."""
    return _by_handle(p, container, arm, CloseAction)


def pick(p, obj, lift=0.1, arm="right"):
    """`obj` picked up by the grasps closest to where the robot stands, lifted `lift` m after the
    grasp (PickUpAction's retreat_distance; CRAM's default 0.1)."""
    a, g = _arm(p, arm), p.annotation(obj)
    standing, navigate, face = _approach(p, Pose(reference_frame=g.root), a)
    return T.a(T.MoveAndPickUpAction)(navigate=navigate, face_and_look_at=face, pick_up=T.a(T.PickUpAction)(
        grasp_candidate=_grasps(g, standing), arm=a, retreat_distance=lift))


def place(p, obj, target, above=None, arm="right"):
    """The held `obj` put down at `target` [x, y, z] (its free body's), upright, turned as it is
    held relative to the robot with the robot facing the target (the hand on its side towards it,
    not reaching round it); above: the pre-place, the TCP this far over where it lets go."""
    a, w = _arm(p, arm), p.world
    x, y, z = [float(v) for v in target]
    B, R = p.body(obj).global_pose.to_np(), p.robot.root.global_pose.to_np()
    side = abs(B[2, 0]) >= 0.9  # (its x axis upright: its y across)
    xa = B[:3, 1] if side else B[:3, 0]
    yaw = (math.atan2(xa[1], xa[0]) - (math.pi / 2 if side else 0)
           - math.atan2(R[1, 0], R[0, 0]) + math.atan2(y - R[1, 3], x - R[0, 3]))
    goal = Pose.from_xyz_rpy(x=x, y=y, z=z, yaw=float(yaw), reference_frame=w.root)
    _, navigate, face = _approach(p, goal, a)
    return T.a(T.MoveAndPlaceAction)(
        carry=T.a(T.CarryAction)(navigate=navigate, holding_arms=[a]), face_and_look_at=face,
        place=T.a(T.PlaceAction)(graspable=p.annotation(obj), goal_pose=goal, arm=a,
                                 **({} if above is None else {"retreat_distance": float(above)})))
