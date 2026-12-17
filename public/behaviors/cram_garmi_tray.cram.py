"""cram_garmi_tray's CRAM side: its steps' plans, run in the CRAM kernel after
lobby_cram.py (lobby.Cram(load=...)); lobby.CramPlan calls them by name, each given
a Plan (p.world, p.robot, p.context) and the lobby's names."""

import math

import coraplex.robot_plans.actions.composite.transporting as T
from coraplex.robot_plans.actions.core.robot_body import ParkArmsAction
from coraplex.robot_plans.plan_transformations import MoveAndOpenAction
from krrood_spatial_math.spatial_types import Pose3Dimensional as Pose
from semantic_digital_twin.semantic_annotations.semantic_annotations import Drawer


def park(p):
    return ParkArmsAction(arms=p.robot.all_arms)


def open_drawer(p, drawer):
    """The drawer (the lobby's "r1/<its body>") opened by its handle, by the grasps closest to where GARMI stands."""
    return MoveAndOpenAction.from_handle_by_closest_grasps(handle=p.annotation(drawer, Drawer).handle,
                                                          arm=p.robot.get_right_arm_if_specified(), context=p.context)


def close_drawer(p, drawer):
    """The drawer pushed shut by its handle: MoveAndOpenAction.from_handle_by_closest_grasps
    with CloseAction for its OpenAction (coraplex has no MoveAndCloseAction)."""
    from coraplex.robot_plans.actions.core.container import CloseAction
    arm, handle = p.robot.get_right_arm_if_specified(), p.annotation(drawer, Drawer).handle
    at = Pose(reference_frame=handle.root)
    standing = T.variable(T.Pose2Dimensional, domain=T.ReachabilityLocation(target_pose=at, arm=arm, reach_fraction=T.ReachFraction.ACCESSING,
                                                                           context=p.context))
    return T.a(T.MoveAndOpenAction)(
        navigate=T.a(T.NavigateAction)(planar_goal_pose=standing),
        face_and_look_at=T.a(T.FaceAndLookAtAction)(face_at=T.a(T.FaceAtAction)(look_target=at),
                                                    look_at=T.a(T.LookAtAction)(look_target=at)),
        open_container=T.a(CloseAction)(grasp_candidate=T.variable_from(T.GraspsByCloseness(
            graspable=handle, standing_position=standing, number_of_grasps=T.GraspsByCloseness.number_of_grasps)), arm=arm))


def pick(p, obj, lift=0.1, arm="right"):
    """MoveAndPickUpAction.from_graspable_by_closest_grasps (the grasps closest to where GARMI
    stands, the closest first), but lifting `lift` m after the grasp (PickUpAction's
    retreat_distance; that one has none: CRAM's default, 0.1), by the `arm` hand ("left", "right")."""
    g = p.annotation(obj)
    arm = p.robot.get_left_arm_if_specified() if arm == "left" else p.robot.get_right_arm_if_specified()
    at = Pose(reference_frame=g.root)
    standing = T.variable(T.Pose2Dimensional, domain=T.ReachabilityLocation(target_pose=at, arm=arm, context=p.context))
    return T.a(T.MoveAndPickUpAction)(
        navigate=T.a(T.NavigateAction)(planar_goal_pose=standing),
        face_and_look_at=T.a(T.FaceAndLookAtAction)(face_at=T.a(T.FaceAtAction)(look_target=at),
                                                    look_at=T.a(T.LookAtAction)(look_target=at)),
        pick_up=T.a(T.PickUpAction)(grasp_candidate=T.variable_from(T.GraspsByCloseness(
            graspable=g, standing_position=standing, number_of_grasps=T.GraspsByCloseness.number_of_grasps)),
            arm=arm, retreat_distance=lift))


def place(p, obj, target, above=None):
    """The held `obj` put down at `target` [x, y, z] (its free body's), upright, turned as it is
    held relative to GARMI with GARMI facing the target (the hand on its side towards GARMI,
    not reaching round it); above: the pre-place, the TCP this far over where it lets go."""
    w, arm = p.world, p.robot.get_right_arm_if_specified()
    x, y, z = [float(v) for v in target]
    B, R = p.body(obj).global_pose.to_np(), p.robot.root.global_pose.to_np()
    side = abs(B[2, 0]) >= 0.9  # (its x axis upright: its y across)
    xa = B[:3, 1] if side else B[:3, 0]
    yaw = (math.atan2(xa[1], xa[0]) - (math.pi / 2 if side else 0)
           - math.atan2(R[1, 0], R[0, 0]) + math.atan2(y - R[1, 3], x - R[0, 3]))
    goal = Pose.from_xyz_rpy(x=x, y=y, z=z, yaw=float(yaw), reference_frame=w.root)
    standing = T.variable(T.Pose2Dimensional, domain=T.ReachabilityLocation(target_pose=goal, arm=arm, context=p.context))
    return T.a(T.MoveAndPlaceAction)(
        carry=T.a(T.CarryAction)(navigate=T.a(T.NavigateAction)(planar_goal_pose=standing), holding_arms=[arm]),
        face_and_look_at=T.a(T.FaceAndLookAtAction)(face_at=T.a(T.FaceAtAction)(look_target=goal),
                                                    look_at=T.a(T.LookAtAction)(look_target=goal)),
        place=T.a(T.PlaceAction)(graspable=p.annotation(obj), goal_pose=goal, arm=arm,
                                 **({} if above is None else {"retreat_distance": float(above)})))
