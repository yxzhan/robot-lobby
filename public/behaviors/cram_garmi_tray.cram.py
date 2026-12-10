"""cram_garmi_tray's CRAM side: its steps' plans, run in the CRAM kernel after
lobby_cram.py (lobby.Cram(load=...)); lobby.CramPlan calls them by name, each given
a Plan (p.world, p.robot, p.context) and the lobby's names."""

import math

import coraplex.robot_plans.actions.composite.transporting as T
from coraplex.robot_plans.actions.core.robot_body import ParkArmsAction
from coraplex.robot_plans.plan_transformations import MoveAndOpenAction
from krrood_spatial_math.spatial_types import Pose
from semantic_digital_twin.semantic_annotations.semantic_annotations import Drawer


def park(p):
    return ParkArmsAction(arms=p.robot.all_arms)


def open_drawer(p, drawer):
    """The drawer (the lobby's "r1/<its body>") opened by its handle, by the grasps closest to where GARMI stands."""
    return MoveAndOpenAction.from_handle_by_closest_grasps(p.annotation(drawer, Drawer).handle,
                                                          p.robot.get_right_arm_if_specified(), p.context)


def close_drawer(p, drawer):
    """The drawer pushed shut by its handle: MoveAndOpenAction with CloseAction for its
    OpenAction (coraplex has no MoveAndCloseAction)."""
    import inspect
    from coraplex.datastructures.enums import ReachFraction
    from coraplex.robot_plans.actions.core.container import CloseAction
    P = inspect.getmodule(MoveAndOpenAction)  # (its names: a, variable, flat_variable, GraspsByCloseness, ...)
    arm, handle = p.robot.get_right_arm_if_specified(), p.annotation(drawer, Drawer).handle
    at = Pose(reference_frame=handle.root)
    standing = P.variable(Pose, domain=P.ReachabilityLocation(target_pose=at, arm=arm, reach_fraction=ReachFraction.ACCESSING,
                                                              context=p.context))
    return P.a(P.MoveAndOpenAction)(
        navigate=P.a(P.NavigateAction)(target_location=standing),
        face_and_look_at=P.a(P.FaceAndLookAtAction)(face_at=P.a(P.FaceAtAction)(target=at),
                                                    look_at=P.a(P.LookAtAction)(target=at)),
        open_container=P.a(CloseAction)(grasp=P.flat_variable(P.GraspsByCloseness(handle, standing, P.GraspsByCloseness.number_of_grasps)),
                                        arm=arm))


def pick(p, obj):
    return T.MoveAndPickUpAction.from_graspable_by_closest_grasps(graspable=p.annotation(obj), arm=p.robot.get_right_arm_if_specified(),
                                                                  context=p.context)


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
    return T.a(T.MoveAndPlaceAction)(
        carry=T.a(T.CarryAction)(navigate=T.a(T.NavigateAction)(target_location=T.variable(
            Pose, domain=T.ReachabilityLocation(target_pose=goal, arm=arm, context=p.context)))),
        face_and_look_at=T.a(T.FaceAndLookAtAction)(face_at=T.a(T.FaceAtAction)(target=goal),
                                                    look_at=T.a(T.LookAtAction)(target=goal)),
        place=T.a(T.PlaceAction)(object_designator=p.annotation(obj), target_location=goal,
                                 **({} if above is None else {"retreat_distance": float(above)})))
