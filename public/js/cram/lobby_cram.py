"""The CRAM side of the lobby's CRAM link (public/js/cram/cram.js): run in a Jupyter
kernel of a cramera Binder session (CRAM's venv, ROS sourced) as the kernel's first
cell, the robot profiles (robots/*.py) after it, and a demo's own CRAM code (its
.cram.py, lobby.Cram(load=...)) after them.

plan(snapshot, robot, make, args, kwargs): CRAM's world brought to the lobby's
`snapshot` (built from it the first time, and anew when what is spawned changes), then
`make` (a function of this kernel, e.g. a demo's) gives the plan for `robot`, run in
CRAM's kinematic simulation; its reply is the robot's actuators' targets every `dt` s,
for the lobby to play back (lobby.CramPlan, public/js/cram/play.js).

CRAM's world has what is spawned in the lobby: an environment from its MJCF (its
drawers found by CRAM's WorldReasoner), an object as one mesh (a semantic annotation by
its model's name: a bowl, a spoon...), a robot of ROBOTS (a profile: robots/*.py) as
CRAM's robot, any other robot as bodies CRAM keeps clear of. The world is served to the
session's cramera viewer (live), save() keeps its recording. Models are read from
/shared/mjcf_assets, the lobby's library, mounted in every session of the hub."""

from __future__ import annotations

import json
import math
import os
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from typing import Callable

import mujoco
import numpy as np

from semantic_digital_twin.adapters.mjcf import MJCFParser
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix3Dimensional as HomogeneousTransformationMatrix
from coraplex.plans.context_extensions import RobotAccess, StatementGrounding
from coraplex.plans.executors import KinematicallySimulatedPlanExecutor
from cramph.composites import Sequence
from cramph.context import StatechartContext
from cramph.statechart import Statechart

ASSETS = os.environ.get("LOBBY_ASSETS", "/shared/mjcf_assets/")  # (the lobby's library; elsewhere: LOBBY_ASSETS)


def _shared(home, shared):
    """The directory `home` a link to `shared` on the hub's shared volume (/shared), what it
    held merged into it (a file there already: left, no link)."""
    home = os.path.expanduser(home)
    if not os.path.isdir("/shared") or os.path.islink(home):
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
            print(f"{home} not linked to {shared}: files in both")
            return
    os.makedirs(os.path.dirname(home), exist_ok=True)
    os.symlink(shared, home)


# cramera's data (~/.cramera) stays the session's own: its live recording in progress
# (scenes/__recording__), its key, its ROS logs; a saved recording is copied to the
# shared scenes (live_save). (An earlier version linked it to /shared/.cramera: undone.)
CRAMERA_DATA = os.path.expanduser(os.environ.get("CRAMERA_DATA") or "~/.cramera")
SHARED_SCENES = "/shared/.cramera/scenes"
if os.path.islink(CRAMERA_DATA):
    os.unlink(CRAMERA_DATA)
os.makedirs(CRAMERA_DATA, exist_ok=True)
# (CRAM's convex decompositions of meshes for its collision checks, by the mesh's hash: the
# first plan's most time, a minute for the kitchen and GARMI, made once for every session)
_shared("~/.cache/semantic_digital_twin/convex_decompositions", "/shared/.cache/semantic_digital_twin/convex_decompositions")


# SDT's MJCF parser has no capsules: read as cylinders of the same radius and half length.
def _capsules_as_cylinders(parse_geom):
    def parse(self, mujoco_geom):
        if mujoco_geom.type == mujoco.mjtGeom.mjGEOM_CAPSULE:
            mujoco_geom.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        return parse_geom(self, mujoco_geom=mujoco_geom)
    parse.lobby = True
    return parse


if not getattr(MJCFParser.parse_geom, "lobby", False):
    MJCFParser.parse_geom = _capsules_as_cylinders(MJCFParser.parse_geom)


# ---- small helpers ----

class Reply(dict):
    """A cell's value the lobby reads (as application/json)."""

    def _repr_json_(self):
        return dict(self)


def _root_cause(e):
    """The exception `e` wraps, innermost first: CRAM's PartiallyAppliedWorldModificationError
    wraps what escaped a modification block (its .cause), once for each block it passed
    through, each repeating the message of the one inside; and how many it passed."""
    depth, seen = 0, {id(e)}
    while isinstance(getattr(e, "cause", None), BaseException) and id(e.cause) not in seen:
        e, depth = e.cause, depth + 1
        seen.add(id(e))
    return e, depth


def _failed(e):
    import traceback
    root, depth = _root_cause(e)
    wrapped = f" (in {depth} world modification blocks)" if depth else ""
    if isinstance(root, RecursionError):
        # the calls that recur: the cycle, by how often each frame is on the stack
        from collections import Counter
        # every wrapping level's traceback holds the stretch of the stack between it and
        # the level inside: together the whole cycle, each of its frames ~once a level
        frames, level = Counter(), e
        for _ in range(depth + 1):
            frames.update(f"{os.path.basename(f.filename)}:{f.lineno} {f.name}" for f in traceback.extract_tb(level.__traceback__))
            level = getattr(level, "cause", None)
            if not isinstance(level, BaseException):
                break
        wrapped += "; recurring: " + ", ".join(f"{k} ×{n}" for k, n in frames.most_common(14))
    return Reply(ok=False, error=f"{type(root).__name__}: {root}{wrapped}"[:1800],
                 where="".join(traceback.format_exception(root))[-1500:])


def _tf(x, y, z, yaw):
    return HomogeneousTransformationMatrix.from_xyz_rpy(x=float(x), y=float(y), z=float(z), roll=0.0, pitch=0.0, yaw=float(yaw))


def _pose_matrix(pose):
    x, y, z, w, qx, qy, qz = [float(v) for v in pose]
    return HomogeneousTransformationMatrix.from_xyz_quaternion(pos_x=x, pos_y=y, pos_z=z, quat_x=qx, quat_y=qy, quat_z=qz, quat_w=w)


def _xy_yaw(M):
    return [round(float(M[0, 3]), 4), round(float(M[1, 3]), 4), round(math.atan2(M[1, 0], M[0, 0]), 4)]


def _quat_yaw(q):
    w, x, y, z = [float(v) for v in q]
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def _cram_name(n):
    """The lobby's "r1/top_drawer" as CRAM's body name "r1_top_drawer"; "r4" as it is."""
    n = str(n)
    return n.replace("/", "_", 1) if "/" in n else n


# ---- the lobby's models as CRAM reads them ----

OBJECT_KINDS = (("bowl", "Bowl"), ("spoon", "Spoon"), ("cup", "Cup"), ("mug", "Mug"), ("milk", "Milk"),
                ("cereal", "Cereal"), ("knife", "Knife"), ("fork", "Fork"), ("plate", "Plate"))
                # an object's semantic annotation: the first whose word is in its model's name (one CRAM has)


def _object_kind(model):
    """The semantic annotation class of the object `model` (OBJECT_KINDS), or None."""
    import semantic_digital_twin.semantic_annotations.semantic_annotations as S
    name = os.path.basename(model).lower()
    return next((getattr(S, c) for w, c in OBJECT_KINDS if w in name and hasattr(S, c)), None)


def _object_mesh(model, out):
    """An object of the library as one mesh file (`out`, .stl; one with a texture an .obj
    beside it, its .mtl and images) in its free body's frame, and its colour (rgba),
    as MuJoCo has it (its visual meshes, recentred and scaled as MuJoCo does): CRAM's
    body of it, the same shape where the lobby has it."""
    import trimesh
    m = mujoco.MjModel.from_xml_path(ASSETS + model.removeprefix("mjcf_assets/"))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    free = next(j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE)
    b = m.jnt_bodyid[free]
    R0, p0 = d.xmat[b].reshape(3, 3), d.xpos[b]
    meshes, rgba = [], []  # (rgba: each mesh's colour, its geom's)
    colour = lambda g: m.mat_rgba[m.geom_matid[g]] if m.geom_matid[g] >= 0 else m.geom_rgba[g]
    for g in range(m.ngeom):
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or m.geom_contype[g] or m.geom_conaffinity[g]:
            continue  # (the visual meshes: no contacts)
        k = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
        f = m.mesh_face[m.mesh_faceadr[k]:m.mesh_faceadr[k] + m.mesh_facenum[k]]
        R, p = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g]
        v = ((v @ R.T + p) - p0) @ R0
        mat = m.geom_matid[g]
        tex = m.mat_texid[mat][int(mujoco.mjtTextureRole.mjTEXROLE_RGB)] if mat >= 0 else -1
        if tex >= 0 and m.mesh_texcoordnum[k] and m.tex_type[tex] == mujoco.mjtTexture.mjTEXTURE_2D:
            # (textured, a robocasa object's: each face's corners their own vertices, MuJoCo's
            # texture coordinates (its v flipped back) and image; written as an OBJ, its .mtl and .png)
            from PIL import Image
            tc = m.mesh_texcoord[m.mesh_texcoordadr[k]:m.mesh_texcoordadr[k] + m.mesh_texcoordnum[k]]
            ft = m.mesh_facetexcoord[m.mesh_faceadr[k]:m.mesh_faceadr[k] + m.mesh_facenum[k]]
            uv = tc[ft].reshape(-1, 2) * [1, -1] + [0, 1]
            h, w, c = int(m.tex_height[tex]), int(m.tex_width[tex]), int(m.tex_nchannel[tex])
            img = Image.fromarray(m.tex_data[m.tex_adr[tex]:m.tex_adr[tex] + h * w * c].reshape(h, w, c)[..., :3].copy())
            meshes.append(trimesh.Trimesh(v[f].reshape(-1, 3), np.arange(3 * len(f)).reshape(-1, 3), process=False,
                                          visual=trimesh.visual.TextureVisuals(uv=uv, material=trimesh.visual.material.SimpleMaterial(
                                              image=img, diffuse=(255 * m.mat_rgba[mat]).astype(np.uint8)))))
        else:
            meshes.append(trimesh.Trimesh(v, f, process=False))
        rgba.append(colour(g))
    if not meshes:  # (no visual mesh: its primitives (the wooden tray's boxes, a ball's sphere), the visible ones)
        G = mujoco.mjtGeom
        prim = [g for g in range(m.ngeom) if int(m.geom_type[g]) in map(int, (G.mjGEOM_BOX, G.mjGEOM_SPHERE, G.mjGEOM_CAPSULE, G.mjGEOM_CYLINDER, G.mjGEOM_ELLIPSOID))]
        vis = [g for g in prim if colour(g)[3] > 0]  # (all it shows: its boxes and a tray's grips, a box's tape; not an invisible region)
        for g in vis or prim:
            T = np.eye(4)
            T[:3, :3] = R0.T @ d.geom_xmat[g].reshape(3, 3)
            T[:3, 3] = R0.T @ (d.geom_xpos[g] - p0)
            sz, t = m.geom_size[g], G(int(m.geom_type[g]))
            if t == G.mjGEOM_BOX:
                meshes.append(trimesh.creation.box(extents=2 * sz, transform=T))
            elif t == G.mjGEOM_SPHERE:
                meshes.append(trimesh.creation.icosphere(subdivisions=3, radius=sz[0]).apply_transform(T))
            elif t == G.mjGEOM_CAPSULE:
                meshes.append(trimesh.creation.capsule(height=2 * sz[1], radius=sz[0]).apply_transform(T))
            elif t == G.mjGEOM_CYLINDER:
                meshes.append(trimesh.creation.cylinder(radius=sz[0], height=2 * sz[1], transform=T))
            else:
                meshes.append(trimesh.creation.icosphere(subdivisions=3).apply_scale(sz).apply_transform(T))
            rgba.append(colour(g))
    if not meshes:
        raise ValueError(f"{model}: no mesh, box, sphere, capsule, cylinder or ellipsoid to make CRAM's body of")
    if any(isinstance(x.visual, trimesh.visual.TextureVisuals) for x in meshes):
        out = os.path.splitext(out)[0] + ".obj"
        os.makedirs(os.path.dirname(out), exist_ok=True)
        trimesh.Scene(meshes).export(out)
        return out, [1.0, 1.0, 1.0, 1.0]  # (its texture's colours)
    else:
        trimesh.util.concatenate(meshes).export(out)
    a = max(range(len(meshes)), key=lambda i: meshes[i].area)  # (its colour: that of the most of its surface; an STL has none)
    return out, [float(c) for c in rgba[a]]


def _cram_color(rgba):
    """CRAM's Color of `rgba` (its fields hue, saturation, value, opacity: its constructors
    differ between CRAM's versions); white if it takes none."""
    import colorsys
    from semantic_digital_twin.world_description.geometry import Color
    h, s, v = colorsys.rgb_to_hsv(*map(float, rgba[:3]))
    try:
        return Color(hue=h, saturation=s, value=v, opacity=float(rgba[3]))
    except TypeError:
        return Color()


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


def _absolute_files(top, here, tmp):
    """The MJCF `top` (its root element; its file in `here`) as a copy in `tmp` reads it:
    its compiler's directories absolute (here when it has none: textures, meshes beside
    it), each mesh given inline (vertex=, no file: CRAM's reader takes only files) an
    .stl of its convex hull (MuJoCo's of it) in `tmp`."""
    import xml.etree.ElementTree as ET
    import trimesh
    cs = list(top.iter("compiler")) or [ET.SubElement(top, "compiler")]
    for c in cs:
        for k in ("meshdir", "texturedir", "assetdir"):
            if c.get(k) is not None:
                c.set(k, os.path.normpath(os.path.join(here, c.get(k))))
        if c.get("assetdir") is None:
            c.set("assetdir", here)
    os.makedirs(tmp, exist_ok=True)
    for i, e in enumerate(top.iter("mesh")):
        if e.get("file") is None and e.get("vertex"):
            v = np.array([float(x) for x in e.get("vertex").split()]).reshape(-1, 3)
            f = os.path.abspath(os.path.join(tmp, f"inline_{i}_{e.get('name') or 'mesh'}.stl"))
            trimesh.Trimesh(v).convex_hull.export(f)
            del e.attrib["vertex"]
            e.set("file", f)


def _prefixed_xml(path, tmp, prefix):
    """A copy of the MJCF `path` in `tmp`, its bodies' and joints' names `prefix`ed
    (_prefix_names), its compiler's directories made absolute."""
    import xml.etree.ElementTree as ET
    tree = ET.parse(path)
    top = tree.getroot()
    here = os.path.dirname(os.path.abspath(path))
    _absolute_files(top, here, tmp)
    wb = top.find("worldbody")
    loose = [e for e in wb if e.tag == "geom"] if wb is not None else []
    if loose:  # (geoms on the world body itself, a ramp's, a pitch's field: a body of their own, <prefix>static; CRAM's world root keeps none)
        static = ET.Element("body", name="static")
        for e in loose:
            wb.remove(e)
            static.append(e)
        wb.insert(0, static)
    _prefix_names(top, prefix)
    os.makedirs(tmp, exist_ok=True)
    out = os.path.join(tmp, os.path.basename(path))
    tree.write(out)
    return out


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
    _absolute_files(top, here, tmp)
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


TURNED = globals().get("TURNED") or set()  # the drawers' joints _cram_env turned the other way (CRAM's position: the lobby's negated)
MOVERS = globals().get("MOVERS") or {}  # each body on a hinge or a slide with its handle a body of its own (_cram_env's): ("Door" or "Drawer", its handle's body)


def _cram_env(path, tmp):
    """The environment at `path` as CRAM is to read it (a copy in `tmp`, the lobby's
    model unchanged): each drawer (a body with a slide joint whose range goes below 0
    to 0, or from 0 up) with its handle in a body of its own, <drawer>_handle (CRAM opens a
    drawer by its handle), and, one whose range goes below 0, its joint turned the other way
    (CRAM has a drawer closed at its lower limit; one from 0 up is so already: it opens along
    its axis): the drawer's own handle, its collision geoms farthest out the way it opens (the
    bar, and what is within 3 cm of it: its posts), moved into that body at the bar's centre;
    a bar 14 cm wide 2.5 cm before its front only where it has none (a flat front). A drawer
    whose handle is a body of its own already (<drawer>_grip: the private meshes';
    <drawer>_handle: scripts/handle_bodies.py's) is left as it is: CRAM's reasoner finds it."""
    import xml.etree.ElementTree as ET
    m = mujoco.MjModel.from_xml_path(path)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    tree = ET.parse(path)
    top = tree.getroot()
    _absolute_files(top, os.path.dirname(os.path.abspath(path)), tmp)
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
        if any(h is not None and h.find("geom") is not None for h in (bodies.get(f"{name}_grip"), bodies.get(f"{name}_handle"))):
            continue  # (its handle a body of its own already: CRAM's reasoner finds it)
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
    for j in range(m.njnt):  # (the doors and drawers by their handles' bodies: World.annotate's)
        if int(m.jnt_type[j]) not in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
            continue
        name = m.body(m.jnt_bodyid[j]).name
        handle = next((c for c in bodies[name].findall("body") if c.get("name") in (f"{name}_handle", f"{name}_grip")
                       and c.find("geom") is not None), None)
        if handle is not None:
            MOVERS[name] = ("Door" if int(m.jnt_type[j]) == mujoco.mjtJoint.mjJNT_HINGE else "Drawer", handle.get("name"))
    out_path = os.path.join(tmp, os.path.basename(path))
    tree.write(out_path)
    return out_path


# ---- the cramera viewer following CRAM's world ----

def _live_running():
    """The LiveVisualization this kernel runs already, or None: the module run again in
    the kernel (the lobby connecting to it anew) keeps serving with it, as its port is
    taken while it runs."""
    import gc
    return next((o for o in gc.get_objects() if type(o).__name__ == "LiveVisualization"
                 and getattr(o, "publisher", None) is not None), None)


LIVE = globals().get("LIVE") or _live_running()  # cramera-bridge's LiveVisualization serving CRAM's world, or None
LIVE_WANTED = True   # whether to serve it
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


def live_save(name, task=None, robot=None, environment=None):
    """The live recording so far ended and saved as the scene bundle `name` (in the
    session's local scenes, ~/.cramera/scenes: the cramera viewer lists it), as the
    viewer's Save does, but here in the kernel (the publisher's own calls: no HTTP, so
    none of the viewer's checks of where a page is). A taken name gets _2, _3, …;
    `name` is cut to the letters, digits, _ and - a bundle's name may have. The world
    goes on being served: a new recording begins with its next change. task, robot,
    environment: the labels saved with it (None: the recorded ones, no task). The bundle
    is then copied to the hub's shared scenes (SHARED_SCENES, if /shared is there; a name
    taken there too is skipped). Returns Reply {ok, scene, frames, shared (its copy's
    path, or None), shared_error} or {ok False, error}."""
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
    shared = os.path.isdir("/shared")
    for k in range(1, 100):
        scene = base if k == 1 else f"{base}_{k}"
        if shared and os.path.lexists(os.path.join(SHARED_SCENES, scene)):
            continue
        try:
            run = pub.save_recording(RecordingSaveRequest(name=scene, task=task, robot=robot, environment=environment))
        except SceneNameTaken:
            continue
        copy, error = _share_scene(run.scene) if shared else (None, None)
        return Reply(ok=True, scene=run.scene, frames=status.frame_count, shared=copy, shared_error=error)
    return Reply(ok=False, error=f"every name {base}, {base}_2 … {base}_99 taken")


def _share_scene(scene):
    """The saved bundle `scene` (CRAMERA_DATA/scenes) copied to SHARED_SCENES: written
    beside it first, then renamed in (another session's of the same name kept).
    Returns (its path, None) or (None, the error)."""
    src, dst = os.path.join(CRAMERA_DATA, "scenes", scene), os.path.join(SHARED_SCENES, scene)
    tmp = None
    try:
        os.makedirs(SHARED_SCENES, exist_ok=True)
        tmp = tempfile.mkdtemp(prefix=f".{scene}.", dir=SHARED_SCENES)
        shutil.copytree(src, tmp, dirs_exist_ok=True)
        if os.path.lexists(dst):
            raise FileExistsError(f"{dst} exists")
        os.rename(tmp, dst)
        return dst, None
    except Exception as e:
        if tmp and os.path.isdir(tmp):
            shutil.rmtree(tmp, ignore_errors=True)
        print(f"{scene}: not copied to {SHARED_SCENES}: {type(e).__name__}: {e}")
        return None, f"{type(e).__name__}: {e}"


save = live_save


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
    return {"live": LIVE is not None, "live_error": LIVE_ERROR if LIVE_WANTED else None}


def _live_extensions(world):
    """The executor extensions publishing a plan run in `world` to the cramera viewer
    (the world served first if it is not yet: _live_serve)."""
    _live_serve(world)
    return [LIVE.progress()] if LIVE is not None and LIVE.world is world else []


# ---- the robots CRAM drives ----

@dataclass
class Robot:
    """A robot CRAM drives (a profile, robots/*.py): cls, CRAM's own robot class
    ("module.Class", read from its URDF: its links and joints named as the lobby's
    model's), or cls(path): a class of the lobby's model `path` (garmi.py's); ctrl: the lobby's actuators, each the target of one CRAM
    connection times a scale {actuator: [connection, scale]}; grippers: those of them
    that open and close a hand; base: a planar base's actuators (x, y, yaw), each moving
    its joint of that name (the plan's base poses become their targets); skip(joint):
    a lobby's joint not taken into CRAM's world (its fingers: CRAM's are what it
    commands)."""
    cls: str | Callable
    ctrl: dict
    grippers: tuple = ()
    base: tuple = ()
    skip: Callable = lambda joint: False


def _spawn_robot(prof, world, path, x, y, yaw):
    """CRAM's robot of `prof` (the lobby's model `path`) in `world`, its base at x, y, yaw; its annotation."""
    import importlib
    from semantic_digital_twin.specifications.robots import RobotSpecification
    if isinstance(prof.cls, str):
        module, name = prof.cls.rsplit(".", 1)
        cls = getattr(importlib.import_module(module), name)
    else:
        cls = prof.cls(path)
    # (the drive's velocity limits are the robot's own now: its mobile base's
    # drive_velocity_limits, GARMI's 0.1 m/s and 0.1 rad/s)
    return RobotSpecification(semantic_annotation_type=cls,
                              odometry_T_robot_start=_tf(x, y, 0, yaw)).spawn(world=world)


ROBOTS = globals().get("ROBOTS") or {}  # the lobby's model path: Robot (robots/*.py add theirs)

HELD_KEEP = 0.25  # m: an object CRAM's hand holds stays in it while the lobby has it this near (else it fell; the
                  # lobby's hangs from where it is gripped, CRAM's sits where it planned the grasp)
PUT_TOL = 0.015   # m: an object no hand holds stays where CRAM has it while the lobby has it this near (CRAM's
                  # fingers just let go of it: the lobby's, some mm off, would put them into it)
_ORDER = {"environment": 0, "object": 1, "robot": 2}


# ---- CRAM's world of the lobby's ----

def _drop_cameras_and_lights(world):
    """The cameras and lights the MJCF parser keeps on `world`'s bodies
    (simulator_additional_properties) taken off: each holds its body, and so the world,
    and copying the world, as CRAM's plans do for each trial, deep-copies them with a
    memo of their own (Entity.copy_for_world), copying the world again, and again, till
    Python's recursion limit (a RecursionError in some 67 modification blocks). CRAM's
    kinematic plans need neither. The world's recorded modifications hold the same bodies,
    so a copy has none either. Returns how many were taken off."""
    from semantic_digital_twin.adapters.multi_sim import MultiSimCamera, MultiSimLight
    dropped = 0
    for body in world.bodies:
        props = body.simulator_additional_properties
        keep = [p for p in props if not isinstance(p, (MultiSimCamera, MultiSimLight))]
        dropped += len(props) - len(keep)
        props[:] = keep
    return dropped


class World:
    """CRAM's world as the lobby has it (take: a snapshot of the lobby's)."""

    def __init__(self):
        self.tmp = tempfile.mkdtemp(prefix="lobby_cram_")
        self.world = None
        self.key = None
        self.things = {}      # name: {model, kind, at, role (environment, object, robot, passive, none)}
        self.robots = {}      # name: (Robot, its semantic annotation)
        self.passive = {}     # name: its root body
        self.base_frame = {}  # name: the lobby's base when taken (x, y, yaw, its base joints)
        self.notes = {}       # name: why it is not in CRAM's world
        self.timing = {}      # part: ms of the last take (sync's parts)

    def cram_name(self, name):
        """CRAM's body name of the lobby's `name`: an object's its asset's ("r4": "coraplex_bowl"), else _cram_name's."""
        return self.things.get(str(name), {}).get("cram") or _cram_name(name)

    def body(self, name):
        return self.world.get_body_by_name(name=self.cram_name(name))

    def annotation(self, name, kind=None):
        """The semantic annotation (of type `kind`, if given: a type or a tuple of them) whose root body is `name`."""
        n = self.cram_name(name)
        for a in self.world.semantic_annotations:
            if getattr(getattr(a, "root", None), "name", None) is not None and a.root.name.name == n \
                    and (kind is None or isinstance(a, kind)):
                return a
        kinds = kind if isinstance(kind, tuple) else (kind,) if kind else ()
        raise KeyError(f"{name}: no semantic annotation" + (f" {' or '.join(k.__name__ for k in kinds)}" if kinds else ""))

    def objects(self):
        return [n for n, t in self.things.items() if t["role"] == "object"]

    def holder(self, body):
        """The lobby's name of the robot CRAM drives whose hand has `body`, or None."""
        roots = {r.root: n for n, (_, r) in self.robots.items()}
        p = body.parent_connection.parent
        while p is not None and p is not self.world.root:
            if p in roots:
                return roots[p]
            c = getattr(p, "parent_connection", None)
            p = c.parent if c is not None else None
        return None

    def held(self, robot=None):
        return [n for n in self.objects() if (h := self.holder(self.body(n))) is not None and (robot is None or h == robot)]

    def hold(self, robot, names):
        """The objects `names` (the lobby's names: in the lobby's robot `robot`'s hand there)
        held by CRAM's too: each its hand has not, attached where it is to its nearest tool
        frame (as CRAM's pick attaches it)."""
        from semantic_digital_twin.robots.robot_parts import EndEffector
        from semantic_digital_twin.world_description.connections import FixedConnection
        w = self.world
        tools = [e.tool_frame for e in w.get_semantic_annotations_by_type(semantic_annotation_type=EndEffector) if self.holder(e.tool_frame) == robot]
        for n in names:
            if n not in self.objects() or not tools or self.holder(self.body(n)) == robot:
                continue
            body = self.body(n)
            at = body.global_pose.to_np()[:3, 3]
            tool = min(tools, key=lambda t: np.linalg.norm(t.global_pose.to_np()[:3, 3] - at))
            T = w.compute_forward_kinematics(root=tool, tip=body)
            with w.modify_world():
                w.remove_connection(connection=body.parent_connection)
                w.add_connection(connection=FixedConnection(parent=tool, child=body, parent_T_connection_expression=T))

    def info(self):
        from semantic_digital_twin.semantic_annotations.semantic_annotations import Drawer
        return {"things": {n: t["role"] for n, t in self.things.items()},
                "annotations": {n: t.get("annotation") for n, t in self.things.items() if t["role"] == "object"},
                "drawers": [d.root.name.name for d in self.world.get_semantic_annotations_by_type(semantic_annotation_type=Drawer)] if self.world else [],
                "held": self.held() if self.world else [], "notes": self.notes}

    # -- built from the lobby's things

    def take(self, snap):
        """The lobby's `snap` ({things: [{name, model, kind, at}], state: {name: {pose,
        joints}}}, play.js's snapshot): the world built anew if what is spawned changed,
        then its state taken."""
        key = sorted((t["name"], t["model"]) for t in snap["things"])
        if self.world is None or key != self.key:
            t0 = time.perf_counter()
            self.build(snap)
            self.timing["build"] = 1000 * (time.perf_counter() - t0)
            self.key = key
        self.set_state(snap.get("state") or {})

    def build(self, snap):
        self.world = MJCFParser.from_xml_string(xml_string='<mujoco model="lobby"/>').create_world()
        self.things, self.robots, self.passive, self.base_frame, self.notes = {}, {}, {}, {}, {}
        state = snap.get("state") or {}
        things = sorted(snap["things"], key=lambda t: _ORDER.get(t["kind"], 3))
        for t in [t for t in things if t["kind"] == "environment"]:
            self.add(t, state.get(t["name"]) or {})
        self.annotate()
        for t in [t for t in things if t["kind"] != "environment"]:
            self.add(t, state.get(t["name"]) or {})
        _drop_cameras_and_lights(self.world)
        _live_serve(self.world)

    def add(self, t, st):
        name, model, kind = t["name"], t["model"], t["kind"]
        t = self.things[name] = dict(t, role="none")
        if not str(model).startswith("mjcf_assets/"):
            self.notes[name] = f"{model}: not of the library CRAM's session has (mjcf_assets/)"
            return
        path = ASSETS + model.removeprefix("mjcf_assets/")
        x, y, z, yaw = [float(v) for v in t["at"]]
        here = os.path.join(self.tmp, name)
        os.makedirs(os.path.join(here, "env"), exist_ok=True)
        try:
            if kind == "environment":
                from semantic_digital_twin.specifications.worlds import WorldSpecification
                src = _prefixed_xml(path, here, f"{name}_")
                ew = WorldSpecification.from_mjcf(file_path=_cram_env(src, os.path.join(here, "env"))).create_world()
                # (a fixed connection, not merge_world_at_pose's 6-DoF one: cramera takes a body on 6 DoF for an object)
                from semantic_digital_twin.world_description.connections import FixedConnection
                with self.world.modify_world():
                    self.world.merge_world(other=ew, root_connection=FixedConnection.create_with_dofs(
                        world=self.world, parent=self.world.root, child=ew.root, parent_T_connection_expression=_tf(x, y, z, yaw)))
                t["role"] = "environment"
            elif kind == "object":
                from semantic_digital_twin.specifications.connections import Connection6DoFSpecification
                from semantic_digital_twin.specifications.kinematic_structure_entities import BodySpecification
                mesh, rgba = _object_mesh(model, os.path.join(here, f"{name}.stl"))
                pose = st.get("pose") or [x, y, z, 1, 0, 0, 0]
                cname = os.path.splitext(os.path.basename(model))[0]  # (its asset's name: what cramera labels it)
                taken = {u.get("cram") for u in self.things.values()}
                cname = next(c for c in [cname] + [f"{cname}_{k}" for k in range(2, 1000)] if c not in taken)
                t["cram"] = cname
                spec = BodySpecification.mesh(name=cname, filename=mesh, color=_cram_color(rgba), parent_T_self=HomogeneousTransformationMatrix(data=_pose_matrix(pose).to_np()))
                cls = _object_kind(model)
                if cls is not None:
                    cls.get_annotation_specification(name=cname, root_specification=spec, parent_connection_specification=Connection6DoFSpecification()
                                                     ).spawn(world=self.world, parent=self.world.root)
                else:
                    spec.connection_specification = Connection6DoFSpecification()
                    spec.spawn(world=self.world, parent=self.world.root)
                t["role"], t["annotation"] = "object", cls and cls.__name__
            elif kind == "robot" and model in ROBOTS and not any(p is ROBOTS[model] for p, _ in self.robots.values()):
                p = st.get("pose")
                bx, by, byaw = (p[0], p[1], _quat_yaw(p[3:7])) if p else (x, y, yaw)
                self.robots[name] = (ROBOTS[model], _spawn_robot(ROBOTS[model], self.world, path, bx, by, byaw))
                t["role"] = "robot"
            elif kind == "robot":  # (one CRAM does not drive: bodies it keeps clear of, a MinimalRobot)
                src, gone = _passive_xml(path, here, prefix=f"{name}_", joints=True)
                pw = MJCFParser.from_file(file_path=src).create_world()
                [root] = list(gone) if gone else [next(b for b in pw.bodies if b is not pw.root).name.name]
                self.world.merge_world_at_pose(other=pw, pose=_tf(x, y, z, yaw))
                self.passive[name] = self.world.get_body_by_name(name=root)
                from semantic_digital_twin.robots.minimal_robot import MinimalRobot
                MinimalRobot.from_branch_in_world(branch_root=self.passive[name])  # (a robot to cramera, not an object; CRAM plans not for it)
                t["role"] = "passive"
        except Exception as e:
            self.notes[name] = f"{type(e).__name__}: {e}"[:300]

    def annotate(self):
        """What CRAM's WorldReasoner finds, and each door and drawer _cram_env saw (MOVERS: by its
        joint, its handle a body of its own) a Door or a Drawer with its Handle: the reasoner's, given
        what it lacks, or made (the reasoner's rules differ between CRAM's versions)."""
        from semantic_digital_twin.reasoning.world_reasoner import WorldReasoner
        import semantic_digital_twin.semantic_annotations.semantic_annotations as S
        w = self.world
        with w.modify_world():
            w.add_semantic_annotations(semantic_annotations=WorldReasoner(world=w).infer_semantic_annotations())
        roots = lambda cls: {a.root.name.name: a for a in w.get_semantic_annotations_by_type(semantic_annotation_type=cls)}
        handles, parts, new = roots(S.Handle), {**roots(S.Drawer), **roots(S.Door)}, []
        for name, (kind, hn) in MOVERS.items():
            if not (w.is_kinematic_structure_entity_in_world_by_name(name=name) and w.is_kinematic_structure_entity_in_world_by_name(name=hn)):
                continue
            h = handles.get(hn)
            if h is None:
                h = handles[hn] = S.Handle(root=w.get_body_by_name(name=hn))
                new.append(h)
            a = parts.get(name)
            if a is None:
                a = getattr(S, kind)(root=w.get_body_by_name(name=name))
                new.append(a)
            if getattr(a, "handle", None) is None:
                a.handle = h
        if new:
            with w.modify_world():
                w.add_semantic_annotations(semantic_annotations=new)

    # -- the lobby's state

    def set_state(self, state):
        """The lobby's `state` in CRAM's world: the joints, the robots' bases, the
        objects (one a hand holds stays in it while the lobby has it HELD_KEEP near; one
        CRAM put down stays where it is while the lobby has it PUT_TOL near)."""
        from semantic_digital_twin.world_description.connections import Connection6DoF
        w, tm, clock = self.world, self.__dict__.setdefault("timing", {}), time.perf_counter

        def lap(part, t0):  # (part's ms, added: a time measured in pieces; the clock now)
            now = clock()
            tm[part] = tm.get(part, 0.0) + 1000 * (now - t0)
            return now
        for n, t in self.things.items():
            t0 = clock()
            st = state.get(n)
            if not st:
                continue
            role, joints = t["role"], st.get("joints") or {}
            if role in ("environment", "passive"):
                for j, q in joints.items():
                    cn = f"{n}_{j}"
                    try:
                        w.state[w.get_connection_by_name(name=cn).raw_dof.id].position = -float(q) if cn in TURNED else float(q)
                    except Exception:
                        pass  # (not CRAM's: a free joint, a planar base's, taken out)
                t0 = lap("joints", t0)
                for bn, pose in (st.get("free") or {}).items():  # (its free bodies, an environment's ball: where the lobby has them)
                    try:
                        c = w.get_body_by_name(name=f"{n}_{bn}").parent_connection
                    except Exception:
                        continue
                    if isinstance(c, Connection6DoF):
                        with w.modify_world():
                            c.origin = HomogeneousTransformationMatrix(
                                data=np.linalg.inv(c.parent.global_pose.to_np()) @ _pose_matrix(pose).to_np(), reference_frame=c.parent)
                t0 = lap("free", t0)
                if role == "passive" and st.get("pose"):
                    root = self.passive[n]
                    if not isinstance(root.parent_connection, Connection6DoF):  # (a fixed base, Daisy's: no joint, a FixedConnection)
                        with w.modify_world():
                            w.remove_connection(connection=root.parent_connection)
                            w.add_connection(connection=Connection6DoF.create_with_dofs(world=w, parent=w.root, child=root))
                    root.parent_connection.origin = HomogeneousTransformationMatrix(
                        data=_pose_matrix(st["pose"]).to_np(), reference_frame=w.root)
                    t0 = lap("bases", t0)
            elif role == "robot":
                prof, robot = self.robots[n]
                if st.get("pose"):
                    p = st["pose"]
                    robot.root.parent_connection.origin = _tf(p[0], p[1], 0, _quat_yaw(p[3:7]))
                    self.base_frame[n] = (p[0], p[1], _quat_yaw(p[3:7]), [float(joints.get(a, 0.0)) for a in prof.base])
                for j, q in joints.items():
                    if j in prof.base or prof.skip(j):
                        continue
                    try:
                        w.state[w.get_connection_by_name(name=j).raw_dof.id].position = float(q)
                    except Exception:
                        pass
                t0 = lap("joints", t0)
        t0 = clock()
        w.notify_state_change()
        t0 = lap("notify", t0)
        for n in self.objects():
            st = state.get(n)
            if not st or not st.get("pose"):
                continue
            body = self.body(n)
            M = _pose_matrix(st["pose"]).to_np()
            near = np.linalg.norm(M[:3, 3] - body.global_pose.to_np()[:3, 3])
            if near < (HELD_KEEP if self.holder(body) is not None else PUT_TOL):
                continue
            c = body.parent_connection
            if not isinstance(c, Connection6DoF):  # (CRAM's pick and place fix it: to a hand, to the world)
                with w.modify_world():
                    w.remove_connection(connection=c)
                    w.add_connection(connection=Connection6DoF.create_with_dofs(world=w, parent=w.root, child=body))
            elif c.parent is not w.root:
                w.move_branch(branch_root=body, new_parent=w.root)
            with w.modify_world():
                body.parent_connection.origin = HomogeneousTransformationMatrix(data=M, reference_frame=w.root)
        t0 = lap("objects", t0)
        w.notify_state_change()
        lap("notify", t0)


WORLD = globals().get("WORLD") or World()  # (this file run again: the world kept, with this run's methods)
WORLD.__class__ = World


# ---- plans ----

DT = 0.05  # s: the kinematic executor's control step, if it does not say


@dataclass
class Plan:
    """What a plan's `make` is given: CRAM's `world`, the `robot` it plans for (its
    semantic annotation), the statechart `context`, and the lobby's things by name."""
    world: object
    robot: object
    context: object
    lobby: World = field(repr=False)

    def body(self, name):
        return self.lobby.body(name)

    def annotation(self, name, kind=None):
        return self.lobby.annotation(name, kind)


def _run(robot_name, make, collision_avoidance=True, drive_base=True):
    """`make(context)`'s nodes run in CRAM's kinematic simulation of WORLD for the robot
    `robot_name`: its actuators' targets (its Robot's ctrl) and its base's pose after every
    control step. drive_base: the base driven to where an action stands (giskard's
    holonomic goal, collision avoidance on), not put there at once (the kinematic
    executor's default: a path that jumps)."""
    w = WORLD.world
    prof, robot = WORLD.robots[robot_name]
    kw = {"extensions": _live_extensions(w)}  # (the plan published to the cramera viewer too)
    if drive_base:
        from coraplex.robot_plans.plan_transformations import WriteTheOdometryInsteadOfDriving
        kw["plan_adaptations"] = [a for a in KinematicallySimulatedPlanExecutor.__dataclass_fields__["plan_adaptations"].default_factory()
                                  if not isinstance(a, WriteTheOdometryInsteadOfDriving)]
    context = StatechartContext.with_extensions(world=w, extensions=[RobotAccess(robot=robot), StatementGrounding()])
    ex = KinematicallySimulatedPlanExecutor(context=context, collision_avoidance=collision_avoidance, **kw)
    nodes = make(ex.context)
    nodes = list(nodes) if isinstance(nodes, (list, tuple)) else [nodes]
    acts = list(prof.ctrl)
    dofs = [w.get_connection_by_name(name=prof.ctrl[a][0]).raw_dof.id for a in acts]
    scale = [prof.ctrl[a][1] for a in acts]
    ctrl, base = [], []

    def sample():
        ctrl.append([round(float(w.state[d].position) * k, 5) for d, k in zip(dofs, scale)])
        base.append(_xy_yaw(robot.root.global_pose.to_np()))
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
        sc.add_node(node=Sequence(nodes=nodes))
        ex.compile(statechart=sc)
        ex.execute()
    except Exception as e:  # (what it did till then is given back too: it can be played back)
        failed = _failed(e)
    finally:
        dt = float(ex.time) / max(1, len(ctrl) - 1) if getattr(ex, "time", None) else DT
        ex.close()
    sample()
    out = Reply(ok=failed is None, robot=robot_name, actuators=acts, joints=[prof.ctrl[a] for a in acts], dt=round(dt, 4),
                ctrl=ctrl, base=base, grippers=list(prof.grippers), base_actuators=list(prof.base))
    if failed is not None:
        out.update(error=failed["error"], where=failed["where"])
    if prof.base:  # (the base's planar joints' targets: CRAM's base pose of each step in their frame)
        x0, y0, yaw_now, q = WORLD.base_frame.get(robot_name, (0.0, 0.0, 0.0, [0.0, 0.0, 0.0]))
        yaw0 = yaw_now - q[2]
        c, s = math.cos(yaw0), math.sin(yaw0)
        p0 = (x0 - (c * q[0] - s * q[1]), y0 - (s * q[0] + c * q[1]))
        qyaw, extra = q[2], []
        for bx, by, byaw in base:
            dx, dy = bx - p0[0], by - p0[1]
            d = byaw - yaw0 - qyaw
            qyaw += math.atan2(math.sin(d), math.cos(d))  # (unwrapped: no turn the long way round)
            extra.append([round(c * dx + s * dy, 5), round(-s * dx + c * dy, 5), round(qyaw, 5)])
        out["ctrl"] = [row + e for row, e in zip(ctrl, extra)]
        out["actuators"] = acts + list(prof.base)
        out["joints"] = out["joints"] + [[a, 1.0] for a in prof.base]
    return out


def plan(snapshot, robot, make, args=(), kwargs=None, collision_avoidance=True, drive_base=True, held=()):
    """CRAM's world brought to the lobby's `snapshot` (JSON, play.js's), then the plan
    `make(p, *args, **kwargs)` gives (`make`: a function's name in this kernel; p: a Plan)
    for the lobby's `robot` (one CRAM drives) run in its kinematic simulation. Returns
    Reply {ok, robot, actuators, joints, dt, ctrl (the actuators' targets every dt s),
    base ([x, y, yaw] every dt), grippers, base_actuators, held (what the robot holds
    after), secs}; a plan failing part way: ok False, error, and what it did till then;
    else {ok False, error}. held: objects the lobby's robot holds (World.hold: CRAM's
    holds them too, whatever CRAM made of them)."""
    t0 = time.time()
    try:
        WORLD.take(json.loads(snapshot) if isinstance(snapshot, str) else snapshot)
        if robot not in WORLD.robots:
            raise KeyError(f"{robot}: not a robot CRAM drives here ({sorted(WORLD.robots) or 'none'}; notes: {WORLD.notes})")
        WORLD.hold(robot, held or ())
        fn = globals()[make] if isinstance(make, str) else make
        out = _run(robot, lambda context: fn(Plan(WORLD.world, WORLD.robots[robot][1], context, WORLD), *args, **(kwargs or {})),
                   collision_avoidance, drive_base)
        out.update(held=WORLD.held(robot), secs=round(time.time() - t0, 2))
        return out
    except Exception as e:
        return _failed(e)


def sync(snapshot):
    """CRAM's world brought to the lobby's `snapshot` (as plan's), nothing planned: the
    cramera viewer following the lobby (lobby.CramSync). Returns Reply {ok, ms, notes:
    {name: why it is not in CRAM's world}, parts: {part: ms} (parse, build (when the
    world was built anew), joints, free (an environment's free bodies), bases (passive
    robots'), objects, notify (notify_state_change: what follows a change, the cramera
    viewer's publishing among it))}."""
    t0 = time.perf_counter()
    try:
        snap = json.loads(snapshot) if isinstance(snapshot, str) else snapshot
        WORLD.timing = {"parse": 1000 * (time.perf_counter() - t0)}
        WORLD.take(snap)
        return Reply(ok=True, ms=round(1000 * (time.perf_counter() - t0), 1), notes=WORLD.notes,
                     parts={k: round(v, 1) for k, v in WORLD.timing.items()})
    except Exception as e:
        return _failed(e)


def info():
    """What CRAM's world has of the lobby: {things: {name: role}, annotations, drawers, held, notes}."""
    return Reply(ok=True, **WORLD.info())


def body(name):
    """CRAM's body of the lobby's `name` ("r4", "r1/top_drawer")."""
    return WORLD.body(name)
