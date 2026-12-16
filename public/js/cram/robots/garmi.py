"""GARMI (the lobby's garmi_planar.xml) as CRAM drives it: CRAM's Garmi class read from
the lobby's MJCF (_lobby_garmi_xml: in the shape of Garmi's URDF), so CRAM plans with
the lobby's links and TCP. Run in the CRAM kernel after lobby_cram.py (its names)."""

from collections import defaultdict
from dataclasses import dataclass

from semantic_digital_twin.datastructures.prefixed_name import PrefixedName

GARMI_MODEL = "mjcf_assets/robots/aicor/garmi_planar/garmi_planar.xml"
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


_LOBBY_MODULE = "lobby_cram_robots"  # (the module the lobby's robot classes are found in)
_LOBBY_GARMI = globals().get("_LOBBY_GARMI") or {}  # LobbyGarmi's class, the model it is read from, CRAM's copy of it (xml)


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
            world = MJCFParser.from_file(file_path=_LOBBY_GARMI["xml"]).create_world()
            with world.modify_world():
                world.root.name = PrefixedName(name="base_link")
            return cls.from_world(world=world)

        def _setup_collision_rules(self):
            cm = self._world.collision_manager
            cm.add_default_rule(rule=AvoidExternalCollisions(buffer_zone_distance=0.05, violated_distance=0.0, robot=self))
            # (the base's shell keeps a wider berth, as Garmi's: its covers, here the chassis)
            cm.add_default_rule(rule=AvoidExternalCollisions(buffer_zone_distance=0.2, violated_distance=0.05, robot=self,
                                                        body_subset={self._world.get_body_in_branch_by_name(branch_root=self.root, name="chassis_link")}))
            # (its links clear of each other: an arm not through its body, nor through the other arm)
            allowed = set()
            for a, b in _self_collision_allowed(_LOBBY_GARMI["xml"], GARMI_SELF_BUFFER):
                try:
                    ba, bb = (self._world.get_body_in_branch_by_name(branch_root=self.root, name=n) for n in (a, b))
                except Exception:
                    continue  # (a body CRAM's world has not: none of GARMI's)
                if ba.has_collision() and bb.has_collision():
                    allowed.add(CollisionCheck.create_for_bodies_with_collision(body_a=ba, body_b=bb))
            cm.add_ignore_collision_rule(rule=SelfCollisionMatrixRule(allowed_collision_pairs=allowed))
            cm.add_default_rule(rule=AvoidSelfCollisions(buffer_zone_distance=GARMI_SELF_BUFFER, violated_distance=0.0, robot=self))
    # (CRAM names a semantic annotation's type by its module and finds it by importing
    # that, merging worlds: this kernel's namespace is no module. Shown as Garmi, so in a
    # module of its own: in Garmi's, the name would find Garmi's own class.)
    import sys, types
    mod = sys.modules.setdefault(_LOBBY_MODULE, types.ModuleType(_LOBBY_MODULE))
    LobbyGarmi.__module__, LobbyGarmi.__name__, LobbyGarmi.__qualname__ = _LOBBY_MODULE, "Garmi", "Garmi"
    mod.Garmi = LobbyGarmi
    _LOBBY_GARMI["cls"] = LobbyGarmi
    return LobbyGarmi


def _garmi_class(path):
    _LOBBY_GARMI["path"] = path
    return _lobby_garmi_class()


ROBOTS[GARMI_MODEL] = Robot(
    cls=_garmi_class,
    ctrl={**{f"{s}_fr3_joint{i}": [f"{s}_fr3_joint{i}", 1.0] for s in ("left", "right") for i in range(1, 8)},
          "left_gripper": ["left_fr3_finger_joint1", 255 / 0.04], "right_gripper": ["right_fr3_finger_joint1", 255 / 0.04],
          "head_pan": ["o1_motor_1", 1.0], "head_tilt": ["o1_motor_2", 1.0], "lift": ["lift_0_lower_joint", 1.0]},
    grippers=("left_gripper", "right_gripper"),
    base=("base_x", "base_y", "base_yaw"),
    skip=lambda j: "finger" in j,
)
