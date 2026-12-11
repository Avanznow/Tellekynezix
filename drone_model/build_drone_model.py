"""
Builds the 3D Tello-style quadcopter used by the Manual Drone Control tab.

    python drone_model/build_drone_model.py

Steps:
  1. Generate drone_model/Drone.obj + Drone.mtl procedurally (units: cm, Y up,
     the camera faces -Z).  Every part is its own OBJ object so balsam keeps
     them as separate Models; the four propellers are generated at the origin
     so they can be spun around their own axis and positioned in QML.
  2. Run PySide6's balsam converter to produce Drone.mesh/meshes/*.mesh,
     exactly like the NAO model in Nao.mesh/.
  3. Write Drone.mesh/Drone.qml with PBR materials and a propAngle property.

Re-run after changing any dimension below.  Nothing else in the project needs
to change; the QML component API (propAngle, ledOn) stays the same.
"""
from __future__ import annotations

import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OBJ_PATH = HERE / "Drone.obj"
MTL_PATH = HERE / "Drone.mtl"
MESH_DIR = ROOT / "Drone.mesh"

# ---------------------------------------------------------------- dimensions
BODY = (6.4, 2.4, 5.6)          # x, y, z of the main shell
BODY_Y = 0.55                   # centre height of the shell
MOTOR_OFFSET = 4.3              # motors at (+-MOTOR_OFFSET, y, +-MOTOR_OFFSET)
MOTOR_Y = 0.9
MOTOR_R, MOTOR_H = 0.78, 1.5
PROP_Y = MOTOR_Y + MOTOR_H / 2 + 0.42
PROP_RADIUS = 3.45
GUARD_R = 3.95                  # ring radius of a prop guard
GUARD_TUBE = 0.13
GUARD_Y = MOTOR_Y + 0.35
MOTOR_POSITIONS = {
    "FL": (-MOTOR_OFFSET, -MOTOR_OFFSET),
    "FR": (MOTOR_OFFSET, -MOTOR_OFFSET),
    "BL": (-MOTOR_OFFSET, MOTOR_OFFSET),
    "BR": (MOTOR_OFFSET, MOTOR_OFFSET),
}

# ---------------------------------------------------------------- materials
# name -> (r, g, b)  (metalness/roughness/emissive live in Drone.qml)
MATERIALS = {
    "whiteShell": (0.93, 0.93, 0.95),
    "darkPlastic": (0.10, 0.10, 0.11),
    "guardGrey": (0.58, 0.60, 0.63),
    "propBlack": (0.05, 0.05, 0.06),
    "aluminum": (0.80, 0.81, 0.83),
    "lensGlass": (0.04, 0.07, 0.12),
    "ledBlue": (0.20, 0.55, 1.00),
    "rubber": (0.06, 0.06, 0.06),
}


# ---------------------------------------------------------------- mesh core
class Mesh:
    """One OBJ object: positions, normals and faces (quads or triangles)."""

    def __init__(self, name: str, material: str):
        self.name = name
        self.material = material
        self.v: list[tuple[float, float, float]] = []
        self.vn: list[tuple[float, float, float]] = []
        self.f: list[list[int]] = []  # 0-based vertex indices; normal index == vertex index

    def add(self, p, n) -> int:
        self.v.append(tuple(p))
        self.vn.append(_norm(n))
        return len(self.v) - 1

    def face(self, *idx: int):
        self.f.append(list(idx))

    def grid(self, rows: list[list[int]], close_ring=False, flip=False):
        """Connect consecutive rows of vertex indices with quads."""
        for a, b in zip(rows, rows[1:]):
            n = len(a)
            m = n if close_ring else n - 1
            for i in range(m):
                j = (i + 1) % n
                q = (a[i], a[j], b[j], b[i])
                self.face(*(q[::-1] if flip else q))

    def fan(self, centre: int, ring: list[int], flip=False):
        n = len(ring)
        for i in range(n):
            j = (i + 1) % n
            t = (centre, ring[i], ring[j])
            self.face(*(t[::-1] if flip else t))


def _norm(n):
    x, y, z = n
    l = math.sqrt(x * x + y * y + z * z) or 1.0
    return (x / l, y / l, z / l)


def _rot_y(p, deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    x, y, z = p
    return (c * x + s * z, y, -s * x + c * z)


def _add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def transform(mesh: Mesh, offset=(0, 0, 0), rot_y=0.0):
    """Rotate about Y then translate every vertex (normals rotated too)."""
    mesh.v = [_add(_rot_y(p, rot_y), offset) for p in mesh.v]
    mesh.vn = [_rot_y(n, rot_y) for n in mesh.vn]


def merge(target: Mesh, src: Mesh):
    base = len(target.v)
    target.v.extend(src.v)
    target.vn.extend(src.vn)
    target.f.extend([i + base for i in f] for f in src.f)


# ---------------------------------------------------------------- primitives
def cylinder(mesh: Mesh, centre, radius, height, segs=32, r_top=None, axis="y", caps=True):
    """Cylinder/frustum along `axis` ('y' or 'z'), centred on `centre`."""
    r_top = radius if r_top is None else r_top
    cx, cy, cz = centre
    h2 = height / 2

    def place(x, y, z):
        # local frame: y along axis
        if axis == "y":
            return (cx + x, cy + y, cz + z)
        if axis == "z":
            return (cx + x, cy + z, cz + y)
        return (cx + y, cy + x, cz + z)  # axis == "x"

    def nplace(x, y, z):
        if axis == "y":
            return (x, y, z)
        if axis == "z":
            return (x, z, y)
        return (y, x, z)

    slope = (radius - r_top) / height if height else 0
    rings = []
    for y, r in ((-h2, radius), (h2, r_top)):
        ring = []
        for i in range(segs):
            a = 2 * math.pi * i / segs
            cs, sn = math.cos(a), math.sin(a)
            ring.append(mesh.add(place(r * cs, y, r * sn), nplace(cs, slope, sn)))
        rings.append(ring)
    mesh.grid(rings, close_ring=True, flip=True)
    if caps:
        for y, r, nrm, flip in ((-h2, radius, -1, False), (h2, r_top, 1, True)):
            c = mesh.add(place(0, y, 0), nplace(0, nrm, 0))
            ring = [mesh.add(place(r * math.cos(2 * math.pi * i / segs), y, r * math.sin(2 * math.pi * i / segs)),
                             nplace(0, nrm, 0)) for i in range(segs)]
            mesh.fan(c, ring, flip=flip)


def torus(mesh: Mesh, centre, R, r, segs_major=48, segs_minor=12):
    cx, cy, cz = centre
    rings = []
    for i in range(segs_major):
        a = 2 * math.pi * i / segs_major
        ca, sa = math.cos(a), math.sin(a)
        ring = []
        for j in range(segs_minor):
            b = 2 * math.pi * j / segs_minor
            cb, sb = math.cos(b), math.sin(b)
            p = (cx + (R + r * cb) * ca, cy + r * sb, cz + (R + r * cb) * sa)
            n = (cb * ca, sb, cb * sa)
            ring.append(mesh.add(p, n))
        rings.append(ring)
    rings.append(rings[0])
    mesh.grid(rings, close_ring=True, flip=True)


def sphere(mesh: Mesh, centre, radius, segs_u=24, segs_v=12, scale=(1, 1, 1), y_min=None):
    """UV sphere / ellipsoid; y_min clips the bottom (open) for domes."""
    cx, cy, cz = centre
    sx, sy, sz = scale
    rows = []
    top = mesh.add((cx, cy + radius * sy, cz), (0, 1, 0))
    for j in range(1, segs_v):
        phi = math.pi * j / segs_v
        y = math.cos(phi)
        if y_min is not None and y * radius * sy < y_min:
            break
        rr = math.sin(phi)
        row = []
        for i in range(segs_u):
            th = 2 * math.pi * i / segs_u
            x, z = rr * math.cos(th), rr * math.sin(th)
            p = (cx + radius * sx * x, cy + radius * sy * y, cz + radius * sz * z)
            n = (x / sx, y / sy, z / sz)
            row.append(mesh.add(p, n))
        rows.append(row)
    mesh.fan(top, rows[0], flip=True)
    mesh.grid(rows, close_ring=True, flip=True)
    if y_min is None:
        bottom = mesh.add((cx, cy - radius * sy, cz), (0, -1, 0))
        mesh.fan(bottom, rows[-1], flip=False)


def superellipsoid(mesh: Mesh, centre, size, e1=0.28, e2=0.28, segs_u=56, segs_v=28, y_scale_top=1.0):
    """Rounded box with analytic normals (polar axis = Y)."""
    cx, cy, cz = centre
    a, b, c = size[0] / 2, size[1] / 2, size[2] / 2

    def pw(w, m):
        return math.copysign(abs(w) ** m, w) if w != 0 else 0.0

    rows = []
    for j in range(segs_v + 1):
        v = -math.pi / 2 + math.pi * j / segs_v
        cv, sv = math.cos(v), math.sin(v)
        row = []
        for i in range(segs_u):
            u = -math.pi + 2 * math.pi * i / segs_u
            cu, su = math.cos(u), math.sin(u)
            x = a * pw(cv, e1) * pw(cu, e2)
            z = c * pw(cv, e1) * pw(su, e2)
            y = b * pw(sv, e1)
            if y > 0:
                y *= y_scale_top
            nx = pw(cv, 2 - e1) * pw(cu, 2 - e2) / a
            nz = pw(cv, 2 - e1) * pw(su, 2 - e2) / c
            ny = pw(sv, 2 - e1) / (b * (y_scale_top if y > 0 else 1.0))
            row.append(mesh.add((cx + x, cy + y, cz + z), (nx, ny, nz)))
        rows.append(row)
    mesh.grid(rows, close_ring=True, flip=False)


def loft(mesh: Mesh, sections: list[list[tuple]], closed_ends=True):
    """Connect closed polygon sections (same point count) into a tube with
    smooth normals, plus flat end caps."""
    rows = [[mesh.add(p, (0, 1, 0)) for p in sec] for sec in sections]
    start_face = len(mesh.f)
    mesh.grid(rows, close_ring=True, flip=False)
    # smooth normals by averaging adjacent face normals
    acc = {}
    for f in mesh.f[start_face:]:
        p0, p1, p2 = (mesh.v[f[0]], mesh.v[f[1]], mesh.v[f[2]])
        u = (p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2])
        w = (p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2])
        n = (u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0])
        for i in f:
            acc[i] = _add(acc.get(i, (0, 0, 0)), n)
    for i, n in acc.items():
        mesh.vn[i] = _norm(n)
    if closed_ends:
        for sec, flip in ((sections[0], False), (sections[-1], True)):
            c = tuple(sum(p[k] for p in sec) / len(sec) for k in range(3))
            n = _polygon_normal(sec)
            if flip:
                n = (-n[0], -n[1], -n[2])
            ci = mesh.add(c, n)
            ring = [mesh.add(p, n) for p in sec]
            mesh.fan(ci, ring, flip=not flip)


def _polygon_normal(pts):
    nx = ny = nz = 0.0
    for i in range(len(pts)):
        p, q = pts[i], pts[(i + 1) % len(pts)]
        nx += (p[1] - q[1]) * (p[2] + q[2])
        ny += (p[2] - q[2]) * (p[0] + q[0])
        nz += (p[0] - q[0]) * (p[1] + q[1])
    return _norm((nx, ny, nz))


def rounded_rect_section(w, h, radius, segs=4):
    """Closed polygon of a rounded rectangle in the (x, y) plane, z = 0."""
    pts = []
    r = min(radius, w / 2, h / 2)
    corners = ((w / 2 - r, h / 2 - r, 0), (-w / 2 + r, h / 2 - r, 90),
               (-w / 2 + r, -h / 2 + r, 180), (w / 2 - r, -h / 2 + r, 270))
    for cx, cy, start in corners:
        for k in range(segs + 1):
            a = math.radians(start + 90 * k / segs)
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return pts


# ---------------------------------------------------------------- parts
def build_body() -> Mesh:
    m = Mesh("body", "whiteShell")
    superellipsoid(m, (0, BODY_Y, 0), BODY, e1=0.30, e2=0.32, y_scale_top=1.15)
    # arms: tapered rounded tubes from body centre to each motor
    for key, (mx, mz) in MOTOR_POSITIONS.items():
        arm = Mesh("arm", "whiteShell")
        length = math.hypot(mx, mz)
        angle = math.degrees(math.atan2(mx, mz))  # rotate +Z to the motor direction
        sections = []
        for t, (w, h) in ((0.42, (1.9, 1.35)), (0.70, (1.65, 1.15)), (1.0, (1.5, 1.05))):
            sec = rounded_rect_section(w, h, 0.35)
            z = t * length
            sections.append([(x, MOTOR_Y - 0.1 + y, z) for x, y in sec])
        loft(arm, sections)
        transform(arm, rot_y=angle)
        merge(m, arm)
    return m


def build_bottom_plate() -> Mesh:
    m = Mesh("bottomPlate", "darkPlastic")
    superellipsoid(m, (0, BODY_Y - 0.95, 0), (BODY[0] - 0.5, 1.1, BODY[2] - 0.5), e1=0.30, e2=0.32)
    # battery hatch at the back
    hatch = Mesh("hatch", "darkPlastic")
    superellipsoid(hatch, (0, BODY_Y - 0.15, BODY[2] / 2 - 0.15), (3.2, 1.5, 0.6), e1=0.35, e2=0.35, segs_u=32, segs_v=14)
    merge(m, hatch)
    return m


def build_motors() -> Mesh:
    m = Mesh("motors", "darkPlastic")
    for mx, mz in MOTOR_POSITIONS.values():
        cylinder(m, (mx, MOTOR_Y, mz), MOTOR_R, MOTOR_H, segs=36)
        # motor bell shoulder
        cylinder(m, (mx, MOTOR_Y + MOTOR_H / 2 + 0.08, mz), MOTOR_R - 0.14, 0.16, segs=36)
    return m


def build_motor_caps() -> Mesh:
    m = Mesh("motorCaps", "aluminum")
    for mx, mz in MOTOR_POSITIONS.values():
        cylinder(m, (mx, MOTOR_Y + MOTOR_H / 2 + 0.26, mz), 0.5, 0.24, segs=32)
        cylinder(m, (mx, MOTOR_Y + MOTOR_H / 2 + 0.26 + 0.22, mz), 0.13, 0.4, segs=16)  # shaft
    return m


def build_guards() -> Mesh:
    m = Mesh("guards", "guardGrey")
    for mx, mz in MOTOR_POSITIONS.values():
        torus(m, (mx, GUARD_Y, mz), GUARD_R, GUARD_TUBE, segs_major=64, segs_minor=12)
        # three struts from the motor housing to the ring
        base_angle = math.degrees(math.atan2(mx, mz))  # pointing away from the body
        for off in (-55, 0, 55):
            strut = Mesh("strut", "guardGrey")
            cylinder(strut, (0, GUARD_Y, (MOTOR_R + GUARD_R) / 2 + 0.05), 0.11, GUARD_R - MOTOR_R + 0.1, segs=10, axis="z", caps=False)
            transform(strut, offset=(mx, 0, mz), rot_y=base_angle + off)
            merge(m, strut)
    return m


def build_feet() -> Mesh:
    m = Mesh("feet", "rubber")
    for mx, mz in MOTOR_POSITIONS.values():
        cylinder(m, (mx * 0.82, MOTOR_Y - MOTOR_H / 2 - 0.3, mz * 0.82), 0.3, 0.6, segs=16, r_top=0.36)
    return m


def build_camera() -> tuple[Mesh, Mesh]:
    front_z = -BODY[2] / 2
    barrel = Mesh("cameraBarrel", "darkPlastic")
    cylinder(barrel, (0.9, BODY_Y + 0.15, front_z + 0.05), 0.5, 0.5, segs=32, axis="z")
    cylinder(barrel, (0.9, BODY_Y + 0.15, front_z - 0.22), 0.34, 0.06, segs=32, axis="z")
    # vision positioning sensor + rangefinder underneath
    cylinder(barrel, (0.0, BODY_Y - 1.5, -0.6), 0.42, 0.14, segs=24)
    cylinder(barrel, (0.0, BODY_Y - 1.5, 0.9), 0.28, 0.14, segs=24)
    lens = Mesh("lens", "lensGlass")
    sphere(lens, (0.9, BODY_Y + 0.15, front_z - 0.12), 0.3, segs_u=24, segs_v=12, scale=(1, 1, 0.6))
    return barrel, lens


def build_led() -> Mesh:
    m = Mesh("led", "ledBlue")
    sphere(m, (-1.3, BODY_Y + 0.15, -BODY[2] / 2 + 0.05), 0.22, segs_u=16, segs_v=8, scale=(1, 1, 0.5))
    return m


def build_prop(name: str, clockwise: bool) -> Mesh:
    """Two-blade propeller at the origin, spinning around +Y."""
    m = Mesh(name, "propBlack")
    cylinder(m, (0, 0, 0), 0.36, 0.42, segs=24)                       # hub
    cylinder(m, (0, 0.27, 0), 0.22, 0.12, segs=24)                      # hub cap
    sign = -1 if clockwise else 1
    for blade_rot in (0, 180):
        blade = Mesh("blade", "propBlack")
        sections = []
        stations = [0.30, 0.6, 1.0, 1.5, 2.1, 2.7, 3.15, PROP_RADIUS]
        for r in stations:
            t = (r - 0.3) / (PROP_RADIUS - 0.3)
            chord = 0.42 + 0.55 * math.sin(math.pi * min(1.0, t * 1.15)) * (1 - 0.35 * t)
            chord = max(chord, 0.18)
            thick = 0.14 * (1 - 0.6 * t) + 0.02
            twist = math.radians(sign * (26 - 20 * t))                   # pitch angle at this station
            sec = []
            for x, y in rounded_rect_section(chord, thick, thick / 2, segs=3):
                # rotate the section about the radial axis (x axis of the blade)
                yy = y * math.cos(twist) - x * math.sin(twist)
                zz = y * math.sin(twist) + x * math.cos(twist)
                sec.append((r, yy, zz))
            sections.append(sec)
        loft(blade, sections)
        transform(blade, rot_y=blade_rot)
        merge(m, blade)
    return m


# ---------------------------------------------------------------- writers
def write_obj(meshes: list[Mesh]):
    with open(MTL_PATH, "w", encoding="utf-8") as f:
        f.write("# Procedural Tello-style quadcopter materials\n")
        for name, (r, g, b) in MATERIALS.items():
            f.write(f"newmtl {name}\nKd {r:.3f} {g:.3f} {b:.3f}\nKa 0 0 0\nKs 0.2 0.2 0.2\nNs 40\n\n")
    v_off = 0
    with open(OBJ_PATH, "w", encoding="utf-8") as f:
        f.write("# Procedural Tello-style quadcopter (cm, Y up, camera faces -Z)\n")
        f.write("# Generated by drone_model/build_drone_model.py - do not edit by hand\n")
        f.write(f"mtllib {MTL_PATH.name}\n")
        for m in meshes:
            f.write(f"\no {m.name}\nusemtl {m.material}\n")
            for p in m.v:
                f.write(f"v {p[0]:.5f} {p[1]:.5f} {p[2]:.5f}\n")
            for n in m.vn:
                f.write(f"vn {n[0]:.5f} {n[1]:.5f} {n[2]:.5f}\n")
            for face in m.f:
                f.write("f " + " ".join(f"{i + 1 + v_off}//{i + 1 + v_off}" for i in face) + "\n")
            v_off += len(m.v)


QML_TEMPLATE = """import QtQuick
import QtQuick3D

// Procedural Tello-style quadcopter.  Generated by drone_model/build_drone_model.py
// from Drone.obj (balsam converts the OBJ into meshes/*.mesh, this file is written
// by the script afterwards).  Units are centimetres; the camera faces -Z.
Node {
    id: drone

    // Propeller rotation in degrees.  Animate it from the scene to spin the props.
    property real propAngle: 0
    // Front status LED.  Blue when the drone is linked, red while it is idle.
    property color ledColor: "#1f8cff"
    property bool ledOn: true

    // ---- materials ----------------------------------------------------
    PrincipledMaterial {
        id: whiteShell
        baseColor: "#f1f2f6"
        metalness: 0.0
        roughness: 0.32
        specularAmount: 0.6
        clearcoatAmount: 0.35
        clearcoatRoughnessAmount: 0.15
    }
    PrincipledMaterial {
        id: darkPlastic
        baseColor: "#1b1c20"
        metalness: 0.05
        roughness: 0.62
    }
    PrincipledMaterial {
        id: guardGrey
        baseColor: "#9a9ea6"
        metalness: 0.0
        roughness: 0.55
    }
    PrincipledMaterial {
        id: propBlack
        baseColor: "#111216"
        metalness: 0.1
        roughness: 0.38
        specularAmount: 0.8
    }
    PrincipledMaterial {
        id: aluminum
        baseColor: "#d8dadf"
        metalness: 0.95
        roughness: 0.28
    }
    PrincipledMaterial {
        id: lensGlass
        baseColor: "#0a1424"
        metalness: 0.2
        roughness: 0.05
        specularAmount: 1.0
        clearcoatAmount: 1.0
        clearcoatRoughnessAmount: 0.02
    }
    PrincipledMaterial {
        id: ledMaterial
        baseColor: drone.ledOn ? drone.ledColor : "#303030"
        emissiveFactor: drone.ledOn ? Qt.vector3d(drone.ledColor.r * 2.2, drone.ledColor.g * 2.2, drone.ledColor.b * 2.2)
                                    : Qt.vector3d(0, 0, 0)
        roughness: 0.3
    }
    PrincipledMaterial {
        id: rubber
        baseColor: "#17171a"
        metalness: 0.0
        roughness: 0.9
    }

    // ---- static parts -------------------------------------------------
    Model { source: "meshes/body_mesh.mesh";          materials: [whiteShell];  castsShadows: true; receivesShadows: true }
    Model { source: "meshes/bottomPlate_mesh.mesh";   materials: [darkPlastic]; castsShadows: true }
    Model { source: "meshes/motors_mesh.mesh";        materials: [darkPlastic]; castsShadows: true }
    Model { source: "meshes/motorCaps_mesh.mesh";     materials: [aluminum];    castsShadows: true }
    Model { source: "meshes/guards_mesh.mesh";        materials: [guardGrey];   castsShadows: true }
    Model { source: "meshes/feet_mesh.mesh";          materials: [rubber];      castsShadows: true }
    Model { source: "meshes/cameraBarrel_mesh.mesh";  materials: [darkPlastic]; castsShadows: true }
    Model { source: "meshes/lens_mesh.mesh";          materials: [lensGlass];   castsShadows: false }
    Model { source: "meshes/led_mesh.mesh";           materials: [ledMaterial]; castsShadows: false }

    // ---- propellers (generated at the origin, placed over each motor) ----
    // FL and BR spin clockwise, FR and BL counter-clockwise, like the real aircraft.
    Model { source: "meshes/propFL_mesh.mesh"; materials: [propBlack]; castsShadows: true
            position: Qt.vector3d(%(mFL)s); eulerRotation.y: -drone.propAngle }
    Model { source: "meshes/propFR_mesh.mesh"; materials: [propBlack]; castsShadows: true
            position: Qt.vector3d(%(mFR)s); eulerRotation.y:  drone.propAngle + 90 }
    Model { source: "meshes/propBL_mesh.mesh"; materials: [propBlack]; castsShadows: true
            position: Qt.vector3d(%(mBL)s); eulerRotation.y:  drone.propAngle + 45 }
    Model { source: "meshes/propBR_mesh.mesh"; materials: [propBlack]; castsShadows: true
            position: Qt.vector3d(%(mBR)s); eulerRotation.y: -drone.propAngle + 135 }
}
"""


def write_qml():
    def pos(key):
        mx, mz = MOTOR_POSITIONS[key]
        return f"{mx:.2f}, {PROP_Y:.2f}, {mz:.2f}"

    (MESH_DIR / "Drone.qml").write_text(
        QML_TEMPLATE % {"mFL": pos("FL"), "mFR": pos("FR"), "mBL": pos("BL"), "mBR": pos("BR")},
        encoding="utf-8",
    )


def find_balsam() -> Path:
    candidates = [Path(sys.executable).parent / "balsam.exe", Path(sys.executable).parent / "balsam"]
    try:
        import PySide6  # noqa: WPS433

        candidates.insert(0, Path(PySide6.__file__).parent / "balsam.exe")
        candidates.insert(1, Path(PySide6.__file__).parent / "balsam")
    except ImportError:
        pass
    found = shutil.which("balsam")
    if found:
        candidates.append(Path(found))
    for c in candidates:
        if c.exists():
            return c
    raise SystemExit("balsam not found: install PySide6 in this interpreter (pip install PySide6)")


def main():
    barrel, lens = build_camera()
    meshes = [
        build_body(),
        build_bottom_plate(),
        build_motors(),
        build_motor_caps(),
        build_guards(),
        build_feet(),
        barrel,
        lens,
        build_led(),
        build_prop("propFL", clockwise=True),
        build_prop("propFR", clockwise=False),
        build_prop("propBL", clockwise=False),
        build_prop("propBR", clockwise=True),
    ]
    write_obj(meshes)
    tris = sum(len(m.f) for m in meshes)
    verts = sum(len(m.v) for m in meshes)
    print(f"wrote {OBJ_PATH.name}: {len(meshes)} objects, {verts} vertices, {tris} faces")

    balsam = find_balsam()
    if MESH_DIR.exists():
        shutil.rmtree(MESH_DIR / "meshes", ignore_errors=True)
    MESH_DIR.mkdir(exist_ok=True)
    result = subprocess.run([str(balsam), str(OBJ_PATH), "-o", str(MESH_DIR)], capture_output=True, text=True)
    if result.returncode != 0:
        print(result.stdout, result.stderr)
        raise SystemExit("balsam failed")
    meshes_written = sorted(p.name for p in (MESH_DIR / "meshes").glob("*.mesh"))
    print("balsam wrote:", ", ".join(meshes_written))
    expected = {f"{m.name}_mesh.mesh" for m in meshes}
    missing = expected - set(meshes_written)
    if missing:
        raise SystemExit(f"balsam did not produce: {sorted(missing)}")
    write_qml()
    print(f"wrote {MESH_DIR / 'Drone.qml'}")


if __name__ == "__main__":
    os.chdir(ROOT)
    main()
