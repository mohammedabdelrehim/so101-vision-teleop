"""Colour-sorting task for the dual SO-101 sim.

Each arm has its own workspace in front of it (positions below are in that arm's base
frame: +x forward, +y = the arm's left = the screen's left in the default view):
  - a RED bin on its left and a BLUE bin on its right,
  - one red and one blue 2.4 cm cube, red on the right and blue on the left,
    so each cube must be carried across.
Goal: every red cube in a red bin, every blue cube in a blue bin.
"""
import mujoco
import numpy as np

CUBE_HALF = 0.012
CUBE_MASS = 0.02
COLORS = {"red": [0.85, 0.15, 0.15, 1], "blue": [0.15, 0.35, 0.9, 1]}

# arm-local layout (x, y)
BIN_XY = {"red": (0.15, 0.12), "blue": (0.15, -0.12)}
CUBE_XY = {"red": (0.22, -0.035), "blue": (0.22, 0.035)}
BIN_INNER_HALF = 0.035   # 7 cm square inside
BIN_WALL = 0.003
BIN_HEIGHT = 0.03


def add_sort_task(spec, arm_base_y):
    wb = spec.worldbody
    for arm, by in arm_base_y.items():
        for color, (bx, ly) in BIN_XY.items():
            body = wb.add_body(name=f"{arm}/bin_{color}", pos=[bx, by + ly, 0.0])
            rgba = [c * 0.7 for c in COLORS[color][:3]] + [1]
            body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[BIN_INNER_HALF + BIN_WALL] * 2 + [0.001],
                          pos=[0, 0, 0.001], rgba=rgba)
            o = BIN_INNER_HALF + BIN_WALL / 2
            for (px, py, sx, sy) in ((o, 0, BIN_WALL / 2, o + BIN_WALL / 2), (-o, 0, BIN_WALL / 2, o + BIN_WALL / 2),
                                     (0, o, o + BIN_WALL / 2, BIN_WALL / 2), (0, -o, o + BIN_WALL / 2, BIN_WALL / 2)):
                body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[sx, sy, BIN_HEIGHT / 2],
                              pos=[px, py, BIN_HEIGHT / 2], rgba=rgba)
        for color, (cx, ly) in CUBE_XY.items():
            body = wb.add_body(name=f"{arm}/cube_{color}", pos=[cx, by + ly, CUBE_HALF])
            body.add_freejoint(name=f"{arm}/cube_{color}_joint")
            body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[CUBE_HALF] * 3, mass=CUBE_MASS,
                          rgba=COLORS[color], friction=[1.2, 0.05, 0.001], condim=4)


def cube_names(model):
    return [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(model.nbody)
            if "/cube_" in (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) or "")]


def score(model, data):
    """{cube_name: bin it is in ('arm1/bin_red', ...) or None}, and number correctly sorted."""
    bins = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i): data.xpos[i]
            for i in range(model.nbody) if "/bin_" in (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) or "")}
    where, correct = {}, 0
    for c in cube_names(model):
        p = data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, c)]
        where[c] = None
        for b, bp in bins.items():
            if np.all(np.abs(p[:2] - bp[:2]) < BIN_INNER_HALF) and p[2] < BIN_HEIGHT + 0.02:
                where[c] = b
                correct += b.split("bin_")[1] == c.split("cube_")[1]
    return where, correct
