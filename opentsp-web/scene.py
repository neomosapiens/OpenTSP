#!/usr/bin/env python3
"""Render the playground's two pictures of the empty chip, `site/images/stage.webp` (the scene) and `above.webp` (from above).

  python opentsp-web/scene.py stage|above [--out DIR] [--width PIXELS] [--samples N]

Needs Python 3.11 with `pip install bpy==4.5.18 numpy pillow` (Blender as a module), not the toolchain environment. A picture takes a
minute or two. The units have the places and the widths of the chip profile's floorplan, as `blocks` of `site/js/chip.js`, and the 44
slices of the memory on each side are drawn one by one; what is inside a unit is an illustration. The page draws all values itself.

For `stage` the script prints the camera, which `site/js/theater.js` needs to draw values at their places."""
import argparse
import math
import random
import tempfile
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from PIL import Image

HERE = Path(__file__).resolve().parent
WIDE, DEEP = 10.0, 5.6
REGISTERS = 45
# the units from west to east, by the stream registers they span
PARTS = [("MXM W", -0.5, 3), ("SXM W", 3, 7), ("MEM W", 7, 20.5), ("VXM", 20.5, 23.5), ("MEM E", 23.5, 37), ("SXM E", 37, 41), ("MXM E", 41, 44.5)]
# metal under a film of oxide: tint, thickness of the film from and to, roughness, scale of the fine structure, its depth
FINISH = {
    "MEM": ((0.62, 0.68, 0.78), 300, 470, 0.17, 70, 0.16),
    "VXM": ((0.88, 0.76, 0.52), 230, 330, 0.2, 60, 0.2),
    "SXM": ((0.60, 0.56, 0.74), 380, 560, 0.18, 0, 0),
    "MXM": ((0.80, 0.60, 0.62), 250, 400, 0.2, 0, 0),
}
# the ground of the page
NIGHT = (1, 2, 7)
scene = None


def add(name, data):
    thing = bpy.data.objects.new(name, data)
    scene.collection.objects.link(thing)
    return thing


def material(name, color, metal, rough):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    inputs = m.node_tree.nodes["Principled BSDF"].inputs
    inputs["Base Color"].default_value = (*color, 1)
    inputs["Metallic"].default_value = metal
    inputs["Roughness"].default_value = rough
    inputs["IOR"].default_value = 1.45
    return m


def silicon(name, tint, thin, thick, rough, micro, bump):
    """Metal under a film whose thickness drifts over the die, with rows of fine structure."""
    m = material(name, tint, 1, rough)
    nodes, link = m.node_tree.nodes, m.node_tree.links.new
    surface = nodes["Principled BSDF"].inputs
    at = nodes.new("ShaderNodeTexCoord").outputs["Object"]
    drift = nodes.new("ShaderNodeTexNoise")
    drift.inputs["Scale"].default_value, drift.inputs["Detail"].default_value = 0.55, 1.5
    film = nodes.new("ShaderNodeMapRange")
    for key, value in (("From Min", 0.3), ("From Max", 0.7), ("To Min", thin), ("To Max", thick)):
        film.inputs[key].default_value = value
    link(at, drift.inputs["Vector"])
    link(drift.outputs["Fac"], film.inputs["Value"])
    link(film.outputs[0], surface["Thin Film Thickness"])
    surface["Thin Film IOR"].default_value = 2.1
    if micro:
        rows, height = nodes.new("ShaderNodeTexBrick"), nodes.new("ShaderNodeBump")
        rows.inputs["Scale"].default_value, rows.inputs["Mortar Size"].default_value = micro, 0.06
        for key, value in (("Color1", 1), ("Color2", 0.55), ("Mortar", 0)):
            rows.inputs[key].default_value = (value, value, value, 1)
        height.inputs["Strength"].default_value, height.inputs["Distance"].default_value = bump, 0.004
        link(at, rows.inputs["Vector"])
        link(rows.outputs["Color"], height.inputs["Height"])
        link(height.outputs["Normal"], surface["Normal"])
    return m


def boxes(name, items, look):
    """One mesh of the boxes (x0, x1, y0, y1, z0, z1)."""
    corners, faces = [], []
    for a, b, c, d, e, g in items:
        k = len(corners)
        corners += [(a, c, e), (b, c, e), (b, d, e), (a, d, e), (a, c, g), (b, c, g), (b, d, g), (a, d, g)]
        faces += [(k, k + 3, k + 2, k + 1), (k + 4, k + 5, k + 6, k + 7), (k, k + 1, k + 5, k + 4), (k + 1, k + 2, k + 6, k + 5), (k + 2, k + 3, k + 7, k + 6), (k + 3, k, k + 4, k + 7)]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(corners, [], faces)
    mesh.update()
    mesh.materials.append(look)
    add(name, mesh)


def memory(a, b, tall, rnd):
    """44 slices of 20 banks, each of two halves of three strips, with a bar of metal between the halves."""
    cells, bars = [], []
    wide, deep = (b - a) / 44, DEEP / 20
    for s in range(44):
        x0, x1 = a + (s + 0.08) * wide, a + (s + 0.92) * wide
        for r in range(20):
            y0, y1 = -DEEP / 2 + (r + 0.05) * deep, -DEEP / 2 + (r + 0.95) * deep
            middle = (y0 + y1) / 2
            high = (0.030 + 0.012 * ((s // 4) % 2) + 0.004 * rnd.random()) * tall
            for q in range(3):
                xa, xb = x0 + (x1 - x0) * (q + 0.06) / 3, x0 + (x1 - x0) * (q + 0.94) / 3
                cells += [(xa, xb, y0, middle - deep * 0.06, 0, high), (xa, xb, middle + deep * 0.06, y1, 0, high)]
            bars.append((x0, x1, middle - deep * 0.03, middle + deep * 0.03, 0, high * 0.6))
    return cells, bars


def vector(a, b, tall, rnd):
    """4 columns of blocks of logic."""
    cells = []
    wide, deep = (b - a) / 4, DEEP / 20
    for c in range(4):
        for r in range(20):
            for _ in range(46):
                u, v = rnd.random(), rnd.random()
                w, d = wide * rnd.uniform(0.05, 0.20), deep * rnd.uniform(0.05, 0.16)
                x = a + (c + 0.06) * wide + u * (wide * 0.88 - w)
                y = -DEEP / 2 + (r + 0.06) * deep + v * (deep * 0.88 - d)
                cells.append((x, x + w, y, y + d, 0, rnd.uniform(0.014, 0.05) * tall))
    return cells, []


def switch(a, b, tall, rnd):
    """Wires that cross."""
    across, along = [], []
    wide = b - a
    for _ in range(170):
        y = -DEEP / 2 + DEEP * rnd.random()
        long = rnd.uniform(0.2, 0.95) * wide
        x = a + wide * 0.03 + rnd.random() * (wide * 0.94 - long)
        across.append((x, x + long, y, y + 0.007, 0.014 * tall, 0.022 * tall))
    for _ in range(70):
        x = a + wide * 0.03 + wide * 0.94 * rnd.random()
        long = rnd.uniform(0.3, 2.2)
        y = -DEEP / 2 + rnd.random() * (DEEP - long)
        along.append((x, x + 0.007, y, y + long, 0, 0.013 * tall))
    return across, along


def matrix(a, b, tall, _):
    """A grid of cells in two planes."""
    wide = b - a
    columns, rows = int(wide / 0.034), int(DEEP / 0.034)
    places = [(a + wide * (0.02 + 0.96 * i / columns), -DEEP / 2 + j * DEEP / rows) for i in range(columns) if abs(i - columns / 2) >= 1 for j in range(rows) if j % 20]
    return [(x, x + 0.024, y, y + 0.024, 0, 0.022 * tall) for x, y in places], []


def chip(tall):
    """The relief of the die, `tall` times its height, with its rim and pads."""
    rnd = random.Random(4)
    edge = lambda register: -WIDE / 2 + (register + 0.5) / REGISTERS * WIDE
    for name, west, east in PARTS:
        kind = name[:3]
        cells, metal = {"MEM": memory, "VXM": vector, "SXM": switch, "MXM": matrix}[kind](edge(west), edge(east), tall, rnd)
        boxes(name, cells, silicon(name, *FINISH[kind]))
        if metal:
            boxes(f"{name} metal", metal, material(f"{name} metal", (0.55, 0.50, 0.46), 1, 0.22))
    x, y = WIDE / 2, DEEP / 2
    boxes("floor", [(-x - 0.12, x + 0.12, -y - 0.12, y + 0.12, -0.09, 0)], material("floor", (0.018, 0.022, 0.035), 0.6, 0.35))
    pads = [(at - 0.026, at + 0.026, side, side + 0.035, 0, 0.01) for at in (-x + WIDE * (k + 0.5) / 120 for k in range(120)) for side in (-y - 0.085, y + 0.055)]
    pads += [(side, side + 0.035, at - 0.026, at + 0.026, 0, 0.01) for at in (-y + DEEP * (k + 0.5) / 66 for k in range(66)) for side in (-x - 0.085, x + 0.055)]
    boxes("pads", pads, material("gold", (1, 0.66, 0.25), 1, 0.18))


def turned(thing, place, angles):
    thing.location, thing.rotation_euler = place, [math.radians(a) for a in angles]
    return thing


def lamp(place, angles, size, power, color, deep=None):
    light = bpy.data.lights.new("lamp", "AREA")
    light.energy, light.color, light.size = power, color, size
    if deep:
        light.shape, light.size_y = "RECTANGLE", deep
    turned(add("lamp", light), place, angles)


def panel(place, angles, wide, deep, colors, power, soft):
    """A soft panel of light with a run of colours, from blue in the west to red in the east. The chip shows it, the camera does not."""
    mesh = bpy.data.meshes.new("panel")
    mesh.from_pydata([(-0.5, -0.5, 0), (0.5, -0.5, 0), (0.5, 0.5, 0), (-0.5, 0.5, 0)], [], [(0, 1, 2, 3)])
    thing = turned(add("panel", mesh), place, angles)
    thing.scale, thing.visible_camera = (wide, deep, 1), False
    look = bpy.data.materials.new("panel")
    look.use_nodes = True
    nodes, link = look.node_tree.nodes, look.node_tree.links.new
    nodes.clear()
    at = nodes.new("ShaderNodeTexCoord").outputs["Object"]
    split, shift, ramp = nodes.new("ShaderNodeSeparateXYZ"), nodes.new("ShaderNodeMath"), nodes.new("ShaderNodeValToRGB")
    shift.inputs[1].default_value = 0.5
    ramp.color_ramp.interpolation = "EASE"
    while len(ramp.color_ramp.elements) < len(colors):
        ramp.color_ramp.elements.new(0.5)
    for stop, (where, color) in zip(ramp.color_ramp.elements, colors):
        stop.position, stop.color = where, (*color, 1)
    link(at, split.inputs[0])
    link(split.outputs[0], shift.inputs[0])
    link(shift.outputs[0], ramp.inputs[0])
    # it fades to its edges
    far, fade = nodes.new("ShaderNodeVectorMath"), nodes.new("ShaderNodeMapRange")
    far.operation, fade.interpolation_type = "LENGTH", "SMOOTHERSTEP"
    for key, value in (("From Min", 0.5), ("From Max", 0.501 - 0.5 * soft), ("To Min", 0), ("To Max", power)):
        fade.inputs[key].default_value = value
    link(at, far.inputs[0])
    link(far.outputs["Value"], fade.inputs["Value"])
    glow, out = nodes.new("ShaderNodeEmission"), nodes.new("ShaderNodeOutputMaterial")
    link(ramp.outputs[0], glow.inputs[0])
    link(fade.outputs[0], glow.inputs[1])
    link(glow.outputs[0], out.inputs[0])
    mesh.materials.append(look)


def world(color, power):
    scene.world = bpy.data.worlds.new("world")
    scene.world.use_nodes = True
    ground = scene.world.node_tree.nodes["Background"].inputs
    ground[0].default_value, ground[1].default_value = (*color, 1), power


def camera(place, at, lens):
    lens_of = bpy.data.cameras.new("camera")
    lens_of.lens = lens
    scene.camera = add("camera", lens_of)
    scene.camera.location = place
    scene.camera.rotation_euler = (Vector(at) - Vector(place)).to_track_quat("-Z", "Y").to_euler()
    return lens_of


def bloom(strength):
    scene.use_nodes = True
    nodes, link = scene.node_tree.nodes, scene.node_tree.links.new
    glare = nodes.new("CompositorNodeGlare")
    glare.glare_type = "BLOOM"
    for key, value in (("Threshold", 1.2), ("Strength", strength), ("Size", 0.45)):
        glare.inputs[key].default_value = value
    link(next(n for n in nodes if n.type == "R_LAYERS").outputs["Image"], glare.inputs[0])
    link(glare.outputs[0], next(n for n in nodes if n.type == "COMPOSITE").inputs[0])


def stage():
    """The chip as the page shows it, from the south-west."""
    chip(2.2)
    world((0.01, 0.015, 0.035), 0.3)
    colors = [(0.12, (0.02, 0.2, 1)), (0.36, (0.12, 0.2, 1)), (0.52, (0.42, 0.12, 1)), (0.68, (1, 0.12, 0.45)), (0.86, (1, 0.25, 0.08))]
    panel((9, 17, 12), (-58, 0, -24), 40, 17, colors, 1.75, 0.8)
    lamp((-11, -1, 2.4), (0, -78, 0), 6, 150, (0.35, 0.45, 1), 1)
    lamp((12, -2, 2.4), (0, 78, 0), 6, 210, (1, 0.40, 0.30), 1)
    camera((-5.2, -12.6, 8.0), (0.25, 0.85, 0), 43)
    bloom(0.25)
    bpy.context.view_layer.update()
    view = scene.camera.calc_matrix_camera(bpy.context.evaluated_depsgraph_get(), x=16, y=10) @ scene.camera.matrix_world.inverted()
    for row in view:
        print("CAMERA", [round(x, 6) for x in row])


def above():
    """The chip straight from above: the ground of the Chip panel."""
    chip(1.7)
    world((0.02, 0.03, 0.06), 0.06)
    colors = [(0.10, (0.03, 0.22, 1)), (0.36, (0.14, 0.20, 1)), (0.54, (0.46, 0.12, 1)), (0.72, (1, 0.10, 0.32)), (0.92, (1, 0.36, 0.06))]
    panel((0, 5, 13), (-14, 0, 0), 30, 24, colors, 1.0, 0.9)
    lamp((-7, 8, 6), (-50, -40, 0), 4, 170, (0.8, 0.9, 1))
    lens = camera((0, 0, 20), (0, 0, 0), 50)
    lens.type, lens.ortho_scale = "ORTHO", 10.24


def main():
    global scene
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("picture", choices=["stage", "above"])
    parser.add_argument("--out", type=Path, default=HERE / "site/images", help="where the picture goes (default opentsp-web/site/images)")
    parser.add_argument("--width", type=int, default=2400)
    parser.add_argument("--samples", type=int, default=34)
    args = parser.parse_args()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    render, cycles, view = scene.render, scene.cycles, scene.view_settings
    render.engine, cycles.device, cycles.samples = "CYCLES", "CPU", args.samples
    cycles.use_denoising, cycles.use_adaptive_sampling, cycles.max_bounces = True, True, 4
    render.resolution_x, render.resolution_y = args.width, round(args.width * (5 / 8 if args.picture == "stage" else 14 / 25))
    view.view_transform, view.look = "AgX", "AgX - Medium High Contrast"
    {"stage": stage, "above": above}[args.picture]()
    with tempfile.TemporaryDirectory() as box:
        render.filepath = f"{box}/render.png"
        bpy.ops.render.render(write_still=True)
        picture = Image.open(render.filepath).convert("RGB")
    if args.picture == "above":
        return picture.resize((round(args.width / 1.2), round(picture.height / 1.2))).save(args.out / "above.webp", quality=84, method=6)
    # the scene ends in the ground of the page
    pixels = np.asarray(picture).astype(float)
    side = lambda n, much: np.minimum(1, np.minimum(np.arange(n), n - 1 - np.arange(n)) / n / much)
    much = side(pixels.shape[0], 0.05)[:, None] * side(pixels.shape[1], 0.07)[None, :]
    much = (much * much * (3 - 2 * much))[..., None]
    faded = (pixels * much + np.array(NIGHT) * (1 - much)).round().astype("uint8")
    Image.fromarray(faded).save(args.out / "stage.webp", quality=90, method=6)


if __name__ == "__main__":
    main()
