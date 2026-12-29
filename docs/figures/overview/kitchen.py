"""Render the F3/07 drawer schedule. This is an illustration, not a simulator asset."""
import argparse
import random
from math import cos, pi, sin
from pathlib import Path

import bpy
from mathutils import Vector


def material(name, color, roughness=.45, metal=0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    shader = mat.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value = (*color, 1)
    shader.inputs["Roughness"].default_value = roughness
    shader.inputs["Metallic"].default_value = metal
    return mat


def textured(name, colors, scale, strength=.2, distance=.001, rough=.4, warp=.2):
    mat = material(name, colors[0], rough)
    nodes, link = mat.node_tree.nodes, mat.node_tree.links.new
    pbr = nodes.get("Principled BSDF")
    coords = nodes.new("ShaderNodeTexCoord")
    mul = nodes.new("ShaderNodeVectorMath")
    mul.operation = "MULTIPLY"
    mul.inputs[1].default_value = scale
    link(coords.outputs['Object'], mul.inputs[0])
    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs['Scale'].default_value = 1
    noise.inputs['Detail'].default_value = 6
    noise.inputs['Roughness'].default_value = .62
    noise.inputs['Distortion'].default_value = warp
    link(mul.outputs[0], noise.inputs[0])
    gradient = nodes.new("ShaderNodeValToRGB")
    stops = gradient.color_ramp.elements
    stops[0].position, stops[1].position = .28, .73
    stops[0].color, stops[1].color = (*colors[0], 1), (*colors[-1], 1)
    for i, color in enumerate(colors[1:-1], 1):
        stops.new(.28 + .45*i/(len(colors)-1)).color = (*color, 1)
    link(noise.outputs['Fac'], gradient.inputs[0])
    link(gradient.outputs[0], pbr.inputs["Base Color"])
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = strength
    bump.inputs["Distance"].default_value = distance
    link(noise.outputs["Fac"], bump.inputs["Height"])
    link(bump.outputs[0], pbr.inputs["Normal"])
    return mat


def finish(obj, mat, bevel, moving):
    obj.data.materials.append(mat)
    if bevel:
        mod = obj.modifiers.new("Rounded edges", 'BEVEL')
        mod.width = bevel
        mod.segments = 4
        mod.harden_normals = True
        obj.modifiers.new("Face normals", 'WEIGHTED_NORMAL')
    if moving:
        obj.parent = drawer
    return obj


def box(pos, size, mat, bevel=.002, moving=False):
    bpy.ops.mesh.primitive_cube_add(size=1, location=pos)
    obj = bpy.context.object
    obj.dimensions = size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    return finish(obj, mat, bevel, moving)


def pin(pos, radius, length, mat, axis='Z', moving=False):
    angles = {'X': (0, pi/2, 0), 'Y': (pi/2, 0, 0), 'Z': (0, 0, 0)}
    bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=radius, depth=length,
                                      rotation=angles[axis], location=pos)
    return finish(bpy.context.object, mat, .0006, moving)


def vessel(pos, profile, mat, moving=False):
    n = 96
    verts = [(r*cos(i*2*pi/n), r*sin(i*2*pi/n), z) for r, z in profile for i in range(n)]
    faces = [(j*n+i, j*n+(i+1)%n, (j+1)*n+(i+1)%n, (j+1)*n+i)
             for j in range(len(profile)-1) for i in range(n)]
    mesh = bpy.data.meshes.new('Pottery')
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = bpy.data.objects.new('Pottery', mesh)
    scene.collection.objects.link(obj)
    obj.location = pos
    for poly in mesh.polygons:
        poly.use_smooth = True
    return finish(obj, mat, 0, moving)


def point_at(obj, target):
    obj.rotation_euler = (Vector(target) - obj.location).to_track_quat('-Z', 'Y').to_euler()


def light(kind, pos, target, size, power, color):
    bpy.ops.object.light_add(type=kind, location=pos)
    lamp = bpy.context.object
    lamp.data.energy = power
    lamp.data.color = color
    if kind == 'SUN':
        lamp.data.angle = size
    else:
        lamp.data.shape = 'DISK'
        lamp.data.size = size
    point_at(lamp, target)


def build():
    timber = [(.012, .004, .002), (.045, .017, .008), (.127, .05, .021),
              (.067, .027, .015), (.195, .083, .029)]
    wood = textured("Walnut", timber, (3, 21, 194), .27, .0009, .38, .16)
    oak = textured("Oak", [(.23, .115, .041), (.51, .29, .132), (.65, .38, .20)],
                   (68, 4, 92), .22, .0007)
    brass = material("Patinated brass", (.56, .32, .134), .38, .93)
    dark = material("Blackened steel", (.017, .013, .012), .31, .42)
    floor = textured("Limestone", [(.19, .153, .127), (.41, .357, .3)], (8, 8, 8), .28)
    stone = textured("Travertine", [(.22, .177, .142), (.41, .392, .366), (.55, .538, .51)],
                     (39, 61, 108), .44, .0012)
    plaster = textured("Plaster", [(.36, .31, .23), (.67, .61, .49)], (23, 23, 23))
    cream = textured("Porcelain", [(.39, .34, .28), (.76, .70, .59), (.82, .79, .71)],
                     (420, 420, 420), .12, .0002, .24)
    celadon = textured("Celadon", [(.002, .015, .012), (.012, .08, .065), (.04, .153, .116)],
                       (350, 350, 350), .16, .0003, .25)
    box((0, 0, -.06), (9, 8, .12), floor)
    box((0, .69, 1.6), (9, .14, 3.2), plaster)
    box((0, .31, .342), (5, .60, .54), dark)
    # Leave an open cavity for the active drawer.
    box((0, .575, .74), (5, .07, .24), dark)
    box((0, .285, .878), (5, .68, .048), stone, .003)
    box((0, .603, .969), (5, .034, .134), stone)
    for i in range(-3, 4):
        x = i*.685
        for j, (z, h) in enumerate(((.214, .26), (.477, .258), (.732, .244))):
            active = i == 0 and j == 2
            box((x, .013, z), (.681, .026, h), wood, .0022, active)
            for side in (-1, 1):
                pin((x+side*.096, -.014, z+.046), .006, .036, brass, 'Y', active)
                pin((x+side*.096, -.002, z+.046), .009, .004, brass, 'Y', active)
            pin((x, -.033, z+.046), .007, .254, brass, 'X', active)
    for side in (-1, 1):
        x = side*.317
        box((x, .291, .717), (.014, .53, .188), oak, .0018, True)
        box((x+side*.009, .287, .653), (.004, .507, .022), dark, .001, True)
    box((0, .291, .629), (.62, .53, .013), oak, .001, True)
    box((0, .55, .717), (.62, .012, .188), oak, .001, True)
    plate = [(0, .004), (.075, .004), (.077, 0), (.081, 0), (.082, .004), (.091, .008),
             (.133, .024), (.134, .027), (.132, .029), (.124, .027), (.092, .016),
             (.079, .014), (0, .014)]
    bowl = [(0, .003), (.043, .003), (.044, 0), (.049, 0), (.05, .005), (.062, .01),
            (.083, .023), (.096, .042), (.103, .064), (.102, .067), (.099, .068),
            (.095, .065), (.089, .044), (.075, .027), (.056, .016), (0, .013)]
    for i in range(8):
        vessel((-.152, .19, .636+i*.016), plate, cream, True)
    for x, y in ((.15, .16), (.115, .394), (-.145, .426)):
        for i in range(4):
            vessel((x, y, .636+i*.023), bowl, celadon if y < .2 else cream, True)

    # Olive branches and soft shadows from a tree beyond the window.
    rng = random.Random(8)
    leaves = [material("Leaf", color, .49) for color in
              ((.033, .073, .008), (.071, .135, .026), (.142, .185, .05))]
    def sprig(base, end, spread):
        direction = Vector(end) - Vector(base)
        twig = pin((Vector(base)+Vector(end))*.5, .0022, direction.length, oak)
        twig.rotation_euler = direction.to_track_quat('Z', 'Y').to_euler()
        for i in range(9):
            loc = Vector(base) + direction*(.32+i*.08)
            axis = Vector((rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-.6, .6)))
            axis.normalize()
            axis *= rng.uniform(.048, .077)*spread
            side = axis.cross(Vector((0,0,1))).normalized()
            normal = axis.normalized().cross(side)
            verts, faces = [], []
            for j in range(11):
                t = j/10
                mid = loc + axis*t - Vector((0, 0, .016*spread*t*t))
                for k in (-1, 0, 1):
                    verts.append(mid + sin(pi*t)*spread*(side*.012*k+normal*.004*abs(k)))
                if j:
                    for k in range(2):
                        p = (j-1)*3+k
                        faces.append((p, p+1, p+4, p+3))
            mesh = bpy.data.meshes.new('Leaf')
            mesh.from_pydata(verts, [], faces)
            mesh.update()
            obj = bpy.data.objects.new('Olive', mesh)
            scene.collection.objects.link(obj)
            finish(obj, rng.choice(leaves), 0, False)
    for _ in range(22):
        base = (-1.14, rng.uniform(-1.56, -.46), rng.uniform(1.29, 1.94))
        sprig(base, Vector(base)+Vector((0, .36, .34)), 1.4)
    # Countertop still life.
    vessel((-.36, .19, .902), [(r*1.43, z*1.33) for r, z in bowl], cream)
    lemon = textured("Citrus", [(.34, .13, .002), (.93, .54, .012), (1, .78, .025)],
                     (280, 280, 280), .29, .0008)
    for dx, dy, z, angle in ((-.05, -.032, 0, .7), (.045, -.03, .005, -.36),
                             (.008, .058, .007, .9), (-.012, .01, .069, -.86)):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=32,
                                            location=(-.36+dx, .19+dy, .965+z))
        obj = bpy.context.object
        obj.scale = (.058, .041, .044)
        obj.rotation_euler = (0, angle/3, angle)
        for v in obj.data.vertices:
            v.co.x *= 1 + .14*abs(v.co.x)**16
            v.co.y *= 1 - .18*abs(v.co.x)**4
            v.co.z *= 1 - .18*abs(v.co.x)**4
        obj.data.materials.append(lemon)
        bpy.ops.object.shade_smooth()
    for end in [(-.19, .304, .923), (-.28, .36, .935), (-.3, .317, .921)]:
        sprig((-.59, .36, .91), end, 1.04)
    for i, x in enumerate((.075, .14)):
        board = box((x, .524-i*.036, 1.068-i*.023),
                    (.223, .025, .34-i*.044), oak, .011)
        board.rotation_euler.x = -.18
    flask = [(0, 0), (.043, 0), (.047, .005), (.048, .011), (.048, .139),
             (.046, .155), (.042, .162), (.021, .180), (.017, .186),
             (.016, .231), (.019, .234), (.019, .241), (.014, .242), (.013, .219)]
    vessel((.127, .26, .902), flask, celadon)
    pin((.127, .26, 1.152), .014, .026, oak)
    vessel((.229, .32, .902), [(r*.64, z*1.25) for r, z in flask], dark)
    pin((.229, .32, 1.211), .009, .022, brass)

    # Sun through vertical window mullions, sky and bounce.
    light('SUN', (-3, -2.62, 3.14), (0, 0, .8), .028, 6.5, (1, .797, .591))
    for y in (-2.27, -1.83, -1.19, -.71, -.14):
        box((-1.5, y, 2.0), (.07, .168, 4), plaster)
    light('AREA', (-1.8, -1.55, 2.53), (0, 0, .7), 2.1, 52, (.57, .77, 1))
    light('AREA', (1.4, -.69, 2.32), (0, 0, .7), 1.5, 21, (.97, .93, .87))
    scene.world.color = (.052, .078, .12)
    bpy.ops.object.camera_add(location=(1.37, -1.51, 1.77))
    cam = bpy.context.object
    point_at(cam, (0, -.145, .65))
    cam.data.lens = 61
    cam.data.dof.use_dof = True
    cam.data.dof.focus_distance = 2.05
    cam.data.dof.aperture_fstop = 3.1
    scene.camera = cam


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("indices", type=int, nargs="+")
    parser.add_argument("--width", type=int, default=560)
    parser.add_argument("--samples", type=int, default=40)
    args = parser.parse_args()
    args.directory.mkdir(exist_ok=True, parents=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.world = bpy.data.worlds.new("Sky")
    scene.render.engine = 'CYCLES'
    scene.render.resolution_x = args.width
    scene.render.resolution_y = args.width*9//8
    scene.render.resolution_percentage = 100
    scene.render.use_persistent_data = True
    scene.cycles.samples = args.samples
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 5
    scene.cycles.diffuse_bounces = 3
    scene.cycles.sample_clamp_indirect = 4
    scene.view_settings.view_transform = 'AgX'
    scene.view_settings.look = 'AgX - Medium High Contrast'
    bpy.ops.object.empty_add()
    drawer = bpy.context.object
    build()
    for i in args.indices:
        if not 0 <= i <= 48:
            raise ValueError(i)
        u = i / 48
        drawer.location.y = -.47*u*u*(3-2*u)
        scene.render.filepath = str((args.directory / f"{i:02}.png").resolve())
        bpy.ops.render.render(write_still=True)
