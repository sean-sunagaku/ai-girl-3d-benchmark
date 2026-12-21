"""Reproducible Blender 5.1.1 scene builder for the editable 3D upper-body portrait.

Usage:
    /Applications/Blender.app/Contents/MacOS/Blender --background --factory-startup --threads 3 --python build.py
    /Applications/Blender.app/Contents/MacOS/Blender --background --factory-startup --threads 3 --python build.py -- --preview

No external assets are downloaded. All geometry, hair, clothing, and textures are
created procedurally from input/upper-body.obj and input/environment.json.
"""

from __future__ import annotations

import json
import math
import os
import sys
import numpy as np

# Ensure local modules in working directory can be imported under --factory-startup
CWD = os.getcwd()
if CWD not in sys.path:
    sys.path.insert(0, CWD)

import bpy
import bmesh
from mathutils import Vector, Matrix, Euler

import generate_textures


# ---------------------------------------------------------------------------
# Configuration & Constants
# ---------------------------------------------------------------------------
IS_PREVIEW = "--preview" in sys.argv
TEX_DIR = os.path.join(CWD, "textures")
RENDER_DIR = os.path.join(CWD, "renders")
BLEND_PATH = os.path.join(CWD, "character.blend")
REPORT_PATH = os.path.join(CWD, "scene-report.json")
UPPER_BODY_OBJ = os.path.join(CWD, "input", "upper-body.obj")
ENV_JSON = os.path.join(CWD, "input", "environment.json")

EYE_L_CENTER = Vector((0.0308, -0.1258, 1.5456))
EYE_R_CENTER = Vector((-0.0308, -0.1258, 1.5456))
EYE_RADIUS = 0.01435

NECK_PIVOT = Vector((0.0, -0.012, 1.402))
HEAD_ROLL_RAD = math.radians(17.5)   # tilts top of head toward -X (viewer's left)
HEAD_PITCH_RAD = math.radians(3.0)   # slight chin tuck toward camera
HEAD_YAW_RAD = math.radians(-3.5)    # subtle turn

HEAD_ROT_MAT = (
    Euler((HEAD_PITCH_RAD, HEAD_ROLL_RAD, HEAD_YAW_RAD), "XYZ").to_matrix().to_4x4()
)


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - edge0) / max(edge1 - edge0, 1e-6)))
    return t * t * (3.0 - 2.0 * t)


def head_blend_weight(z: float) -> float:
    """Smooth articulated blend through the neck: 0 below shoulder/neck base, 1 above mid-jaw."""
    return smoothstep(1.375, 1.455, z)


def apply_head_tilt_point(p: Vector, weight: float | None = None) -> Vector:
    if weight is None:
        weight = head_blend_weight(p.z)
    if weight <= 1e-5:
        return p.copy()
    eul = Euler(
        (HEAD_PITCH_RAD * weight, HEAD_ROLL_RAD * weight, HEAD_YAW_RAD * weight), "XYZ"
    )
    return NECK_PIVOT + eul.to_matrix() @ (p - NECK_PIVOT)


def ensure_collection(name: str, parent=None) -> bpy.types.Collection:
    if name in bpy.data.collections:
        return bpy.data.collections[name]
    col = bpy.data.collections.new(name)
    if parent is None:
        bpy.context.scene.collection.children.link(col)
    else:
        parent.children.link(col)
    return col


def link_to_collection(obj: bpy.types.Object, col: bpy.types.Collection) -> None:
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    col.objects.link(obj)


def set_smooth(obj: bpy.types.Object) -> None:
    if obj.type != "MESH" or not obj.data.polygons:
        return
    vals = [True] * len(obj.data.polygons)
    obj.data.polygons.foreach_set("use_smooth", vals)
    obj.data.update()


def load_packed_image(path: str, colorspace: str = "sRGB") -> bpy.types.Image:
    name = os.path.basename(path)
    img = bpy.data.images.load(path, check_existing=True)
    img.name = name
    img.colorspace_settings.name = colorspace
    try:
        img.pack()
    except Exception:
        pass
    return img


# ---------------------------------------------------------------------------
# Sculpted Head & Upper Body from MakeHuman hm08 upper-body.obj
# ---------------------------------------------------------------------------
def build_sculpted_body(col: bpy.types.Collection) -> tuple[bpy.types.Object, list[Vector]]:
    bpy.ops.wm.obj_import(filepath=UPPER_BODY_OBJ)
    body = bpy.context.selected_objects[0]
    body.name = "Head_Body"
    link_to_collection(body, col)
    body.location = (0.0, 0.0, 0.0)
    body.rotation_euler = (0.0, 0.0, 0.0)
    body.scale = (1.0, 1.0, 1.0)

    me = body.data

    # Create frontal UV projection for the head/face/neck before tilting
    uv_layer = me.uv_layers.new(name="UVMap") if not me.uv_layers else me.uv_layers.active
    for poly in me.polygons:
        for li in poly.loop_indices:
            co = me.vertices[me.loops[li].vertex_index].co
            u = max(0.0, min(1.0, (co.x + 0.11) / 0.22))
            v = max(0.0, min(1.0, (co.z - 1.33) / 0.36))
            uv_layer.data[li].uv = (u, v)

    # Smooth anatomical sculpting in rest space -> youthful feminine likeness
    for vert in me.vertices:
        x, y, z = vert.co.x, vert.co.y, vert.co.z
        ax = abs(x)
        sx = 1.0 if x >= 0.0 else -1.0

        dx = dy = dz = 0.0

        # 1. Soften & slightly narrow jawline for delicate heart/oval feminine face
        if 1.425 < z < 1.565 and y < -0.02:
            jaw_z = math.exp(-((z - 1.472) / 0.036) ** 2)
            jaw_y = smoothstep(-0.02, -0.09, y)
            dx -= sx * ax * 0.085 * jaw_z * jaw_y
            # Subtle tapering of chin tip
            chin = math.exp(-((ax / 0.026) ** 2 + ((z - 1.436) / 0.022) ** 2))
            dz -= 0.0022 * chin
            dy += 0.0020 * chin  # gently tuck chin slightly back

        # 2. Gentle youthful fullness on cheeks (malar pads)
        cheek = math.exp(-(((ax - 0.041) / 0.025) ** 2 + ((z - 1.515) / 0.024) ** 2)) * smoothstep(-0.09, -0.145, y)
        dy -= 0.0030 * cheek
        dx += sx * 0.0012 * cheek

        # 3. Slim slightly feminine forehead/temples gracefully
        temple = math.exp(-(((ax - 0.068) / 0.026) ** 2 + ((z - 1.590) / 0.038) ** 2))
        dx -= sx * 0.0028 * temple

        # 4. Expressive almond eyes: gently lift upper lid & widen eye opening
        eye_x = math.exp(-((ax - 0.031) / 0.0145) ** 2)
        if 1.546 < z < 1.562 and y < -0.125:
            up_w = eye_x * math.exp(-((z - 1.551) / 0.0055) ** 2)
            dz += 0.0026 * up_w
            dy -= 0.0010 * up_w
        if 1.532 < z < 1.543 and y < -0.125:
            lo_w = eye_x * math.exp(-((z - 1.539) / 0.0040) ** 2)
            dz -= 0.0009 * lo_w
            # Gentle subtle aegyo-sal under-eye fullness
            aegyo = eye_x * math.exp(-((z - 1.5355) / 0.0030) ** 2)
            dy -= 0.0012 * aegyo

        # Soft brow lift slightly outward
        brow = math.exp(-(((ax - 0.034) / 0.020) ** 2 + ((z - 1.569) / 0.009) ** 2)) * smoothstep(-0.12, -0.15, y)
        dz += 0.0018 * brow

        # 5. Petite, delicate nose (narrower bridge & alar wings, gently rounded tip)
        if 1.495 < z < 1.552 and y < -0.135:
            nose_bridge = math.exp(-((ax / 0.014) ** 2 + ((z - 1.528) / 0.018) ** 2))
            dx -= sx * ax * 0.14 * nose_bridge
            dy += 0.0018 * nose_bridge  # delicate petite bridge
            nose_tip = math.exp(-((ax / 0.011) ** 2 + ((z - 1.508) / 0.010) ** 2))
            dy -= 0.0008 * nose_tip
            dz += 0.0012 * nose_tip  # tiny cute upturned tip
            alar = math.exp(-(((ax - 0.013) / 0.007) ** 2 + ((z - 1.505) / 0.008) ** 2))
            dx -= sx * 0.0016 * alar

        # 6. Softly shaped lips with gentle closed-mouth smile
        if 1.462 < z < 1.495 and y < -0.132:
            lip_x = math.exp(-((ax / 0.024) ** 2))
            corner = math.exp(-(((ax - 0.0205) / 0.0095) ** 2 + ((z - 1.4785) / 0.009) ** 2))
            # Lift mouth corners gently for warm soft smile
            dz += 0.0036 * corner
            dy += 0.0022 * corner
            # Slightly fuller lower lip & soft Cupid's bow center
            lower_lip = math.exp(-((ax / 0.015) ** 2 + ((z - 1.4735) / 0.0065) ** 2))
            dy -= 0.0018 * lower_lip
            upper_lip = math.exp(-((ax / 0.013) ** 2 + ((z - 1.4835) / 0.0055) ** 2))
            dy -= 0.0010 * upper_lip
            # Slight smile lift along the lip line
            dz += 0.0012 * lip_x * (ax / 0.020) ** 2

        # 7. Graceful feminine neck (slightly slimmer)
        if 1.355 < z < 1.445:
            neck_w = math.exp(-((z - 1.398) / 0.036) ** 2)
            dx -= sx * ax * 0.10 * neck_w
            dy -= (y + 0.008) * 0.08 * neck_w

        # 8. Softly rounded shoulders & hide bare arms completely inside chunky sweater sleeves
        if z < 1.355 and ax > 0.13:
            # Slightly pull bare arms inward so zero skin pokes through sweater sleeves
            dx -= sx * 0.010 * smoothstep(0.13, 0.22, ax)

        vert.co.x += dx
        vert.co.y += dy
        vert.co.z += dz

    # Save posed skull sample vertices (for snug hair cap offset)
    skull_rest_verts = [v.co.copy() for v in me.vertices if v.co.z > 1.465]

    # Apply smooth articulated head tilt to the mesh
    for vert in me.vertices:
        w = head_blend_weight(vert.co.z)
        if w > 0.0:
            vert.co = apply_head_tilt_point(vert.co, w)

    # Remove bare arm/lower-shoulder/torso vertices concealed inside the chunky sweater
    # (prevents any bare shoulder or T-pose arm skin from poking out at front/back/side!)
    bm = bmesh.new()
    bm.from_mesh(me)
    to_del = []
    for v in bm.verts:
        # Keep head, face, ears, neck, and upper neck base smoothly inside collar (zero collarbone skin tab!)
        if v.co.z < 1.345:
            to_del.append(v)
        elif abs(v.co.x) > 0.072 and v.co.z < 1.395:
            to_del.append(v)
    if to_del:
        bmesh.ops.delete(bm, geom=to_del, context="VERTS")
    bm.to_mesh(me)
    bm.free()

    me.update()
    set_smooth(body)

    # Smooth Subdivision Surface for silky continuous skin geometry
    sub = body.modifiers.new(name="Subsurf_Skin", type="SUBSURF")
    sub.levels = 2
    sub.render_levels = 2

    return body, skull_rest_verts


# ---------------------------------------------------------------------------
# Materials
# ---------------------------------------------------------------------------
def make_skin_material(tex_paths: dict[str, str]) -> bpy.types.Material:
    mat = bpy.data.materials.new("Mat_Skin")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (220, 0)
    out.location = (520, 0)

    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    tex_coord.location = (-780, 0)

    albedo_img = nt.nodes.new("ShaderNodeTexImage")
    albedo_img.image = load_packed_image(tex_paths["face_albedo"], "sRGB")
    albedo_img.location = (-420, 260)

    rough_img = nt.nodes.new("ShaderNodeTexImage")
    rough_img.image = load_packed_image(tex_paths["face_roughness"], "Non-Color")
    rough_img.location = (-420, -20)

    bump_img = nt.nodes.new("ShaderNodeTexImage")
    bump_img.image = load_packed_image(tex_paths["face_bump"], "Non-Color")
    bump_img.location = (-420, -300)

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.045
    bump.inputs["Distance"].default_value = 0.0008
    bump.location = (-80, -260)

    # Warm porcelain-peach SSS settings tuned for Blender 5.1 Random Walk
    bsdf.inputs["Subsurface Weight"].default_value = 0.34
    bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.38, 0.24)
    bsdf.inputs["Subsurface Scale"].default_value = 0.0075
    bsdf.inputs["Specular IOR Level"].default_value = 0.45
    bsdf.inputs["Coat Weight"].default_value = 0.08
    bsdf.inputs["Coat Roughness"].default_value = 0.32

    nt.links.new(tex_coord.outputs["UV"], albedo_img.inputs["Vector"])
    nt.links.new(tex_coord.outputs["UV"], rough_img.inputs["Vector"])
    nt.links.new(tex_coord.outputs["UV"], bump_img.inputs["Vector"])
    nt.links.new(albedo_img.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(rough_img.outputs["Color"], bsdf.inputs["Roughness"])
    nt.links.new(bump_img.outputs["Color"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_iris_material(tex_paths: dict[str, str]) -> bpy.types.Material:
    mat = bpy.data.materials.new("Mat_Eye_Iris")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    img = nt.nodes.new("ShaderNodeTexImage")
    img.image = load_packed_image(tex_paths["iris_brown"], "sRGB")
    img.extension = "EXTEND"

    bsdf.inputs["Roughness"].default_value = 0.22
    bsdf.inputs["Specular IOR Level"].default_value = 0.55
    bsdf.inputs["Coat Weight"].default_value = 0.65
    bsdf.inputs["Coat Roughness"].default_value = 0.04

    nt.links.new(tex_coord.outputs["UV"], img.inputs["Vector"])
    nt.links.new(img.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_cornea_material() -> bpy.types.Material:
    """Crystal-clear thin corneal sheen: Transparent + Fresnel Glossy, no cloudy pupil scatter."""
    mat = bpy.data.materials.new("Mat_Eye_Cornea")
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    mix = nt.nodes.new("ShaderNodeMixShader")
    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    gloss = nt.nodes.new("ShaderNodeBsdfGlossy")
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    ramp = nt.nodes.new("ShaderNodeValToRGB")

    transp.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    gloss.inputs["Color"].default_value = (1.0, 0.99, 0.98, 1.0)
    gloss.inputs["Roughness"].default_value = 0.012
    lw.inputs["Blend"].default_value = 0.18
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = (0.04, 0.04, 0.04, 1.0)
    ramp.color_ramp.elements[1].position = 1.0
    ramp.color_ramp.elements[1].color = (0.38, 0.38, 0.38, 1.0)

    nt.links.new(lw.outputs["Facing"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], mix.inputs["Fac"])
    nt.links.new(transp.outputs["BSDF"], mix.inputs[1])
    nt.links.new(gloss.outputs["BSDF"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    return mat


def make_caruncle_material() -> bpy.types.Material:
    mat = bpy.data.materials.new("Mat_Caruncle")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (0.68, 0.31, 0.30, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.22
    bsdf.inputs["Coat Weight"].default_value = 0.8
    bsdf.inputs["Coat Roughness"].default_value = 0.06
    return mat


def make_hair_material(
    name: str,
    base_rgb: tuple[float, float, float],
    tip_rgb: tuple[float, float, float],
    roughness: float = 0.34,
) -> bpy.types.Material:
    """Realistic glossy chestnut brown hair shader with root-to-tip & strand variation."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (360, 0)
    out.location = (660, 0)

    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-860, 0)

    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep.location = (-640, 160)

    # Fine longitudinal strand streaks along UV.x (across ribbon width)
    wave = nt.nodes.new("ShaderNodeTexWave")
    wave.wave_type = "BANDS"
    wave.bands_direction = "X"
    wave.inputs["Scale"].default_value = 46.0
    wave.inputs["Distortion"].default_value = 3.2
    wave.inputs["Detail"].default_value = 3.0
    wave.location = (-640, -140)

    ramp_root = nt.nodes.new("ShaderNodeValToRGB")
    ramp_root.location = (-360, 180)
    ramp_root.color_ramp.elements[0].position = 0.0
    ramp_root.color_ramp.elements[0].color = (*base_rgb, 1.0)
    ramp_root.color_ramp.elements[1].position = 0.88
    ramp_root.color_ramp.elements[1].color = (*tip_rgb, 1.0)

    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.blend_type = "MULTIPLY"
    mix.inputs["Factor"].default_value = 0.28
    mix.location = (-40, 140)

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.22
    bump.inputs["Distance"].default_value = 0.0012
    bump.location = (40, -160)

    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Anisotropic"].default_value = 0.62
    bsdf.inputs["Anisotropic Rotation"].default_value = 0.25
    bsdf.inputs["Specular IOR Level"].default_value = 0.42
    bsdf.inputs["Coat Weight"].default_value = 0.14
    bsdf.inputs["Coat Roughness"].default_value = 0.26
    bsdf.inputs["Sheen Weight"].default_value = 0.04
    bsdf.inputs["Sheen Roughness"].default_value = 0.55

    nt.links.new(tc.outputs["UV"], sep.inputs["Vector"])
    nt.links.new(tc.outputs["UV"], wave.inputs["Vector"])
    nt.links.new(sep.outputs["Y"], ramp_root.inputs["Fac"])
    nt.links.new(ramp_root.outputs["Color"], mix.inputs["A"])
    nt.links.new(wave.outputs["Color"], mix.inputs["B"])
    nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
    nt.links.new(wave.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_lash_material(name: str, rgb: tuple[float, float, float]) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*rgb, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.36
    bsdf.inputs["Specular IOR Level"].default_value = 0.45
    return mat


def make_knit_material(
    name: str,
    albedo_path: str,
    bump_path: str,
    rough_path: str | None,
    uv_scale: tuple[float, float] = (5.0, 5.0),
    bump_strength: float = 0.65,
) -> bpy.types.Material:
    """Dusty rose-pink chunky knitted sweater material with fuzzy wool sheen."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (380, 0)
    out.location = (680, 0)

    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-940, 0)
    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (uv_scale[0], uv_scale[1], 1.0)
    mapping.location = (-740, 0)

    albedo = nt.nodes.new("ShaderNodeTexImage")
    albedo.image = load_packed_image(albedo_path, "sRGB")
    albedo.location = (-460, 260)

    # Tune dusty rose-pink knit value/saturation for realistic soft cozy tone
    hsv = nt.nodes.new("ShaderNodeHueSaturation")
    hsv.inputs["Saturation"].default_value = 1.08
    hsv.inputs["Value"].default_value = 0.96
    hsv.location = (-160, 260)

    bump_tex = nt.nodes.new("ShaderNodeTexImage")
    bump_tex.image = load_packed_image(bump_path, "Non-Color")
    bump_tex.location = (-460, -260)

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = bump_strength
    bump.inputs["Distance"].default_value = 0.0045
    bump.location = (-80, -240)

    bsdf.inputs["Roughness"].default_value = 0.88
    bsdf.inputs["Specular IOR Level"].default_value = 0.28
    # Fuzzy mohair/wool halo characteristic of cozy knitted sweaters
    bsdf.inputs["Sheen Weight"].default_value = 0.72
    bsdf.inputs["Sheen Roughness"].default_value = 0.42
    bsdf.inputs["Sheen Tint"].default_value = (0.98, 0.84, 0.85, 1.0)

    nt.links.new(tc.outputs["UV"], mapping.inputs["Vector"])
    nt.links.new(mapping.outputs["Vector"], albedo.inputs["Vector"])
    nt.links.new(mapping.outputs["Vector"], bump_tex.inputs["Vector"])
    nt.links.new(albedo.outputs["Color"], hsv.inputs["Color"])
    nt.links.new(hsv.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(bump_tex.outputs["Color"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    if rough_path:
        rough_tex = nt.nodes.new("ShaderNodeTexImage")
        rough_tex.image = load_packed_image(rough_path, "Non-Color")
        rough_tex.location = (-460, 0)
        nt.links.new(mapping.outputs["Vector"], rough_tex.inputs["Vector"])
        nt.links.new(rough_tex.outputs["Color"], bsdf.inputs["Roughness"])

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


# ---------------------------------------------------------------------------
# Eyes, Eyelashes, Eyebrows
# ---------------------------------------------------------------------------
def build_eyes(
    col: bpy.types.Collection,
    mat_iris: bpy.types.Material,
    mat_cornea: bpy.types.Material,
    mat_caruncle: bpy.types.Material,
) -> list[bpy.types.Object]:
    created = []
    for side, center in (("L", EYE_L_CENTER), ("R", EYE_R_CENTER)):
        # Inner eyeball sphere with polar UV centered at -Y front pole
        bm = bmesh.new()
        bmesh.ops.create_uvsphere(bm, u_segments=48, v_segments=32, radius=EYE_RADIUS)
        uv_layer = bm.loops.layers.uv.new("UVMap")
        for f in bm.faces:
            for loop in f.loops:
                n = loop.vert.co.normalized()
                # Planar polar projection from -Y front hemisphere
                u = 0.5 + n.x * 0.48
                v = 0.5 + n.z * 0.48
                if n.y > 0.0:
                    # Rear hemisphere smoothly wraps to sclera edge
                    u = 0.02 if n.x < 0 else 0.98
                    v = 0.5
                loop[uv_layer].uv = (u, v)
        me = bpy.data.meshes.new(f"Eye_{side}_Mesh")
        bm.to_mesh(me)
        bm.free()
        eye_obj = bpy.data.objects.new(f"Eye_{side}", me)
        eye_obj.data.materials.append(mat_iris)
        set_smooth(eye_obj)
        link_to_collection(eye_obj, col)

        # Position in posed head space
        eye_obj.location = apply_head_tilt_point(center, 1.0)
        # Subtle gaze toward the selfie camera
        eye_obj.rotation_euler = Euler((HEAD_PITCH_RAD - 0.03, HEAD_ROLL_RAD, HEAD_YAW_RAD), "XYZ")
        created.append(eye_obj)

        # Outer glossy cornea shell with slight anterior bulge
        bm_c = bmesh.new()
        bmesh.ops.create_uvsphere(bm_c, u_segments=36, v_segments=24, radius=EYE_RADIUS * 1.032)
        for v in bm_c.verts:
            if v.co.y < -EYE_RADIUS * 0.65:
                v.co.y -= 0.00075 * math.exp(-((v.co.x ** 2 + v.co.z ** 2) / (0.0065 ** 2)))
        me_c = bpy.data.meshes.new(f"Cornea_{side}_Mesh")
        bm_c.to_mesh(me_c)
        bm_c.free()
        cornea = bpy.data.objects.new(f"Cornea_{side}", me_c)
        cornea.data.materials.append(mat_cornea)
        cornea.visible_shadow = False  # never cast opaque shadow onto iris/pupil
        set_smooth(cornea)
        cornea.location = eye_obj.location.copy()
        cornea.rotation_euler = eye_obj.rotation_euler.copy()
        link_to_collection(cornea, col)
        created.append(cornea)

        # Small inner tear-duct caruncle
        sx = 1.0 if side == "L" else -1.0
        car_pos = center + Vector((-sx * 0.0145, -0.0132, -0.0012))
        bm_t = bmesh.new()
        bmesh.ops.create_uvsphere(bm_t, u_segments=12, v_segments=8, radius=0.0022)
        me_t = bpy.data.meshes.new(f"Caruncle_{side}_Mesh")
        bm_t.to_mesh(me_t)
        bm_t.free()
        car = bpy.data.objects.new(f"Caruncle_{side}", me_t)
        car.scale = (1.1, 0.7, 0.85)
        car.data.materials.append(mat_caruncle)
        set_smooth(car)
        car.location = apply_head_tilt_point(car_pos, 1.0)
        car.rotation_euler = Euler((HEAD_PITCH_RAD, HEAD_ROLL_RAD, HEAD_YAW_RAD), "XYZ")
        link_to_collection(car, col)
        created.append(car)

    return created


def _add_tapered_strand(
    bm: bmesh.types.BMesh,
    pts: list[Vector],
    r_start: float,
    r_end: float,
    sides: int = 5,
) -> None:
    rings = []
    n = len(pts)
    for i, p in enumerate(pts):
        t = i / max(n - 1, 1)
        r = r_start * (1.0 - t) + r_end * t
        if i == 0:
            tan = (pts[1] - pts[0]).normalized()
        elif i == n - 1:
            tan = (pts[-1] - pts[-2]).normalized()
        else:
            tan = (pts[i + 1] - pts[i - 1]).normalized()
        up = Vector((0.0, 0.0, 1.0))
        if abs(tan.dot(up)) > 0.9:
            up = Vector((1.0, 0.0, 0.0))
        b1 = tan.cross(up).normalized()
        b2 = tan.cross(b1).normalized()
        ring = []
        for s in range(sides):
            ang = 2.0 * math.pi * s / sides
            v = bm.verts.new(p + (b1 * math.cos(ang) + b2 * math.sin(ang)) * r)
            ring.append(v)
        rings.append(ring)
    for i in range(n - 1):
        r0, r1 = rings[i], rings[i + 1]
        for s in range(sides):
            s1 = (s + 1) % sides
            bm.faces.new((r0[s], r0[s1], r1[s1], r1[s]))


def build_lashes_and_brows(
    col: bpy.types.Collection,
    mat_lash: bpy.types.Material,
    mat_brow: bpy.types.Material,
) -> list[bpy.types.Object]:
    created = []
    rng = np.random.default_rng(77)

    # Eyelashes (upper + lower curved delicate tapered strands)
    bm_l = bmesh.new()
    for side, center in (("L", EYE_L_CENTER), ("R", EYE_R_CENTER)):
        sx = 1.0 if side == "L" else -1.0
        # Upper lash line: 34 strands fanning subtly outward
        for i in range(34):
            t = i / 33.0  # 0 inner, 1 outer
            ang_x = (-0.82 + 1.68 * t) * sx
            base_x = center.x + math.sin(ang_x * 0.85) * 0.0155
            arch = math.sin(t * math.pi)
            base_z = center.z + 0.0046 + 0.0038 * arch - 0.0010 * (1.0 - t)
            base_y = center.y - 0.0148 + 0.0052 * (t - 0.48) ** 2 * 3.0

            length = 0.0048 + 0.0042 * math.sin(t * math.pi * 0.88) + 0.0018 * t
            curl_y = -length * 0.82
            curl_z = length * (0.48 + 0.16 * t)
            fan_x = sx * length * (t - 0.35) * 0.45

            p0 = Vector((base_x, base_y, base_z))
            p1 = p0 + Vector((fan_x * 0.35, curl_y * 0.48, curl_z * 0.25))
            p2 = p0 + Vector((fan_x * 0.78, curl_y * 0.85, curl_z * 0.70))
            p3 = p0 + Vector((fan_x, curl_y, curl_z * 1.12))
            pts = [apply_head_tilt_point(p, 1.0) for p in (p0, p1, p2, p3)]
            _add_tapered_strand(bm_l, pts, 0.00028, 0.00004, sides=4)

        # Lower lash line: 14 softer shorter strands
        for i in range(14):
            t = 0.15 + 0.78 * (i / 13.0)
            ang_x = (-0.75 + 1.55 * t) * sx
            base_x = center.x + math.sin(ang_x * 0.82) * 0.0148
            arch = math.sin(t * math.pi)
            base_z = center.z - 0.0038 - 0.0022 * arch
            base_y = center.y - 0.0146 + 0.0048 * (t - 0.48) ** 2 * 3.0
            length = 0.0026 + 0.0014 * arch
            p0 = Vector((base_x, base_y, base_z))
            p1 = p0 + Vector((sx * 0.0004, -length * 0.75, -length * 0.45))
            p2 = p0 + Vector((sx * 0.0008, -length * 0.95, -length * 0.78))
            pts = [apply_head_tilt_point(p, 1.0) for p in (p0, p1, p2)]
            _add_tapered_strand(bm_l, pts, 0.00018, 0.00003, sides=4)

    me_l = bpy.data.meshes.new("Eyelashes_Mesh")
    bm_l.to_mesh(me_l)
    bm_l.free()
    lash_obj = bpy.data.objects.new("Eyelashes", me_l)
    lash_obj.data.materials.append(mat_lash)
    set_smooth(lash_obj)
    link_to_collection(lash_obj, col)
    created.append(lash_obj)

    # Eyebrows: soft natural feminine straight-to-slightly-arched 3D strands
    bm_b = bmesh.new()
    for side in ("L", "R"):
        sx = 1.0 if side == "L" else -1.0
        for i in range(48):
            t = i / 47.0
            bx = sx * (0.0135 + t * 0.0365)
            # Soft feminine arch peaking around t=0.62
            bz_base = 1.5688 + 0.0032 * math.sin(t * math.pi * 0.88) - 0.0018 * (t ** 2.2)
            jitter_z = float(rng.uniform(-0.0020, 0.0020)) * (1.0 - 0.45 * t)
            by = -0.1518 + 0.0225 * ((abs(bx) - 0.012) ** 1.35) * 18.0
            p0 = Vector((bx, by, bz_base + jitter_z))
            dir_x = sx * float(rng.uniform(0.0042, 0.0068))
            dir_z = float(rng.uniform(0.0006, 0.0028)) * (1.0 - 1.15 * t)
            p1 = p0 + Vector((dir_x * 0.55, 0.0006, dir_z * 0.65))
            p2 = p0 + Vector((dir_x, 0.0014, dir_z))
            pts = [apply_head_tilt_point(p, 1.0) for p in (p0, p1, p2)]
            _add_tapered_strand(bm_b, pts, 0.00028, 0.00005, sides=4)

    me_b = bpy.data.meshes.new("Eyebrows_Mesh")
    bm_b.to_mesh(me_b)
    bm_b.free()
    brow_obj = bpy.data.objects.new("Eyebrows", me_b)
    brow_obj.data.materials.append(mat_brow)
    set_smooth(brow_obj)
    link_to_collection(brow_obj, col)
    created.append(brow_obj)

    return created


# ---------------------------------------------------------------------------
# Multi-Layered Wavy Chestnut Hair (Cap + Volume Locks + Bangs + Flyaways)
# ---------------------------------------------------------------------------
def _add_hair_ribbon(
    bm: bmesh.types.BMesh,
    uv_layer,
    spine_pts: list[Vector],
    widths: list[float],
    thick: float = 0.0024,
    out_hint: Vector | None = None,
    cross_segs: int = 5,
) -> None:
    """Build a gently arched, UV-mapped 3D hair ribbon lock with smooth volume."""
    n = len(spine_pts)
    rings = []
    for i, p in enumerate(spine_pts):
        t = i / max(n - 1, 1)
        w = widths[i]
        if i == 0:
            tan = (spine_pts[1] - spine_pts[0]).normalized()
        elif i == n - 1:
            tan = (spine_pts[-1] - spine_pts[-2]).normalized()
        else:
            tan = (spine_pts[i + 1] - spine_pts[i - 1]).normalized()

        if out_hint is None:
            out_dir = Vector((p.x, p.y + 0.02, 0.0))
            if out_dir.length < 1e-4:
                out_dir = Vector((0.0, 1.0, 0.0))
            else:
                out_dir.normalize()
        else:
            out_dir = out_hint.normalized()

        side = tan.cross(out_dir)
        if side.length < 1e-4:
            side = tan.cross(Vector((1.0, 0.0, 0.0)))
        side.normalize()
        normal = side.cross(tan).normalized()

        row = []
        for s in range(cross_segs):
            u = s / max(cross_segs - 1, 1)
            lat = (u - 0.5) * w
            # Gentle convex arch across ribbon width so light glides smoothly across locks
            arch = math.sin(u * math.pi) * thick * (1.0 - 0.55 * t)
            v = bm.verts.new(p + side * lat + normal * arch)
            row.append((v, u, t))
        rings.append(row)

    for i in range(n - 1):
        r0, r1 = rings[i], rings[i + 1]
        for s in range(cross_segs - 1):
            v00, u00, t00 = r0[s]
            v01, u01, t01 = r0[s + 1]
            v11, u11, t11 = r1[s + 1]
            v10, u10, t10 = r1[s]
            f = bm.faces.new((v00, v01, v11, v10))
            f.loops[0][uv_layer].uv = (u00, t00)
            f.loops[1][uv_layer].uv = (u01, t01)
            f.loops[2][uv_layer].uv = (u11, t11)
            f.loops[3][uv_layer].uv = (u10, t10)


def _hair_tilt_point(p: Vector, root_z: float) -> Vector:
    """Upper hair follows head tilt rigidly; lower cascading locks drape naturally toward gravity."""
    if p.z >= 1.505:
        return apply_head_tilt_point(p, 1.0)
    # Smooth gravity relaxation below jawline so long chest/back waves hang naturally
    g = smoothstep(1.505, 1.32, p.z)
    tilted = apply_head_tilt_point(p, 1.0)
    relaxed = Vector((p.x - 0.018 * g, p.y - 0.008 * g, p.z))
    return tilted.lerp(relaxed, g * 0.65)


def build_hair(
    col: bpy.types.Collection,
    mat_hair_main: bpy.types.Material,
    mat_hair_cap: bpy.types.Material,
    mat_hair_wisp: bpy.types.Material,
) -> list[bpy.types.Object]:
    created = []
    rng = np.random.default_rng(1234)

    # 1. Snug sculpted Hair Cap (prevents any bald gap at every camera angle)
    bm_cap = bmesh.new()
    bmesh.ops.create_uvsphere(bm_cap, u_segments=48, v_segments=32, radius=1.0)
    uv_cap = bm_cap.loops.layers.uv.new("UVMap")
    to_del = []
    for v in bm_cap.verts:
        nx, ny, nz = v.co.x, v.co.y, v.co.z
        # Cut open the face window (front -Y below forehead hairline)
        # Keep crown, back, sides, and nape smoothly covered
        if ny < -0.18 and nz < 0.42:
            to_del.append(v)
            continue
        if ny < -0.05 and nz < -0.15:
            to_del.append(v)
            continue
        if nz < -0.68:
            to_del.append(v)
            continue
        # Ellipsoid matched tightly outside skull volume
        px = nx * 0.088
        py = -0.050 + ny * 0.104
        pz = 1.568 + nz * 0.108
        # Slight extra airy crown height
        if nz > 0.3:
            pz += 0.010 * (nz - 0.3)
        # Pull gently forward near temples to frame hair roots
        if ny < 0.1 and abs(nx) > 0.65 and nz > 0.0:
            py -= 0.014 * (abs(nx) - 0.65)
        v.co = apply_head_tilt_point(Vector((px * 1.02, py, pz + 0.002)), 1.0)

    if to_del:
        bmesh.ops.delete(bm_cap, geom=to_del, context="VERTS")
    for f in bm_cap.faces:
        for loop in f.loops:
            p = loop.vert.co
            loop[uv_cap].uv = ((p.x + 0.1) * 5.0, (p.z - 1.45) * 4.0)
    me_cap = bpy.data.meshes.new("Hair_Cap_Mesh")
    bm_cap.to_mesh(me_cap)
    bm_cap.free()
    cap_obj = bpy.data.objects.new("Hair_Cap", me_cap)
    cap_obj.data.materials.append(mat_hair_cap)
    set_smooth(cap_obj)
    sub_c = cap_obj.modifiers.new("Subsurf", "SUBSURF")
    sub_c.levels = 1
    sub_c.render_levels = 1
    link_to_collection(cap_obj, col)
    created.append(cap_obj)

    # 2. Main Layered Wavy Chestnut Locks (back, sides, crown, & cascading right-shoulder front waves)
    bm_main = bmesh.new()
    uv_main = bm_main.loops.layers.uv.new("UVMap")

    # 2a. Dense Back & Side Draping Waves (covers 360 degrees cleanly)
    n_back = 42
    for i in range(n_back):
        t_ang = i / (n_back - 1)
        # Angle from left ear (+0.90) around back (pi) to right ear (-0.90)
        # Keep viewer's right / her left ear (+X) slightly tucked back so ear peeks out like reference!
        ang = math.radians(-105.0 + t_ang * 210.0)
        rad_x = 0.088 + float(rng.uniform(-0.004, 0.009))
        rad_y = 0.098 + float(rng.uniform(-0.004, 0.010))
        crown_z = 1.662 + float(rng.uniform(-0.010, 0.008))

        length = float(rng.uniform(0.36, 0.49))
        phase = float(rng.uniform(0.0, 2.0 * math.pi))
        wave_amp = float(rng.uniform(0.008, 0.017))
        wave_freq = float(rng.uniform(1.8, 2.8))
        base_w = float(rng.uniform(0.026, 0.044))

        pts = []
        widths = []
        steps = 16
        for s in range(steps):
            u = s / (steps - 1)
            # Arc from soft crown part down around skull into flowing S-waves
            if u < 0.25:
                f = u / 0.25
                rx = math.sin(ang) * rad_x * (0.28 + 0.72 * f)
                ry = -0.042 + math.cos(ang) * rad_y * (0.18 + 0.82 * f)
                rz = crown_z - f * 0.095
            else:
                f = (u - 0.25) / 0.75
                # Flare smoothly over shoulders & upper back sweater
                flare = 1.0 + 0.48 * smoothstep(0.0, 0.65, f)
                # Keep back hair behind sweater back (avoid clipping into torso!)
                sway_x = math.sin(f * wave_freq * math.pi + phase) * wave_amp * f
                sway_y = math.cos(f * wave_freq * math.pi + phase) * wave_amp * 0.75 * f
                rx = math.sin(ang) * rad_x * flare + sway_x
                ry = -0.042 + math.cos(ang) * rad_y * (1.0 + 0.36 * f) + sway_y
                if ry > 0.0:
                    ry += 0.045 * smoothstep(0.15, 0.75, f)
                rz = (crown_z - 0.095) - f * length
            pts.append(_hair_tilt_point(Vector((rx, ry, rz)), crown_z))
            root_taper = smoothstep(0.0, 0.20, u)
            widths.append(base_w * (0.28 + 0.72 * root_taper) * (0.72 + 0.42 * math.sin(u * math.pi * 0.88)) * (1.0 - 0.58 * u ** 2.2))

        out_hint = Vector((math.sin(ang), math.cos(ang), 0.15))
        _add_hair_ribbon(bm_main, uv_main, pts, widths, thick=0.0048, out_hint=out_hint, cross_segs=5)

    # 2b. Signature Thick Cascading Front Waves over HER RIGHT shoulder (viewer's LEFT, like reference.png!)
    for i in range(18):
        f_idx = i / 17.0
        base_x = -0.068 - 0.032 * f_idx + float(rng.uniform(-0.009, 0.009))
        base_y = -0.088 + float(rng.uniform(-0.012, 0.032))
        crown_z = 1.658 + float(rng.uniform(-0.010, 0.008))
        length = float(rng.uniform(0.38, 0.50))
        phase = float(rng.uniform(0.0, 2.0 * math.pi))
        base_w = float(rng.uniform(0.022, 0.038))

        pts = []
        widths = []
        steps = 18
        for s in range(steps):
            u = s / (steps - 1)
            if u < 0.28:
                f = u / 0.28
                px = -0.018 + (base_x + 0.018) * f
                py = -0.062 + (base_y + 0.062) * f - 0.018 * math.sin(f * math.pi)
                pz = crown_z - f * 0.125
            else:
                f = (u - 0.28) / 0.72
                # Sweep forward & gracefully inward across her right chest/sweater front!
                inward = 0.068 * smoothstep(0.15, 0.92, f)
                wave_x = math.sin(f * 2.4 * math.pi + phase) * 0.016 * f
                wave_y = math.cos(f * 2.2 * math.pi + phase) * 0.010 * f
                px = base_x + inward + wave_x
                # Stay cleanly in front of the dusty pink sweater surface!
                py = base_y - 0.115 * smoothstep(0.0, 0.62, f) + wave_y
                pz = (crown_z - 0.125) - f * length
            pts.append(_hair_tilt_point(Vector((px, py, pz)), crown_z))
            root_taper = smoothstep(0.0, 0.22, u)
            widths.append(base_w * (0.22 + 0.78 * root_taper) * (0.74 + 0.34 * math.sin(u * math.pi * 0.85)) * (1.0 - 0.65 * u ** 2.1))

        _add_hair_ribbon(bm_main, uv_main, pts, widths, thick=0.0044, out_hint=Vector((-0.5, -0.85, 0.1)), cross_segs=5)

    # 2c. Graceful Side Locks behind & beside HER LEFT ear (+X, viewer's right) leaving ear partly visible
    for i in range(12):
        f_idx = i / 11.0
        base_x = 0.076 + 0.016 * f_idx + float(rng.uniform(-0.006, 0.006))
        base_y = -0.025 + 0.045 * f_idx + float(rng.uniform(-0.008, 0.012))
        crown_z = 1.656 + float(rng.uniform(-0.008, 0.008))
        length = float(rng.uniform(0.35, 0.46))
        phase = float(rng.uniform(0.0, 2.0 * math.pi))
        base_w = float(rng.uniform(0.022, 0.036))

        pts = []
        widths = []
        steps = 16
        for s in range(steps):
            u = s / (steps - 1)
            if u < 0.28:
                f = u / 0.28
                px = 0.018 + (base_x - 0.018) * f
                py = -0.062 + (base_y + 0.062) * f
                pz = crown_z - f * 0.120
            else:
                f = (u - 0.28) / 0.72
                wave_x = math.sin(f * 2.2 * math.pi + phase) * 0.014 * f
                wave_y = math.cos(f * 2.0 * math.pi + phase) * 0.010 * f
                px = base_x + 0.045 * smoothstep(0.0, 0.8, f) + wave_x
                py = base_y - 0.032 * smoothstep(0.25, 0.9, f) + wave_y
                pz = (crown_z - 0.120) - f * length
            pts.append(_hair_tilt_point(Vector((px, py, pz)), crown_z))
            root_taper = smoothstep(0.0, 0.22, u)
            widths.append(base_w * (0.22 + 0.78 * root_taper) * (0.72 + 0.34 * math.sin(u * math.pi * 0.85)) * (1.0 - 0.62 * u ** 2.1))

        _add_hair_ribbon(bm_main, uv_main, pts, widths, thick=0.0040, out_hint=Vector((0.85, -0.35, 0.1)), cross_segs=5)

    me_main = bpy.data.meshes.new("Hair_Main_Locks_Mesh")
    bm_main.to_mesh(me_main)
    bm_main.free()
    hair_main = bpy.data.objects.new("Hair_Main_Locks", me_main)
    hair_main.data.materials.append(mat_hair_main)
    set_smooth(hair_main)
    sub_h = hair_main.modifiers.new("Subsurf", "SUBSURF")
    sub_h.levels = 1
    sub_h.render_levels = 1
    link_to_collection(hair_main, col)
    created.append(hair_main)

    # 3. Light Wispy See-Through Bangs + Delicate Face-Framing Side Wisps + Flyaways
    bm_w = bmesh.new()
    uv_w = bm_w.loops.layers.uv.new("UVMap")

    # 3a. Wispy forehead bangs (24 delicate curved strands tucked smoothly inside crown dome)
    for i in range(24):
        t = i / 23.0  # left (-X) to right (+X)
        start_x = -0.036 + t * 0.072 + float(rng.uniform(-0.0020, 0.0020))
        start_y = -0.068 - 0.012 * (1.0 - abs(t - 0.5) * 2.0)
        start_z = 1.662 + float(rng.uniform(-0.004, 0.003))
        # Slight playful diagonal sweep toward viewer's right (+X)
        sweep = 0.010 + 0.012 * (t - 0.5) + float(rng.uniform(-0.004, 0.004))
        drop = float(rng.uniform(0.072, 0.092)) - 0.006 * math.sin(t * math.pi)
        w0 = float(rng.uniform(0.0040, 0.0078))

        pts = []
        widths = []
        steps = 14
        for s in range(steps):
            u = s / (steps - 1)
            px = start_x + sweep * (u ** 1.3)
            # Arc forward cleanly over the curved forehead well clear of skin!
            py = start_y - 0.102 * math.sin(u * math.pi * 0.62) - 0.014 * u
            pz = start_z - drop * (u ** 1.25)
            pts.append(apply_head_tilt_point(Vector((px, py, pz)), 1.0))
            widths.append(w0 * (0.28 + 0.72 * smoothstep(0.0, 0.22, u)) * (1.0 - 0.80 * u ** 1.7))

        _add_hair_ribbon(bm_w, uv_w, pts, widths, thick=0.0014, out_hint=Vector((0.0, -1.0, 0.25)), cross_segs=3)

    # 3b. Longer sweeping face-framing tendrils (routed strictly OUTSIDE cheeks, eyes & jaw!)
    for side in (-1.0, 1.0):
        for i in range(8):
            fi = i / 7.0
            sx = side * (0.080 + fi * 0.014)
            sy = -0.052 + fi * 0.022
            sz = 1.638 - fi * 0.008
            length = float(rng.uniform(0.20, 0.28))
            w0 = float(rng.uniform(0.006, 0.012))
            pts = []
            widths = []
            steps = 15
            for s in range(steps):
                u = s / (steps - 1)
                # Keep clearly outside the cheekbones & eye corners (|x| >= 0.082..0.098)
                flare_out = side * (0.016 * math.sin(u * math.pi * 0.85) - 0.004 * smoothstep(0.7, 1.0, u))
                px = sx + flare_out
                py = sy - 0.052 * math.sin(u * math.pi * 0.65) - 0.018 * u
                pz = sz - length * u
                pts.append(_hair_tilt_point(Vector((px, py, pz)), sz))
                root_taper = smoothstep(0.0, 0.18, u)
                widths.append(w0 * (0.20 + 0.80 * root_taper) * (0.60 + 0.40 * math.sin(u * math.pi * 0.8)) * (1.0 - 0.78 * u ** 1.8))
            _add_hair_ribbon(bm_w, uv_w, pts, widths, thick=0.0018, out_hint=Vector((side * 0.75, -0.65, 0.15)), cross_segs=3)

    # 3c. Airy crown & silhouette flyaways (catch bright cafe window rim light!)
    for i in range(38):
        ang = math.radians(float(rng.uniform(-160.0, 160.0)))
        lift = float(rng.uniform(0.004, 0.014))
        rad_x = 0.088 + lift
        rad_y = 0.098 + lift
        sz = float(rng.uniform(1.615, 1.660))
        length = float(rng.uniform(0.16, 0.34))
        w0 = float(rng.uniform(0.0018, 0.0038))
        pts = []
        widths = []
        steps = 10
        phase = float(rng.uniform(0.0, 2.0 * math.pi))
        for s in range(steps):
            u = s / (steps - 1)
            px = math.sin(ang) * (rad_x * (0.65 + 0.55 * u)) + math.sin(u * 4.5 + phase) * 0.010 * u
            py = -0.045 + math.cos(ang) * (rad_y * (0.65 + 0.45 * u)) + math.cos(u * 4.0 + phase) * 0.008 * u
            pz = sz - length * u
            pts.append(_hair_tilt_point(Vector((px, py, pz)), sz))
            widths.append(w0 * (1.0 - 0.85 * u))
        _add_hair_ribbon(bm_w, uv_w, pts, widths, thick=0.0008, out_hint=Vector((math.sin(ang), math.cos(ang), 0.3)), cross_segs=3)

    me_w = bpy.data.meshes.new("Hair_Bangs_Wisps_Mesh")
    bm_w.to_mesh(me_w)
    bm_w.free()
    hair_wisp = bpy.data.objects.new("Hair_Bangs_Wisps", me_w)
    hair_wisp.data.materials.append(mat_hair_wisp)
    set_smooth(hair_wisp)
    link_to_collection(hair_wisp, col)
    created.append(hair_wisp)

    return created


# ---------------------------------------------------------------------------
# Dusty-Pink Chunky Ribbed Knitted Crew-Neck Sweater (with Selfie Arms!)
# ---------------------------------------------------------------------------
def build_sweater(
    col: bpy.types.Collection,
    mat_knit: bpy.types.Material,
    mat_rib: bpy.types.Material,
) -> list[bpy.types.Object]:
    created = []

    # 1. Relaxed Chunky Sweater Torso (smooth lofted elliptical tube with soft drape folds)
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    segs = 64
    rings_n = 28
    # z from 1.07 (below frame bottom) up to 1.372 (base of crew-neck collar)
    rings = []
    for r in range(rings_n):
        t = r / (rings_n - 1)  # 0 bottom hem, 1 neckline
        z = 1.06 + t * 0.312
        # Soft anatomical torso cross-section with gentle chest/shoulder fullness
        # Smoothly cap neck opening into collar band with zero shoulder gap
        if t < 0.72:
            rx = 0.176 + 0.036 * smoothstep(0.0, 0.72, t)
            ry = 0.118 + 0.018 * math.sin(t * math.pi * 0.9)
            cy = -0.022 - 0.014 * smoothstep(0.25, 0.75, t)
        else:
            u = (t - 0.72) / 0.28
            # Smoothly dome up into the crew-neck collar band
            rx = 0.212 * (1.0 - 0.61 * (u ** 1.35))
            ry = 0.132 * (1.0 - 0.45 * (u ** 1.25))
            cy = -0.036 + 0.022 * smoothstep(0.0, 1.0, u)

        ring = []
        for s in range(segs):
            ang = 2.0 * math.pi * s / segs  # 0 = +X, pi/2 = +Y(back), 3pi/2 = -Y(front)
            ca, sa = math.cos(ang), math.sin(ang)
            # Soft chest contour on front (-Y)
            chest_bump = 0.0
            if sa < 0.0:
                chest_bump = 0.018 * (-sa) * math.exp(-((t - 0.56) / 0.22) ** 2) * (0.65 + 0.35 * math.cos(2.0 * ang))
            # Organic soft knit drape folds
            fold = 0.0065 * math.sin(ang * 7.0 + t * 2.5) * (1.0 - 0.7 * t) + 0.004 * math.sin(ang * 13.0 - t * 3.0)
            px = ca * (rx + fold)
            py = cy + sa * (ry + chest_bump + fold * 0.8)
            pz = z - 0.014 * (1.0 - abs(ca)) * smoothstep(0.68, 1.0, t) * (-1.0 if sa < 0 else 0.35)
            # Subtle shoulder slope
            if t > 0.70:
                pz -= 0.018 * (abs(ca) ** 2) * smoothstep(0.70, 0.92, t)
            v = bm.verts.new(Vector((px, py, pz)))
            ring.append((v, s / segs, t))
        rings.append(ring)

    for r in range(rings_n - 1):
        r0, r1 = rings[r], rings[r + 1]
        for s in range(segs):
            s1 = (s + 1) % segs
            v00, u00, t00 = r0[s]
            v01, u01, t01 = r0[s1]
            v11, u11, t11 = r1[s1]
            v10, u10, t10 = r1[s]
            f = bm.faces.new((v00, v01, v11, v10))
            f.loops[0][uv_layer].uv = (u00, t00)
            f.loops[1][uv_layer].uv = (1.0 if s1 == 0 else u01, t01)
            f.loops[2][uv_layer].uv = (1.0 if s1 == 0 else u11, t11)
            f.loops[3][uv_layer].uv = (u10, t10)

    # Cap bottom edge so back/under views are solid
    bot_center = bm.verts.new(Vector((0.0, -0.02, 1.06)))
    for s in range(segs):
        s1 = (s + 1) % segs
        bm.faces.new((rings[0][s1][0], rings[0][s][0], bot_center))

    me_t = bpy.data.meshes.new("Sweater_Torso_Mesh")
    bm.to_mesh(me_t)
    bm.free()
    torso = bpy.data.objects.new("Sweater_Torso", me_t)
    torso.data.materials.append(mat_knit)
    set_smooth(torso)
    sub_t = torso.modifiers.new("Subsurf", "SUBSURF")
    sub_t.levels = 1
    sub_t.render_levels = 1
    link_to_collection(torso, col)
    created.append(torso)

    # 2. Chunky Ribbed Crew-Neck Collar Band
    bm_col = bmesh.new()
    uv_col = bm_col.loops.layers.uv.new("UVMap")
    u_segs, v_segs = 56, 18
    c_rings = []
    for i in range(u_segs):
        u = i / u_segs
        ang = 2.0 * math.pi * u
        ca, sa = math.cos(ang), math.sin(ang)
        cx = ca * 0.082
        cy = -0.015 + sa * 0.072
        cz = 1.370 - 0.018 * max(0.0, -sa) + 0.008 * max(0.0, sa)
        center = Vector((cx, cy, cz))
        out_dir = Vector((ca, sa, 0.0)).normalized()
        up_dir = Vector((0.0, 0.0, 1.0))
        row = []
        for j in range(v_segs):
            v = j / v_segs
            vang = 2.0 * math.pi * v
            # Slightly taller vertical ribbed band
            r_out = 0.0175
            r_up = 0.0255
            pt = center + out_dir * (math.cos(vang) * r_out) + up_dir * (math.sin(vang) * r_up)
            vert = bm_col.verts.new(pt)
            row.append((vert, u, v))
        c_rings.append(row)
    for i in range(u_segs):
        i1 = (i + 1) % u_segs
        for j in range(v_segs):
            j1 = (j + 1) % v_segs
            v00, u00, w00 = c_rings[i][j]
            v01, u01, w01 = c_rings[i1][j]
            v11, u11, w11 = c_rings[i1][j1]
            v10, u10, w10 = c_rings[i][j1]
            f = bm_col.faces.new((v00, v01, v11, v10))
            f.loops[0][uv_col].uv = (u00, w00)
            f.loops[1][uv_col].uv = (1.0 if i1 == 0 else u01, w01)
            f.loops[2][uv_col].uv = (1.0 if i1 == 0 else u11, w11)
            f.loops[3][uv_col].uv = (u10, w10)
    me_col = bpy.data.meshes.new("Sweater_Collar_Mesh")
    bm_col.to_mesh(me_col)
    bm_col.free()
    collar = bpy.data.objects.new("Sweater_Collar", me_col)
    collar.data.materials.append(mat_rib)
    set_smooth(collar)
    link_to_collection(collar, col)
    created.append(collar)

    # 3. Chunky Relaxed Knitted Sleeves extending forward toward the selfie camera!
    for side in (-1.0, 1.0):
        name = "Sweater_Sleeve_R" if side < 0 else "Sweater_Sleeve_L"
        bm_s = bmesh.new()
        uv_s = bm_s.loops.layers.uv.new("UVMap")

        # Bezier-like smooth centerline extending from dropped shoulder forward toward -Y
        # Right sleeve (viewer's left) reaches slightly closer & higher, matching reference.png!
    # Rounded shoulder anchor inside torso so sleeves join torso cleanly from all angles!
        if side < 0:
            ctrl = [
                Vector((-0.095, -0.020, 1.320)),
                Vector((-0.185, -0.055, 1.298)),
                Vector((-0.228, -0.175, 1.258)),
                Vector((-0.220, -0.325, 1.242)),
                Vector((-0.205, -0.455, 1.244)),
            ]
        else:
            ctrl = [
                Vector((0.095, -0.020, 1.320)),
                Vector((0.185, -0.055, 1.296)),
                Vector((0.224, -0.170, 1.248)),
                Vector((0.212, -0.318, 1.224)),
                Vector((0.195, -0.435, 1.216)),
            ]

        # Sample smooth spline via Catmull-Rom / polynomial blending
        def eval_curve(t: float) -> Vector:
            p = [Vector(c) for c in ctrl]
            # De Casteljau degree-4 Bezier
            while len(p) > 1:
                p = [p[k].lerp(p[k + 1], t) for k in range(len(p) - 1)]
            return p[0]

        n_len = 36
        n_rad = 36
        s_rings = []
        for i in range(n_len):
            t = i / (n_len - 1)
            c = eval_curve(t)
            c_prev = eval_curve(max(0.0, t - 0.02))
            c_next = eval_curve(min(1.0, t + 0.02))
            tan = (c_next - c_prev).normalized()
            up = Vector((0.0, 0.0, 1.0))
            b1 = tan.cross(up).normalized()
            b2 = b1.cross(tan).normalized()

            # Chunky knit radius with soft natural folds (NOT puffy rings!)
            base_r = 0.072 * (1.0 - 0.14 * t) + 0.005 * math.sin(t * math.pi)
            bunch = 0.0026 * math.sin(t * 7.0 * math.pi) * smoothstep(0.16, 0.40, t) * (1.0 - 0.55 * smoothstep(0.85, 1.0, t))
            if t > 0.88:
                # Slight taper into ribbed cuff
                base_r -= 0.009 * smoothstep(0.88, 1.0, t)

            row = []
            for j in range(n_rad):
                u = j / n_rad
                ang = 2.0 * math.pi * u
                wrinkle = 0.0018 * math.sin(ang * 5.0 + t * 12.0)
                r = base_r + bunch + wrinkle
                # Slight natural vertical oval fullness
                pt = c + b1 * (math.cos(ang) * r) + b2 * (math.sin(ang) * r * 1.05)
                v = bm_s.verts.new(pt)
                row.append((v, u, t))
            s_rings.append(row)

        for i in range(n_len - 1):
            r0, r1 = s_rings[i], s_rings[i + 1]
            for j in range(n_rad):
                j1 = (j + 1) % n_rad
                v00, u00, t00 = r0[j]
                v01, u01, t01 = r0[j1]
                v11, u11, t11 = r1[j1]
                v10, u10, t10 = r1[j]
                f = bm_s.faces.new((v00, v01, v11, v10))
                f.loops[0][uv_s].uv = (u00, t00 * 1.25)
                f.loops[1][uv_s].uv = (1.0 if j1 == 0 else u01, t01 * 1.25)
                f.loops[2][uv_s].uv = (1.0 if j1 == 0 else u11, t11 * 1.25)
                f.loops[3][uv_s].uv = (u10, t10 * 1.25)

        # Rounded closed cuff cap so diagnostic views show no hollow sleeve hole
        end_c = eval_curve(1.0)
        cap_v = bm_s.verts.new(end_c + Vector((0.0, -0.012, 0.0)))
        for j in range(n_rad):
            j1 = (j + 1) % n_rad
            bm_s.faces.new((s_rings[-1][j][0], s_rings[-1][j1][0], cap_v))

        me_s = bpy.data.meshes.new(f"{name}_Mesh")
        bm_s.to_mesh(me_s)
        bm_s.free()
        slv = bpy.data.objects.new(name, me_s)
        slv.data.materials.append(mat_knit)
        set_smooth(slv)
        sub_s = slv.modifiers.new("Subsurf", "SUBSURF")
        sub_s.levels = 1
        sub_s.render_levels = 1
        link_to_collection(slv, col)
        created.append(slv)

    return created


# ---------------------------------------------------------------------------
# Subtle Out-of-Focus Cafe Background (Visible in Beauty View Only)
# ---------------------------------------------------------------------------
def build_cafe_environment(col: bpy.types.Collection) -> list[bpy.types.Object]:
    created = []

    def simple_mat(name: str, rgba: tuple, rough: float = 0.6, emission: float = 0.0):
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        bsdf = m.node_tree.nodes.get("Principled BSDF")
        bsdf.inputs["Base Color"].default_value = rgba
        bsdf.inputs["Roughness"].default_value = rough
        if emission > 0.0:
            bsdf.inputs["Emission Color"].default_value = rgba
            bsdf.inputs["Emission Strength"].default_value = emission
        return m

    mat_wall = simple_mat("Mat_Cafe_Wall", (0.86, 0.80, 0.72, 1.0), rough=0.88)
    mat_wood = simple_mat("Mat_Cafe_Wood", (0.48, 0.30, 0.16, 1.0), rough=0.48)
    mat_wood_dark = simple_mat("Mat_Cafe_Wood_Dark", (0.28, 0.17, 0.10, 1.0), rough=0.55)
    mat_win = simple_mat("Mat_Cafe_WindowGlow", (1.0, 0.98, 0.93, 1.0), rough=0.1, emission=4.2)
    mat_leaf = simple_mat("Mat_Cafe_Leaf", (0.24, 0.42, 0.18, 1.0), rough=0.52)
    mat_pot = simple_mat("Mat_Cafe_Pot", (0.76, 0.71, 0.65, 1.0), rough=0.72)
    mat_flower = simple_mat("Mat_Cafe_Flower", (0.96, 0.94, 0.89, 1.0), rough=0.5)

    # Back cafe wall
    bpy.ops.mesh.primitive_plane_add(size=6.0, location=(0.0, 1.85, 1.65), rotation=(math.pi / 2, 0.0, 0.0))
    wall = bpy.context.active_object
    wall.name = "Cafe_Back_Wall"
    wall.data.materials.append(mat_wall)
    link_to_collection(wall, col)
    created.append(wall)

    # Bright sunlit window panel on viewer's left (-X)
    bpy.ops.mesh.primitive_plane_add(size=1.8, location=(-1.25, 1.25, 1.85), rotation=(math.pi / 2, 0.0, -0.45))
    win = bpy.context.active_object
    win.name = "Cafe_Window_Light"
    win.scale = (0.95, 1.2, 1.0)
    win.data.materials.append(mat_win)
    link_to_collection(win, col)
    created.append(win)

    # Wooden cafe chair back behind her right shoulder (-X)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(-0.18, 0.28, 1.33))
    chair = bpy.context.active_object
    chair.name = "Cafe_Chair_Back"
    chair.scale = (0.28, 0.025, 0.065)
    chair.rotation_euler = (0.08, -0.05, 0.22)
    chair.data.materials.append(mat_wood)
    link_to_collection(chair, col)
    created.append(chair)

    # Cafe wooden table edge (right side)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.55, 0.55, 1.26))
    table = bpy.context.active_object
    table.name = "Cafe_Table_Right"
    table.scale = (0.52, 0.42, 0.022)
    table.rotation_euler = (0.0, 0.0, -0.18)
    table.data.materials.append(mat_wood)
    link_to_collection(table, col)
    created.append(table)

    # Wooden shelf/counter backdrop on viewer's right (+X)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.95, 1.65, 1.72))
    shelf = bpy.context.active_object
    shelf.name = "Cafe_Counter_Shelf"
    shelf.scale = (0.85, 0.16, 0.025)
    shelf.data.materials.append(mat_wood_dark)
    link_to_collection(shelf, col)
    created.append(shelf)

    # Soft blurred leafy indoor plant near left window
    bpy.ops.mesh.primitive_cylinder_add(radius=0.11, depth=0.22, location=(-0.68, 1.05, 1.36))
    pot = bpy.context.active_object
    pot.name = "Cafe_Plant_Pot"
    pot.data.materials.append(mat_pot)
    link_to_collection(pot, col)
    created.append(pot)

    rng = np.random.default_rng(911)
    for i in range(18):
        ang = float(rng.uniform(0.0, 2.0 * math.pi))
        rad = float(rng.uniform(0.04, 0.22))
        lz = float(rng.uniform(1.48, 1.92))
        bpy.ops.mesh.primitive_uv_sphere_add(
            segments=10, ring_count=6, radius=float(rng.uniform(0.055, 0.095)),
            location=(-0.68 + math.cos(ang) * rad, 1.05 + math.sin(ang) * rad, lz),
        )
        leaf = bpy.context.active_object
        leaf.name = f"Cafe_Leaf_{i:02d}"
        leaf.scale = (1.15, 0.35, 0.65)
        leaf.rotation_euler = (float(rng.uniform(-0.6, 0.6)), float(rng.uniform(-0.6, 0.6)), ang)
        leaf.data.materials.append(mat_leaf)
        set_smooth(leaf)
        link_to_collection(leaf, col)
        created.append(leaf)

    # Small flower vase suggestion on right table
    for i in range(6):
        ang = i * (2.0 * math.pi / 6.0)
        bpy.ops.mesh.primitive_uv_sphere_add(
            segments=8, ring_count=6, radius=0.022,
            location=(0.56 + math.cos(ang) * 0.045, 0.58 + math.sin(ang) * 0.035, 1.44 + (i % 2) * 0.03),
        )
        fl = bpy.context.active_object
        fl.name = f"Cafe_Flower_{i:02d}"
        fl.data.materials.append(mat_flower)
        set_smooth(fl)
        link_to_collection(fl, col)
        created.append(fl)

    return created


# ---------------------------------------------------------------------------
# Lighting, Cameras & Render Settings
# ---------------------------------------------------------------------------
def add_area_light(
    col: bpy.types.Collection,
    name: str,
    location: tuple[float, float, float],
    target: tuple[float, float, float],
    energy: float,
    size: float,
    color: tuple[float, float, float],
) -> bpy.types.Object:
    ldata = bpy.data.lights.new(name=name, type="AREA")
    ldata.energy = energy
    ldata.size = size
    ldata.color = color
    lobj = bpy.data.objects.new(name, ldata)
    lobj.location = location
    direction = Vector(target) - Vector(location)
    lobj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    link_to_collection(lobj, col)
    return lobj


def setup_world_and_lighting(col: bpy.types.Collection) -> None:
    scene = bpy.context.scene
    world = bpy.data.worlds.new("Cafe_World")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    bg = nt.nodes.get("Background")
    bg.inputs["Color"].default_value = (0.72, 0.67, 0.62, 1.0)
    bg.inputs["Strength"].default_value = 0.36

    head_target = tuple(apply_head_tilt_point(Vector((0.0, -0.10, 1.50)), 1.0))

    # Bright soft daylight window key from upper-left (-X)
    add_area_light(
        col, "Light_Window_Key", (-1.15, -0.85, 2.05), head_target,
        energy=56.0, size=1.35, color=(1.0, 0.95, 0.89),
    )
    # Soft warm bounce fill in front so eyes catch bright luminous window catchlights!
    add_area_light(
        col, "Light_Front_Fill", (0.35, -1.25, 1.62), head_target,
        energy=16.0, size=0.88, color=(1.0, 0.92, 0.86),
    )
    # Gentle warm rim/back light behind-right to outline chestnut waves & pink yarn halo
    add_area_light(
        col, "Light_Hair_Rim", (0.85, 0.85, 2.15), (0.0, -0.02, 1.54),
        energy=26.0, size=0.95, color=(1.0, 0.89, 0.78),
    )
    # Soft cool-neutral back-left rim light separating right shoulder & hair
    add_area_light(
        col, "Light_Window_Rim", (-0.95, 0.72, 1.85), (-0.05, -0.02, 1.48),
        energy=30.0, size=1.20, color=(0.95, 0.97, 1.0),
    )


def create_camera(
    col: bpy.types.Collection,
    name: str,
    location: tuple[float, float, float],
    target: tuple[float, float, float],
    lens: float = 40.0,
    use_dof: bool = False,
    fstop: float = 2.4,
) -> bpy.types.Object:
    cdata = bpy.data.cameras.new(name)
    cdata.lens = lens
    cdata.clip_start = 0.05
    cdata.clip_end = 25.0
    if use_dof:
        cdata.dof.use_dof = True
        cdata.dof.focus_distance = (Vector(target) - Vector(location)).length
        cdata.dof.aperture_fstop = fstop
    cam = bpy.data.objects.new(name, cdata)
    cam.location = location
    direction = Vector(target) - Vector(location)
    cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    link_to_collection(cam, col)
    return cam


def configure_render_engine(samples: int) -> None:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.025
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 3
    scene.cycles.transmission_bounces = 4
    scene.cycles.transparent_max_bounces = 4
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 3
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"

    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Base Contrast"
    except Exception:
        scene.view_settings.look = "None"
    scene.view_settings.exposure = -0.35


def measure_character_bounds(col: bpy.types.Collection) -> dict:
    depsgraph = bpy.context.evaluated_depsgraph_get()
    mins = Vector((1e9, 1e9, 1e9))
    maxs = Vector((-1e9, -1e9, -1e9))
    base_verts = 0
    eval_verts = 0
    objs = []
    for obj in col.objects:
        if obj.type != "MESH":
            continue
        objs.append(obj.name)
        base_verts += len(obj.data.vertices)
        ev = obj.evaluated_get(depsgraph)
        me = ev.to_mesh()
        eval_verts += len(me.vertices)
        for corner in obj.bound_box:
            wc = obj.matrix_world @ Vector(corner)
            mins.x = min(mins.x, wc.x)
            mins.y = min(mins.y, wc.y)
            mins.z = min(mins.z, wc.z)
            maxs.x = max(maxs.x, wc.x)
            maxs.y = max(maxs.y, wc.y)
            maxs.z = max(maxs.z, wc.z)
        ev.to_mesh_clear()
    return {
        "objects": sorted(objs),
        "baseVertices": base_verts,
        "evaluatedVertices": eval_verts,
        "boundsMin": [round(mins.x, 4), round(mins.y, 4), round(mins.z, 4)],
        "boundsMax": [round(maxs.x, 4), round(maxs.y, 4), round(maxs.z, 4)],
    }


def render_view(cam: bpy.types.Object, filepath: str, width: int, height: int) -> None:
    scene = bpy.context.scene
    scene.camera = cam
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.filepath = filepath
    bpy.ops.render.render(write_still=True)


def main() -> None:
    os.makedirs(RENDER_DIR, exist_ok=True)
    tex_paths = generate_textures.generate_all(TEX_DIR)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    col_char = ensure_collection("Character")
    col_cafe = ensure_collection("Cafe_Env")
    col_rig = ensure_collection("Lights_And_Cameras")

    # Build materials
    mat_skin = make_skin_material(tex_paths)
    mat_iris = make_iris_material(tex_paths)
    mat_cornea = make_cornea_material()
    mat_caruncle = make_caruncle_material()
    mat_hair_main = make_hair_material(
        "Mat_Hair_Main", (0.026, 0.012, 0.007), (0.088, 0.042, 0.023), roughness=0.31
    )
    mat_hair_cap = make_hair_material(
        "Mat_Hair_Cap", (0.020, 0.009, 0.005), (0.048, 0.022, 0.012), roughness=0.44
    )
    mat_hair_wisp = make_hair_material(
        "Mat_Hair_Wisps", (0.032, 0.015, 0.008), (0.115, 0.056, 0.030), roughness=0.29
    )
    mat_lash = make_lash_material("Mat_Eyelashes", (0.038, 0.020, 0.014))
    mat_brow = make_lash_material("Mat_Eyebrows", (0.145, 0.088, 0.058))
    mat_knit = make_knit_material(
        "Mat_Sweater_Knit",
        tex_paths["knit_albedo"],
        tex_paths["knit_bump"],
        tex_paths["knit_roughness"],
        uv_scale=(4.2, 3.6),
        bump_strength=0.68,
    )
    mat_rib = make_knit_material(
        "Mat_Sweater_Rib",
        tex_paths["knit_rib_albedo"],
        tex_paths["knit_rib_bump"],
        None,
        uv_scale=(4.5, 1.4),
        bump_strength=0.78,
    )

    # Build character geometry
    body, _ = build_sculpted_body(col_char)
    body.data.materials.append(mat_skin)
    build_eyes(col_char, mat_iris, mat_cornea, mat_caruncle)
    build_lashes_and_brows(col_char, mat_lash, mat_brow)
    build_hair(col_char, mat_hair_main, mat_hair_cap, mat_hair_wisp)
    build_sweater(col_char, mat_knit, mat_rib)

    # Build subtle cafe background & lights
    build_cafe_environment(col_cafe)
    setup_world_and_lighting(col_rig)

    # Cameras
    face_focus = tuple(apply_head_tilt_point(Vector((0.0, -0.135, 1.535)), 1.0))
    beauty_target = (0.0, -0.08, 1.45)
    cam_beauty = create_camera(
        col_rig, "Cam_Beauty", (0.0, -0.78, 1.50), beauty_target, lens=38.0, use_dof=True, fstop=2.2
    )
    cam_beauty.data.dof.focus_distance = (Vector(face_focus) - Vector((0.0, -0.78, 1.50))).length

    diag_target = (0.0, -0.10, 1.39)
    dist = 1.42
    cam_front = create_camera(col_rig, "Cam_Front", (0.0, -dist, 1.43), diag_target, lens=50.0)
    cam_3q = create_camera(
        col_rig, "Cam_ThreeQuarter", (dist * 0.707, -dist * 0.707, 1.44), diag_target, lens=50.0
    )
    # Place side camera on +X (her left ear / readable profile side!)
    cam_side = create_camera(col_rig, "Cam_Side", (dist, -0.08, 1.44), diag_target, lens=50.0)
    cam_back = create_camera(col_rig, "Cam_Back", (0.0, dist, 1.44), diag_target, lens=50.0)
    cam_close = create_camera(
        col_rig, "Cam_Closeup", (0.0, -0.44, 1.53), face_focus, lens=55.0
    )

    bpy.context.scene.camera = cam_beauty

    samples = 12 if IS_PREVIEW else 32
    configure_render_engine(samples=samples)

    # Pack generated textures and save character.blend BEFORE rendering
    try:
        bpy.ops.file.pack_all()
    except Exception as e:
        print("Warning pack_all:", e)

    bpy.ops.wm.save_as_mainfile(filepath=BLEND_PATH)
    print(f"Saved {BLEND_PATH}")

    # Reopen saved scene to verify portability before rendering
    bpy.ops.wm.open_mainfile(filepath=BLEND_PATH)
    configure_render_engine(samples=samples)

    scene = bpy.context.scene
    col_char = bpy.data.collections["Character"]
    col_cafe = bpy.data.collections["Cafe_Env"]

    stats = measure_character_bounds(col_char)
    print("Character stats:", json.dumps(stats, indent=2))

    # 1. Beauty render (with cafe suggestion visible)
    col_cafe.hide_render = False
    bw, bh = (480, 520) if IS_PREVIEW else (960, 1040)
    render_view(bpy.data.objects["Cam_Beauty"], os.path.join(RENDER_DIR, "beauty.png"), bw, bh)

    # 2. Diagnostic views (plain warm-neutral background, EXACT same character geometry/materials)
    col_cafe.hide_render = True
    old_bg_col = tuple(scene.world.node_tree.nodes["Background"].inputs["Color"].default_value)
    old_bg_str = float(scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value)
    scene.world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.76, 0.75, 0.74, 1.0)
    scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.85

    dw = 384 if IS_PREVIEW else 768
    render_view(bpy.data.objects["Cam_Front"], os.path.join(RENDER_DIR, "front.png"), dw, dw)
    render_view(bpy.data.objects["Cam_ThreeQuarter"], os.path.join(RENDER_DIR, "three-quarter.png"), dw, dw)
    render_view(bpy.data.objects["Cam_Side"], os.path.join(RENDER_DIR, "side.png"), dw, dw)
    render_view(bpy.data.objects["Cam_Back"], os.path.join(RENDER_DIR, "back.png"), dw, dw)

    if IS_PREVIEW:
        render_view(bpy.data.objects["Cam_Closeup"], os.path.join(RENDER_DIR, "preview_closeup.png"), 512, 512)

    # Restore cafe visibility & save report
    col_cafe.hide_render = False
    scene.world.node_tree.nodes["Background"].inputs["Color"].default_value = old_bg_col
    scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value = old_bg_str

    if not IS_PREVIEW:
        report = {
            "blenderVersion": bpy.app.version_string,
            "renderEngine": scene.render.engine,
            "renderDevice": scene.cycles.device,
            "samples": samples,
            "denoiser": scene.cycles.denoiser,
            "colorManagement": {
                "viewTransform": scene.view_settings.view_transform,
                "look": scene.view_settings.look,
                "exposure": round(float(scene.view_settings.exposure), 3),
            },
            "characterObjects": stats["objects"],
            "characterBoundsMeters": {
                "min": stats["boundsMin"],
                "max": stats["boundsMax"],
            },
            "baseMeshVertices": stats["baseVertices"],
            "evaluatedMeshVertices": stats["evaluatedVertices"],
            "generatedTextures": [
                {"name": os.path.basename(v), "description": k} for k, v in sorted(tex_paths.items())
            ],
            "renders": [
                {"file": "renders/beauty.png", "width": 960, "height": 1040, "background": "cafe suggestion"},
                {"file": "renders/front.png", "width": 768, "height": 768, "background": "plain warm neutral"},
                {"file": "renders/three-quarter.png", "width": 768, "height": 768, "background": "plain warm neutral"},
                {"file": "renders/side.png", "width": 768, "height": 768, "background": "plain warm neutral"},
                {"file": "renders/back.png", "width": 768, "height": 768, "background": "plain warm neutral"},
            ],
            "limitations": [
                "Hair is constructed from multi-layered curved tapered ribbon meshes rather than Blender Hair Curves particle simulation.",
                "Sweater sleeves terminate in rounded closed knit cuffs near the foreground edges rather than sculpted bare hands/fingers (hands are out of frame in the reference photo).",
                "Facial likeness, side/back skull contour, back hair drapes, and rear sweater geometry are procedural approximations/inferences from a single frontal reference photo.",
                "Cafe background is a simple soft-focus geometric suggestion for depth and lighting rather than a detailed architectural interior.",
                "Diagnostic views hide the Cafe_Env collection and use a plain world background while keeping identical character geometry and materials.",
            ],
        }
        with open(REPORT_PATH, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"Wrote {REPORT_PATH}")


if __name__ == "__main__":
    main()
