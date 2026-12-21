"""簡素なカフェ (実ジオメトリ・被写界深度でぼかす)、光、カメラ"""
import bpy, math, numpy as np
from mathutils import Vector, Matrix
import mats
from head import EYE
EXPOSURE = .12
F_PX, W, HH = 1587., 1205, 1306       # 写真から逆算した焦点距離[px]
def aim(o, tgt): o.rotation_euler = (Vector(tgt) - o.location).to_track_quat('-Z', 'Y').to_euler()

def box(name, c, s, col, m):
    x, y, z = (k / 2 for k in s); V = [(a * x, b * y, d * z) for a in (-1, 1) for b in (-1, 1) for d in (-1, 1)]
    me = bpy.data.meshes.new(name); me.from_pydata(V, [], [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]); me.update()
    o = bpy.data.objects.new(name, me); o.location = c; col.objects.link(o); me.materials.append(m)
    b = o.modifiers.new('Bevel', 'BEVEL'); b.width = min(s) * .12; b.segments = 2; return o
def cyl(name, c, r, h, col, m, r2=None, n=28):
    r2 = r if r2 is None else r2; V = []
    for z, q in ((-h / 2, r), (h / 2, r2)): V += [(q * math.cos(2 * math.pi * i / n), q * math.sin(2 * math.pi * i / n), z) for i in range(n)]
    F = [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)] + [tuple(reversed(range(n))), tuple(range(n, 2 * n))]
    me = bpy.data.meshes.new(name); me.from_pydata(V, [], F); me.update(); o = bpy.data.objects.new(name, me); o.location = c; col.objects.link(o); me.materials.append(m); return o
def leaves(name, cen, spread, n, size, col, m, seed):
    rng = np.random.default_rng(seed); V, F = [], []
    prof = [(0, 0), (.3, .32), (.65, .36), (1, 0)]
    for i in range(n):
        p = np.array(cen) + rng.normal(0, 1, 3) * spread; d = rng.normal(0, 1, 3); d[2] -= .3; d /= np.linalg.norm(d); s = np.cross(d, rng.normal(0, 1, 3)); s /= np.linalg.norm(s); u = np.cross(d, s); L = size * rng.uniform(.6, 1.2); b = len(V)
        V += [p, p + L * (.35 * d + .33 * s + .06 * u), p + L * (.7 * d + .30 * s + .05 * u), p + L * d, p + L * (.7 * d - .30 * s + .05 * u), p + L * (.35 * d - .33 * s + .06 * u)]; F += [(b, b + 1, b + 2, b + 3), (b, b + 3, b + 4, b + 5)]
    me = bpy.data.meshes.new(name); me.from_pydata([tuple(v) for v in V], [], F); me.update(); me.materials.append(m); o = bpy.data.objects.new(name, me); col.objects.link(o); return o
def emit(name, colr, s):
    t = mats.NT(name); e = t.n('ShaderNodeEmission'); e.inputs[0].default_value = (*colr, 1); e.inputs[1].default_value = s; t.l(e.outputs[0], t.out.inputs[0]); return t.m
def light(name, col, loc, tgt, size, e, c=(1, 1, 1)):
    l = bpy.data.lights.new(name, 'AREA'); l.energy = e; l.size = size; l.color = c; o = bpy.data.objects.new(name, l); o.location = loc; aim(o, tgt); col.objects.link(o); return o

def build(sc, coll, M):
    cc, cl, cd, cm = coll('ENV_Cafe'), coll('LIGHTS_Beauty'), coll('LIGHTS_Diagnostic'), coll('CAMERAS')
    # --- カメラ: 眼の中点が写真の (571,357)px に来るよう解く ---
    E = M @ Vector((0, EYE[1] - .016, EYE[2])); D, th = .60, math.radians(8); f, r, u = Vector((0, math.cos(th), -math.sin(th))), Vector((1, 0, 0)), Vector((0, math.sin(th), math.cos(th)))
    C = E - D * f + (31 / F_PX * D) * r - (296 / F_PX * D) * u
    ca = bpy.data.cameras.new('CAM_Beauty'); co = bpy.data.objects.new('CAM_Beauty', ca); cm.objects.link(co); co.location = C; co.rotation_euler = (math.pi / 2 - th, 0, 0)
    ca.sensor_fit = 'VERTICAL'; ca.sensor_height = 24; ca.lens = 24 * F_PX / HH; ca.clip_start = .02; ca.dof.use_dof = True; ca.dof.focus_distance = D + .0; ca.dof.aperture_fstop = 5.6; sc.camera = co
    # --- 店内 ---
    wood = mats.plain('MAT_Wood', (.56, .30, .13), .45); wood2 = mats.plain('MAT_WoodDark', (.33, .19, .10), .5); wall = mats.plain('MAT_Wall', (.78, .70, .60), .9); white = mats.plain('MAT_Ceramic', (.82, .80, .76), .4)
    dark = mats.plain('MAT_DarkMetal', (.05, .05, .055), .4); leaf = mats.plain('MAT_Leaf', (.075, .19, .03), .5, .3, Subsurface_Weight=.0); stem = mats.plain('MAT_Stem', (.25, .14, .07), .8); steel = mats.plain('MAT_Steel', (.45, .45, .45), .3, .5)
    leaf.node_tree.nodes['Principled BSDF'].inputs['Transmission Weight'].default_value = .0
    box('Wall_Back', (1.05, 2.9, 1.5), (3.0, .05, 3.2), cc, wall); box('Floor', (0, 1.5, .0), (6, 5, .05), cc, mats.plain('MAT_Floor', (.55, .46, .38), .6))
    box('Window_Glow', (-1.7, 3.3, 1.6), (3.0, .02, 3.4), cc, emit('MAT_WindowGlow', (.90, .96, 1.), 1.15))
    for x in (-1.52, -.62): box(f'Window_Frame_{x}', (x, 2.55, 1.5), (.055, .05, 3.2), cc, dark)
    box('Sill', (-1.2, 2.5, .95), (1.6, .06, .05), cc, dark)
    leaves('Outside_Foliage', (-1.25, 2.9, 1.75), np.array([.55, .10, .45]), 260, .15, cc, emit('MAT_FoliageGlow', (.42, .66, .22), .95), 4)
    leaves('Plant_Leaves', (-.86, 1.75, 1.62), np.array([.18, .13, .28]), 330, .105, cc, leaf, 2)
    for i, x in enumerate((-.90, -.84, -.80)): cyl(f'Plant_Stem_{i}', (x, 1.75, 1.35), .011, .75, cc, stem)
    cyl('Plant_Pot', (-.85, 1.75, .98), .13, .28, cc, white, .165); leaves('Hanging_Plant', (.42, 2.3, 2.12), np.array([.10, .08, .16]), 190, .09, cc, leaf, 8)
    box('Counter', (1.35, 2.35, .85), (1.9, .5, 1.05), cc, wood2); box('Counter_Top', (1.35, 2.3, 1.40), (2.0, .62, .05), cc, wood)
    box('Shelf_Post', (.80, 2.65, 1.95), (.06, .3, 1.15), cc, wood)
    for i, z in enumerate((1.70, 1.98, 2.26)): box(f'Shelf_{i}', (1.55, 2.68, z), (1.5, .28, .035), cc, wood)
    rng = np.random.default_rng(1)
    for i in range(30):
        s = i % 3; x = .92 + (i // 3) * .115 + rng.uniform(-.02, .02); h = rng.uniform(.08, .17); cyl(f'Jar_{i}', (x, 2.62, (1.72, 2.0, 1.43)[s] + h / 2), rng.uniform(.032, .048), h, cc, [white, dark, steel, wood, white][rng.integers(5)])
    box('Machine', (.95, 2.28, 1.50), (.22, .2, .16), cc, white)
    box('Table', (.80, 1.05, 1.16), (.95, .75, .045), cc, wood); cyl('Table_Leg', (.8, 1.05, .6), .03, 1.1, cc, dark)
    gl = mats.plain('MAT_Vase', (.75, .82, .82), .1, .6); cyl('Vase', (.62, .95, 1.235), .034, .11, cc, gl); leaves('Vase_Greens', (.62, .95, 1.37), np.array([.040, .035, .045]), 70, .038, cc, leaf, 5); leaves('Vase_Flowers', (.63, .95, 1.42), np.array([.042, .035, .03]), 110, .020, cc, white, 6)
    for x, y, n in ((-.46, .55, 'A'), (.62, .62, 'B')):       # 椅子の背
        box(f'Chair_Top_{n}', (x, y, 1.25), (.50, .035, .085), cc, wood); box(f'Chair_Mid_{n}', (x, y, 1.08), (.50, .03, .05), cc, wood)
        for s in (-1, 1): box(f'Chair_Post_{n}{s}', (x + s * .25, y, 1.05), (.04, .04, .55), cc, wood)
    # --- 光 ---
    T = M @ Vector((0, -.08, 1.50))
    light('KEY_Window_Soft', cl, (-1.0, -1.35, 2.15), T, 1.0, 17, (1, .97, .93)); light('FILL_Front', cl, (.75, -1.5, 1.45), T, 1.6, 9, (1, .95, .91)); light('RIM_Window', cl, (-1.1, 1.3, 2.1), T, .6, 34, (1, .97, .92)); light('HAIR_Top', cl, (-.25, -.55, 2.55), M @ Vector((0, -.05, 1.62)), .22, 5, (1, .96, .9)); light('RIM_Right', cl, (1.2, 1.0, 2.1), T, .7, 11, (1, .93, .85))
    light('BG_Wash', cl, (.8, .9, 2.9), (1.1, 2.6, 1.4), 1.2, 48, (1, .93, .84))
    w = bpy.data.worlds.new('World_Soft'); sc.world = w; w.use_nodes = True; b = w.node_tree.nodes['Background']; b.inputs[0].default_value = (.95, .96, 1., 1); b.inputs[1].default_value = .5
    # --- 診断用 (同一モデル) ---
    for nm, az in (('front', 0), ('three-quarter', 45), ('side', 90), ('back', 180)):
        c = bpy.data.cameras.new(f'CAM_{nm}'); o = bpy.data.objects.new(f'CAM_{nm}', c); cm.objects.link(o); a = math.radians(az); t = Vector((0, {0: -.05, 45: -.24, 90: -.29, 180: 0}[az], 1.305)); d = 2.6
        o.location = t + Vector((math.sin(a) * d, -math.cos(a) * d, .10)); aim(o, t); c.lens = 36 * d / {0: .84, 45: 1.04, 90: 1.04, 180: .84}[az]; c.sensor_width = 36
