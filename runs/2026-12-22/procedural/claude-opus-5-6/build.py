"""Blender --background --factory-startup --threads 3 --python build.py
input/ だけから character.blend を構築して保存する (レンダリングは render.py)。"""
import bpy, sys, os, json, math, time
sys.path.insert(0, os.getcwd()); sys.dont_write_bytecode = True
import numpy as np
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree
import head, body, hair, mats, cafe
t0 = time.time(); log = lambda *a: print(f'[{time.time() - t0:5.1f}s]', *a, flush=True)
bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; sc.name = 'Portrait'
def coll(n):
    c = bpy.data.collections.new(n); sc.collection.children.link(c); return c
cH, cR, cS = coll('CHARACTER_Head'), coll('CHARACTER_Hair'), coll('CHARACTER_Clothing')
env = json.load(open('input/environment.json')); M = head.head_matrix()
# 頭部
ho, _ = head.build_head(cH, 'input/upper-body.obj'); rest = head.get_co(ho.data); skin = mats.skin(); ho.data.materials.clear(); ho.data.materials.append(skin)
rest_bvh = head.bvh_of(ho.data, rest)
me_, mc, mw = mats.eye(), mats.cornea(), mats.plain('MAT_Caruncle', (.75, .33, .30), .3)
for o in head.build_eyes(cH):
    o.data.materials.append(mc if 'Cornea' in o.name else mw if 'Caruncle' in o.name else me_)
    o.matrix_world = M @ Matrix.LocRotScale(o.location, None, o.scale)
log('head')
# 服
im = mats.knit_images(); knit = mats.sweater(im); sw, paths = body.build_sweater(cS, knit); body.build_ribs(cS, knit, paths, head.bvh_of(sw.data)); sb = head.bvh_of(sw.data); log('sweater', len(sw.data.vertices))
body.build_hands(cS, skin, paths, env)
# 髪 (静止姿勢の頭部メッシュで頭皮を参照)
mh = mats.hair('MAT_Hair_Chestnut', (.040, .0118, .0055), .16, .85); hair.build_hair(cR, mh, ho, rest, M, sb); log('hair')
hair.build_lashes_brows(cR, mats.hair('MAT_Lash', (.006, .004, .003), .4, .3), mats.hair('MAT_Brow', (.095, .048, .034), .45, .3), rest_bvh, M)
hair.build_fuzz(cR, mats.hair('MAT_Fuzz', (.86, .55, .53), .5, .1), sw)
# 頭部を姿勢へ, 服の下に隠れる肌を除去
Pp = head.pose(rest); er = np.hypot(Pp[:, 0] / .062, (Pp[:, 1] - body.NECK_C[1]) / .062); drop = (Pp[:, 2] < 1.41) & ((er > 1.35) | (Pp[:, 2] < 1.31))
slide = (Pp[:, 2] < 1.41) & (er > .93); Pp[slide, 2] -= (er[slide] - .93) * .085       # 襟の下へ滑り込ませ、覗いても隙間が見えないようにする
head.set_co(ho.data, Pp)
import bmesh
bm = bmesh.new(); bm.from_mesh(ho.data); bmesh.ops.delete(bm, geom=[v for v in bm.verts if drop[v.index]], context='VERTS'); bm.to_mesh(ho.data); bm.free()
# 背景・光・カメラ
cafe.build(sc, coll, M); log('scene')
sc.render.engine = 'CYCLES'; cy = sc.cycles; cy.device = 'CPU'; cy.samples = 32; cy.use_denoising = True; cy.denoising_prefilter = 'ACCURATE'; cy.max_bounces = 8; cy.transparent_max_bounces = 16; cy.sample_clamp_indirect = 4
sc.cycles_curves.shape = 'RIBBONS' if hasattr(sc, 'cycles_curves') else 'RIBBONS'
sc.render.threads_mode = 'FIXED'; sc.render.threads = 3
sc.render.resolution_x, sc.render.resolution_y = 960, 1040
sc.view_settings.view_transform = 'Standard'; sc.view_settings.look = 'None'; sc.view_settings.exposure = cafe.EXPOSURE
bpy.ops.file.pack_all(); bpy.ops.wm.save_as_mainfile(filepath=os.path.join(os.getcwd(), 'character.blend'), compress=True); log('saved')
