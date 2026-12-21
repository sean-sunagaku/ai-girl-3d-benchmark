"""Blender --background character.blend --threads 3 --python report.py : 再オープン検証 + scene-report.json"""
import bpy, json, os
from mathutils import Vector
s = bpy.context.scene; dg = bpy.context.evaluated_depsgraph_get(); dg.update(); ch = [c for c in bpy.data.collections if c.name.startswith('CHARACTER')]
lo, hi = [1e9] * 3, [-1e9] * 3; objs = {}; bt = et = env = 0
def cnt(o): return len(o.data.vertices) if o.type == 'MESH' else len(o.data.points) if o.type == 'CURVES' else 0
def ev(o):
    if o.type != 'MESH': return cnt(o)
    e = o.evaluated_get(dg); m = e.to_mesh(); n = len(m.vertices); e.to_mesh_clear(); return n
for c in ch:
    for o in c.objects:
        b, e = cnt(o), ev(o); bt += b; et += e
        objs[o.name] = {'type': o.type, 'collection': c.name, 'base_vertices_or_points': b, 'evaluated_vertices_or_points': e, 'strands': len(o.data.curves) if o.type == 'CURVES' else None, 'materials': [m.name for m in o.data.materials]}
        pts = [o.matrix_world @ v.co for v in o.data.vertices] if o.type == 'MESH' else [Vector(p.position) for p in o.data.points]
        for p in pts:
            for k in range(3): lo[k] = min(lo[k], p[k]); hi[k] = max(hi[k], p[k])
for o in bpy.data.collections['ENV_Cafe'].objects: env += ev(o)
imgs = [i for i in bpy.data.images if i.type == 'IMAGE']; rn = [f'renders/{n}.png' for n in ('beauty', 'front', 'three-quarter', 'side', 'back')]
r = {'blender_version': bpy.app.version_string, 'render': {'engine': s.render.engine, 'device': s.cycles.device, 'samples': s.cycles.samples, 'denoising': s.cycles.use_denoising, 'threads': s.render.threads, 'view_transform': s.view_settings.view_transform},
     'reopened_ok': bool(objs) and all(i.packed_file for i in imgs), 'reference_photo_in_blend': any('reference' in i.name for i in bpy.data.images),
     'character_bounds_m': {'min': [round(x, 4) for x in lo], 'max': [round(x, 4) for x in hi]}, 'counts': {'character_base': bt, 'character_evaluated': et, 'environment_evaluated': env, 'total_evaluated': et + env, 'note': 'メッシュは頂点数、カーブは制御点数。レンダー時のカーブ細分は含まない'},
     'important_objects': objs, 'cameras': [o.name for o in bpy.data.collections['CAMERAS'].objects],
     'generated_textures': [{'name': i.name, 'size': list(i.size), 'packed': bool(i.packed_file), 'description': '数式で生成したメリヤス編み 4x4 目の高さマップ (色とバンプに使用)'} for i in imgs] + [{'name': '手続きノード', 'size': None, 'packed': None, 'description': '肌ムラ/毛穴 Noise+Voronoi、虹彩の放射繊維、毛糸の毛羽ノイズ、頂点属性マスク (唇・頬・目元・生え際)'}],
     'renders': [{'file': f, 'exists': os.path.exists(f)} for f in rn], 'render_time_seconds': None, 'likeness_metric': None,
     'limitations': ['写真1枚からの目視・ランドマーク近似であり、同一の顔の復元ではない', '側面・背面・手・裾・隠れた耳は推定', '編み目はバンプで、糸1本ごとのジオメトリではない (リブの畝は実形状)', 'しわは手続き変形で、布シミュレーションではない', '髪は約2.5万本で実際より太く少ない。束感と毛流れは写真と一致しない', '写真で左耳が見える量や前髪の配置は完全には一致しない', '肌の微細ディテールは控えめで、CG的な滑らかさが残る', 'カフェは簡略化した小物。リグ・口腔内・脚は未制作']}
json.dump(r, open('scene-report.json', 'w'), ensure_ascii=False, indent=1); print('REPORT', r['counts'], r['character_bounds_m'], r['reopened_ok'], r['reference_photo_in_blend'])
