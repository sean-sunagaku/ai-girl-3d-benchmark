"""Blender --background character.blend --threads 3 --python render.py -- [views...] [--scale .5] [--samples 32] [--out renders]"""
import bpy, sys, os
a = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
def opt(k, d):
    if k in a: i = a.index(k); v = a[i + 1]; del a[i:i + 2]; return type(d)(v)
    return d
scale, spp, out = opt('--scale', 1.), opt('--samples', 32), opt('--out', 'renders'); crop = opt('--crop', '')
s = bpy.context.scene; s.cycles.samples = spp; C = bpy.data.collections
for v in a or ['beauty', 'front', 'three-quarter', 'side', 'back']:
    b = v == 'beauty'; C['ENV_Cafe'].hide_render = not b; C['LIGHTS_Beauty'].hide_render = False
    for n in ('BG_Wash',): bpy.data.objects[n].hide_render = not b
    rig = [o for o in C['LIGHTS_Beauty'].objects]; cam = bpy.data.objects['CAM_Beauty' if b else 'CAM_' + v]; s.camera = cam
    s.render.resolution_x, s.render.resolution_y = (960, 1040) if b else (768, 768); s.render.resolution_percentage = int(100 * scale)
    if crop and b: q = [float(x) for x in crop.split(',')]; s.render.use_border = s.render.use_crop_to_border = True; s.render.border_min_x, s.render.border_max_x, s.render.border_min_y, s.render.border_max_y = q
    s.render.filepath = os.path.join(os.getcwd(), out, v + '.png'); bpy.ops.render.render(write_still=True)
