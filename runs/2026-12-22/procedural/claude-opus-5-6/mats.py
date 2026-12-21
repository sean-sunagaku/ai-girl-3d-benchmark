"""手続き型マテリアル"""
import bpy
class NT:
    def __init__(s, name):
        s.m = bpy.data.materials.new(name); s.m.use_nodes = True; s.t = s.m.node_tree; s.t.nodes.clear()
        s.out = s.n('ShaderNodeOutputMaterial')
    def n(s, ty, **kw):
        nd = s.t.nodes.new(ty)
        for k, v in kw.items():
            if k.startswith('i_'): nd.inputs[k[2:].replace('_', ' ')].default_value = v
            else: setattr(nd, k, v)
        return nd
    def l(s, a, b): s.t.links.new(a, b)
    def attr(s, name): return s.n('ShaderNodeAttribute', attribute_name=name).outputs['Fac']
    def mix(s, fac, a, b, mode='MIX'):
        nd = s.n('ShaderNodeMix', data_type='RGBA', blend_type=mode)
        for sock, v in ((nd.inputs[0], fac), (nd.inputs[6], a), (nd.inputs[7], b)):
            if isinstance(v, bpy.types.NodeSocket): s.l(v, sock)
            else: sock.default_value = v if not isinstance(v, tuple) else (*v, 1)[:4]
        return nd.outputs[2]
    def math(s, op, a, b=0., clamp=False):
        nd = s.n('ShaderNodeMath', operation=op, use_clamp=clamp)
        for sock, v in ((nd.inputs[0], a), (nd.inputs[1], b)):
            if isinstance(v, bpy.types.NodeSocket): s.l(v, sock)
            else: sock.default_value = v
        return nd.outputs[0]
    def ramp(s, fac, stops):
        nd = s.n('ShaderNodeValToRGB'); s.l(fac, nd.inputs[0]); e = nd.color_ramp.elements
        while len(e) < len(stops): e.new(.5)
        for el, (p, c) in zip(e, stops): el.position = p; el.color = (*c, 1) if len(c) == 3 else c
        return nd.outputs[0]

def skin():
    t = NT('MAT_Skin'); b = t.n('ShaderNodeBsdfPrincipled'); t.l(b.outputs[0], t.out.inputs[0])
    tc = t.n('ShaderNodeTexCoord').outputs['Object']
    n1 = t.n('ShaderNodeTexNoise', i_Scale=38., i_Detail=4.); t.l(tc, n1.inputs['Vector'])
    base = t.mix(t.math('MULTIPLY', n1.outputs[0], .35), (.89, .61, .50), (.88, .53, .43))
    c = t.mix(t.math('MULTIPLY', t.attr('blush'), .40), base, (.86, .30, .27))
    c = t.mix(t.math('MULTIPLY', t.attr('eye_shade'), .42), c, (.62, .26, .20))
    c = t.mix(t.math('MULTIPLY', t.attr('nostril'), .75), c, (.30, .09, .07))
    c = t.mix(t.math('MULTIPLY', t.attr('liner'), .85), c, (.085, .035, .025))
    c = t.mix(t.math('MULTIPLY', t.attr('waterline'), .6), c, (.80, .36, .32))
    c = t.mix(t.math('MULTIPLY', t.attr('lips'), .80), c, (.80, .20, .195))
    c = t.mix(t.math('MULTIPLY', t.attr('mouth_line'), .6), c, (.25, .035, .035))
    c = t.mix(t.math('MULTIPLY', t.attr('scalp'), .92), c, (.05, .022, .014))
    t.l(c, b.inputs['Base Color'])
    b.inputs['Subsurface Weight'].default_value = .22; b.inputs['Subsurface Radius'].default_value = (1., .36, .20); b.inputs['Subsurface Scale'].default_value = .0045
    r = t.math('ADD', .40, t.math('MULTIPLY', n1.outputs[0], .10)); r = t.math('SUBTRACT', r, t.math('MULTIPLY', t.attr('lips'), .18)); t.l(r, b.inputs['Roughness'])
    b.inputs['Specular IOR Level'].default_value = .42; b.inputs['Coat Weight'].default_value = .04; b.inputs['Coat Roughness'].default_value = .3
    v = t.n('ShaderNodeTexVoronoi', i_Scale=1500.); t.l(tc, v.inputs['Vector'])
    n2 = t.n('ShaderNodeTexNoise', i_Scale=900., i_Detail=3.); t.l(tc, n2.inputs['Vector'])
    h = t.math('ADD', v.outputs[0], n2.outputs[0])
    bu = t.n('ShaderNodeBump', i_Strength=.10, i_Distance=.00015); t.l(h, bu.inputs['Height']); t.l(bu.outputs[0], b.inputs['Normal'])
    return t.m

def eye():
    t = NT('MAT_Eyeball_Iris'); b = t.n('ShaderNodeBsdfPrincipled'); t.l(b.outputs[0], t.out.inputs[0])
    tc = t.n('ShaderNodeTexCoord').outputs['Object']; sx = t.n('ShaderNodeSeparateXYZ'); t.l(tc, sx.inputs[0])
    x, z = sx.outputs[0], sx.outputs[2]
    rr = t.math('SQRT', t.math('ADD', t.math('MULTIPLY', x, x), t.math('MULTIPLY', z, z)))
    rn = t.math('DIVIDE', rr, .0067)
    ang = t.math('ARCTAN2', z, x); cmb = t.n('ShaderNodeCombineXYZ')
    t.l(t.math('MULTIPLY', t.math('COSINE', ang), 7.), cmb.inputs[0]); t.l(t.math('MULTIPLY', t.math('SINE', ang), 7.), cmb.inputs[1]); t.l(t.math('MULTIPLY', rn, 1.2), cmb.inputs[2])
    no = t.n('ShaderNodeTexNoise', i_Scale=2.2, i_Detail=5.); t.l(cmb.outputs[0], no.inputs['Vector'])
    fib = t.ramp(no.outputs[0], [(.35, (.45, .45, .45)), (.68, (1.35, 1.35, 1.35))])
    ir = t.ramp(rn, [(0, (.004, .003, .003)), (.30, (.005, .003, .003)), (.36, (.10, .036, .014)), (.62, (.22, .088, .036)), (.86, (.115, .042, .018)), (.97, (.030, .013, .009)), (1., (.03, .014, .01))])
    ir = t.mix(1., ir, fib, 'MULTIPLY')
    vn = t.n('ShaderNodeTexNoise', i_Scale=300., i_Detail=4.); t.l(tc, vn.inputs['Vector'])
    scl = t.mix(t.math('MULTIPLY', t.math('SUBTRACT', rn, 1.2, True), .55, True), (.80, .77, .75), (.74, .42, .37))
    scl = t.mix(t.math('MULTIPLY', vn.outputs[0], .12), scl, (.8, .5, .45))
    k = t.n('ShaderNodeMapRange', interpolation_type='SMOOTHSTEP', i_From_Min=.95, i_From_Max=1.10); t.l(rn, k.inputs[0])
    t.l(t.mix(k.outputs[0], ir, scl), b.inputs['Base Color'])
    b.inputs['Roughness'].default_value = .35; b.inputs['Specular IOR Level'].default_value = .25
    t.l(t.mix(k.outputs[0], (.0, .0, .0), (.12, .12, .12)), b.inputs['Subsurface Weight']); b.inputs['Subsurface Scale'].default_value = .002
    return t.m

def cornea():
    """屈折を伴わない透明+鏡面: 影で虹彩が沈まず実際の凸角膜でハイライトを作る"""
    t = NT('MAT_Cornea'); g = t.n('ShaderNodeBsdfGlossy', i_Roughness=.025); tr = t.n('ShaderNodeBsdfTransparent'); f = t.n('ShaderNodeFresnel', i_IOR=1.40)
    lp = t.n('ShaderNodeLightPath'); fac = t.math('MULTIPLY', f.outputs[0], t.math('SUBTRACT', 1., lp.outputs['Is Shadow Ray']))
    m = t.n('ShaderNodeMixShader'); t.l(fac, m.inputs[0]); t.l(tr.outputs[0], m.inputs[1]); t.l(g.outputs[0], m.inputs[2]); t.l(m.outputs[0], t.out.inputs[0])
    return t.m

def hair(name, color, rough=.20, var=.5):
    t = NT(name); h = t.n('ShaderNodeBsdfHairPrincipled'); h.model = 'CHIANG'; h.parametrization = 'COLOR'
    hi = t.n('ShaderNodeHairInfo')
    root = t.ramp(hi.outputs['Intercept'], [(0, (.50, .50, .50)), (.10, (.70, .70, .70)), (.45, (1., 1., 1.)), (1, (1.35, 1.35, 1.35))])
    dark = tuple(c * (1 - var) for c in color); light = tuple(min(1, c * (1 + var)) for c in color)
    t.l(t.mix(1., t.mix(t.math('ADD', t.math('MULTIPLY', hi.outputs['Random'], .45), t.math('MULTIPLY', t.attr('lock'), .55)), dark, light), root, 'MULTIPLY'), h.inputs['Color'])
    h.inputs['Roughness'].default_value = rough; h.inputs['Radial Roughness'].default_value = .30; h.inputs['Coat'].default_value = .0
    h.inputs['Random Roughness'].default_value = .25; h.inputs['Offset'].default_value = .035
    t.l(h.outputs[0], t.out.inputs[0]); return t.m

def plain(name, col, rough=.6, spec=.3, **kw):
    t = NT(name); b = t.n('ShaderNodeBsdfPrincipled'); t.l(b.outputs[0], t.out.inputs[0])
    b.inputs['Base Color'].default_value = (*col, 1); b.inputs['Roughness'].default_value = rough; b.inputs['Specular IOR Level'].default_value = spec
    for k, v in kw.items(): b.inputs[k.replace('_', ' ')].default_value = v
    return t.m

def knit_images(size=768, n=4):
    """メリヤス編みタイルを数式から生成 (R=糸の高さ) -> .blend にパック"""
    import numpy as np
    rng = np.random.default_rng(3); px = (np.arange(size) + .5) / size * n
    X, Y = np.meshgrid(px, px); H = np.zeros((size, size))
    for i in range(-1, n + 1):
        for j in range(-2, n + 1):
            r = np.random.default_rng((i % n) * 31 + (j % n) * 7 + 5); jx, jh = r.normal(0, .018), r.normal(0, .05)
            for sg in (-1, 1):
                t = (Y - j) / 1.45; cx = i + .5 + jx + sg * (.085 + .30 * np.clip(t, 0, 1) ** .8)
                d = (X - cx) / .215; env = np.clip(1 - np.abs(2 * t - 1) ** 3.5, 0, 1) ** .5
                h = np.sqrt(np.clip(1 - d * d, 0, 1)) * env * (.92 + jh) * (1 - .28 * t)
                h *= 1 + .055 * np.sin((t * 5.5 + sg * d * .55) * 2 * np.pi)
                H = np.maximum(H, h)
    H += rng.normal(0, .012, H.shape); H = np.clip(H, 0, 1)
    im = bpy.data.images.new('TEX_knit_height', size, size, alpha=False, is_data=True)
    a = np.ones((size, size, 4), np.float32); a[..., :3] = H[..., None]; im.pixels.foreach_set(a.ravel()); im.update(); im.pack()
    return im

def sweater(im, name='MAT_Knit_DustyPink', rib=False):
    t = NT(name); b = t.n('ShaderNodeBsdfPrincipled'); t.l(b.outputs[0], t.out.inputs[0])
    tc = t.n('ShaderNodeTexCoord').outputs['Object']
    uv = t.n('ShaderNodeUVMap', uv_map='UVMap').outputs[0]
    wob = t.n('ShaderNodeTexNoise', i_Scale=60.); t.l(tc, wob.inputs['Vector'])
    vm = t.n('ShaderNodeVectorMath', operation='MULTIPLY_ADD'); t.l(wob.outputs['Color'], vm.inputs[0]); vm.inputs[1].default_value = (.035, .035, 0); t.l(uv, vm.inputs[2])
    tx = t.n('ShaderNodeTexImage', image=im, extension='REPEAT'); t.l(vm.outputs[0], tx.inputs[0]); h = tx.outputs[0]
    fz = t.n('ShaderNodeTexNoise', i_Scale=1400., i_Detail=4.); t.l(tc, fz.inputs['Vector'])
    mo = t.n('ShaderNodeTexNoise', i_Scale=45., i_Detail=3.); t.l(tc, mo.inputs['Vector'])
    col = t.ramp(h, [(0, (.33, .085, .085)), (.45, (.70, .29, .28)), (1, (.88, .47, .445))])
    col = t.mix(t.math('MULTIPLY', mo.outputs[0], .28), col, (.80, .44, .43))
    col = t.mix(t.math('MULTIPLY', fz.outputs[0], .25), col, (.86, .52, .50)); t.l(col, b.inputs['Base Color'])
    hh = t.math('ADD', h, t.math('MULTIPLY', fz.outputs[0], .22))
    bu = t.n('ShaderNodeBump', i_Strength=.85, i_Distance=.0022); t.l(hh, bu.inputs['Height']); t.l(bu.outputs[0], b.inputs['Normal'])
    b.inputs['Roughness'].default_value = .88; b.inputs['Specular IOR Level'].default_value = .15
    b.inputs['Sheen Weight'].default_value = .35; b.inputs['Sheen Roughness'].default_value = .5; b.inputs['Sheen Tint'].default_value = (1, .78, .76, 1)
    return t.m
