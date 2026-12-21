"""頭部: hm08 を細分割し、写真から測った比率へ RBF ワープ + 局所スカルプト。すべて実ジオメトリ。"""
import bpy, math, numpy as np
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree

EYE = np.array([0.0303, -0.1224, 1.5452])   # 左眼球中心 (右は x 反転)
EYE_R = 0.0165

def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)

def link(ob, coll):
    for c in ob.users_collection: c.objects.unlink(ob)
    coll.objects.link(ob); return ob

def get_co(me):
    a = np.empty(len(me.vertices) * 3, np.float64); me.vertices.foreach_get('co', a); return a.reshape(-1, 3)

def set_co(me, P):
    me.vertices.foreach_set('co', np.asarray(P, np.float32).ravel()); me.update()

def normals(me):
    a = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('normal', a); return a.reshape(-1, 3).astype(float)

def add_attr(me, name, v):
    at = me.attributes.new(name, 'FLOAT', 'POINT'); at.data.foreach_set('value', np.asarray(v, np.float32))

def bvh_of(me, P=None):
    P = get_co(me) if P is None else P
    return BVHTree.FromPolygons([Vector(p) for p in P], [tuple(p.vertices) for p in me.polygons])

# ---------- ランドマーク (元位置 x,z -> 目標 x,z, dy) ----------
# 写真: 瞳孔間 164px, 眼-顎 251px, 口幅 130px などから比率を決定
UP0 = [(-1, .0167, 1.5439), (0, .0202, 1.5462), (0, .0235, 1.5479), (0, .0265, 1.5490), (0, .0312, 1.5498), (0, .0347, 1.5497), (0, .0383, 1.5493), (0, .0410, 1.5485), (0, .0429, 1.5472)]
def lid_upper(x):   # 目標の上瞼縁 (高さは眼中心から)
    xs = [.0166, .0185, .0208, .0240, .0278, .0312, .0345, .0378, .0408, .0431, .0450]
    zs = [-.0030, .0001, .0027, .0045, .0055, .0057, .0054, .0046, .0033, .0019, .0005]
    return EYE[2] + np.interp(x, xs, zs)
def lid_lower(x):
    xs = [.0166, .0185, .0208, .0240, .0278, .0312, .0345, .0378, .0408, .0431, .0450]
    zs = [-.0030, -.0035, -.0041, -.0047, -.0050, -.0051, -.0050, -.0044, -.0033, -.0015, .0005]
    return EYE[2] + np.interp(x, xs, zs)

MLX, MLZ = [0, .0070, .0143, .0214, .0260, .0300], [1.4862, 1.4860, 1.4866, 1.4882, 1.4901, 1.4915]
def rbf(src, dst, Q, c=.004):
    n = len(src); f = lambda r2: np.sqrt(r2 + c * c)
    D = ((src[:, None] - src[None]) ** 2).sum(-1)
    A = np.zeros((n + 4, n + 4)); A[:n, :n] = f(D) - 0 + np.eye(n) * 1e-6
    A[:n, n] = 1; A[:n, n + 1:] = src; A[n:, :n] = A[:n, n:].T
    b = np.zeros((n + 4, 3)); b[:n] = dst - src
    w = np.linalg.lstsq(A, b, rcond=None)[0]
    out = np.empty_like(Q)
    for i in range(0, len(Q), 8000):
        q = Q[i:i + 8000]; d = ((q[:, None] - src[None]) ** 2).sum(-1)
        out[i:i + 8000] = q + f(d) @ w[:n] + w[n] + q @ w[n + 1:]
    return out

def hair_mask(P, soft=.006):
    """生え際 (静止姿勢の頭部座標)"""
    zh = np.interp(P[:, 1], [-.16, -.137, -.118, -.098, -.078, -.062, -.050, -.035, -.012, .002, .015, .03], [1.613, 1.612, 1.600, 1.580, 1.560, 1.540, 1.550, 1.574, 1.574, 1.515, 1.475, 1.450])
    ear = (np.abs(P[:, 0]) > .0705) & (P[:, 2] < 1.565) & (P[:, 2] > 1.47) & (P[:, 1] > -.066) & (P[:, 1] < .010)
    return smooth(-soft, soft, P[:, 2] - zh) * ~ear

# ---------- 姿勢 ----------
ROLL, YAW, PITCH = math.radians(-28), math.radians(-8), math.radians(-3)
JOINTS = [1.390, 1.412, 1.434, 1.456]
def _step(P, j, w):
    n = len(JOINTS); piv = Vector((0, -.020, JOINTS[j]))
    R = np.array(Matrix.Rotation(ROLL / n, 3, 'Y') @ Matrix.Rotation(YAW / n, 3, 'Z') @ Matrix.Rotation(PITCH / n, 3, 'X'))
    q = (P - np.array(piv)) @ R.T + np.array(piv)
    return P + (q - P) * w
def pose(P):
    """首の4関節に回転を分散する滑らかなFK"""
    sk = P[:, 2] + .45 * -(P[:, 1] + .03); Q = P.copy()
    for j in reversed(range(len(JOINTS))): Q = _step(Q, j, smooth(JOINTS[j] - .024, JOINTS[j] + .024, sk)[:, None])
    return Q
def head_matrix():
    B = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.]])
    for j in reversed(range(len(JOINTS))): B = _step(B, j, 1.)
    M = Matrix.Identity(4)
    for k in range(3):
        for i in range(3): M[i][k] = B[k + 1][i] - B[0][i]
        M[k][3] = B[0][k]
    return M

def build_head(coll, objpath):
    bpy.ops.wm.obj_import(filepath=objpath, forward_axis='Y', up_axis='Z')
    ob = bpy.context.object; ob.name = 'CHR_Head_Skin'; link(ob, coll)
    import bmesh
    bm = bmesh.new(); bm.from_mesh(ob.data)
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if v.co.z < 1.30 or abs(v.co.x) > .16], context='VERTS')
    # 眼窩内の袋を瞼縁の手前までトポロジー距離で除去 (眼球は別オブジェクト)
    bm.verts.ensure_lookup_table(); bad = set()
    for sg in (1, -1):
        seed = min(bm.verts, key=lambda v: (v.co - Vector((.03446 * sg, -.10876, 1.54553))).length); cur = {seed}; bad.add(seed)
        for _ in range(15):
            cur = {e.other_vert(v) for v in cur for e in v.link_edges} - bad; bad |= cur
    bmesh.ops.delete(bm, geom=list(bad), context='VERTS')
    bm.to_mesh(ob.data); bm.free()
    m = ob.modifiers.new('s', 'SUBSURF'); m.levels = 2; bpy.context.view_layer.objects.active = ob
    bpy.ops.object.modifier_apply(modifier='s')
    me = ob.data; ob.data.name = 'CHR_Head_Skin'
    P0 = get_co(me); bvh = bvh_of(me)
    def front(x, z):
        h = bvh.ray_cast(Vector((x, -.4, z)), Vector((0, 1, 0)))[0]
        if h is None or h[1] > -.12:      # 眼裂を抜けたレイ -> 最寄りの瞼縁頂点
            fr = np.where(P0[:, 1] < -.125)[0]
            return P0[fr[np.argmin((P0[fr, 0] - x) ** 2 + (P0[fr, 2] - z) ** 2)]].copy()
        return np.array(h)
    def side(y, z):
        return np.array(bvh.ray_cast(Vector((.4, y, z)), Vector((-1, 0, 0)))[0])
    S, D = [], []
    def L(p, q, mirror=True):
        S.append(np.array(p, float)); D.append(np.array(q, float))
        if mirror and abs(p[0]) > 1e-5:
            S.append(np.array(p) * [-1, 1, 1]); D.append(np.array(q) * [-1, 1, 1])
    def F(x, z, tx, tz, dy=0.):
        p = front(x, z)
        L(p, (tx, p[1] + dy, tz))
    def ball_y(x, z, t=.0009):
        r2 = (EYE_R + t) ** 2 - (x - EYE[0]) ** 2 - (z - EYE[2]) ** 2
        return EYE[1] - math.sqrt(max(r2, 1e-6))
    # 瞼縁
    def ximg(x): return np.interp(x, [.0167, .0438], [.0166, .0450])
    vis = [i for i in range(len(P0)) if P0[i, 0] > 0]
    up = [(.0202, 1.5463), (.0235, 1.5480), (.0265, 1.5491), (.0312, 1.5499), (.0347, 1.5498), (.0383, 1.5494), (.0410, 1.5486), (.0429, 1.5473)]
    lo = [(.0205, 1.5435), (.0235, 1.5422), (.0274, 1.5415), (.0312, 1.5411), (.0350, 1.5411), (.0385, 1.5417), (.0410, 1.5426), (.0430, 1.5440)]
    for (x, z), fn in [(p, lid_upper) for p in up] + [(p, lid_lower) for p in lo]:
        d = 0.0005 if fn is lid_upper else -.0005
        p = front(x, z + d); tx = ximg(x); tz = fn(tx) + d
        L(p, (tx, ball_y(tx, tz, .0013), tz))
    p = front(.0163, 1.5439); L(p, (.0160, -.1352, EYE[2] - .0030))
    p = front(.0442, 1.5455); L(p, (.0452, ball_y(.0452, EYE[2] + .0004, .0009), EYE[2] + .0004))
    # 眉弓・眼窩上: ほぼ平ら、眼窩を浅く
    for x, z, tx, tz, dy in [(.014, 1.567, .014, 1.567, .001), (.030, 1.572, .030, 1.572, .0012), (.048, 1.568, .047, 1.568, .0),
                         (.030, 1.5590, .030, 1.5605, -.0022), (.044, 1.5560, .044, 1.5575, -.0010), (.019, 1.5560, .019, 1.5575, -.0015),
                         (.031, 1.5290, .031, 1.5290, -.0018), (.045, 1.527, .0445, 1.527, -.0018)]: F(x, z, tx, tz, dy)
    # 鼻
    F(0, 1.5560, 0, 1.5560, .0012); F(0, 1.5455, 0, 1.5455, .0016); F(0, 1.5300, 0, 1.5290, .0022)
    F(0, 1.5107, 0, 1.5118, .0016); F(0, 1.5040, 0, 1.5052, .0010); F(0, 1.4957, 0, 1.4995, .0008)
    F(.0085, 1.530, .0060, 1.529, .0008); F(.0168, 1.5085, .0138, 1.5095, .0); F(.0135, 1.5160, .0100, 1.5165, .0008); F(.0085, 1.519, .0062, 1.519, .001)
    F(.0100, 1.5021, .0080, 1.5045, .0010); F(.0060, 1.5050, .0046, 1.5065, .0010)
    # 口 (微笑)
    ML = lambda x: float(np.interp(x, MLX, MLZ))
    for x, tx, dy in [(0, 0, .002), (.0065, .0070, .002), (.0130, .0143, .0024), (.0200, .0216, .0034)]:
        F(x, 1.4790, tx, ML(tx) + .0004, dy); F(x, 1.4766, tx, ML(tx) - .0004, dy - .0002)
    for z, o in ((1.4785, .0002), (1.4771, -.0002)): F(.0230, z, .0245, ML(.0245) + o, .0040)
    for x, z, tx, tz, dy in [(.0247, 1.4778, .0259, ML(.0259), .0044),
                         (0, 1.4852, 0, 1.4904, .0020), (.0080, 1.4874, .0060, 1.4915, .0020), (.0145, 1.4845, .0145, 1.4915, .0026), (.0204, 1.4812, .0215, 1.4908, .0036),
                         (0, 1.4656, 0, 1.4768, .001), (.0055, 1.4653, .0052, 1.4768, .001), (.0131, 1.4674, .0130, 1.4791, .0018), (.0189, 1.4714, .0198, 1.4848, .0032)]:
        F(x, z, tx, tz, dy)
    F(0, 1.4600, 0, 1.4712, .0008)
    # 顎・輪郭
    F(0, 1.4480, 0, 1.4630, -.0022); F(.012, 1.4480, .0108, 1.4632, -.0016); F(.024, 1.4500, .0212, 1.4655, .0010)
    F(0, 1.4380, 0, 1.4540, -.0018); F(.040, 1.4590, .0362, 1.4715, .0005); F(.030, 1.4440, .0255, 1.4592, .002)
    F(.036, 1.5120, .0360, 1.5135, -.0030); F(.050, 1.5120, .0490, 1.5135, -.0010); F(.045, 1.4850, .0420, 1.4900, .0004)
    F(.030, 1.4930, .0305, 1.4990, -.0014)
    for y, z, dx, dz in [(-.10, 1.565, -.0045, 0), (-.06, 1.565, -.0045, 0), (-.09, 1.52, -.0030, .001), (-.085, 1.490, -.0030, .004),
                      (-.065, 1.470, -.0050, .006), (-.04, 1.480, -.0045, .004), (-.10, 1.462, -.0045, .009), (-.09, 1.60, -.003, 0), (0, 1.58, -.003, 0), (.03, 1.53, -.002, 0), (-.005, 1.45, -.005, 0)]:
        p = side(y, z); L(p, p + [dx, 0, dz])
    L((0, -.1346, 1.4329), (0, -.1335, 1.4494)); L((0, -.1030, 1.4337), (0, -.1030, 1.4470)); L((0, -.0852, 1.4329), (0, -.0830, 1.4390)); L((0, -.0710, 1.4099), (0, -.0690, 1.4110))
    for y, z in [(-.04, 1.41), (-.015, 1.41), (.008, 1.41)]:
        p = side(y, z); L(p, p + [-.0040, 0, 0])
    # 固定点
    for z in (1.60, 1.63): F(0, z, 0, z); F(.035, z, .035, z)
    F(0, 1.575, 0, 1.575, -.0005)
    for p in [(0, -.0316, 1.6646), (0, .06, 1.58), (0, .05, 1.62), (0, .045, 1.50), (0, .03, 1.42), (0, -.0697, 1.38), (.06, -.03, 1.64), (.05, .05, 1.57), (.1, 0, 1.36), (.1, -.05, 1.33), (.05, -.08, 1.34), (0, -.0942, 1.34), (0, .04, 1.34)]: L(p, p)
    P = rbf(np.array(S), np.array(D), P0)
    ears = (np.abs(P[:, 0]) > .069) & (P[:, 2] > 1.48) & (P[:, 2] < 1.57)   # 耳を側頭へ寝かせる
    P[ears, 0] = np.sign(P[ears, 0]) * (.069 + (np.abs(P[ears, 0]) - .069) * .92)
    # ---------- 瞼が眼球を包む ----------
    E = np.where(P[:, :1] >= 0, 1, -1) * [1, 0, 0] * EYE + [0, EYE[1], EYE[2]]
    v = P - E; r = np.linalg.norm(v, axis=1); near = (r < EYE_R + .010) & (P[:, 1] < -.122)
    lim = EYE_R + .0006
    r2 = np.where(near & (r < lim), lim, r); P = E + v * (r2 / np.maximum(r, 1e-9))[:, None]
    set_co(me, P); N = normals(me)
    # ---------- 局所スカルプト ----------
    ax = np.abs(P[:, 0]); fr = smooth(-.10, -.125, P[:, 1])
    g = lambda d, s: np.exp(-(d / s) ** 2)
    disp = np.zeros(len(P))
    inx = smooth(.0165, .022, ax) * smooth(.0490, .0435, ax)
    zu = lid_upper(np.clip(ax, .0166, .0450)); zl = lid_lower(np.clip(ax, .0166, .0450))
    crease = zu + .0026 + .0010 * smooth(.018, .036, ax)
    disp -= .00075 * g(P[:, 2] - crease, .00065) * inx * fr       # 二重線
    disp += .00035 * g(P[:, 2] - crease - .0018, .0012) * inx * fr
    disp += .00085 * g(P[:, 2] - (zl - .0034), .0019) * inx * fr       # 涙袋
    disp -= .00045 * g(P[:, 2] - (zl - .0068), .0016) * inx * fr
    disp += .0014 * np.exp(-((ax - .037) / .014) ** 2 - ((P[:, 2] - 1.514) / .012) ** 2) * fr  # 頬
    # 口角のくぼみ
    disp -= .0011 * np.exp(-((ax - .0282) / .0028) ** 2 - ((P[:, 2] - 1.4909) / .0030) ** 2) * fr
    P = P + N * disp[:, None]; set_co(me, P)
    # ---------- マスク (元トポロジ座標で評価) ----------
    x0 = np.abs(P0[:, 0]); z0 = P0[:, 2]
    U = np.interp(x0, [0, .004, .0080, .0145, .0204, .0246], [1.4852, 1.4864, 1.4874, 1.4845, 1.4812, 1.4780])
    Lw = np.interp(x0, [0, .0055, .0131, .0189, .0246], [1.4656, 1.4653, 1.4674, 1.4714, 1.4776])
    lips = smooth(.0006, .0021, U - z0) * smooth(-.0005, .0012, z0 - Lw) * (P0[:, 1] < -.128) * (x0 < .0252)
    add_attr(me, 'lips', lips)
    add_attr(me, 'blush', np.exp(-((ax - .043) / .017) ** 2 - ((P[:, 2] - 1.511) / .013) ** 2) * fr
             + .35 * np.exp(-(ax / .010) ** 2 - ((P[:, 2] - 1.510) / .008) ** 2) * fr + .25 * np.exp(-(ax / .015) ** 2 - ((P[:, 2] - 1.455) / .008) ** 2) * fr
             + .75 * smooth(.066, .074, ax) * smooth(1.50, 1.51, P[:, 2]) * smooth(1.575, 1.565, P[:, 2]) * (P[:, 1] > -.075))
    ey = g(np.minimum(np.abs(P[:, 2] - zl + .0015), np.abs(P[:, 2] - zu - .0012)), .0026) * smooth(.0135, .018, ax) * smooth(.0525, .044, ax) * fr
    add_attr(me, 'eye_shade', ey)
    add_attr(me, 'nostril', np.exp(-((ax - .0078) / .0034) ** 2 - ((P[:, 2] - 1.5035) / .0018) ** 2) * (N[:, 2] < -.15) * fr)
    add_attr(me, 'liner', g(P[:, 2] - zu - .0002, .00075) * smooth(.0175, .024, ax) * smooth(.0475, .0445, ax) * fr)
    waterline = smooth(.0021, .0011, np.linalg.norm(P - E, axis=1) - EYE_R) * smooth(.013, .016, ax) * smooth(.049, .046, ax) * fr
    add_attr(me, 'waterline', waterline)
    bz = bvh_of(me, P)
    line = np.zeros(len(P))
    ml = np.interp(ax, MLX, MLZ)
    line = g(P[:, 2] - ml, .0007) * smooth(.0290, .0262, ax) * fr
    add_attr(me, 'mouth_line', line)
    add_attr(me, 'scalp', hair_mask(P))
    for p in me.polygons: p.use_smooth = True
    return ob, P0

def build_eyes(coll):
    """強膜+虹彩を持つ眼球、別体の角膜、涙丘。極を -Y に向けた球。"""
    obs = []
    for sgn, tag in ((1, 'L'), (-1, 'R')):
        cen = Vector((EYE[0] * sgn, EYE[1], EYE[2]))
        nseg, V, Fc = 64, [], []
        prof = [0, .02, .06, .1, .14, .17, .2, .24, .28, .31, .33, .35, .365, .38, .395, .41, .43, .46, .5, .55, .62, .7, .8, .95, 1.1, 1.3, 1.6, 1.9]
        irisang = .0069 / EYE_R
        def ring(cornea):
            V.clear(); Fc.clear(); pr = [a for a in prof if not cornea or a <= .55]
            for a in pr:
                r = EYE_R
                if cornea: r = EYE_R + .00012 + .00115 * float(smooth(.47, .0, a))
                elif a < irisang: r = EYE_R - .0011 * float(smooth(irisang, .31, a))
                for k in range(nseg):
                    t = 2 * math.pi * k / nseg
                    V.append((r * math.sin(a) * math.cos(t), -r * math.cos(a), r * math.sin(a) * math.sin(t)))
            for i in range(len(pr) - 1):
                for k in range(nseg):
                    a, b = i * nseg + k, i * nseg + (k + 1) % nseg; Fc.append((a, b, b + nseg, a + nseg))
            return list(V), list(Fc)
        for cornea, nm in ((False, 'Eyeball'), (True, 'Cornea')):
            v, f = ring(cornea); me = bpy.data.meshes.new(f'CHR_{nm}_{tag}'); me.from_pydata(v, [], f); me.update()
            for p in me.polygons: p.use_smooth = True
            o = bpy.data.objects.new(f'CHR_{nm}_{tag}', me); coll.objects.link(o); o.location = cen; obs.append(o)
        # 涙丘: 目頭の隙間を埋める小さな粘膜
        import bmesh
        bm = bmesh.new(); bmesh.ops.create_uvsphere(bm, u_segments=20, v_segments=12, radius=1)
        me = bpy.data.meshes.new(f'CHR_Caruncle_{tag}'); bm.to_mesh(me); bm.free()
        for p in me.polygons: p.use_smooth = True
        o = bpy.data.objects.new(f'CHR_Caruncle_{tag}', me); coll.objects.link(o); o.location = (.0172 * sgn, -.1328, EYE[2] - .0029); o.scale = (.0020, .0016, .0012); obs.append(o)
    return obs
