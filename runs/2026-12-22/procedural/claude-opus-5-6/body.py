"""セーター (ボクセル結合した連続面 + 解析的な編み目UV + しわ)、リブ、手"""
import bpy, math, json, numpy as np
from mathutils import Vector, Matrix, noise
from head import smooth, get_co, set_co, normals, link
SW, SH = .0056, .0046          # 1目の幅/高さ [m]
NECK_C = np.array([0, -.022]); NECK_A = (.0655, .0655)

ARMS = {'R': [(-.112, -.018, 1.332), (-.158, -.045, 1.352), (-.194, -.150, 1.322), (-.206, -.262, 1.283), (-.212, -.375, 1.275), (-.212, -.490, 1.280)],
        'L': [(.112, -.018, 1.322), (.156, -.045, 1.338), (.182, -.150, 1.290), (.182, -.260, 1.238), (.165, -.372, 1.230), (.140, -.485, 1.236)]}
RAD = ([0, .2, .45, .62, .85, 1.], [.056, .063, .060, .056, .049, .034])
TORSO = [(.985, 0, -.045, .160, .110), (1.05, 0, -.047, .166, .117), (1.12, 0, -.051, .167, .121), (1.19, 0, -.054, .167, .123), (1.25, 0, -.048, .167, .116),
         (1.30, 0, -.036, .163, .101), (1.335, 0, -.026, .146, .083), (1.360, 0, -.023, .114, .073), (1.378, 0, -.020, .086, .066), (1.392, 0, -.014, .060, .056)]

def spline(pts, n):
    p = np.array(pts, float); p = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]]); out = []
    m = len(p) - 3
    for u in np.linspace(0, m - 1e-6, n):
        i = int(u); t = u - i; a, b, c, d = p[i:i + 4]
        out.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3))
    return np.array(out)

def tube(path, rad, k=40, up=(0, 0, 1)):
    T = np.gradient(path, axis=0); T /= np.linalg.norm(T, axis=1)[:, None]
    A = np.array(up)[None] - T * (T @ np.array(up))[:, None]; A /= np.linalg.norm(A, axis=1)[:, None]; B = np.cross(T, A)
    th = np.linspace(0, 2 * np.pi, k, endpoint=False)
    V = path[:, None] + rad[:, None, None] * (np.cos(th)[None, :, None] * A[:, None] + np.sin(th)[None, :, None] * B[:, None])
    return V, T, A, B

def grid_faces(n, k, cap=False, base=0):
    F = [(base + i * k + j, base + i * k + (j + 1) % k, base + (i + 1) * k + (j + 1) % k, base + (i + 1) * k + j) for i in range(n - 1) for j in range(k)]
    if cap: F += [tuple(base + j for j in reversed(range(k))), tuple(base + (n - 1) * k + j for j in range(k))]
    return F

def mk(name, V, F, coll, mat=None, uv=None):
    me = bpy.data.meshes.new(name); me.from_pydata([tuple(v) for v in V], [], F); me.update()
    ob = bpy.data.objects.new(name, me); coll.objects.link(ob)
    for p in me.polygons: p.use_smooth = True
    if mat: me.materials.append(mat)
    if uv is not None: put_uv(me, uv)
    return ob
def put_uv(me, uv):
    l = me.uv_layers.new(name='UVMap'); l.data.foreach_set('uv', np.asarray(uv, np.float32).ravel())

def torso_par(P):
    T = np.array(TORSO); z = np.clip(P[:, 2], T[0, 0], T[-1, 0])
    cy, ax, ay = (np.interp(z, T[:, 0], T[:, i]) for i in (2, 3, 4))
    x, y = P[:, 0], P[:, 1] - cy
    e = (np.abs(x / ax) ** 2.4 + np.abs(y / ay) ** 2.4) ** (1 / 2.4)
    return np.arctan2(x / .167, -y / .12), (e - 1) * np.minimum(ax, ay), e * np.minimum(ax, ay)

def build_sweater(coll, knit):
    V, F = [], []
    T = np.array(TORSO); zz = np.linspace(T[0, 0], T[-1, 0], 40); k = 72; th = np.linspace(0, 2 * np.pi, k, endpoint=False)
    c, s = np.cos(th), np.sin(th); q = (np.abs(c) ** 2.4 + np.abs(s) ** 2.4) ** (-1 / 2.4)
    for z in zz:
        cy, ax, ay = (np.interp(z, T[:, 0], T[:, i]) for i in (2, 3, 4))
        V += list(np.stack([ax * q * c, cy + ay * q * s, np.full(k, z)], 1))
    F += grid_faces(40, k, True); paths = {}
    for a, pts in ARMS.items():
        pa = spline(pts, 70); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pa, axis=0), axis=1))]; rd = np.interp(L / L[-1], *RAD)
        tv, tt, ta, tb = tube(pa, rd); paths[a] = (pa, L, rd, tt, ta, tb); b = len(V); V += list(tv.reshape(-1, 3)); F += grid_faces(70, 40, True, b)
    ob = mk('CHR_Sweater', V, F, coll); me = ob.data
    m = ob.modifiers.new('r', 'REMESH'); m.mode = 'VOXEL'; m.voxel_size = .0052; bpy.context.view_layer.objects.active = ob; bpy.ops.object.modifier_apply(modifier='r')
    me = ob.data; P = get_co(me); E = np.empty(len(me.edges) * 2, int); me.edges.foreach_get('vertices', E); E = E.reshape(-1, 2)
    deg = np.bincount(E.ravel(), minlength=len(P))[:, None]
    def lap(P, n):
        for _ in range(n):
            A = np.zeros_like(P)
            for d in range(3): A[:, d] = np.bincount(E[:, 0], P[E[:, 1], d], len(P)) + np.bincount(E[:, 1], P[E[:, 0], d], len(P))
            P = P * .4 + A / deg * .6
        return P
    P = lap(P, 14); set_co(me, P)
    ob.modifiers.new('s', 'SUBSURF').levels = 1; bpy.ops.object.modifier_apply(modifier='s'); me = ob.data; P = get_co(me)
    # --- パラメータ ---
    phi, sd, ex = torso_par(P); lab = np.zeros(len(P), int); best = sd + 0; S = np.zeros(len(P)); AN = np.zeros(len(P))
    for i, a in enumerate(('R', 'L')):
        pa, L, rd, tt, ta, tb = paths[a]; D = ((P[:, None] - pa[None]) ** 2).sum(-1); j = D.argmin(1); v = P - pa[j]
        s_ = L[j] + (v * tt[j]).sum(1); dd = np.sqrt(D.min(1)) - rd[j]; hit = (dd < best) & (s_ > .052)
        lab[hit] = i + 1; best[hit] = dd[hit]; S[hit] = s_[hit]; AN[hit] = np.arctan2((v * tb[j]).sum(1), (v * ta[j]).sum(1))[hit]
    # --- しわ ---
    N = normals(me); disp = np.zeros(len(P)); nz = lambda x, y, z: noise.noise(Vector((x, y, z)))
    for i in range(len(P)):
        x, y, z = P[i]
        if lab[i]:
            s, an = S[i], AN[i]; e = lab[i] * 9.
            ph = s * 25 + .8 * math.cos(an + e) + 1.5 * nz(math.cos(an) * .9 + e, math.sin(an) * .9, s * 9)
            w = .5 + .5 * math.sin(ph * 2 * math.pi * .95)
            amp = (.0030 + .0092 * float(np.interp(s, [.05, .12, .24, .34, .42, .47], [.15, .45, 1., .75, .9, .2]))) * (.65 + .6 * nz(s * 14, math.cos(an) + e, math.sin(an)) )
            disp[i] = amp * (w ** 1.6 - .35) * (.75 + .25 * math.cos(an - 2.6))
        else:
            sx = abs(x); f = smooth(.03, .15, sx)
            dg = (z - 1.27) * 1.0 + (sx - .13) * 1.1                     # 脇から斜めに走る張りじわ
            disp[i] = .0062 * f * math.sin(dg * 165 + 2.4 * nz(x * 7, y * 7, z * 5)) * math.exp(-((z - 1.25) / .10) ** 2)
            disp[i] += .0085 * nz(x * 11 + 3, y * 9, z * 5.5) + .0030 * nz(x * 24, y * 20 + 7, z * 9)
            disp[i] += .0045 * math.sin((z - 1.0) * 95 + 3 * nz(x * 6, y * 6, 2)) * float(smooth(1.13, 1.02, z))   # 裾のたるみ
    P = P + N * disp[:, None]
    seam = np.where(lab > 0, S - .056, 9); P -= N * (.0022 * np.exp(-(seam / .0035) ** 2))[:, None]    # 袖付けの溝
    P = lap2(me, P, 2); set_co(me, P)
    # --- 編み目UV (面コーナー毎・角度を面内で連続化) ---
    li = np.empty(len(me.loops), int); me.loops.foreach_get('vertex_index', li); assert len(li) == 4 * len(me.polygons); li = li.reshape(-1, 4)
    fl = np.where((lab[li] > 0).sum(1) >= 2, lab[li].max(1), 0)[:, None]
    an = np.where(fl > 0, AN[li], phi[li])
    # 袖面にトルソ頂点が混じる場合も袖座標で評価し直す
    for i, a in enumerate(('R', 'L')):
        pa, L, rd, tt, ta, tb = paths[a]; ff = np.where(fl[:, 0] == i + 1)[0]; vv = np.unique(li[ff]); vv = vv[lab[vv] != i + 1]
        if len(vv):
            D = ((P[vv][:, None] - pa[None]) ** 2).sum(-1); j = D.argmin(1); v = P[vv] - pa[j]
            sA = S.copy(); sA[vv] = L[j] + (v * tt[j]).sum(1); aA = AN.copy(); aA[vv] = np.arctan2((v * tb[j]).sum(1), (v * ta[j]).sum(1))
            S_ = sA[li[ff]]; an[ff] = aA[li[ff]]
        else: S_ = S[li[ff]]
        if i == 0: vS = S[li].copy()
        vS[ff] = S_
    an = an[:, :1] + (an - an[:, :1] + np.pi) % (2 * np.pi) - np.pi
    arc = P[li][..., 2] + .85 * np.maximum(0, .118 - ex[li])
    u = np.where(fl > 0, an * .058, an * .150) / SW; vv = np.where(fl > 0, -vS, arc) / SH
    n_u = np.where(fl > 0, 2 * np.pi * .058 / SW, 2 * np.pi * .150 / SW); u = u * np.round(n_u / 4) * 4 / n_u
    put_uv(me, np.stack([u, vv], -1).reshape(-1, 2) / 4)
    # --- 首穴と裾/袖口を開ける ---
    import bmesh
    bm = bmesh.new(); bm.from_mesh(me)
    dl = [v for v in bm.verts if (v.co.x / (NECK_A[0] + .002)) ** 2 + ((v.co.y - NECK_C[1]) / (NECK_A[1] + .002)) ** 2 < 1 and v.co.z > 1.30]
    dl += [v for v in bm.verts if v.co.z < .987 or v.co.y < -.35 and any((Vector(paths[a][0][-1]) - v.co).dot(Vector(paths[a][3][-1])) < .002 for a in paths if (v.co - Vector(paths[a][0][-1])).length < .07)]
    bmesh.ops.delete(bm, geom=list(set(dl)), context='VERTS'); bm.to_mesh(me); bm.free()
    for p in me.polygons: p.use_smooth = True
    me.materials.append(knit); return ob, paths

def lap2(me, P, n):
    E = np.empty(len(me.edges) * 2, int); me.edges.foreach_get('vertices', E); E = E.reshape(-1, 2); deg = np.bincount(E.ravel(), minlength=len(P))[:, None]
    for _ in range(n):
        A = np.stack([np.bincount(E[:, 0], P[E[:, 1], d], len(P)) + np.bincount(E[:, 1], P[E[:, 0], d], len(P)) for d in range(3)], 1); P = P * .5 + A / deg * .5
    return P

def rib_band(name, center, X, Y, ax, ay, prof, nrib, coll, mat, amp=.0011, zoff=None):
    """断面 prof [(半径方向, 高さ)] を周回させ実ジオメトリの畝を付けた帯"""
    K = nrib * 8; Z = np.cross(X, Y); th = np.arange(K) / K * 2 * np.pi; pr = np.array(prof); n = len(pr); V, uv = [], []
    tn = np.gradient(np.vstack([pr[-1:], pr, pr[:1]]), axis=0)[1:-1]; nn = np.stack([tn[:, 1], -tn[:, 0]], 1); nn /= np.linalg.norm(nn, axis=1)[:, None] + 1e-9
    rb = np.sign(np.cos(th * nrib)) * np.abs(np.cos(th * nrib)) ** .6
    dn = np.array([noise.noise(Vector((math.cos(t) * 2, math.sin(t) * 2, len(name)))) for t in th]) * .0018
    for i in range(n):
        r = pr[i, 0] + nn[i, 0] * amp * rb + dn; h = pr[i, 1] + nn[i, 1] * amp * rb + (zoff(th) if zoff else 0)
        d = np.stack([np.cos(th), np.sin(th)], 1)
        nx = d / np.array([ax, ay]); nx /= np.linalg.norm(nx, axis=1)[:, None]
        q = d * [ax, ay] + nx * r[:, None]
        V.append(np.array(center) + q[:, :1] * X + q[:, 1:] * Y + h[:, None] * Z)
    F = []
    for i in range(n):
        for j in range(K):
            j2 = (j + 1) % K; i2 = (i + 1) % n; F.append((i * K + j, i * K + j2, i2 * K + j2, i2 * K + j))
            L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pr, axis=0), axis=1))]
            v0 = L[i]; v1 = L[i2] if i2 else L[-1] + .004
            u0, u1 = (j - 4) / 8 , (j - 3) / 8   # 1畝=1目
            uv += [(u0, v0 / SH), (u1, v0 / SH), (u1, v1 / SH), (u0, v1 / SH)]
    return mk(name, np.concatenate(V), F, coll, mat, np.array(uv) / 4)

def oval(w, h, n=22, lean=0.):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False); c, s = np.cos(t), np.sin(t)
    z = np.sign(s) * np.abs(s) ** .55 * h / 2; return np.stack([np.sign(c) * np.abs(c) ** .8 * w / 2 + lean * z, z], 1)

def build_ribs(coll, mat, paths, bvh):
    X, Y = np.array([1., 0, 0]), np.array([0, 1., 0]); out = []
    # 襟は服の表面に沿わせる: 首穴のすぐ外側の実表面高さをフーリエ低次で平滑化
    ta_ = np.linspace(0, 2 * np.pi, 72, endpoint=False); zs = []
    for t in ta_:
        h = bvh.ray_cast(Vector((1.10 * NECK_A[0] * math.cos(t), NECK_C[1] + 1.10 * NECK_A[1] * math.sin(t), 1.6)), Vector((0, 0, -1)))[0]; zs.append(h.z if h else 1.37)
    cf = np.fft.rfft(zs); cf[4:] = 0; zf = np.fft.irfft(cf, 72); zo = lambda th: np.interp(th, np.r_[ta_, 2 * np.pi], np.r_[zf, zf[0]]) + .0075
    out.append(rib_band('CHR_Collar_Rib', (0, NECK_C[1], 0.), X, Y, NECK_A[0], NECK_A[1], oval(.0058, .028, 26, -.62), 76, coll, mat, zoff=zo))
    T = TORSO[0]; out.append(rib_band('CHR_Hem_Rib', (0, T[2], .966), X, Y, T[3] - .006, T[4] - .006, oval(.007, .060, 30), 150, coll, mat, amp=.0015))
    for a, (pa, L, rd, tt, ta, tb) in paths.items():
        Tn = tt[-1]; A = ta[-1]; B = np.cross(Tn, A); out.append(rib_band(f'CHR_Cuff_Rib_{a}', pa[-1] + Tn * .022, A, B, .0275, .0265, oval(.006, .060, 26), 44, coll, mat, amp=.0013))
    return out

def build_hands(coll, mat, paths, env):
    """base.obj (CC0) の手を袖の先へ剛体配置"""
    V, F, g = [], [], ''
    for l in open('input/base.obj'):
        if l.startswith('v '): x, y, z = map(float, l.split()[1:4]); V.append((x * .1, -z * .1, (y + 8.168) * .1))
        elif l.startswith('g '): g = l.split()[1]
        elif l.startswith('f ') and g == 'body': F.append([int(t.split('/')[0]) - 1 for t in l.split()[1:]])
    V = np.array(V); lm = {k: np.array(v) for k, v in env['landmarks'].items()}; out = []
    for a, sd in (('R', 'r'), ('L', 'l')):
        w = lm[f'joint-{sd}-hand']; d = lm[f'joint-{sd}-finger-3-1'] - w; d /= np.linalg.norm(d); t = lm[f'joint-{sd}-finger-2-1'] - lm[f'joint-{sd}-finger-5-1']; t -= d * (t @ d); t /= np.linalg.norm(t)
        sx = -1 if sd == 'r' else 1; keep = ((V - w) @ d > -.115) & (V[:, 0] * sx > .30) & (V[:, 2] > .8)
        fs = [f for f in F if all(keep[i] for i in f)]; ids = sorted({i for f in fs for i in f}); mp = {i: k for k, i in enumerate(ids)}
        pa, L, rd, tt, ta, tb = paths[a]; D = tt[-1]; U = ta[-1] + np.array([-sx * .55, 0, 0]); U -= D * (U @ D); U /= np.linalg.norm(U)
        R0 = np.stack([d, t, np.cross(d, t)], 1); R1 = np.stack([D, U, np.cross(D, U)], 1)
        # 手首より後ろは元の前腕の曲がりを除き、新しい前腕軸に揃える
        W_ = V[ids] - w; s_ = np.minimum(W_ @ d, 0); el = w - lm[f'joint-{sd}-elbow']; el /= np.linalg.norm(el); W_ = W_ - s_[:, None] * (el / (el @ d) - d)
        Q = W_ @ (R1 @ R0.T).T * .95 + pa[-1] + D * .046
        o = mk(f'CHR_Hand_{a}', Q, [[mp[i] for i in f] for f in fs], coll, mat); m = o.modifiers.new('Subdivision', 'SUBSURF'); m.levels = m.render_levels = 1; out.append(o)
    return out
