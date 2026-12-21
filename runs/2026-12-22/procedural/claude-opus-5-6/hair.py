"""髪: ガイドを頭皮から追跡 (梳き方向+重力+衝突) -> 近傍ガイドの束へ子毛を補間。眉・睫毛・毛羽も実カーブ。"""
import bpy, math, numpy as np
from mathutils import Vector, noise
from mathutils.bvhtree import BVHTree
import head as H
from head import smooth, EYE, EYE_R

def curves(name, pts, rad, coll, mat, lock=None):
    """pts: (n,k,3) rad: (n,k)"""
    n, k = pts.shape[:2]; cu = bpy.data.hair_curves.new(name); cu.add_curves([k] * n)
    cu.attributes['position'].data.foreach_set('vector', pts.astype(np.float32).ravel())
    r = cu.attributes.get('radius') or cu.attributes.new('radius', 'FLOAT', 'POINT'); r.data.foreach_set('value', rad.astype(np.float32).ravel())
    ob = bpy.data.objects.new(name, cu); coll.objects.link(ob); cu.materials.append(mat)
    at = cu.attributes.new('lock', 'FLOAT', 'CURVE'); at.data.foreach_set('value', np.asarray(np.full(n, .5) if lock is None else lock, np.float32)); return ob

def resample(P, k):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; t = np.linspace(0, d[-1], k)
    return np.stack([np.interp(t, d, P[:, i]) for i in range(3)], 1)

def scatter(P, tris, w, n, rng):
    a, b, c = P[tris[:, 0]], P[tris[:, 1]], P[tris[:, 2]]; ar = np.linalg.norm(np.cross(b - a, c - a), axis=1) * w
    f = rng.choice(len(tris), n, p=ar / ar.sum()); r1, r2 = np.sqrt(rng.random(n)), rng.random(n)
    return (1 - r1)[:, None] * a[f] + (r1 * (1 - r2))[:, None] * b[f] + (r1 * r2)[:, None] * c[f], f

def push(P, bvh, mind, maxd=.05):
    """表面から mind 未満の点を外へ"""
    out = P.copy()
    for i, (p, m) in enumerate(zip(P, mind)):
        h = bvh.find_nearest(Vector(p), maxd)
        if h[0] is None: continue
        d = (Vector(p) - h[0]).dot(h[1])
        if d < m: out[i] = np.array(h[0] + h[1] * m)
    return out

PART = .010
def build_hair(coll, mat, head_ob, rest, M, sweater_bvh, n_child=25000, n_guide=1000, K=20, seed=7):
    rng = np.random.default_rng(seed); me = head_ob.data; me.calc_loop_triangles()
    tris = np.empty(len(me.loop_triangles) * 3, int); me.loop_triangles.foreach_get('vertices', tris); tris = tris.reshape(-1, 3)
    mask = H.hair_mask(rest, .004); w = mask[tris].mean(1) ** 2
    Mi = np.array(M.inverted()); Mn = np.array(M); toW = lambda q: q @ Mn[:3, :3].T + Mn[:3, 3]; toR = lambda p: p @ Mi[:3, :3].T + Mi[:3, 3]
    hb = BVHTree.FromPolygons([Vector(p) for p in rest], [tuple(t) for t in tris])     # 頭部座標の衝突形状
    gr, _ = scatter(rest, tris, w, n_guide, rng); G = []; grav_r = Mi[:3, :3] @ np.array([0, 0, -1.])
    ds = .011
    for r in gr:
        sd = 1 if r[0] > PART else -1; h = hb.find_nearest(Vector(r)); nrm = np.array(h[1])
        ang = math.atan2(abs(r[0] - PART), .02); top = float(smooth(1.53, 1.655, r[2])); front = float(smooth(-.03, -.11, r[1])); back = float(smooth(-.01, .045, r[1]))
        lay = .0035 + (.0165 if sd < 0 else .0085) * top + .010 * float(smooth(1.625, 1.66, r[2])) + .006 * rng.random() + (.010 * rng.random() if rng.random() < .16 else 0); ramp = 5 + 7 * math.exp(-((r[0] - PART) / .022) ** 2) * (1 - float(smooth(-.03, .02, r[1])) * .4)
        nn = noise.noise(Vector(r * 22)); ph = 2.2 * nn + rng.normal(0, .32)
        # 落とし先: 右(画面左)は胸前へ流れる大きな束, 左は耳にかけて背中側
        if sd < 0: fr_lane = r[1] < .012 + rng.normal(0, .014); L = rng.uniform(.46, .60) if fr_lane else rng.uniform(.42, .56)
        else: fr_lane = (rng.random() < .16) and r[1] < -.02; L = rng.uniform(.38, .50)
        if sd < 0: tgt = np.array([rng.normal(-.074, .036), -.21, 0]) if fr_lane else np.array([np.clip(1.25 * toW(r[None])[0, 0] + .02 + rng.normal(0, .02), -.17, .06), .095, 0])
        else: tgt = np.array([rng.normal(.098, .010), -.15, 0]) if fr_lane else np.array([rng.uniform(.03, .125) if back < .4 else np.clip(1.2 * toW(r[None])[0, 0] + .035 + rng.normal(0, .02), -.06, .12), .090, 0])
        p = r.copy(); path = [p.copy()]; wisp = rng.random() < .05; bk = float(smooth(-.045, .010, r[1])); d = nrm * .45 + np.array([sd * .6 * (1 - bk), .3 * bk, .1]); d /= np.linalg.norm(d); fell = 0.
        for k in range(int(L / ds)):
            pw = toW(p[None])[0]; h = hb.find_nearest(Vector(p)); q, n = np.array(h[0]), np.array(h[1]); dist = (p - q) @ n
            if p[2] > 1.515 and fell == 0:       # 頭部上: 梳き方向
                if sd > 0: c = np.array([.9 * sd, .10 + 1.05 * float(smooth(1.625, 1.585, p[2])) * float(smooth(.02, -.03, p[1])), -.55 - .5 * back])
                else: c = np.array([.9 * sd, .02 + .30 * front * float(smooth(1.62, 1.58, p[2])), -.75 - .5 * back])
                rad_ = p - np.array([.004, -.012, 1.665]); rad_ /= np.linalg.norm(rad_) + 1e-6; rad_[2] -= .45   # つむじから放射
                c = c * (1 - bk) + rad_ * 1.2 * bk
                c = c / np.linalg.norm(c) + .45 * grav_r
                c -= n * min(0, c @ n) * 1.0 if dist < lay else 0
                c -= n * .35 * max(0, dist - lay) / .01
                turn = .42
            else:
                fell = min(1, fell + .09); aim = tgt - pw; aim[2] = 0; aim *= 4.2 * fell
                zf = float(smooth(1.40, 1.30, pw[2]))
                gw = np.array([0, 0, -1.]) + aim * (1 - .55 * zf); c = Mi[:3, :3] @ gw; turn = .30
            c /= np.linalg.norm(c) + 1e-9; d = d * (1 - turn) + c * turn; d /= np.linalg.norm(d); p = p + d * ds
            h = hb.find_nearest(Vector(p)); q, n = np.array(h[0]), np.array(h[1]); dist = (p - q) @ n; m_ = lay * min(1, (k + 1) / ramp) if fell < .6 else .004
            if dist < m_ and np.linalg.norm(p - q) < .05: p = p + n * (m_ - dist) * .8
            if sd > 0 and not wisp and 1.455 < p[2] < 1.605 and -.09 < p[1] < .012 and p[0] > .045: p[1] += (.016 - p[1]) * (.12 + .26 * float(smooth(1.605, 1.575, p[2])))     # 左耳に掛ける
            # 顔面の窓を塞がない
            if p[1] < -.075 and p[2] < 1.605:
                lim = float(np.interp(p[2], [1.40, 1.46, 1.50, 1.545, 1.575, 1.605], [.050, .058, .067, .066, .056, .030])) + (.004 if sd < 0 else .003)
                if abs(p[0]) < lim and p[0] * sd > -.03: p[0] = p[0] + (sd * lim - p[0]) * .55
            if fell > 0:
                pw = toW(p[None])[0]; h = sweater_bvh.find_nearest(Vector(pw), .08)
                if h[0] is not None:
                    dd = (Vector(pw) - h[0]).dot(h[1]); m2 = .006 + lay * .9
                    if dd < m2: pw = pw + np.array(h[1]) * (m2 - dd) * .85; p = toR(pw[None])[0]
            path.append(p.copy())
        path = np.array(path)
        for _ in range(10): path[1:-1] = path[1:-1] * .5 + (path[:-2] + path[2:]) * .25
        pw = resample(toW(path), 48); t = np.linspace(0, 1, 48)
        # ゆるい波
        amp = .0150 * smooth(.28, .8, t); wl = .185; s_ = t * L; tx = np.gradient(pw, axis=0); tx /= np.linalg.norm(tx, axis=1)[:, None]
        sdv = np.cross(tx, np.array([0, 1., 0])); sdv /= np.linalg.norm(sdv, axis=1)[:, None] + 1e-6
        a_ = s_ / wl * 2 * np.pi + ph
        pw = pw + sdv * (amp * np.sin(a_))[:, None] + np.cross(sdv, tx) * (.6 * amp * np.cos(a_))[:, None]
        jj = rng.uniform(0, 50, 3); wob = np.array([[noise.noise(Vector((jj[c_] + x_ * 3.2, jj[(c_ + 1) % 3], 0))) for c_ in range(3)] for x_ in t]); pw = pw + wob * (.0085 * smooth(.08, .45, t))[:, None]
        G.append(resample(pw, K))
    G = np.array(G); ok = (G[:, :, 0].min(1) > -.185) & (G[:, :, 0].max(1) < .185) & ((G[:, 1:, 2] - G[:, :-1, 2])[:, 5:].max(1) < .004)     # 肩で跳ねたガイドを除外
    print('guides kept', ok.sum(), len(ok)); G, gr = G[ok], gr[ok]; n_guide = len(G); gs = np.where(gr[:, 0] > PART, 1, -1)
    # --- 子毛 ---
    cr, _ = scatter(rest, tris, w, n_child, rng); cs = np.where(cr[:, 0] > PART, 1, -1)
    D = ((cr[:, None].astype(np.float32) - gr[None].astype(np.float32)) ** 2).sum(-1) + ((cs[:, None] != gs[None]) & (cr[:, None, 1] < -.03)) * 1.; idx = np.argpartition(D, 3, axis=1)[:, :3]
    dd = np.take_along_axis(D, idx, 1); wt = 1 / (dd + 3e-6); o = wt.argmax(1); mainw = .72; wt /= wt.sum(1, keepdims=True); wt *= 1 - mainw; wt[np.arange(len(o)), o] += mainw
    crw, grw = toW(cr), toW(gr); t = np.linspace(0, 1, K)[None, :, None]
    base = sum(wt[:, j, None, None] * G[idx[:, j]] for j in range(3)); off = crw - base[:, 0]
    clump = 1 - .86 * smooth(.04, .50, t); spread = rng.normal(0, 1, (n_child, 1, 3)) * .0014 * smooth(.05, .5, t)
    C = base + off[:, None] * clump + spread
    # 長さのばらつき・縮れ・飛び毛
    cut = np.where(rng.random(n_child) < .15, rng.uniform(.45, .8, n_child), rng.uniform(.80, 1., n_child)); tt = np.linspace(0, 1, K)[None] * cut[:, None] * (K - 1); i0 = np.minimum(tt.astype(int), K - 2); fr = (tt - i0)[..., None]; ar = np.arange(n_child)[:, None]
    C = C[ar, i0] * (1 - fr) + C[ar, i0 + 1] * fr
    ph = rng.uniform(0, 6.28, (n_child, 1, 3)); fq = rng.uniform(1.5, 4., (n_child, 1, 3)); fly = np.where(rng.random(n_child) < .06, 9., 1.)[:, None, None]
    C += np.sin(t * fq * 6.28 + ph) * .0007 * fly * smooth(.03, .4, t) * (1 + 1.2 * t)
    # 衝突の後処理 (頭/セーター)
    fl = C.reshape(-1, 3); R = toR(fl); kk = np.tile(np.arange(K), n_child); near = (R[:, 2] > 1.42) & (kk > 0)
    R[near] = push(R[near], hb, np.where(kk[near] < 3, .0008, .0025), .03); fl = toW(R)
    low = fl[:, 2] < 1.45; fl[low] = push(fl[low], sweater_bvh, np.full(low.sum(), .0025), .03); C = fl.reshape(n_child, K, 3); C[:, 0] = crw
    rad = np.interp(np.linspace(0, 1, K), [0, .1, .7, 1], [.00013, .00020, .00018, .00005])[None] * rng.uniform(.75, 1.25, (n_child, 1))
    main = curves('CHR_Hair_Main', C, rad, coll, mat, rng.random(n_guide)[idx[np.arange(n_child), o]])
    # ---------- 前髪: (根元x, 根元y前後, 終点x, 終点z, 本数, 膨らみ) ----------
    B = [(-.034, -.062, 1.540, 70), (-.030, -.056, 1.538, 60), (-.027, -.045, 1.550, 40), (-.022, -.039, 1.541, 64), (-.017, -.030, 1.560, 26), (-.012, -.018, 1.563, 26), (-.008, -.013, 1.545, 60), (-.003, -.004, 1.535, 84), (.001, .003, 1.542, 40),
         (.006, .017, 1.558, 26), (.010, .031, 1.552, 64), (.014, .046, 1.553, 70), (.017, .057, 1.545, 110), (.020, .064, 1.533, 130), (.023, .069, 1.522, 120), (.026, .0700, 1.512, 60), (-.038, -.068, 1.515, 110), (-.041, -.0705, 1.500, 110)]
    ps = []; kb = 18; tb = np.linspace(0, 1, kb)
    def surf(x, z):
        h = hb.ray_cast(Vector((x, -.35, z)), Vector((0, 1, 0)))[0]; return h.y if h else -.06
    for x0, x1, z1, n in B:
        cen = []
        for u in tb:
            zr = 1.622; x = x0 + (x1 - x0) * (u ** 1.35) + .004 * math.sin(u * 3.1) * math.copysign(1, x1); z = zr + (z1 - zr) * u ** 1.05
            cen.append((x, surf(x, z) - .0012 - .0043 * min(1, u * 5) - .0110 * math.sin(math.pi * min(1, u * 1.1)) * (1 - .35 * u), z))
        cen = np.array(cen)
        for _ in range(int(n * .78)):
            o_ = rng.normal(0, 1, 3) * [.0036, .0012, .0030]; sp = 1 - .72 * smooth(.1, .8, tb); e = rng.normal(0, 1, 3) * [.0017, .0012, .001]; s = cen + o_ * sp[:, None] + e * (tb ** 2)[:, None] * 1.6
            s += np.sin(tb[:, None] * rng.uniform(3, 9, 3) + rng.uniform(0, 6, 3)) * .0006 * tb[:, None]
            s = resample(s[:max(9, int(kb * rng.uniform(.80, 1.0)))], kb); h = hb.find_nearest(Vector(s[0])); s[0] = np.array(h[0]) - np.array(h[1]) * .0005; ps.append(s)
    ps = np.array(ps); f = push(ps[:, 1:].reshape(-1, 3), hb, np.full(len(ps) * (kb - 1), .0018)); ps[:, 1:] = f.reshape(-1, kb - 1, 3)
    rad = np.interp(tb, [0, .1, .6, 1], [.00010, .00015, .00013, .00004])[None] * rng.uniform(.8, 1.2, (len(ps), 1))
    bangs = curves('CHR_Hair_Bangs', toW(ps.reshape(-1, 3)).reshape(ps.shape), rad, coll, mat)
    return main, bangs

def build_lashes_brows(coll, mlash, mbrow, rest_bvh, M, seed=5):
    rng = np.random.default_rng(seed); Mn = np.array(M); toW = lambda q: q @ Mn[:3, :3].T + Mn[:3, 3]; up, br = [], []; rl, rb = [], []
    for sg in (1, -1):
        for upper, n in ((True, 190), (False, 60)):
            for i in range(n):
                x = rng.uniform(.0190, .0446) if upper else rng.uniform(.022, .0440); z = (H.lid_upper(x) + .0004) if upper else (H.lid_lower(x) - .0004)
                # 眼球面のすぐ外 = 瞼縁
                r2 = (EYE_R + .0013) ** 2 - (x - EYE[0]) ** 2 - (z - EYE[2]) ** 2; y = EYE[1] - math.sqrt(max(r2, 1e-5))
                h = rest_bvh.ray_cast(Vector((x * sg, -.3, z + (.0003 if upper else -.0003))), Vector((0, 1, 0)))[0]
                if h and h.y < -.11: y = min(y, h.y) + .0004
                u = (x - .031) / .0145; ln = (.0046 + .0022 * max(0, u)) * rng.uniform(.7, 1.1) if upper else .0032 * rng.uniform(.6, 1.1)
                d = np.array([u * .75 + rng.normal(0, .10), -1., .10 if upper else -.55]); d /= np.linalg.norm(d); t = np.linspace(0, 1, 7)[:, None]
                c = np.array([x, y, z]) + d * ln * (t - .25 * t * t) + np.array([u * .15, 0, 1. if upper else -.35]) * ln * .40 * t ** 2
                c[:, 0] *= sg; up.append(c); rl.append(np.linspace(.000095 if upper else .000045, .000015, 7))
        for i in range(520):
            u = rng.random() ** .82; x = .0125 + .0375 * u; zc = 1.5655 + .0030 * math.sin(min(1, u / .70) * 1.57) - .0045 * max(0, u - .62) / .38; th = .0035 * float(np.interp(u, [0, .15, .6, 1], [.6, 1., .85, .25]))
            z = zc + rng.uniform(-1, 1) * th; h = rest_bvh.ray_cast(Vector((x * sg, -.3, z)), Vector((0, 1, 0)))
            if h[0] is None: continue
            n = np.array(h[1]); p = np.array(h[0]); dr = np.array([sg * (.45 + .6 * u), 0, .75 - 1.0 * u - .5 * (z - zc) / th]) + rng.normal(0, .12, 3); dr -= n * (dr @ n); dr /= np.linalg.norm(dr); ln = rng.uniform(.004, .0068); t = np.linspace(0, 1, 5)[:, None]
            br.append(p + dr * ln * t + n * (.0007 * np.sin(t * 2.6) + .0001)); rb.append(np.linspace(.000044, .000012, 5) * rng.uniform(.8, 1.2))
    f = lambda a: toW(np.array(a).reshape(-1, 3)).reshape(np.array(a).shape)
    return curves('CHR_Eyelashes', f(up), np.array(rl), coll, mlash), curves('CHR_Eyebrows', f(br), np.array(rb), coll, mbrow)

def build_fuzz(coll, mat, ob, n=18000, seed=9):
    rng = np.random.default_rng(seed); me = ob.data; me.calc_loop_triangles(); P = H.get_co(me); N = H.normals(me)
    tr = np.empty(len(me.loop_triangles) * 3, int); me.loop_triangles.foreach_get('vertices', tr); tr = tr.reshape(-1, 3)
    p, f = scatter(P, tr, np.ones(len(tr)), n, rng); nn = N[tr[f, 0]]; tg = np.cross(nn, rng.normal(0, 1, (n, 3))); tg /= np.linalg.norm(tg, axis=1)[:, None]; ln = rng.uniform(.0018, .0058, (n, 1, 1)); t = np.linspace(0, 1, 4)[None, :, None]
    C = p[:, None] + nn[:, None] * ln * (.75 * t - .25 * t * t) + tg[:, None] * ln * (.9 * t * t + .2 * t) + rng.normal(0, .00025, (n, 4, 3)) * t
    return curves('CHR_Sweater_Fuzz', C, np.tile([.00005, .00004, .00003, .000014], (n, 1)), coll, mat)
