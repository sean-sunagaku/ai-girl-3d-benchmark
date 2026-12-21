"""Procedural texture generator for the 3D portrait scene.

Uses only NumPy + Python stdlib (plus optional Blender image packing).
All textures are <= 1024x1024, deterministic, and contain no external images.
"""

from __future__ import annotations

import os
import struct
import zlib
import numpy as np


def _write_png_rgba(path: str, rgba: np.ndarray) -> None:
    """Write an HxWx4 uint8 array (top-to-bottom) as a PNG without PIL."""
    arr = np.asarray(rgba, dtype=np.uint8)
    h, w, c = arr.shape
    assert c == 4
    raw = b"".join(b"\x00" + arr[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw, level=6))
        + chunk(b"IEND", b"")
    )
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(png)


def _value_noise(h: int, w: int, scale: int, seed: int) -> np.ndarray:
    """Smooth tileable 2D value noise in [0, 1]."""
    rng = np.random.default_rng(seed)
    gh = max(2, h // scale)
    gw = max(2, w // scale)
    grid = rng.random((gh, gw), dtype=np.float32)

    ys = np.linspace(0, gh, h, endpoint=False, dtype=np.float32)
    xs = np.linspace(0, gw, w, endpoint=False, dtype=np.float32)
    y0 = np.floor(ys).astype(np.int32) % gh
    x0 = np.floor(xs).astype(np.int32) % gw
    y1 = (y0 + 1) % gh
    x1 = (x0 + 1) % gw
    fy = (ys - np.floor(ys)).astype(np.float32)
    fx = (xs - np.floor(xs)).astype(np.float32)
    fy = fy * fy * (3.0 - 2.0 * fy)
    fx = fx * fx * (3.0 - 2.0 * fx)

    v00 = grid[np.ix_(y0, x0)]
    v10 = grid[np.ix_(y0, x1)]
    v01 = grid[np.ix_(y1, x0)]
    v11 = grid[np.ix_(y1, x1)]
    top = v00 * (1.0 - fx[None, :]) + v10 * fx[None, :]
    bot = v01 * (1.0 - fx[None, :]) + v11 * fx[None, :]
    return top * (1.0 - fy[:, None]) + bot * fy[:, None]


def _fbm(h: int, w: int, base_scale: int, octaves: int, seed: int) -> np.ndarray:
    out = np.zeros((h, w), dtype=np.float32)
    amp = 0.5
    total = 0.0
    scale = base_scale
    for i in range(octaves):
        out += amp * _value_noise(h, w, max(2, scale), seed + i * 31)
        total += amp
        amp *= 0.5
        scale = max(2, scale // 2)
    return out / max(total, 1e-6)


def generate_iris_texture(path: str, size: int = 1024) -> None:
    """Warm dark-chocolate brown human iris mapped to polar UV on eyeball front.

    UV center (0.5, 0.5) is the front pole (-Y on eyeball).
    Radius 0.0..0.115: pupil; 0.115..0.33: iris; 0.33..0.38: limbal transition; >0.38: sclera.
    """
    lin = np.linspace(-1.0, 1.0, size, dtype=np.float32)
    xx, yy = np.meshgrid(lin, lin)
    r = np.sqrt(xx * xx + yy * yy) * 0.5  # 0 at center, 0.5 at edge
    ang = np.arctan2(yy, xx)

    # Multi-frequency radial fiber striations
    rng = np.random.default_rng(101)
    n_ang = 720
    ang_idx = ((ang + np.pi) / (2.0 * np.pi) * n_ang) % n_ang
    f1 = rng.normal(0.0, 1.0, n_ang).astype(np.float32)
    f2 = rng.normal(0.0, 1.0, n_ang // 2).astype(np.float32)
    # Smooth circularly
    k = np.array([0.1, 0.2, 0.4, 0.2, 0.1], dtype=np.float32)
    f1 = np.convolve(np.pad(f1, 2, mode="wrap"), k, mode="valid")
    f2 = np.convolve(np.pad(f2, 2, mode="wrap"), k, mode="valid")
    i0 = np.floor(ang_idx).astype(np.int32) % n_ang
    i1 = (i0 + 1) % n_ang
    ft = ang_idx - np.floor(ang_idx)
    fib_fine = f1[i0] * (1.0 - ft) + f1[i1] * ft
    ang_idx2 = (ang_idx * 0.5) % (n_ang // 2)
    j0 = np.floor(ang_idx2).astype(np.int32) % (n_ang // 2)
    j1 = (j0 + 1) % (n_ang // 2)
    ft2 = ang_idx2 - np.floor(ang_idx2)
    fib_broad = f2[j0] * (1.0 - ft2) + f2[j1] * ft2

    noise = _fbm(size, size, 64, 4, seed=202)
    micro = _value_noise(size, size, 8, seed=203)

    # Sclera base: warm creamy off-white with subtle outer blush/vein tint
    sclera = np.zeros((size, size, 3), dtype=np.float32)
    sclera[..., 0] = 0.945 - 0.04 * np.clip((r - 0.35) / 0.15, 0.0, 1.0)
    sclera[..., 1] = 0.922 - 0.065 * np.clip((r - 0.35) / 0.15, 0.0, 1.0)
    sclera[..., 2] = 0.905 - 0.075 * np.clip((r - 0.35) / 0.15, 0.0, 1.0)
    sclera += (noise[..., None] - 0.5) * 0.025

    # Soft shadow rim just outside limbal ring
    outer_ao = np.exp(-((r - 0.34) / 0.05) ** 2) * 0.12
    sclera *= (1.0 - outer_ao[..., None])

    # Iris colors (warm rich chocolate brown + soft amber inner collarette)
    pupil_r = 0.125
    iris_outer = 0.345
    t_iris = np.clip((r - pupil_r) / (iris_outer - pupil_r), 0.0, 1.0)

    c_inner = np.array([0.36, 0.21, 0.12], dtype=np.float32)  # warm amber brown
    c_mid = np.array([0.23, 0.125, 0.075], dtype=np.float32)  # chocolate chestnut
    c_outer = np.array([0.085, 0.048, 0.032], dtype=np.float32)  # deep dark limbal brown

    iris = np.zeros((size, size, 3), dtype=np.float32)
    w_mid = np.clip(t_iris * 1.45, 0.0, 1.0)
    w_limbal = np.clip((t_iris - 0.68) / 0.32, 0.0, 1.0) ** 1.7
    for c in range(3):
        col = c_inner[c] * (1.0 - w_mid) + c_mid[c] * w_mid
        col = col * (1.0 - w_limbal) + c_outer[c] * w_limbal
        iris[..., c] = col

    # Add collarette glow ring around r ~ 0.17
    coll = np.exp(-((r - 0.175 + 0.012 * fib_broad) / 0.032) ** 2)
    iris[..., 0] += coll * 0.11
    iris[..., 1] += coll * 0.068
    iris[..., 2] += coll * 0.028

    # Radial fiber modulation (stronger in mid iris)
    radial_mask = np.sin(np.pi * np.clip(t_iris, 0.0, 1.0))
    fib = (0.045 * fib_fine + 0.055 * fib_broad + 0.03 * (micro - 0.5)) * radial_mask
    iris[..., 0] += fib * 1.15
    iris[..., 1] += fib * 0.72
    iris[..., 2] += fib * 0.42

    # Dark subtle upper eyelid ambient occlusion inside iris texture
    lid_ao = np.clip((-yy - 0.06) / 0.42, 0.0, 1.0) ** 1.5 * 0.22
    iris *= (1.0 - lid_ao[..., None])

    # Combine sclera + iris + pupil with soft anti-aliased transitions
    iris_mask = 1.0 - np.clip((r - (iris_outer - 0.016)) / 0.030, 0.0, 1.0)
    iris_mask = iris_mask * iris_mask * (3.0 - 2.0 * iris_mask)

    rgb = sclera * (1.0 - iris_mask[..., None]) + iris * iris_mask[..., None]

    pupil_mask = 1.0 - np.clip((r - (pupil_r - 0.008)) / 0.016, 0.0, 1.0)
    pupil_mask = pupil_mask * pupil_mask * (3.0 - 2.0 * pupil_mask)
    pupil_col = np.array([0.012, 0.009, 0.010], dtype=np.float32)
    rgb = rgb * (1.0 - pupil_mask[..., None]) + pupil_col * pupil_mask[..., None]

    rgb = np.clip(rgb, 0.0, 1.0)
    rgba = np.full((size, size, 4), 255, dtype=np.uint8)
    rgba[..., :3] = (rgb * 255.0).astype(np.uint8)
    _write_png_rgba(path, rgba)


def generate_face_textures(
    albedo_path: str,
    rough_path: str,
    bump_path: str,
    size: int = 1024,
) -> None:
    """Anatomically aligned frontal-UV face albedo, roughness, and pore bump maps.

    UV mapping used on Head_Body front face region:
      u = (x + 0.11) / 0.22        -> x in [-0.11, +0.11] (0.5 is nose midline)
      v = (z - 1.33) / 0.36        -> z in [1.33, 1.69]   (0 at bottom neck, 1 at top crown)
    Note: PNG row 0 is v=1.0 (top), row size-1 is v=0.0 (bottom).
    """
    u = np.linspace(0.0, 1.0, size, dtype=np.float32)
    v = np.linspace(1.0, 0.0, size, dtype=np.float32)
    uu, vv = np.meshgrid(u, v)

    # Convert UV back to rest-space face (x, z) meters
    x = uu * 0.22 - 0.11
    z = vv * 0.36 + 1.33
    ax = np.abs(x)

    # Subtle multi-scale organic skin noise
    n_broad = _fbm(size, size, 96, 3, seed=301)
    n_med = _fbm(size, size, 24, 3, seed=302)
    n_pore = _value_noise(size, size, 4, seed=303)
    n_micro = _value_noise(size, size, 2, seed=304)

    # Base fair warm porcelain-peach skin (matching reference photo, not chalky white)
    base = np.zeros((size, size, 3), dtype=np.float32)
    base[..., 0] = 0.895 + 0.024 * (n_broad - 0.5) + 0.012 * (n_med - 0.5)
    base[..., 1] = 0.725 + 0.020 * (n_broad - 0.5) + 0.010 * (n_med - 0.5)
    base[..., 2] = 0.652 + 0.018 * (n_broad - 0.5) + 0.010 * (n_med - 0.5)

    # Soft facial color zones: slightly brighter warm forehead/T-zone
    forehead = np.exp(-((x / 0.052) ** 2 + ((z - 1.595) / 0.042) ** 2))
    base += forehead[..., None] * np.array([0.028, 0.022, 0.018], dtype=np.float32)

    # Natural neck warmth/slight shadow under chin
    under_chin = np.exp(-((x / 0.048) ** 2 + ((z - 1.418) / 0.026) ** 2))
    base -= under_chin[..., None] * np.array([0.055, 0.058, 0.052], dtype=np.float32)

    # Soft rosy peach cheek blush (aligned to youthful feminine malar pads)
    cheek = np.exp(-(((ax - 0.040) / 0.026) ** 2 + ((z - 1.515) / 0.020) ** 2))
    cheek_col = np.array([0.89, 0.47, 0.45], dtype=np.float32)
    base = base * (1.0 - 0.30 * cheek[..., None]) + cheek_col * (0.30 * cheek[..., None])

    # Delicate rosy nose tip & bridge blush
    nose_tip = np.exp(-((x / 0.012) ** 2 + ((z - 1.507) / 0.011) ** 2))
    base = base * (1.0 - 0.20 * nose_tip[..., None]) + np.array([0.90, 0.53, 0.50]) * (0.20 * nose_tip[..., None])

    # Soft chin warmth
    chin_blush = np.exp(-((x / 0.018) ** 2 + ((z - 1.448) / 0.014) ** 2))
    base = base * (1.0 - 0.09 * chin_blush[..., None]) + np.array([0.90, 0.60, 0.56]) * (0.09 * chin_blush[..., None])

    # Subtle ear redness
    ear = np.exp(-(((ax - 0.080) / 0.014) ** 2 + ((z - 1.528) / 0.028) ** 2))
    base = base * (1.0 - 0.18 * ear[..., None]) + np.array([0.89, 0.55, 0.52]) * (0.18 * ear[..., None])

    # Delicate warm eyelid crease shadow (soft peach-brown)
    lid_z = 1.5525 - 0.0020 * ((ax - 0.031) / 0.018) ** 2
    eyelid_shade = np.exp(-(((ax - 0.031) / 0.017) ** 2 + ((z - lid_z) / 0.006) ** 2))
    base = base * (1.0 - 0.22 * eyelid_shade[..., None]) + np.array([0.62, 0.43, 0.37]) * (0.22 * eyelid_shade[..., None])

    # Thin delicate upper lash-line tightline eyeliner (strictly confined to lid width)
    lash_z = 1.5512 - 0.0028 * ((ax - 0.031) / 0.014) ** 2
    lash_line = np.exp(-(((ax - 0.031) / 0.0135) ** 2 + ((z - lash_z) / 0.0019) ** 2))
    lash_line *= np.clip((ax - 0.014) / 0.004, 0.0, 1.0)
    base = base * (1.0 - 0.78 * lash_line[..., None]) + np.array([0.09, 0.05, 0.04]) * (0.78 * lash_line[..., None])

    # Subtle lower aegyo-sal shadow just under lower lid
    aegyo_z = 1.5335 + 0.0016 * ((ax - 0.031) / 0.015) ** 2
    aegyo = np.exp(-(((ax - 0.031) / 0.015) ** 2 + ((z - aegyo_z) / 0.0035) ** 2))
    base = base * (1.0 - 0.11 * aegyo[..., None]) + np.array([0.68, 0.50, 0.44]) * (0.11 * aegyo[..., None])

    # Soft light-brown brow undertone beneath 3D brow strands
    brow_z = 1.5695 + 0.0025 * np.sin((ax - 0.018) / 0.032 * np.pi * 0.85)
    brow_mask = np.exp(-(((ax - 0.032) / 0.018) ** 2 + ((z - brow_z) / 0.0032) ** 2))
    base = base * (1.0 - 0.30 * brow_mask[..., None]) + np.array([0.38, 0.25, 0.19]) * (0.30 * brow_mask[..., None])

    # Subtle nostril shading
    nostril = np.exp(-(((ax - 0.0072) / 0.0040) ** 2 + ((z - 1.5015) / 0.0025) ** 2))
    base = base * (1.0 - 0.55 * nostril[..., None]) + np.array([0.32, 0.18, 0.16]) * (0.55 * nostril[..., None])

    # Soft rosy-coral/peach lips with gentle upturned smile arc
    smile_z = 1.4775 + 0.0032 * np.clip(ax / 0.022, 0.0, 1.0) ** 2.0
    # Upper lip with Cupid's bow dip
    cupid = 0.0012 * np.cos(np.clip(ax / 0.0085, 0.0, 1.0) * np.pi)
    upper_top = smile_z + 0.0056 - 0.0048 * (ax / 0.0235) ** 1.65 - 0.0010 * (1.0 - np.clip(ax / 0.005, 0.0, 1.0)) + cupid * 0.25
    lower_bot = smile_z - 0.0076 + 0.0066 * (ax / 0.0235) ** 1.75
    lip_x_mask = np.clip(1.0 - (ax / 0.0245) ** 4.0, 0.0, 1.0)

    in_upper = np.clip((z - (smile_z - 0.0008)) / 0.0018, 0.0, 1.0) * np.clip((upper_top - z) / 0.0022, 0.0, 1.0)
    in_lower = np.clip((smile_z + 0.0008 - z) / 0.0018, 0.0, 1.0) * np.clip((z - lower_bot) / 0.0028, 0.0, 1.0)
    lip_mask = np.clip((in_upper + in_lower) * lip_x_mask, 0.0, 1.0)
    lip_mask = lip_mask * lip_mask * (3.0 - 2.0 * lip_mask)

    lip_col = np.array([0.82, 0.36, 0.35], dtype=np.float32)
    lip_inner_col = np.array([0.66, 0.22, 0.23], dtype=np.float32)
    seam = np.exp(-((z - smile_z) / 0.0011) ** 2) * np.clip(1.0 - (ax / 0.023) ** 3.0, 0.0, 1.0)
    base = base * (1.0 - 0.80 * lip_mask[..., None]) + lip_col * (0.80 * lip_mask[..., None])
    base = base * (1.0 - 0.65 * seam[..., None]) + lip_inner_col * (0.65 * seam[..., None])

    # Subtle lower-lip plump highlight tint
    lip_hl = np.exp(-((x / 0.011) ** 2 + ((z - (smile_z - 0.0036)) / 0.0024) ** 2)) * lip_mask
    base += lip_hl[..., None] * np.array([0.06, 0.045, 0.042], dtype=np.float32)

    base = np.clip(base, 0.0, 1.0)
    albedo_rgba = np.full((size, size, 4), 255, dtype=np.uint8)
    albedo_rgba[..., :3] = (base * 255.0).astype(np.uint8)
    _write_png_rgba(albedo_path, albedo_rgba)

    # Roughness map: natural variation (glossy lips ~0.18, satin nose/cheeks ~0.35, softer matte ~0.48)
    rough = 0.46 + 0.07 * (n_med - 0.5) + 0.04 * (n_pore - 0.5)
    tzone_gloss = np.exp(-((x / 0.024) ** 2 + ((z - 1.54) / 0.06) ** 2))
    rough -= 0.09 * tzone_gloss
    rough -= 0.08 * cheek
    rough -= 0.12 * nose_tip
    rough = rough * (1.0 - lip_mask) + (0.20 + 0.04 * (n_micro - 0.5)) * lip_mask
    rough = np.clip(rough, 0.14, 0.68)
    r_rgba = np.full((size, size, 4), 255, dtype=np.uint8)
    rv = (rough * 255.0).astype(np.uint8)
    r_rgba[..., 0] = rv
    r_rgba[..., 1] = rv
    r_rgba[..., 2] = rv
    _write_png_rgba(rough_path, r_rgba)

    # Subtle micro-pore bump map
    bump = 0.5 + 0.22 * (n_pore - 0.5) + 0.16 * (n_micro - 0.5) + 0.10 * (n_med - 0.5)
    # Fine vertical lip creases
    lip_lines = np.sin(x * 1600.0 + n_med * 3.0) * 0.14 * lip_mask
    bump = np.clip(bump + lip_lines, 0.0, 1.0)
    b_rgba = np.full((size, size, 4), 255, dtype=np.uint8)
    bv = (bump * 255.0).astype(np.uint8)
    b_rgba[..., 0] = bv
    b_rgba[..., 1] = bv
    b_rgba[..., 2] = bv
    _write_png_rgba(bump_path, b_rgba)


def generate_knit_textures(
    albedo_path: str,
    bump_path: str,
    rough_path: str,
    size: int = 1024,
    cols: int = 24,
    rows: int = 32,
    is_rib: bool = False,
) -> None:
    """Tileable chunky V-stitch ribbed knit sweater textures (dusty rose-pink)."""
    u = np.linspace(0.0, 1.0, size, endpoint=False, dtype=np.float32)
    v = np.linspace(0.0, 1.0, size, endpoint=False, dtype=np.float32)
    uu, vv = np.meshgrid(u, v)

    # Stitch cell coords
    cu = (uu * cols) % 1.0
    cv = (vv * rows) % 1.0
    col_idx = np.floor(uu * cols).astype(np.int32)

    # V-stitch loop profile: left diagonal leg & right diagonal leg
    dx = cu - 0.5  # [-0.5, 0.5]
    # Diagonal V slant: legs move outward as cv increases
    leg_l = np.exp(-(((dx + 0.21) + 0.17 * (cv - 0.5)) / 0.125) ** 2)
    leg_r = np.exp(-(((dx - 0.21) - 0.17 * (cv - 0.5)) / 0.125) ** 2)

    # Rounded vertical loop arch modulation
    arch = 0.72 + 0.28 * np.cos((cv - 0.45) * 2.0 * np.pi)
    stitch = np.maximum(leg_l, leg_r) * arch

    # Alternating rib columns (creates tactile vertical knit channels)
    rib_factor = 0.58 + 0.42 * np.cos(uu * cols * 2.0 * np.pi) if not is_rib else 0.42 + 0.58 * np.cos(uu * cols * 2.0 * np.pi)
    height = stitch * (0.62 + 0.38 * rib_factor)

    # Subtle twisted yarn ply diagonal striping inside each loop
    twist = 0.5 + 0.5 * np.sin((cv * 5.0 + np.abs(dx) * 8.0) * 2.0 * np.pi)
    fuzz = _fbm(size, size, 16, 3, seed=401 if not is_rib else 411)
    fine = _value_noise(size, size, 2, seed=402 if not is_rib else 412)
    height = np.clip(height * (0.86 + 0.14 * twist) + 0.10 * (fuzz - 0.5) + 0.06 * (fine - 0.5), 0.0, 1.0)

    # Color variation: warm dusty rose-pink raised loops, deeper muted mauve valleys
    c_valley = np.array([0.59, 0.37, 0.39], dtype=np.float32)
    c_mid = np.array([0.79, 0.55, 0.57], dtype=np.float32)
    c_peak = np.array([0.89, 0.67, 0.69], dtype=np.float32)

    # Subtle column heathering for organic knitted yarn look
    rng = np.random.default_rng(455)
    col_var = rng.uniform(-0.025, 0.025, size=cols).astype(np.float32)[col_idx % cols]

    albedo = np.zeros((size, size, 3), dtype=np.float32)
    t1 = np.clip(height * 1.4, 0.0, 1.0)
    t2 = np.clip((height - 0.55) / 0.45, 0.0, 1.0)
    for c in range(3):
        col = c_valley[c] * (1.0 - t1) + c_mid[c] * t1
        col = col * (1.0 - t2) + c_peak[c] * t2
        albedo[..., c] = col + col_var + 0.04 * (fuzz - 0.5)

    albedo = np.clip(albedo, 0.0, 1.0)
    a_rgba = np.full((size, size, 4), 255, dtype=np.uint8)
    a_rgba[..., :3] = (albedo * 255.0).astype(np.uint8)
    _write_png_rgba(albedo_path, a_rgba)

    b_rgba = np.full((size, size, 4), 255, dtype=np.uint8)
    bv = (height * 255.0).astype(np.uint8)
    b_rgba[..., 0] = bv
    b_rgba[..., 1] = bv
    b_rgba[..., 2] = bv
    _write_png_rgba(bump_path, b_rgba)

    if rough_path:
        rough = np.clip(0.92 - 0.16 * height + 0.06 * (fine - 0.5), 0.65, 0.98)
        r_rgba = np.full((size, size, 4), 255, dtype=np.uint8)
        rv = (rough * 255.0).astype(np.uint8)
        r_rgba[..., 0] = rv
        r_rgba[..., 1] = rv
        r_rgba[..., 2] = rv
        _write_png_rgba(rough_path, r_rgba)


def generate_all(out_dir: str = "textures") -> dict[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    paths = {
        "iris_brown": os.path.join(out_dir, "iris_brown.png"),
        "face_albedo": os.path.join(out_dir, "face_albedo.png"),
        "face_roughness": os.path.join(out_dir, "face_roughness.png"),
        "face_bump": os.path.join(out_dir, "face_bump.png"),
        "knit_albedo": os.path.join(out_dir, "knit_albedo.png"),
        "knit_bump": os.path.join(out_dir, "knit_bump.png"),
        "knit_roughness": os.path.join(out_dir, "knit_roughness.png"),
        "knit_rib_albedo": os.path.join(out_dir, "knit_rib_albedo.png"),
        "knit_rib_bump": os.path.join(out_dir, "knit_rib_bump.png"),
    }
    generate_iris_texture(paths["iris_brown"], size=1024)
    generate_face_textures(
        paths["face_albedo"], paths["face_roughness"], paths["face_bump"], size=1024
    )
    generate_knit_textures(
        paths["knit_albedo"],
        paths["knit_bump"],
        paths["knit_roughness"],
        size=1024,
        cols=24,
        rows=32,
        is_rib=False,
    )
    generate_knit_textures(
        paths["knit_rib_albedo"],
        paths["knit_rib_bump"],
        "",
        size=512,
        cols=28,
        rows=18,
        is_rib=True,
    )
    return paths


if __name__ == "__main__":
    p = generate_all("textures")
    for k, v in p.items():
        print(f"Generated {k}: {v} ({os.path.getsize(v)} bytes)")
