#!/usr/bin/env python3
"""OMBRA pour renderer.

Builds the locked-off scene from two free-licence Unsplash photos
(tools/src/glass.jpg: empty glass on white; tools/src/palm.jpg: palm-frond
shadows on a white wall) and renders the seven pours as one continuous
shot, written as seven 5 s clips (p1.mp4 .. p7.mp4) the way an "extend"
chain would deliver them: every clip after the first starts with its
source clip's last frame.

usage: python3 tools/render_pours.py OUTDIR [--still] [--frames k:f,...]
"""
import sys, os, math, subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates

HERE = os.path.dirname(os.path.abspath(__file__))
W, H, FPS, SEGLEN = 1920, 1080, 24, 5.0
rng = np.random.default_rng(7)

# ---------------------------------------------------------------- geometry
S = 0.80                      # source -> frame scale for the glass photo
GCX, RIM = 941.0, 225.0       # glass centre x, rim top y (frame px)
SRC_CX, SRC_RIM = 1215.5, 335.0
def g2f(x, y): return GCX + (x - SRC_CX) * S, RIM + (y - SRC_RIM) * S
OUT_L0, _ = g2f(938, 335);  OUT_R0, _ = g2f(1493, 335)
OUT_L1, YW1 = g2f(1000, 1125); OUT_R1, _ = g2f(1440, 1125)
_, FLOOR = g2f(0, 1132)       # inner bottom (top of the thick base)
_, BASE = g2f(0, 1215)        # base underside
WALL = 9.0
def inner_lr(y):
    t = (y - RIM) / (YW1 - RIM)
    return OUT_L0 + (OUT_L1 - OUT_L0) * t + WALL, OUT_R0 + (OUT_R1 - OUT_R0) * t - WALL

HORIZON = 745
LEVEL_SYRUP, LEVEL_MANGO, LEVEL_ORANGE = FLOOR - 82, FLOOR - 162, RIM + 27
FLOAT_DEPTH, FLOAT_BLEND = 78, 105

# ROI that ever changes
RX0, RY0, RW, RH = 560, 0, 860, 1000

def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)
def ease(x):
    x = min(max(x, 0.0), 1.0); return x * x * (3 - 2 * x)
def easeout(x):
    x = min(max(x, 0.0), 1.0); return 1 - (1 - x) ** 3

def blurnoise(shape, sigma, seed):
    r = np.random.default_rng(seed).standard_normal(shape).astype(np.float32)
    r = gaussian_filter(r, sigma)
    return r / (r.std() + 1e-6)

# ---------------------------------------------------------------- plate
def build_plate():
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    wall = np.array([226, 168, 132], np.float32)
    table = np.array([238, 214, 190], np.float32)
    # sun from the upper left
    d = np.hypot(xx - 260, yy - 60) / 2100.0
    sun = 1.10 - 0.20 * d
    img = np.where((yy < HORIZON)[..., None], wall, table) * sun[..., None]
    # table darkens a little toward the viewer, wall a touch toward the floor line
    img *= np.where(yy < HORIZON, 1 - 0.05 * (yy / HORIZON), 1 - 0.07 * ((yy - HORIZON) / (H - HORIZON)))[..., None]
    # limewash texture
    n = 0.010 * blurnoise((H, W), 6, 1) + 0.007 * blurnoise((H, W), 1.2, 2) + 0.008 * blurnoise((H, W), 90, 3)
    img *= (1 + n)[..., None]
    # palm shadows from the photo
    p = Image.open(os.path.join(HERE, 'src/palm.jpg')).convert('L')
    p = p.transpose(Image.FLIP_LEFT_RIGHT).resize((W, int(W * p.height / p.width)), Image.LANCZOS)
    pa = np.asarray(p, np.float32)
    pa = pa / np.percentile(pa, 99.5)
    sh = np.clip((1 - pa) / 0.55, 0, 1)
    sh = gaussian_filter(sh, 2.5)
    wsh = sh[:HORIZON, :] if sh.shape[0] >= HORIZON else np.pad(sh, ((0, HORIZON - sh.shape[0]), (0, 0)))
    full = np.zeros((H, W), np.float32)
    full[:HORIZON] = wsh[:HORIZON] * 0.95
    # on the table: squash the lower part of the photo into perspective
    tb = Image.fromarray((sh[-500:] * 255).astype(np.uint8)).resize((W, H - HORIZON), Image.BILINEAR)
    full[HORIZON:] = np.asarray(tb, np.float32) / 255 * 0.35
    full = gaussian_filter(full, 1.2)
    k = np.array([0.34, 0.44, 0.50], np.float32)
    img *= (1 - full[..., None] * k)
    # soft floor line
    edge = np.exp(-((yy - HORIZON) / 2.2) ** 2) * 0.06 + np.exp(-((yy - HORIZON - 6) / 10) ** 2) * 0.03
    img *= (1 - edge)[..., None]
    return np.clip(img, 0, 255)

def coaster_layer():
    """RGBA of the travertine coaster (frame-sized, float)."""
    cx, cy, rx, ry, th = GCX, BASE + 2, 290.0, 40.0, 20.0
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    top = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2
    side = (((xx - cx) / rx) ** 2 + ((yy - cy - th) / ry) ** 2 <= 1) | ((np.abs(xx - cx) <= rx) & (yy >= cy) & (yy <= cy + th))
    a_top = np.clip((1 - top) * ry * 0.9, 0, 1)
    a_side = side.astype(np.float32)
    a_side = gaussian_filter(a_side, 0.7)
    base = np.array([238, 228, 212], np.float32)
    tex = 1 + 0.025 * blurnoise((H, W), 1.0, 11) + 0.03 * np.sin(yy * 0.9 + 0.004 * xx + 2 * blurnoise((H, W), 25, 12))
    pores = (blurnoise((H, W), 1.3, 13) > 2.4).astype(np.float32) * 0.18
    col_top = base * (tex - pores)[..., None] * (1.04 - 0.10 * ((xx - (cx - rx)) / (2 * rx)))[..., None]
    col_side = base * 0.80 * (tex - pores * 0.5)[..., None] * (1 - 0.12 * ((xx - (cx - rx)) / (2 * rx)))[..., None]
    rgb = np.where((a_top > 0)[..., None], col_top, col_side)
    alpha = np.maximum(a_top, a_side)
    # rim highlight on the near edge of the top face
    ring = np.exp(-((np.sqrt(np.maximum(top, 0)) - 1) * ry / 1.5) ** 2) * (yy > cy) * 0.25
    rgb = rgb + ring[..., None] * 40
    return rgb, alpha, (cx, cy, rx, ry, th)

def glass_map():
    im = np.asarray(Image.open(os.path.join(HERE, 'src/glass.jpg')).convert('RGB'), np.float32)
    L = im.mean(2)
    xs = np.r_[np.arange(300, 850), np.arange(1600, 2100)]
    X = np.arange(L.shape[1])
    bg = np.empty_like(L)
    for y in range(L.shape[0]):
        bg[y] = np.polyval(np.polyfit(xs, L[y, xs], 2), X)
    T = L / bg
    x0, y0, x1, y1 = 905, 322, 1528, 1218
    T = T[y0:y1, x0:x1]
    # suppress background noise, keep the glass
    dev = T - 1
    T = 1 + dev * smooth(0.012, 0.035, np.abs(gaussian_filter(dev, 1.0)))
    # fade the bottom rows so the photo's mirror reflection never shows
    fade = smooth(0, 1, (y1 - 1 - np.arange(y0, y1)) / 10.0)[:, None]
    T = 1 + (T - 1) * fade
    w, h = int(round((x1 - x0) * S)), int(round((y1 - y0) * S))
    Ti = Image.fromarray(T.astype(np.float32), 'F').resize((w, h), Image.LANCZOS)
    T = np.asarray(Ti, np.float32)
    fx, fy = g2f(x0, y0)
    full = np.ones((H, W), np.float32)
    ix, iy = int(round(fx)), int(round(fy))
    full[iy:iy + h, ix:ix + w] = T
    return full

# ---------------------------------------------------------------- sprites
def ice_sprite(size, seed):
    r = np.random.default_rng(seed)
    s2 = size * 2
    rad = 26
    body = Image.new('L', (s2, s2), 0)
    ImageDraw.Draw(body).rounded_rectangle([4, 4, s2 - 5, s2 - 5], radius=rad * 2, fill=255)
    m = np.asarray(body, np.float32) / 255
    yy, xx = np.mgrid[0:s2, 0:s2].astype(np.float32) / s2
    dist = gaussian_filter(m, 10)          # 0..1 soft inner distance
    edge = np.clip((0.75 - dist) / 0.5, 0, 1) * m
    a = m * 0.13 + edge * 0.45
    col = np.ones((s2, s2, 3), np.float32) * np.array([238, 246, 250], np.float32)
    # top face: brighter band
    topf = (yy < 0.2) * m
    a += topf * 0.16
    # frosty core
    core = np.exp(-(((xx - 0.5) / 0.22) ** 2 + ((yy - 0.55) / 0.25) ** 2)) * m * 0.14
    a += core
    # shaded right / bottom edges
    shade = np.clip((xx - 0.82) / 0.15, 0, 1) * edge + np.clip((yy - 0.84) / 0.12, 0, 1) * edge
    col = col * (1 - 0.32 * shade[..., None])
    # fracture lines
    im = Image.new('L', (s2, s2), 0); d = ImageDraw.Draw(im)
    for _ in range(3):
        x0, y0 = r.uniform(0.2, 0.8) * s2, r.uniform(0.25, 0.8) * s2
        pts = [(x0, y0)]
        for _ in range(4):
            x0 += r.uniform(-30, 30); y0 += r.uniform(-24, 24); pts.append((x0, y0))
        d.line(pts, fill=255, width=2)
    fr = gaussian_filter(np.asarray(im, np.float32) / 255, 1.0) * m
    a += fr * 0.35
    # crisp specular corner
    spec = np.exp(-(((xx - 0.22) / 0.06) ** 2 + ((yy - 0.18) / 0.05) ** 2)) * m
    a += spec * 0.5
    # thin dark outline from refraction
    outline = np.clip(1 - np.abs(m - 0.5) * 2, 0, 1)
    col = col * (1 - 0.45 * outline[..., None]); a += outline * 0.25
    a = np.clip(a, 0, 0.95)
    rgba = np.dstack([col, a * 255]).astype(np.uint8)
    return Image.fromarray(rgba, 'RGBA').resize((size, size), Image.LANCZOS)

def orange_wheel(radius):
    s = radius * 4 + 8
    c = s / 2
    yy, xx = np.mgrid[0:s, 0:s].astype(np.float32)
    rr = np.hypot(xx - c, yy - c) / (radius * 2)
    th = np.arctan2(yy - c, xx - c)
    a = np.clip((1 - rr) * radius * 2 / 2.0, 0, 1)
    col = np.zeros((s, s, 3), np.float32)
    rind = rr > 0.91
    pith = (rr > 0.84) & ~rind
    flesh = rr <= 0.84
    seg = 11
    wedge = np.abs(((th / (2 * np.pi) * seg) % 1) - 0.5)            # 0 at membrane
    memb = np.clip(1 - wedge / 0.06, 0, 1) * (rr > 0.08)
    centre = rr < 0.08
    grain = 1 + 0.08 * blurnoise((s, s), 2, 21)
    col[:] = np.array([246, 150, 52], np.float32)
    col *= grain[..., None]
    col = np.where((flesh & (memb > 0))[..., None], col * (1 - memb[..., None]) + np.array([255, 214, 160]) * memb[..., None], col)
    col = np.where(pith[..., None], np.array([255, 236, 205], np.float32), col)
    col = np.where(rind[..., None], np.array([226, 108, 20], np.float32), col)
    col = np.where(centre[..., None], np.array([255, 225, 180], np.float32), col)
    alpha = a * np.where(flesh, 0.86, 1.0)
    img = Image.fromarray(np.dstack([np.clip(col, 0, 255), alpha * 255]).astype(np.uint8), 'RGBA')
    return img.resize((s // 2, s // 2), Image.LANCZOS)

def mint_sprite():
    Wd, Hd = 560, 440           # drawn at 2x
    base = Image.new('RGBA', (Wd, Hd), (0, 0, 0, 0))
    d = ImageDraw.Draw(base)
    stem = [(280, 430), (282, 360), (276, 290), (270, 220), (268, 150)]
    d.line(stem, fill=(86, 120, 58, 255), width=9)
    leaves = [  # (x, y, angle deg, length, width, shade)
        (268, 150, -90, 120, 62, 1.10), (262, 170, -150, 140, 74, 0.95), (276, 168, -32, 140, 72, 1.0),
        (270, 245, -165, 170, 86, 0.85), (278, 240, -12, 170, 86, 0.92), (276, 320, -175, 150, 80, 0.78),
        (284, 315, 2, 150, 78, 0.82)]
    order = sorted(leaves, key=lambda l: -l[1])
    for (x, y, ang, ln, wd, sh) in order:
        leaf = Image.new('RGBA', (ln * 2, ln * 2), (0, 0, 0, 0))
        ld = ImageDraw.Draw(leaf)
        cx = ln; cy = ln
        pts = []
        for i in range(41):
            t = i / 40
            px = cx + t * ln
            w = math.sin(math.pi * t) ** 0.9 * wd / 2 * (1 + 0.18 * math.sin(t * math.pi * 6) ** 2 * 0.3)
            pts.append((px, cy - w))
        for i in range(40, -1, -1):
            t = i / 40
            px = cx + t * ln
            w = math.sin(math.pi * t) ** 0.9 * wd / 2
            pts.append((px, cy + w))
        g = (int(92 * sh), int(165 * sh), int(72 * sh))
        ld.polygon(pts, fill=g + (255,))
        # lighter upper half, darker lower half
        ld.polygon(pts[:41] + [(cx + ln, cy), (cx, cy)], fill=(min(255, int(g[0] * 1.15)), min(255, int(g[1] * 1.12)), min(255, int(g[2] * 1.1)), 255))
        ld.line([(cx + 4, cy), (cx + ln * 0.92, cy)], fill=(170, 215, 140, 230), width=3)
        for i in range(1, 6):
            t = i / 6.5
            ld.line([(cx + t * ln, cy), (cx + t * ln + 18, cy - wd * 0.32)], fill=(150, 200, 120, 160), width=2)
            ld.line([(cx + t * ln, cy), (cx + t * ln + 18, cy + wd * 0.32)], fill=(55, 105, 45, 140), width=2)
        leaf = leaf.rotate(-ang, resample=Image.BICUBIC, center=(cx, cy))
        base.alpha_composite(leaf, (int(x - cx), int(y - cy)))
    base = base.filter(ImageFilter.GaussianBlur(0.6))
    return base.resize((Wd // 2, Hd // 2), Image.LANCZOS)

# ---------------------------------------------------------------- scene state
ICE = [  # final centre x, centre y, size, angle
    (862, FLOOR - 80, 168, -6), (1036, FLOOR - 78, 164, 5),
    (866, FLOOR - 236, 160, 9), (1032, FLOOR - 240, 166, -4),
    (872, FLOOR - 392, 156, -3), (1028, FLOOR - 398, 158, 8)]
RUBY_T, RUBY_B = np.array([170, 26, 44.]), np.array([112, 10, 28.])
MANGO = np.array([243, 164, 38.])
ORANGE_T, ORANGE_B = np.array([246, 124, 66.]), np.array([222, 80, 40.])
INDIGO, VIOLET, MAGENTA = np.array([48, 52, 150.]), np.array([108, 62, 160.]), np.array([182, 70, 128.])

def seg_t(t, k):  # local time in pour k (1-based)
    return t - (k - 1) * SEGLEN

def levels(t):
    ys = FLOOR - 82 * ease((seg_t(t, 2) - 0.5) / 2.3)
    ym = LEVEL_SYRUP - 80 * ease((seg_t(t, 3) - 0.5) / 2.0)
    yo = LEVEL_MANGO - (LEVEL_MANGO - LEVEL_ORANGE) * ease((seg_t(t, 4) - 0.5) / 2.9)
    fb = ease((seg_t(t, 6) - 0.4) / 2.2)
    return ys, ym, yo, fb

def profile(t):
    """Per-row colour and alpha of the drink for Y in 0..RH-1 (frame rows)."""
    ys, ym, yo, fb = levels(t)
    Y = np.arange(RH, dtype=np.float32)
    col = np.zeros((RH, 3), np.float32); al = np.zeros(RH, np.float32)
    def band(top, bot, ct, cb, a):
        if bot - top < 0.5: return
        m = (Y >= top) & (Y <= bot)
        f = ((Y - top) / max(bot - top, 1))[:, None]
        col[m] = (ct * (1 - f) + cb * f)[m]; al[m] = a
    band(ys, FLOOR, RUBY_T, RUBY_B, 0.94)
    # syrup ribbons rising into the ice while it pours
    rib = ease((seg_t(t, 2) - 0.4) / 0.8) * (1 - ease((seg_t(t, 2) - 2.2) / 1.6))
    if rib > 0.01 and ys < FLOOR:
        m = (Y >= ys - 70) & (Y < ys)
        f = np.clip((ys - Y) / 70, 0, 1)
        col[m] = RUBY_T; al[m] = (rib * 0.55 * (1 - f) ** 1.5)[m]
    band(ym, LEVEL_SYRUP, MANGO * 1.02, MANGO * 0.93, 0.96)
    band(yo, LEVEL_MANGO, ORANGE_T, ORANGE_B, 0.86)
    if fb > 0:
        top = LEVEL_ORANGE
        d1 = FLOAT_DEPTH * fb; d2 = FLOAT_BLEND * fb
        m = (Y >= top) & (Y <= top + d1 + d2)
        f = np.clip((Y - top) / max(d1 + d2, 1), 0, 1)
        stops = [(0, INDIGO), (0.42, INDIGO * 0.55 + VIOLET * 0.45), (0.62, VIOLET), (0.82, MAGENTA), (1.0, ORANGE_T)]
        c = np.zeros((RH, 3), np.float32)
        for (a0, c0), (a1, c1) in zip(stops, stops[1:]):
            mm = (f >= a0) & (f <= a1)
            g = ((f - a0) / (a1 - a0))[:, None]
            c[mm] = (c0 * (1 - g) + c1 * g)[mm]
        col[m] = c[m]; al[m] = np.maximum(al[m], (0.92 - 0.06 * f)[m])
    col = gaussian_filter1d(col, 2.0, axis=0); al = gaussian_filter1d(al, 1.2)
    return col, al

def boundaries(t):
    """(y, amplitude) of the wispy borders, all reaching their still value by ~4 s."""
    ys, ym, yo, fb = levels(t)
    out = []
    a2 = 16 * (1 - ease((seg_t(t, 2) - 1.5) / 2.2)) + 1.5
    out.append((ys, a2 if seg_t(t, 2) > 0 else 0))
    a3 = 7 * (1 - ease((seg_t(t, 3) - 1.0) / 2.0)) + 1.0
    out.append((LEVEL_SYRUP, a3 if seg_t(t, 3) > 0 else 0))
    a4 = 9 * (1 - ease((seg_t(t, 4) - 1.5) / 2.2)) + 1.2
    out.append((LEVEL_MANGO, a4 if seg_t(t, 4) > 0 else 0))
    if fb > 0:
        a6 = (14 * (1 - ease((seg_t(t, 6) - 1.2) / 2.0)) + 4) * fb
        out.append((LEVEL_ORANGE + FLOAT_DEPTH * fb, a6))
        out.append((LEVEL_ORANGE + (FLOAT_DEPTH + FLOAT_BLEND * 0.7) * fb, a6 * 0.8))
    return out

def phase(t, k, t_stop0, t_stop1):
    """Integrated motion clock for drifting wisps: runs during pour k, eases to a halt."""
    lt = seg_t(t, k)
    if lt <= 0: return 0.0
    if lt < t_stop0: return lt
    if lt < t_stop1:
        u = (lt - t_stop0) / (t_stop1 - t_stop0)
        return t_stop0 + (t_stop1 - t_stop0) * (u - u * u / 2)
    return t_stop0 + (t_stop1 - t_stop0) / 2

STREAMS = {  # pour: (start, stop, width, colour, alpha, from_y)
    2: (0.3, 2.5, 7, RUBY_T * 1.05, 0.95, -40),
    3: (0.3, 2.1, 10, MANGO, 0.97, -40),
    4: (0.3, 3.2, 11, ORANGE_T, 0.9, -40),
    5: (0.2, 1.15, 6, np.array([245, 245, 238.]), 0.45, -40),
    6: (0.3, 2.3, 6, INDIGO * 1.2, 0.92, RIM - 70),
}

def surface(t):
    ys, ym, yo, fb = levels(t)
    if seg_t(t, 4) > 0: return yo
    if seg_t(t, 3) > 0: return ym
    if seg_t(t, 2) > 0: return ys
    return FLOOR

# ---------------------------------------------------------------- renderer
class Renderer:
    def __init__(self):
        plate = build_plate()
        crgb, calpha, self.co = coaster_layer()
        cx, cy, rx, ry, th = self.co
        # coaster + glass contact shadows on the table
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        sh = np.clip(1 - (((xx - cx - 38) / (rx + 18)) ** 2 + ((yy - cy - th - 10) / (ry + 10)) ** 2), 0, 1)
        sh = gaussian_filter(sh, 8) * 0.42
        plate *= (1 - sh[..., None] * np.array([0.8, 0.9, 0.95]))
        # long soft glass shadow falling back-right (sun upper left)
        poly = Image.new('L', (W, H), 0)
        ImageDraw.Draw(poly).polygon([(OUT_L1 + 40, BASE - 4), (OUT_R1 - 10, BASE + 2), (OUT_R1 + 330, HORIZON + 22), (OUT_L1 + 330, HORIZON + 8)], fill=255)
        gs = gaussian_filter(np.asarray(poly, np.float32) / 255, 14) * 0.22
        self.gshadow = gs
        plate *= (1 - gs[..., None] * np.array([0.75, 0.9, 0.95]))
        plate = plate * (1 - calpha[..., None]) + crgb * calpha[..., None]
        # glass shadow also lands on the coaster's top face
        plate *= (1 - (gs * (calpha > 0))[..., None] * 0.3)
        self.plate = plate.astype(np.float32)
        self.T = glass_map()
        # caustic patch inside the glass shadow: takes the drink's colour
        cy2 = (BASE + HORIZON) / 2 + 30
        self.caustic = (np.exp(-(((xx - (OUT_R1 + 120)) / 120) ** 2 + ((yy - cy2) / 38) ** 2))).astype(np.float32)
        # ROI caches
        self.ry, self.rx = np.mgrid[RY0:RY0 + RH, RX0:RX0 + RW].astype(np.float32)
        xl, xr = inner_lr(self.ry)
        inside = np.clip(np.minimum(self.rx - xl, xr - self.rx) + 0.5, 0, 1) * (self.ry >= RIM + 4) * (self.ry <= FLOOR)
        self.inside = inside.astype(np.float32)
        self.u = np.clip((self.rx - xl) / np.maximum(xr - xl, 1), 0, 1)
        u = self.u
        self.shade = (0.74 + 0.34 * np.clip(np.sin(np.pi * u), 0, 1) ** 0.8 - 0.10 * u).astype(np.float32)
        self.hilite = (np.exp(-((u - 0.16) / 0.035) ** 2) * 0.22 + np.exp(-((u - 0.9) / 0.02) ** 2) * 0.10).astype(np.float32)
        # glass specular streaks on the outside of the walls
        gl = np.zeros((RH, RW), np.float32)
        xl0, xr0 = inner_lr(self.ry)
        gl += np.exp(-((self.rx - (xl0 + 14)) / 4.0) ** 2) * 0.35
        gl += np.exp(-((self.rx - (xr0 - 10)) / 2.5) ** 2) * 0.18
        gl *= (self.ry > RIM + 14) * (self.ry < FLOOR - 10) * smooth(RIM + 14, RIM + 120, self.ry)
        self.gspec = gl
        self.ice = [ice_sprite(s, 100 + i) for i, (_, _, s, _) in enumerate(ICE)]
        self.wheel = orange_wheel(78)
        self.mint = mint_sprite()
        b = np.random.default_rng(5)
        n = 520
        self.bub = dict(u=b.uniform(0.04, 0.96, n), y0=b.uniform(0, 1, n), sp=b.uniform(0.25, 1.0, n),
                        r=b.uniform(0.8, 2.6, n), on=b.uniform(0.5, 1.9, n))
        self.fizz_noise = blurnoise((40, RW), 1.0, 33)

    # paste RGBA PIL sprite into ROI float buffer (centre cx, cy in frame px)
    def paste(self, buf, spr, cx, cy, alpha_mul=1.0, clip_fn=None):
        w, h = spr.size
        x0 = int(round(cx - w / 2)) - RX0; y0 = int(round(cy - h / 2)) - RY0
        a = np.asarray(spr, np.float32)
        sx0, sy0 = max(0, -x0), max(0, -y0)
        dx0, dy0 = max(0, x0), max(0, y0)
        dx1, dy1 = min(RW, x0 + w), min(RH, y0 + h)
        if dx1 <= dx0 or dy1 <= dy0: return
        a = a[sy0:sy0 + dy1 - dy0, sx0:sx0 + dx1 - dx0]
        al = a[..., 3:4] / 255 * alpha_mul
        if clip_fn is not None: al = al * clip_fn(dy0, dy1, dx0, dx1)[..., None]
        reg = buf[dy0:dy1, dx0:dx1]
        reg[:] = reg * (1 - al) + a[..., :3] * al

    def frame(self, t):
        out = self.plate.copy()
        roi = out[RY0:RY0 + RH, RX0:RX0 + RW]
        col, al = profile(t)
        surf = surface(t)
        # wisps: vertical displacement near each border
        ry, rx = self.ry, self.rx
        disp = np.zeros_like(ry)
        ph = (phase(t, 2, 2.2, 3.8) * 0.9 + phase(t, 3, 1.6, 3.2) * 0.7 + phase(t, 4, 2.4, 3.9) * 0.8 + phase(t, 6, 1.8, 3.6) * 1.1)
        for (yb, amp) in boundaries(t):
            if amp <= 0: continue
            wgt = np.exp(-((ry - yb) / 46) ** 2)
            nz = (0.6 * np.sin(rx * 0.043 + ry * 0.021 + ph * 1.7 + yb * 0.01) + 0.4 * np.sin(rx * 0.11 - ry * 0.05 - ph * 2.3))
            disp += amp * wgt * nz
        yy = np.clip(ry + disp, 0, RH - 1.001)
        i0 = yy.astype(np.int32); fr = (yy - i0)[..., None]
        c2 = col[i0] * (1 - fr) + col[i0 + 1] * fr
        a2 = al[i0] * (1 - fr[..., 0]) + al[i0 + 1] * fr[..., 0]
        a2 = a2 * self.inside * np.clip(ry - surf + 0.5, 0, 1)
        lc = c2 * self.shade[..., None] + 255 * self.hilite[..., None] * (a2 > 0)[..., None]
        # bright meniscus line
        men = np.exp(-((ry - surf - 1.5) / 1.3) ** 2) * self.inside * (surf < FLOOR - 1)
        lc = lc + men[..., None] * 60
        roi[:] = roi * (1 - a2[..., None]) + np.clip(lc, 0, 255) * a2[..., None]

        # pour streams + last drops
        for k, (s0, s1, wd, sc, sa, fy) in STREAMS.items():
            lt = seg_t(t, k)
            if lt < s0 or lt > s1 + 0.9: continue
            target = surf if k != 5 else LEVEL_ORANGE
            head = fy + (target - fy) * min(1, (lt - s0) / 0.28)
            tail = fy + (target - fy) * min(1, max(0, (lt - s1) / 0.32)) ** 2 if lt > s1 else fy
            taper = min(1, (lt - s0) / 0.2) * (1 - 0.6 * min(1, max(0, (lt - s1 + 0.15) / 0.15)))
            xc = GCX - 22 + 1.6 * np.sin(ry * 0.045 + lt * 9)
            ww = wd * taper * (0.85 + 0.15 * np.sin(ry * 0.08 + lt * 14))
            m = np.clip(1 - np.abs(rx - xc) / np.maximum(ww / 2, 0.3), 0, 1) ** 0.6
            m = m * (ry >= tail) * (ry <= head)
            m = m * np.where(ry > surf, self.inside * 0.0 + 0.0, 1.0)  # stream hides once in the drink
            sh = 1 + 0.35 * np.exp(-((rx - (xc - ww * 0.18)) / np.maximum(ww * 0.15, 0.6)) ** 2)
            scol = np.clip(sc[None, None, :] * sh[..., None], 0, 255)
            aa = (m * sa)[..., None]
            roi[:] = roi * (1 - aa) + scol * aa
            # last drops
            for j in range(3):
                dt = lt - s1 - 0.25 - j * 0.16
                if 0 < dt < 0.4:
                    dy = fy + (target - fy) * (dt / 0.4) ** 2
                    if dy < target:
                        dm = np.clip(1 - np.hypot(rx - (GCX - 22), (ry - dy) / 1.6) / 3.2, 0, 1)
                        aa = (dm * sa)[..., None]
                        roi[:] = roi * (1 - aa) + sc * aa

        # orange wheel (garnish) – behind the ice, seen through the drink
        lt7 = seg_t(t, 7)
        if lt7 > 0.3:
            k = easeout((lt7 - 0.3) / 0.9)
            wy = -120 + (LEVEL_ORANGE + 92 + 120) * k
            bounce = 6 * math.sin(min(1, max(0, (lt7 - 1.2) / 0.5)) * math.pi) * (lt7 < 1.7)
            wy -= bounce
            wx = GCX + 52
            spr = self.wheel.rotate(-8 * (1 - k), resample=Image.BICUBIC)
            def clipw(y0, y1, x0, x1, wy=wy):
                yyy = self.ry[y0:y1, x0:x1]
                sub = np.where(yyy > surf, 0.62, 1.0)
                return sub
            self.paste(roi, spr, wx, wy, 1.0, clipw)

        # bubbles + fizz crown
        lt5 = seg_t(t, 5)
        if lt5 > 0.5:
            b = self.bub
            clock = phase(t, 5, 3.2, 4.4) + 0.25 * phase(t, 6, 0.0, 2.5)
            top, bot = LEVEL_ORANGE + 8, LEVEL_MANGO - 6
            span = bot - top
            by = top + ((b['y0'] * span - clock * 60 * b['sp']) % span)
            vis = np.clip((lt5 - b['on']) / 0.3, 0, 1)
            for i in range(len(by)):
                if vis[i] <= 0: continue
                yi = by[i]
                xl, xr = inner_lr(yi)
                xi = xl + 6 + b['u'][i] * (xr - xl - 12)
                rr = b['r'][i]
                y0, y1 = int(yi - 4), int(yi + 5); x0, x1 = int(xi - 4) - RX0, int(xi + 5) - RX0
                sub = roi[y0:y1, x0:x1]
                gy, gx = np.mgrid[y0:y1, x0 + RX0:x1 + RX0].astype(np.float32)
                d = np.hypot(gx - xi, gy - yi)
                ring = np.clip(1 - np.abs(d - rr * 0.8) / 0.9, 0, 1) * 0.55 + np.clip(1 - np.hypot(gx - xi + rr * 0.3, gy - yi + rr * 0.3) / 0.9, 0, 1) * 0.7
                aa = (ring * vis[i])[..., None]
                sub[:] = sub * (1 - aa) + 255 * aa
            fz = ease((lt5 - 0.8) / 1.2)
            if fz > 0:
                th = 9 * fz
                band = np.clip(1 - np.abs(ry - (LEVEL_ORANGE + th / 2 - 1)) / (th / 2 + 0.5), 0, 1)
                nz = np.zeros_like(ry)
                yi0 = int(LEVEL_ORANGE - 6)
                nz[yi0:yi0 + 40] = self.fizz_noise
                fa = band * self.inside * np.clip(0.65 + 0.35 * nz, 0, 1)
                fcol = np.array([252, 246, 240.]) if seg_t(t, 6) <= 0 else np.array([244, 236, 250.])
                aa = (fa * 0.9)[..., None]
                roi[:] = roi * (1 - aa) + fcol * aa

        # ice cubes
        for i, (fx, fy, sz, ang) in enumerate(ICE):
            lt = seg_t(t, 1)
            st = 0.35 + i * 0.32
            if t < st: continue
            if lt < st + 0.5:
                u = (lt - st) / 0.5
                cy = -sz + (fy + sz) * u * u
                a = ang + (1 - u) * (30 if i % 2 else -30)
            else:
                v = min(1, (lt - st - 0.5) / 0.4)
                cy = fy - 10 * abs(math.sin(v * math.pi)) * (1 - v)
                a = ang
            spr = self.ice[i].rotate(a, resample=Image.BICUBIC, expand=True)
            self.paste(roi, spr, fx, cy)

        # glass: transmission + highlights
        Tr = self.T[RY0:RY0 + RH, RX0:RX0 + RW]
        roi[:] = roi * np.minimum(Tr, 1.0)[..., None] + (np.maximum(Tr - 1, 0) * 900)[..., None]
        roi[:] = roi + (self.gspec * 255)[..., None] * (1 - roi / 300)

        # caustic tint in the glass shadow from the drink
        meanc = (col * al[:, None]).sum(0) / max(al.sum(), 1)
        strength = min(1.0, al.sum() / 300.0) * 0.30
        if strength > 0:
            cz = self.caustic[RY0:RY0 + RH, RX0:RX0 + RW][..., None] * strength
            roi[:] = roi * (1 - cz) + np.clip(meanc * 1.25, 0, 255) * cz

        # mint sprig on top (in front of the rim)
        if lt7 > 1.6:
            k = easeout((lt7 - 1.6) / 0.75)
            my = -140 + (RIM - 22 + 140) * k
            wob = 7 * math.sin(min(1, max(0, (lt7 - 2.3) / 0.9)) * math.pi * 2.5) * (1 - min(1, max(0, (lt7 - 2.3) / 0.9)))
            spr = self.mint.rotate(-4 + wob * 0.6, resample=Image.BICUBIC, expand=True)
            self.paste(roi, spr, GCX - 34, my - wob * 0.4)

        return np.clip(out, 0, 255).astype(np.uint8)

def main():
    outdir = sys.argv[1]
    os.makedirs(outdir, exist_ok=True)
    R = Renderer()
    if '--frames' in sys.argv:
        spec = sys.argv[sys.argv.index('--frames') + 1]
        for item in spec.split(','):
            tt = float(item)
            Image.fromarray(R.frame(tt)).save(os.path.join(outdir, f'f_{tt:06.3f}.jpg'), quality=90)
        return
    n = int(SEGLEN * FPS)
    for k in range(1, 8):
        ts = [(k - 1) * SEGLEN + f / FPS for f in range(n)]
        if k > 1:  # extend-style: start on the source clip's exact last frame
            ts = [(k - 1) * SEGLEN - 1 / FPS] + ts
        path = os.path.join(outdir, f'p{k}.mp4')
        p = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}',
                              '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'medium', '-crf', '14',
                              '-pix_fmt', 'yuv420p', path], stdin=subprocess.PIPE)
        for tt in ts:
            p.stdin.write(R.frame(tt).tobytes())
        p.stdin.close(); p.wait()
        print('wrote', path, len(ts), 'frames', flush=True)

if __name__ == '__main__':
    main()
