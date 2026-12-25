"""Render the Uraikal demo video (1920x1080, 30 fps) with voice, music and sound effects.

    python video/tts.py                 # once: narration -> video/out/voice/*.wav
    python video/make_video.py          # full render -> video/out/uraikal_demo.mp4
    python video/make_video.py --stills 5,20,40   # preview frames at given seconds

Everything (animation, 3D projection, music, sound effects) is generated here with
numpy + Pillow; the narration is a neural TTS voice. Numbers shown are the real
results from runs/patram_test/report.json.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import sys
import wave
from functools import lru_cache
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
OUT = ROOT / "out"
VOICE_DIR = OUT / "voice"
W, H, FPS = 1920, 1080, 30
SR = 48000
VO = 0.45          # voice starts this long after a scene starts
PAD = 1.15         # silence after the voice in each scene
XFADE = 0.3        # crossfade between scenes
FF = imageio_ffmpeg.get_ffmpeg_exe()

sys.path.insert(0, str(ROOT))
from script import SCENES  # noqa: E402

# ------------------------------------------------------------------ style
FONTS = {
    "reg": "C:/Windows/Fonts/segoeui.ttf", "semi": "C:/Windows/Fonts/seguisb.ttf",
    "bold": "C:/Windows/Fonts/segoeuib.ttf", "black": "C:/Windows/Fonts/seguibl.ttf",
    "light": "C:/Windows/Fonts/segoeuil.ttf",
    "mono": "C:/Windows/Fonts/consola.ttf", "monob": "C:/Windows/Fonts/consolab.ttf",
}
TAMIL = ("C:/Windows/Fonts/Nirmala.ttc", 1)
INK = (17, 17, 20)
GREY = (110, 112, 120)
WHITE = (255, 255, 255)
GOLD = (245, 179, 1)
GOLD2 = (255, 214, 102)
GREEN = (34, 197, 94)
RED = (239, 68, 68)
AMBER = (245, 158, 11)
BLUE = (10, 132, 255)
PURPLE = (139, 92, 246)


@lru_cache(None)
def fnt(name, size):
    if name == "tamil":
        return ImageFont.truetype(TAMIL[0], size, index=TAMIL[1])
    return ImageFont.truetype(FONTS[name], size)


def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def prog(t, a, b):
    if b <= a:
        return 1.0 if t >= a else 0.0
    return clamp((t - a) / (b - a))


def eo(x):  # ease out cubic
    return 1 - (1 - x) ** 3


def eio(x):
    return 4 * x ** 3 if x < .5 else 1 - (-2 * x + 2) ** 3 / 2


def back(x, s=1.6):
    x = x - 1
    return 1 + (s + 1) * x ** 3 + s * x ** 2


def lerp(a, b, x):
    return a + (b - a) * x


def mix(c1, c2, x):
    return tuple(int(lerp(a, b, x)) for a, b in zip(c1, c2))


# ------------------------------------------------------------------ text & sprites
@lru_cache(4096)
def text_img(s, size, font="bold", color=INK):
    f = fnt(font, size)
    asc, desc = f.getmetrics()
    w = int(f.getlength(s)) + 12
    im = Image.new("RGBA", (max(w, 2), asc + desc + 12), (0, 0, 0, 0))
    ImageDraw.Draw(im).text((6, 6), s, font=f, fill=color)
    return im


@lru_cache(512)
def grad_text(s, size, font="black", top=GOLD2, bottom=GOLD):
    m = text_img(s, size, font, WHITE).getchannel("A")
    g = Image.new("RGB", m.size)
    d = ImageDraw.Draw(g)
    for y in range(m.size[1]):
        d.line([(0, y), (m.size[0], y)], fill=mix(top, bottom, y / max(1, m.size[1] - 1)))
    out = g.convert("RGBA")
    out.putalpha(m)
    return out


@lru_cache(16)
def tamil_word(size, top=(255, 236, 170), bottom=GOLD):
    """உரைகல், shaped by Windows (Pillow here has no Tamil shaping); size ~ font px."""
    m = Image.open(ROOT / "tamil_uraikal.png").getchannel("A")
    h = int(size * 1.05)
    m = m.resize((int(m.width * h / m.height), h), Image.LANCZOS)
    g = Image.new("RGB", m.size)
    d = ImageDraw.Draw(g)
    for y in range(h):
        d.line([(0, y), (m.width, y)], fill=mix(top, bottom, y / max(1, h - 1)))
    out = g.convert("RGBA")
    out.putalpha(m)
    return out


def with_alpha(im, a):
    if a >= 0.999:
        return im
    im = im.copy()
    im.putalpha(im.getchannel("A").point(lambda v: int(v * a)))
    return im


def put(cv, im, x, y, anchor="mm", alpha=1.0, scale=1.0):
    if alpha <= 0.003 or scale <= 0.01:
        return
    if abs(scale - 1) > 0.002:
        im = im.resize((max(1, int(im.width * scale)), max(1, int(im.height * scale))), Image.BICUBIC)
    im = with_alpha(im, alpha)
    ax = {"l": 0, "m": .5, "r": 1}[anchor[0]]
    ay = {"t": 0, "m": .5, "b": 1}[anchor[1]]
    cv.paste(im, (int(x - im.width * ax), int(y - im.height * ay)), im)


def text(cv, s, x, y, size, font="bold", color=INK, anchor="mm", alpha=1.0, scale=1.0):
    put(cv, text_img(s, size, font, color), x, y, anchor, alpha, scale)


def rich(segs):
    """segs: list of (text, size, font, color) -> one RGBA line image (shared baseline)."""
    ims = [text_img(*s) for s in segs]
    w = sum(i.width - 12 for i in ims) + 12
    h = max(i.height for i in ims)
    out = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    x = 0
    for (s, size, font, color), im in zip(segs, ims):
        asc = fnt(font, size).getmetrics()[0]
        maxasc = max(fnt(f, sz).getmetrics()[0] for _, sz, f, _ in segs)
        out.paste(im, (x, maxasc - asc), im)
        x += im.width - 12
    return out


@lru_cache(256)
def rrect(w, h, r, fill, outline=None, width=0):
    im = Image.new("RGBA", (int(w), int(h)), (0, 0, 0, 0))
    ImageDraw.Draw(im).rounded_rectangle([0, 0, int(w) - 1, int(h) - 1], r, fill=fill,
                                         outline=outline, width=width)
    return im


@lru_cache(64)
def glow(w, h, color, strength=160, blur=40):
    im = Image.new("RGBA", (w + blur * 4, h + blur * 4), color + (0,))
    ImageDraw.Draw(im).ellipse([blur * 2, blur * 2, blur * 2 + w, blur * 2 + h], fill=color + (strength,))
    return im.filter(ImageFilter.GaussianBlur(blur))


SHADOW = None


def shadow_sprite():
    global SHADOW
    if SHADOW is None:
        im = Image.new("RGBA", (700, 200), (0, 0, 0, 0))
        ImageDraw.Draw(im).ellipse([60, 60, 640, 140], fill=(0, 0, 0, 120))
        SHADOW = im.filter(ImageFilter.GaussianBlur(28))
    return SHADOW


# ------------------------------------------------------------------ backgrounds
_yy, _xx = np.mgrid[0:54, 0:96].astype(np.float32)
_yy /= 54.0
_xx /= 54.0


def blobs(t, base, spots, strength=0.85):
    img = np.ones((54, 96, 3), np.float32) * (np.array(base, np.float32) / 255)
    for i, (c, cx, cy, r, sp) in enumerate(spots):
        x = cx + 0.18 * math.sin(t * sp + i * 1.7)
        y = cy + 0.13 * math.cos(t * sp * 0.8 + i * 2.3)
        a = np.exp(-((_xx - x * 96 / 54) ** 2 + (_yy - y) ** 2) / (r * r))[..., None] * strength
        img = img * (1 - a) + (np.array(c, np.float32) / 255) * a
    return Image.fromarray((img * 255).clip(0, 255).astype(np.uint8)).resize((W, H), Image.BICUBIC)


LIGHT_COOL = [((190, 225, 255), .15, .2, .35, .4), ((235, 210, 255), .85, .8, .38, .35),
              ((210, 255, 240), .9, .15, .3, .5)]
LIGHT_WARM = [((255, 226, 190), .1, .85, .4, .35), ((255, 205, 225), .85, .25, .35, .45),
              ((230, 245, 200), .55, .5, .3, .3)]
DARK_GLOW = [((20, 90, 60), .2, 1.15, .45, .3), ((150, 70, 10), .8, 1.2, .45, .35),
             ((60, 30, 110), .5, 1.25, .35, .25)]
DARK_GOLD = [((90, 60, 0), .5, 1.2, .55, .3), ((40, 25, 70), .1, .1, .4, .2)]


def bg_light(t, warm=False):
    return blobs(t * 0.6, (250, 250, 252), LIGHT_WARM if warm else LIGHT_COOL, 0.7)


def bg_dark(t, gold=False):
    return blobs(t * 0.5, (6, 6, 8), DARK_GOLD if gold else DARK_GLOW, 0.75)


STONE = None


def stone_bg():
    global STONE
    if STONE is None:
        rng = np.random.default_rng(3)
        n = rng.normal(0, 1, (H // 4, W // 4)).astype(np.float32)
        im = Image.fromarray(((n * 10) + 22).clip(0, 255).astype(np.uint8)).resize((W, H), Image.BICUBIC)
        im = im.filter(ImageFilter.GaussianBlur(2))
        yy, xx = np.mgrid[0:H, 0:W]
        v = 1 - 0.55 * (((xx - W / 2) / (W / 1.3)) ** 2 + ((yy - H / 2) / (H / 1.1)) ** 2)
        arr = (np.array(im, np.float32) * v.clip(0.2, 1))
        STONE = Image.fromarray(np.stack([arr, arr, arr * 1.05], -1).clip(0, 255).astype(np.uint8))
    return STONE.copy()


# ------------------------------------------------------------------ 3D helpers
FOC, CAMD = 1400.0, 1400.0


def rotm(rx=0.0, ry=0.0, rz=0.0):
    rx, ry, rz = map(math.radians, (rx, ry, rz))
    cx, sx, cy, sy, cz, sz = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rx @ Ry @ Rz


def project(P, cx=W / 2, cy=H / 2, f=FOC, d=CAMD):
    z = P[:, 2] + d
    z = np.maximum(z, 50)
    return np.stack([cx + f * P[:, 0] / z, cy + f * P[:, 1] / z], 1), z


def coeffs(dst, src):
    A, B = [], []
    for (x, y), (X, Y) in zip(dst, src):
        A.append([x, y, 1, 0, 0, 0, -X * x, -X * y]); B.append(X)
        A.append([0, 0, 0, x, y, 1, -Y * x, -Y * y]); B.append(Y)
    return np.linalg.solve(np.array(A, float), np.array(B, float)).tolist()


def card3d(cv, im, pos=(0, 0, 0), rot=(0, 0, 0), height=500, alpha=1.0, shadow=True, shade=True):
    """Draw image `im` as a flat card in 3D. pos in px relative to screen centre (z away)."""
    if alpha <= 0.01:
        return None
    w = height * im.width / im.height
    corners = np.array([[-w / 2, -height / 2, 0], [w / 2, -height / 2, 0],
                        [w / 2, height / 2, 0], [-w / 2, height / 2, 0]])
    P = corners @ rotm(*rot).T + np.array(pos, float)
    pts, z = project(P)
    x0, y0 = np.floor(pts.min(0)).astype(int)
    x1, y1 = np.ceil(pts.max(0)).astype(int)
    bw, bh = x1 - x0, y1 - y0
    if bw < 2 or bh < 2 or bw > 6000 or bh > 6000:
        return None
    if shadow:
        sw = int(abs(pts[1, 0] - pts[0, 0]) * 1.15) + 20
        put(cv, shadow_sprite(), (pts[2, 0] + pts[3, 0]) / 2, max(pts[2, 1], pts[3, 1]) + 10,
            alpha=0.75 * alpha, scale=sw / 600)
    src = [(0, 0), (im.width, 0), (im.width, im.height), (0, im.height)]
    dst = [(p[0] - x0, p[1] - y0) for p in pts]
    try:
        c = coeffs(dst, src)
    except np.linalg.LinAlgError:
        return None
    warped = im.convert("RGBA").transform((bw, bh), Image.PERSPECTIVE, c, Image.BICUBIC)
    # mask the warped quad (transform fills outside with black transparent already for RGBA)
    if shade:
        n = rotm(*rot) @ np.array([0, 0, -1.0])
        k = clamp(abs(n[2]), 0.55, 1.0)
        if k < 0.999:
            r, g, b, a = warped.split()
            r, g, b = (ch.point(lambda v: int(v * k)) for ch in (r, g, b))
            warped = Image.merge("RGBA", (r, g, b, a))
    put(cv, warped, x0, y0, "lt", alpha)
    return pts


# ------------------------------------------------------------------ assets
def load_doc(case, name, h=900):
    im = Image.open(REPO / "data" / case / name).convert("RGB")
    im = im.resize((int(im.width * h / im.height), h), Image.LANCZOS)
    bordered = Image.new("RGB", (im.width + 8, im.height + 8), (225, 225, 230))
    bordered.paste(im, (4, 4))
    return bordered.convert("RGBA")


DOCS = {}


def docs():
    if not DOCS:
        for n in ("invoice", "ewaybill", "lr"):
            DOCS[n] = load_doc("test/case_0024", f"{n}.jpg")
        DOCS["demo_invoice"] = load_doc("dev/case_0001", "invoice.jpg", 1100)
    return DOCS


REPORT = json.loads((REPO / "runs/patram_test/report.json").read_text(encoding="utf-8"))
S_BASE = REPORT["summaries"]["baseline"]
S_FULL = REPORT["summaries"]["full"]


# ------------------------------------------------------------------ scene helpers
def chip(label, size=34, fg=INK, bg=(255, 255, 255, 235), pad=26, font="semi", border=None):
    t = text_img(label, size, font, fg)
    w, h = t.width - 12 + pad * 2, int(size * 1.9)
    base = rrect(w, h, h // 2, bg, border, 2 if border else 0).copy()
    base.paste(t, (pad - 6, (h - t.height) // 2), t)
    return base


def pop(t, t0, dur=0.45):
    x = prog(t, t0, t0 + dur)
    return (back(x) if x > 0 else 0.0), clamp(x * 2.5)


def checkmark(d, cx, cy, s, color, width=10):
    d.line([(cx - s * .45, cy), (cx - s * .12, cy + s * .33), (cx + s * .5, cy - s * .35)],
           fill=color, width=width, joint="curve")


@lru_cache(16)
def icon_disc(kind, size=150):
    col = {"ok": GREEN, "bad": RED, "rev": AMBER}[kind]
    im = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.ellipse([0, 0, size - 1, size - 1], fill=col)
    c = size / 2
    if kind == "ok":
        checkmark(d, c, c, size * .55, WHITE, int(size * .09))
    elif kind == "bad":
        d.rounded_rectangle([c - size * .05, c - size * .3, c + size * .05, c + size * .1], 6, fill=WHITE)
        d.ellipse([c - size * .065, c + size * .17, c + size * .065, c + size * .3], fill=WHITE)
    else:
        q = text_img("?", int(size * .7), "black", WHITE)
        im.paste(q, (int(c - q.width / 2), int(c - q.height / 2 - size * .03)), q)
    return im


# ================================================================== scenes
# Each scene: draw(t) -> Image, with t = seconds since the narration started (may be < 0).

def s_hook(t):
    cv = bg_light(t + 3)
    bubbles = [
        (0.0, "l", "Truck driver", (249, 115, 22), "D",
         [[("Stopped at the checkpost again...", 40, "semi", INK)]]),
        (2.0, "l", "GST mobile squad", (71, 85, 105), "G",
         [[("E-way bill:     ", 38, "semi", INK), ("TN 38 TK 11", 40, "monob", INK), ("0", 40, "monob", RED), ("4", 40, "monob", INK)],
          [("Lorry receipt:  ", 38, "semi", INK), ("TN 38 TK 11", 40, "monob", INK), ("8", 40, "monob", RED), ("4", 40, "monob", INK)]]),
        (5.0, "r", "", BLUE, "", [[("It's just one digit!", 42, "semi", WHITE)]]),
    ]
    y = 200
    for t0, side, name, col, ini, lines in bubbles:
        rows = [rich(l) for l in lines]
        bw = max(r.width for r in rows) + 56
        bh = sum(r.height for r in rows) + 40
        s, a = pop(t, t0, 0.5)
        fill = (BLUE + (255,)) if side == "r" else (236, 238, 242, 255)
        b = rrect(bw, bh, 34, fill).copy()
        yy = 20
        for r in rows:
            b.paste(r, (28, yy), r)
            yy += r.height
        if side == "l":
            x = 360
            if a > 0:
                av = Image.new("RGBA", (96, 96), (0, 0, 0, 0))
                ImageDraw.Draw(av).ellipse([0, 0, 95, 95], fill=col)
                put(av, text_img(ini, 46, "bold", WHITE), 48, 46)
                put(cv, av, 300, y + 40 + (1 - a) * 20, alpha=a, scale=s)
                text(cv, name, x, y - 22, 28, "semi", GREY, "lm", alpha=a)
            put(cv, b, x, y + (1 - a) * 30, "lt", a, 1)
        else:
            x = W - 300
            put(cv, b, x, y + (1 - a) * 30, "rt", a, 1)
            text(cv, "Sent", x - 10, y + bh + 22, 24, "reg", GREY, "rm", alpha=a)
        y += bh + 90
    # DETAINED stamp
    x = prog(t, 6.6, 7.0)
    if x > 0:
        lab = text_img("GOODS DETAINED", 104, "black", RED)
        sw_ = lab.width + 80
        st = Image.new("RGBA", (sw_, 230), (0, 0, 0, 0))
        d = ImageDraw.Draw(st)
        d.rounded_rectangle([8, 8, sw_ - 9, 221], 26, outline=RED + (255,), width=14)
        put(st, lab, sw_ / 2, 112)
        st = st.rotate(-7, expand=True, resample=Image.BICUBIC)
        put(cv, st, W / 2, 900, alpha=clamp(x * 3) * 0.92, scale=lerp(2.4, 1.0, eo(x)))
    sh = prog(t, 7.0, 7.35)
    if 0 < sh < 1:
        k = int(14 * (1 - sh) * math.sin(sh * 40))
        cv = ImageChops.offset(cv, k, -k // 2)
    return cv


def s_papers(t):
    cv = bg_light(t, warm=True)
    D = docs()
    a1 = 1 - prog(t, 3.4, 3.9)
    s, a = pop(t, 0.0, 0.6)
    text(cv, "Every consignment.", W / 2, 470, 96, "black", INK, alpha=a * a1, scale=lerp(.9, 1, s))
    s2, a2 = pop(t, 1.6, 0.6)
    put(cv, grad_text("Three papers.", 120, "black", (255, 140, 0), (230, 60, 60)), W / 2, 600,
        alpha=a2 * a1, scale=lerp(.9, 1, s2))
    specs = [("invoice", "Tax invoice", 3.6, -560, 22), ("ewaybill", "E-way bill", 4.6, 0, 0),
             ("lr", "Lorry receipt", 5.6, 560, -22)]
    order = [specs[0], specs[2], specs[1]]
    for key, label, t0, x, ry in order:
        x_ = prog(t, t0, t0 + 1.0)
        if x_ <= 0:
            continue
        e = eo(x_)
        bob = math.sin((t - t0) * 1.3 + x) * 10 * e
        sway = math.sin(t * 0.5) * 6
        pos = (x * e + 900 * (1 - e) * (1 if x >= 0 else -1) * (0.3 if x == 0 else 1),
               -40 + 700 * (1 - e) + bob, -60 * (x == 0) + 900 * (1 - e))
        rot = (8 * (1 - e) + 4, ry + 70 * (1 - e) * (-1 if x > 0 else 1) + sway, -6 * (1 - e))
        card3d(cv, D[key], pos, rot, 560, alpha=clamp(x_ * 3))
        la = prog(t, t0 + 0.6, t0 + 1.1)
        text(cv, label, W / 2 + x * 0.93, 900, 44, "bold", INK, alpha=la)
    for i, lab in enumerate(["busy clerks", "phone photos", "in a hurry"]):
        s, a = pop(t, 7.6 + i * 0.45, 0.45)
        put(cv, chip(lab, 34, WHITE, (17, 17, 20, 235)), W / 2 + (i - 1) * 330, 120, alpha=a, scale=s)
    return cv


def s_problem(t):
    cv = bg_dark(t)
    a = prog(t, 0.0, 0.5) * (1 - prog(t, 2.5, 2.9))
    up = eo(prog(t, 2.5, 2.9)) * 60
    text(cv, "Reading is not the hard part.", W / 2, H / 2 - up, 92, "bold", WHITE, alpha=a,
         scale=lerp(.95, 1, eo(prog(t, 0, .5))))
    a2 = prog(t, 2.7, 3.2) * (1 - prog(t, 5.8, 6.2))
    if a2 > 0:
        line = text_img("Knowing when it's ", 96, "bold", WHITE)
        word = text_img("wrong", 96, "black", WHITE)
        tw = line.width + word.width - 12
        x0 = W / 2 - tw / 2
        hx = eo(prog(t, 3.6, 4.2))
        if hx > 0:
            box = rrect(int((word.width + 10) * hx) + 2, word.height - 4, 14, RED + (255,))
            put(cv, box, x0 + line.width - 18, H / 2 + 4, "lm", a2)
        put(cv, line, x0, H / 2, "lm", a2)
        put(cv, word, x0 + line.width - 12, H / 2, "lm", a2)
    words = [("ZERO", 7.7), ("SILENT", 8.1), ("ERRORS", 8.5)]
    for i, (w_, t0) in enumerate(words):
        x = prog(t, t0, t0 + 0.28)
        if x > 0:
            im = grad_text(w_, 190, "black", WHITE, (200, 205, 215)) if i < 2 else grad_text(w_, 190, "black", GOLD2, GOLD)
            put(cv, im, W / 2, 300 + i * 220, alpha=clamp(x * 2), scale=lerp(1.6, 1, eo(x)))
    ga = prog(t, 6.2, 7.6)
    if ga > 0 and t < 7.7:
        text(cv, "One goal.", W / 2, H / 2, 110, "black", WHITE, alpha=ga * (1 - prog(t, 7.4, 7.7)))
    return cv


def s_name(t):
    cv = stone_bg()
    # gold bar rubbing across the stone, leaving a streak
    x = eio(prog(t, -0.4, 1.1))
    sx0, sx1, sy = 380, 1540, 760
    cur = lerp(sx0, sx1, x)
    if x > 0:
        streak = Image.new("RGBA", (int(cur - sx0) + 2, 60), (0, 0, 0, 0))
        d = ImageDraw.Draw(streak)
        rng = random.Random(7)
        for i in range(0, streak.width, 3):
            jit = rng.randint(-6, 6)
            d.line([(i, 14 + jit), (i, 46 + rng.randint(-6, 6))], fill=mix(GOLD2, GOLD, rng.random()) + (235,), width=3)
        streak = streak.filter(ImageFilter.GaussianBlur(1.2))
        put(cv, glow(int(cur - sx0) + 40, 60, GOLD, 90, 30), (sx0 + cur) / 2, sy, alpha=0.8)
        put(cv, streak, sx0, sy, "lm")
    if x < 1:
        bar = rrect(150, 90, 18, GOLD2 + (255,)).copy()
        ImageDraw.Draw(bar).rectangle([0, 50, 149, 89], fill=GOLD + (255,))
        put(cv, bar, cur, sy - 30, alpha=clamp(prog(t, -0.4, -0.1)) * (1 - prog(t, 1.0, 1.3)))
    s, a = pop(t, 0.5, 0.7)
    put(cv, grad_text("Uraikal", 210, "black"), W / 2, 380, alpha=a, scale=lerp(.85, 1, s))
    s2, a2 = pop(t, 2.2, 0.7)
    put(cv, tamil_word(120), W / 2, 580, alpha=a2, scale=lerp(.85, 1, s2))
    a3 = prog(t, 4.0, 4.6)
    text(cv, "Tamil: the touchstone goldsmiths rub gold on to test it", W / 2, 900, 40, "semi", (220, 210, 180), alpha=a3)
    a4 = prog(t, 7.2, 7.8)
    text(cv, "Every value is tested before it is trusted.", W / 2, 965, 46, "bold", WHITE, alpha=a4)
    return cv


def read_card(title, tag, body, accent, w=780, h=168):
    im = rrect(w, h, 28, (255, 255, 255, 245), (225, 228, 236, 255), 2).copy()
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([0, 0, 14, h - 1], 7, fill=accent + (255,))
    put(im, chip(tag, 24, WHITE, accent + (255,), 16, "bold"), 40, 44, "lm")
    put(im, text_img(title, 34, "bold", INK), 40 + chip(tag, 24, WHITE, accent + (255,), 16, "bold").width + 14, 44, "lm")
    put(im, body, 40, 116, "lm")
    return im


def s_pipeline(t):
    cv = bg_light(t + 10)
    D = docs()
    e = eo(prog(t, -0.3, 0.8))
    card3d(cv, D["invoice"], (-640 - 300 * (1 - e), 0, 100), (4, 24 + math.sin(t * .6) * 4, 0), 560, alpha=e)
    # Patram chip
    s, a = pop(t, 0.6, 0.6)
    pulse = 0.5 + 0.5 * math.sin(t * 3)
    put(cv, glow(320, 200, PURPLE, int(90 + 70 * pulse), 40), W / 2 - 230, H / 2, alpha=a)
    pc = rrect(330, 170, 36, (20, 20, 28, 255)).copy()
    put(pc, grad_text("Patram 1.5", 54, "black", (200, 170, 255), (120, 160, 255)), 165, 70)
    put(pc, text_img("reads every page", 26, "semi", (190, 190, 210)), 165, 122)
    put(cv, pc, W / 2 - 230, H / 2, alpha=a, scale=lerp(.8, 1, s))
    # arrow doc -> Patram
    ax = eo(prog(t, 1.0, 1.6))
    d = ImageDraw.Draw(cv)
    if ax > 0:
        d.line([(560, H / 2), (560 + (W / 2 - 400 - 560) * ax, H / 2)], fill=(150, 120, 240), width=6)
    cards = [
        (3.8, "READ A", "Structured fields", BLUE,
         rich([('{"supplier_gstin": "', 28, "mono", GREY), ("36SJRCT2961D3Z0", 28, "monob", INK), ('", ...}', 28, "mono", GREY)])),
        (6.4, "READ B", "Verbatim, other order", PURPLE,
         rich([("... GSTIN ", 28, "mono", GREY), ("36SJRCT2961D3Z0", 28, "monob", INK), ("   A = B ", 28, "bold", GREEN)])),
        (10.2, "READ C", "Targeted question", AMBER,
         rich([("Q: e-way bill no.?  ->  ", 28, "mono", GREY), ('"UNREADABLE"', 30, "monob", AMBER)])),
        (15.0, "READ D", "Spell it out", GREEN, None),
    ]
    ys = [-345, -115, 115, 345]
    for (t0, tag, title, col, body), yy in zip(cards, ys):
        x_ = prog(t, t0, t0 + 0.7)
        if x_ <= 0:
            continue
        if body is None:
            seq = "3 6 S J R C T 2 9 6 1 D 3 Z 0"
            n = int(clamp((t - t0 - 0.4) / 3.2) * len(seq))
            body = rich([(seq[:n] if n else " ", 32, "monob", INK), ("|" if (t * 2) % 1 < .5 else " ", 32, "mono", GREEN)])
        im = read_card(title, tag, body, col)
        ee = eo(x_)
        card3d(cv, im, (430 + 500 * (1 - ee), yy, 0), (0, -14 - 50 * (1 - ee), 0), 168, alpha=clamp(x_ * 2.5), shadow=False)
        if ax >= 1:
            ImageDraw.Draw(cv).line([(W / 2 - 60, H / 2), (W / 2 + 10, H / 2 + yy)], fill=col, width=3)
    if prog(t, 13.0, 13.3) > 0 and t < 15:
        k = 0.5 + 0.5 * math.sin(t * 10)
        put(cv, glow(380, 120, AMBER, int(60 + 80 * k), 30), W / 2 + 470, H / 2 + 115 + 30, alpha=0.6)
    return cv


RULES = ["Supplier GSTIN valid", "Buyer GSTIN valid", "EWB from-GSTIN", "EWB to-GSTIN", "CGST+SGST / IGST",
         "Lines add up", "Words = figures", "EWB no. format", "Vehicle no. format", "LR vehicle format",
         "Validity 1 day / 200 km", "Booked within validity", "Invoice no. match", "Invoice date match",
         "Supplier GSTIN match", "Buyer GSTIN match", "Value match", "HSN match", "Vehicle no. match", "EWB no. match"]


def s_trust(t):
    cv = bg_dark(t + 5)
    p1 = 1 - prog(t, 8.4, 8.9)
    if p1 > 0:
        s, a = pop(t, -0.2, 0.5)
        text(cv, "Trusted only if", W / 2, 230, 64, "bold", (200, 200, 210), alpha=a * p1)
        s, a = pop(t, 0.9, 0.5)
        put(cv, chip("the reads agree", 56, INK, GOLD2 + (255,), 40, "black"), W / 2, 360, alpha=a * p1, scale=s)
        s, a = pop(t, 2.8, 0.5)
        text(cv, "or the page proves it", W / 2, 500, 58, "bold", WHITE, alpha=a * p1)
        proofs = [(4.3, "Line items add up to the total"), (5.6, "Amount in words = figures"), (7.0, "GSTIN checksum valid")]
        for i, (t0, lab) in enumerate(proofs):
            s, a = pop(t, t0, 0.45)
            c = rrect(560, 200, 30, (30, 32, 40, 240), (70, 74, 90, 255), 2).copy()
            dd = ImageDraw.Draw(c)
            dd.ellipse([30, 60, 110, 140], fill=GREEN + (255,))
            checkmark(dd, 70, 100, 50, WHITE, 7)
            words = lab.split(" ")
            mid = len(words) // 2 + (len(words) % 2)
            put(c, text_img(" ".join(words[:mid]), 34, "bold", WHITE), 135, 78, "lm")
            put(c, text_img(" ".join(words[mid:]), 34, "bold", WHITE), 135, 122, "lm")
            put(cv, c, W / 2 + (i - 1) * 600, 720, alpha=a * p1, scale=s)
    # 3D ring of the 20 rules
    rp = prog(t, 8.6, 9.6)
    if rp > 0:
        dim = 1 - 0.55 * prog(t, 12.2, 12.8)
        spin = t * 22
        R = rotm(-24, 0, 0)
        items = []
        for i, lab in enumerate(RULES):
            ang = math.radians(i * 360 / len(RULES) + spin)
            P = np.array([[math.sin(ang) * 780, 0, math.cos(ang) * 780]]) @ R.T
            items.append((P[0, 2], P, lab, i))
        items.sort(key=lambda z: -z[0])
        for z, P, lab, i in items:
            pts, zz = project(P, cy=H / 2 + 130)
            sc = FOC / zz[0]
            appear = clamp((rp * 20 - i * 0.6) / 3)
            depth = clamp(1 - (z + 780) / 1560 * 0.85)
            c = chip(lab, 30, WHITE, (36, 38, 48, 240), 22, "semi", (90, 95, 115, 255))
            put(cv, c, pts[0, 0], pts[0, 1], alpha=appear * depth * dim, scale=sc * 0.9 * eo(appear))
        a = eo(prog(t, 8.8, 9.5)) * (1 - prog(t, 12.0, 12.4))
        put(cv, grad_text("20", 230, "black"), W / 2, H / 2 - 30, alpha=a)
        text(cv, "GST rules, on trusted values only", W / 2, H / 2 + 120, 44, "bold", WHITE, alpha=a)
        s, a = pop(t, 12.4, 0.6)
        if a > 0:
            put(cv, glow(900, 260, GOLD, 120, 50), W / 2, H / 2, alpha=a)
            b = rrect(980, 220, 40, (20, 18, 10, 245), GOLD + (255,), 4).copy()
            put(b, grad_text("Confirm before accusing", 72, "black"), 490, 85)
            put(b, text_img("Patram re-checks every value behind a discrepancy", 32, "semi", (230, 220, 190)), 490, 162)
            put(cv, b, W / 2, H / 2, alpha=a, scale=s)
    return cv


def verdict_card(kind, title, l1, l2):
    col = {"ok": GREEN, "bad": RED, "rev": AMBER}[kind]
    im = rrect(500, 600, 44, (255, 255, 255, 250), mix(col, WHITE, .55) + (255,), 4).copy()
    put(im, icon_disc(kind, 170), 250, 170)
    put(im, text_img(title, 56 if len(title) < 10 else 46, "black", col), 250, 330)
    put(im, text_img(l1, 30, "semi", INK), 250, 430)
    put(im, text_img(l2, 30, "reg", GREY), 250, 480)
    return im


def s_verdicts(t):
    cv = bg_light(t + 20)
    s, a = pop(t, -0.2, 0.5)
    text(cv, "One of three answers", W / 2, 120, 64, "black", INK, alpha=a * (1 - prog(t, 8.4, 8.8)))
    cards = [(1.9, "ok", "CLEAR", "Every rule passes", "safe to dispatch", -560),
             (2.9, "bad", "DISCREPANCY", "Vehicle no.: LR ≠ e-way bill", "names the exact rule", 0),
             (5.7, "rev", "REVIEW", "E-way bill no. unreadable", "names the field to check", 560)]
    for t0, kind, title, l1, l2, x in cards:
        x_ = prog(t, t0, t0 + 0.7)
        if x_ <= 0:
            continue
        e = back(x_, 1.2)
        card3d(cv, verdict_card(kind, title, l1, l2), (x, 30 + math.sin(t + x) * 6, 0),
               (0, 90 * (1 - e), 0), 600, alpha=clamp(x_ * 3))
    s, a = pop(t, 8.8, 0.5)
    put(cv, chip("Uraikal never guesses.", 54, WHITE, (17, 17, 20, 245), 40, "black"), W / 2, 980, alpha=a, scale=s)
    return cv


ITEMS = [("Engine Oil 15W-40 5L", 248, 1399, "3,46,952"), ("LED Bulb 9W B22", 195, 67, "13,065"),
         ("Portland Cement OPC 53", 112, 419, "56,928"), ("Copper Winding Wire 1.2mm", 435, "856.50", "3,72,577.50")]


def s_demo(t):
    cv = bg_light(t + 30, warm=True)
    D = docs()
    e = eo(prog(t, -0.4, 0.6))
    card3d(cv, D["demo_invoice"], (-560, 20, 60), (3, 18 + math.sin(t * .5) * 3, 0), 760, alpha=e)
    s, a = pop(t, 0.0, 0.5)
    put(cv, chip("Real Patram 1.5 run  ·  dev case 0001", 30, WHITE, (17, 17, 20, 240)), 470, 70, alpha=a, scale=s)
    px, py, pw = 1010, 130, 820
    panel = rrect(pw, 640, 34, (255, 255, 255, 248), (225, 228, 236, 255), 2)
    put(cv, panel, px, py, "lt", alpha=e)
    text(cv, "Line items read by Patram", px + 40, py + 50, 36, "bold", INK, "lm", alpha=e)
    hdr = [("Item", 0), ("Qty", 430), ("Rate", 540), ("Amount", 660)]
    for h_, dx in hdr:
        text(cv, h_, px + 40 + dx, py + 110, 26, "semi", GREY, "lm", alpha=e)
    for i, (desc, q, r, amt) in enumerate(ITEMS):
        ra = prog(t, 0.5 + i * 0.25, 0.8 + i * 0.25)
        y = py + 170 + i * 80
        if i == 2:
            hl = prog(t, 3.0, 3.4)
            if hl > 0:
                put(cv, rrect(pw - 40, 70, 16, RED + (int(40 * hl),), RED + (int(255 * hl),), 3), px + 20, y, "lm")
        text(cv, desc, px + 40, y, 28, "semi", INK, "lm", alpha=ra)
        text(cv, str(q), px + 470, y, 28, "monob", INK, "lm", alpha=ra)
        text(cv, str(r), px + 580, y, 28, "monob", INK, "lm", alpha=ra)
        text(cv, amt, px + 690, y, 28, "monob", RED if (i == 2 and t > 3.2) else INK, "lm", alpha=ra)
    ca = prog(t, 4.0, 4.5)
    if ca > 0:
        line = rich([("112 × 419 = ", 38, "monob", INK), ("46,928", 38, "monob", GREEN),
                     ("   printed ", 30, "semi", GREY), ("56,928", 38, "monob", RED)])
        put(cv, line, px + 40, py + 520, "lm", ca)
        if t > 4.4:
            ww = text_img("56,928", 38, "monob", RED).width
            x2 = px + 40 + line.width - ww + 6
            ImageDraw.Draw(cv).line([(x2, py + 522), (x2 + (ww - 12) * eo(prog(t, 4.4, 4.8)), py + 522)], fill=RED, width=4)
    s, a = pop(t, 6.6, 0.5)
    vb = rrect(820, 110, 28, RED + (255,)).copy()
    put(vb, text_img("DISCREPANCY", 44, "black", WHITE), 30, 55, "lm")
    put(vb, text_img("Line 3: qty × rate ≠ amount", 30, "semi", (255, 228, 228)), 790, 55, "rm")
    put(cv, vb, px + pw / 2, py + 710, alpha=a, scale=s)
    c = prog(t, 8.8, 10.4)
    if c > 0:
        n = int(round(31 * eo(c)))
        s, a = pop(t, 8.8, 0.4)
        im = rich([(f"{n}", 80, "black", GREEN), (" / 31", 54, "bold", INK), ("  fields read correctly", 34, "semi", GREY)])
        put(cv, im, px + pw / 2, py + 845, alpha=a, scale=s)
    return cv


def box_faces(x0, x1, y1, z0, z1):
    V = np.array([[x0, 0, z0], [x1, 0, z0], [x1, y1, z0], [x0, y1, z0],
                  [x0, 0, z1], [x1, 0, z1], [x1, y1, z1], [x0, y1, z1]], float)
    F = {"front": [0, 1, 2, 3], "back": [5, 4, 7, 6], "left": [4, 0, 3, 7], "right": [1, 5, 6, 2],
         "top": [3, 2, 6, 7]}
    return V, F


def s_results(t):
    cv = bg_dark(t + 40)
    for i, lab in enumerate(["60 unseen consignments", "13 fault types", "phone-photo damage"]):
        s, a = pop(t, 0.2 + i * 0.6, 0.45)
        put(cv, chip(lab, 30, WHITE, (40, 42, 52, 235), 24, "semi", (90, 95, 115, 255)), 260 + i * 400, 90, alpha=a, scale=s)
    # 3D bar chart
    ry = -28 + 10 * eio(prog(t, 0, 16))
    R = rotm(-18, ry, 0)
    cx, cy = 650, 760
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    def P(V):
        Q = (V @ R.T) * np.array([1, -1, 1])
        pts, z = project(Q, cx, cy, 1300, 1500)
        return pts, Q
    # floor grid
    ga = prog(t, 0.0, 0.8)
    for gx in range(-500, 501, 100):
        a_, _ = P(np.array([[gx, 0, -300.0], [gx, 0, 300.0]]))
        d.line([tuple(a_[0]), tuple(a_[1])], fill=(90, 95, 120, int(90 * ga)), width=2)
    for gz in range(-300, 301, 100):
        a_, _ = P(np.array([[-500, 0, gz * 1.0], [500, 0, gz * 1.0]]))
        d.line([tuple(a_[0]), tuple(a_[1])], fill=(90, 95, 120, int(90 * ga)), width=2)
    bars = [(-330, -70, 36, (226, 75, 75), 5.2, 7.6), (70, 330, 6, GOLD, 8.9, 9.6)]
    vals = []
    for x0, x1, v, col, t0, t1 in bars:
        g = eo(prog(t, t0, t1))
        h = max(2.0, 14.0 * v * g)
        V, Fc = box_faces(x0, x1, h, -110, 110)
        pts, Q = P(V)
        faces = []
        for name, idx in Fc.items():
            q = Q[idx]
            nrm = np.cross(q[1] - q[0], q[2] - q[0])
            cen = q.mean(0)
            if np.dot(nrm, cen + np.array([0, 0, 1500])) >= 0:
                continue
            k = {"top": 1.15, "front": 1.0, "left": .72, "right": .72, "back": .6}[name]
            faces.append((cen[2], [tuple(pts[i]) for i in idx], tuple(min(255, int(c * k)) for c in col)))
        for _, poly, c in sorted(faces, key=lambda f: -f[0]):
            d.polygon(poly, fill=c + (255 if g > 0 else 0,), outline=tuple(min(255, int(x * 1.2)) for x in c) + (255,))
        top = P(np.array([[(x0 + x1) / 2, h + 20, 0.0]]))[0][0]
        base = P(np.array([[(x0 + x1) / 2, 0, -150.0]]))[0][0]
        vals.append((top, base, int(round(v * g)), g, col))
    cv.paste(layer, (0, 0), layer)
    labels = ["1-read baseline", "Uraikal"]
    for (top, base, n, g, col), lab in zip(vals, labels):
        if g > 0:
            text(cv, str(n), top[0], top[1] - 40, 96, "black", WHITE)
        text(cv, lab, base[0], base[1] + 50, 38, "bold", (210, 210, 220), alpha=ga)
    text(cv, "silent errors (wrong automatic verdicts)", 650, 990, 32, "semi", (160, 165, 180), alpha=ga)
    s, a = pop(t, 10.1, 0.4)
    put(cv, glow(500, 200, GOLD, 90, 40), 1500, 300, alpha=a)
    put(cv, grad_text("6× fewer", 140, "black"), 1500, 300, alpha=a, scale=lerp(1.5, 1, eo(prog(t, 10.1, 10.4))))
    tiles = [(11.7, "94.4%", "of faulty consignments caught", GREEN, f"baseline {S_BASE['discrepancy_catch_rate']*100:.1f}%"),
             (15.1, "0", "bad consignments passed as CLEAR", GOLD2, "zero missed")]
    for i, (t0, big, small, col, sub) in enumerate(tiles):
        s, a = pop(t, t0, 0.5)
        tl = rrect(640, 220, 34, (28, 30, 38, 240), (80, 84, 100, 255), 2).copy()
        val = big
        if big.endswith("%"):
            val = f"{float(big[:-1]) * eo(prog(t, t0, t0 + 1.2)):.1f}%"
        put(tl, grad_text(val, 96, "black", mix(col, WHITE, .3), col), 40, 92, "lm")
        put(tl, text_img(small, 30, "semi", WHITE), 40, 165, "lm")
        put(tl, text_img(sub, 24, "reg", (150, 155, 170)), 600, 40, "rm")
        put(cv, tl, 1500, 560 + i * 260, alpha=a, scale=s)
    return cv


TERM = [
    "60 cases from data/test; backend cached(hf:bharatgenai/Patram1.5-7B:4bit)",
    "",
    "      mode | coverage | silent err | missed | catch | trusted-field prec",
    "  baseline |   100.0% | 36 (60.0%) |      0 | 38.9% |  95.2%",
    "      full |    81.7% |  6 (10.0%) |      0 | 94.4% |  99.4%",
    "",
    "model calls: 784 (0 live), mean model latency 9.53 s/call (recorded)",
]
CMD = "$ python -m uraikal.evaluate --backend replay --run runs/patram_test"


def s_repro(t):
    cv = bg_light(t + 50)
    tw, th = 1500, 640
    term = rrect(tw, th, 30, (18, 19, 24, 255)).copy()
    d = ImageDraw.Draw(term)
    for i, c in enumerate([(255, 95, 87), (255, 189, 46), (40, 200, 64)]):
        d.ellipse([30 + i * 40, 26, 54 + i * 40, 50], fill=c)
    put(term, text_img("uraikal - replay (no GPU)", 24, "semi", (140, 140, 155)), tw / 2, 38)
    n = int(clamp((t - 0.2) / 2.4) * len(CMD))
    put(term, text_img(CMD[:n] + ("_" if (t * 2) % 1 < .5 else ""), 30, "mono", (230, 230, 240)), 40, 110, "lm")
    for i, line in enumerate(TERM):
        a = prog(t, 2.9 + i * 0.18, 3.1 + i * 0.18)
        if a <= 0 or not line:
            continue
        col = (200, 200, 210)
        if line.strip().startswith("full"):
            col = GOLD2
        if line.startswith("model calls"):
            col = (90, 230, 140)
        put(term, with_alpha(text_img(line, 28, "monob" if col != (200, 200, 210) else "mono", col), a), 40, 180 + i * 56, "lm")
    if t > 4.6:
        hl = prog(t, 4.6, 5.0)
        hw = text_img("model calls: 784 (0 live)", 28, "monob").width
        ImageDraw.Draw(term).rounded_rectangle([30, 180 + 6 * 56 - 26, 40 + hw, 180 + 6 * 56 + 26], 10,
                                               outline=(90, 230, 140, int(255 * hl)), width=3)
    e = eo(prog(t, -0.4, 0.8))
    card3d(cv, term, (0, 30 + 300 * (1 - e), 0), (10 * (1 - e) + 3, -8 * (1 - e) + math.sin(t * .6) * 3, 0), th, alpha=e)
    s, a = pop(t, 5.0, 0.5)
    put(cv, chip("No GPU needed  ·  reproduces exactly", 40, WHITE, GREEN + (255,), 36, "black"), W / 2, 980, alpha=a, scale=s)
    return cv


def s_close(t):
    p1 = 1 - prog(t, 9.4, 9.9)
    if p1 > 0.001:
        cv = bg_dark(t + 60)
        s, a = pop(t, -0.2, 0.5)
        put(cv, chip("Still hard", 40, INK, AMBER + (255,), 30, "black"), W / 2, 200, alpha=a * p1, scale=s)
        text(cv, "Misreads Patram repeats on every read", W / 2, 330, 60, "bold", WHITE, alpha=prog(t, 0.3, 0.8) * p1)
        sw = prog(t, 2.6, 3.1)
        line = rich([("GSTIN  07RG", 64, "monob", (200, 200, 210)), ("EC", 64, "monob", GREEN),
                     ("A4304Q3ZP", 64, "monob", (200, 200, 210)), ("   ->   ", 48, "bold", GREY),
                     ("07RG", 64, "monob", (200, 200, 210)), ("CE", 64, "monob", RED), ("A4304Q3ZP", 64, "monob", (200, 200, 210))])
        put(cv, line, W / 2, 470, alpha=sw * p1)
        text(cv, "the GSTIN checksum still catches it, so Uraikal flags it instead of guessing", W / 2, 560, 32, "semi",
             (160, 165, 180), alpha=prog(t, 3.4, 3.9) * p1)
        s, a = pop(t, 5.6, 0.45)
        put(cv, chip("Next", 40, WHITE, BLUE + (255,), 30, "black"), W / 2, 720, alpha=a * p1, scale=s)
        for i, lab in enumerate(["Zoomed re-reads", "Handwritten bilties", "Regional-script LRs"]):
            s, a = pop(t, 6.2 + i * 0.5, 0.45)
            put(cv, chip(lab, 38, WHITE, (40, 42, 52, 240), 30, "semi", (90, 95, 115, 255)), W / 2 + (i - 1) * 470, 840,
                alpha=a * p1, scale=s)
        if p1 >= 1:
            return cv
        first = cv
    else:
        first = None
    cv = bg_dark(t + 60, gold=False)
    s, a = pop(t, 9.7, 0.8)
    put(cv, glow(900, 300, GOLD, 70, 60), W / 2, 380, alpha=a)
    put(cv, grad_text("Uraikal", 190, "black"), W / 2, 330, alpha=a, scale=lerp(.9, 1, s))
    put(cv, tamil_word(84), W / 2, 500, alpha=prog(t, 10.2, 10.8))
    text(cv, "Zero silent errors.", W / 2, 640, 70, "black", WHITE, alpha=prog(t, 10.6, 11.1))
    text(cv, "Built for Bharat.", W / 2, 730, 70, "black", GOLD2, alpha=prog(t, 12.0, 12.5))
    a2 = prog(t, 13.0, 13.6)
    text(cv, "github.com/Prasannaverse13/uraikal", W / 2, 860, 38, "monob", (220, 220, 230), alpha=a2)
    text(cv, "Powered by Patram 1.5 (BharatGen)  ·  Track 3: Zero silent errors  ·  Patram Innovision Hackathon 2026",
         W / 2, 930, 28, "semi", (150, 155, 170), alpha=a2)
    if first is not None:
        cv = Image.blend(first, cv, 1 - p1)
    return cv


DRAW = {"hook": s_hook, "papers": s_papers, "problem": s_problem, "name": s_name, "pipeline": s_pipeline,
        "trust": s_trust, "verdicts": s_verdicts, "demo": s_demo, "results": s_results, "repro": s_repro,
        "close": s_close}
EXTRA = {"close": 4.0}

# sound effects per scene, at narration-relative times
SFX = {
    "hook": [(0.0, "pop"), (2.0, "pop"), (5.0, "pop_hi"), (6.6, "whoosh_in"), (7.0, "thud")],
    "papers": [(0.0, "soft"), (1.6, "soft"), (3.6, "whoosh"), (4.6, "whoosh"), (5.6, "whoosh"),
               (7.6, "tick"), (8.05, "tick"), (8.5, "tick")],
    "problem": [(3.6, "swipe"), (7.7, "impact"), (8.1, "impact"), (8.5, "impact_big")],
    "name": [(-0.4, "scrape"), (0.5, "shimmer"), (2.2, "soft")],
    "pipeline": [(0.6, "pop"), (1.0, "swipe"), (3.8, "whoosh"), (6.4, "whoosh"), (6.9, "ding_small"),
                 (10.2, "whoosh"), (13.0, "alert"), (15.0, "whoosh")] + [(15.4 + i * 0.21, "key") for i in range(15)],
    "trust": [(0.9, "pop"), (2.8, "soft"), (4.3, "ding_small"), (5.6, "ding_small"), (7.0, "ding_small"),
              (8.6, "riser_short"), (9.0, "whoosh"), (12.4, "impact"), (12.5, "shimmer")],
    "verdicts": [(1.9, "flip"), (2.0, "ding"), (2.9, "flip"), (3.0, "buzz"), (5.7, "flip"), (5.8, "hmm"), (8.8, "pop")],
    "demo": [(0.5, "tick"), (0.75, "tick"), (1.0, "tick"), (1.25, "tick"), (3.0, "alert"), (4.4, "swipe"),
             (6.6, "buzz"), (10.4, "ding")] + [(8.8 + i * 0.05, "tick") for i in range(0, 31, 1)],
    "results": [(0.2, "tick"), (0.8, "tick"), (1.4, "tick"), (5.2, "riser"), (7.6, "thud"), (8.9, "pop"),
                (10.1, "impact_big"), (11.7, "whoosh"), (12.9, "ding"), (15.1, "whoosh"), (15.6, "ding")],
    "repro": [(0.2 + i * 0.12, "key") for i in range(20)] + [(2.9, "soft"), (4.6, "ding_small"), (5.0, "pop")],
    "close": [(-0.2, "pop"), (2.6, "swipe"), (5.6, "pop"), (6.2, "tick"), (6.7, "tick"), (7.2, "tick"),
              (9.7, "impact_big"), (9.8, "shimmer"), (12.0, "soft")],
}


# ================================================================== timeline
def timeline():
    durs = json.loads((VOICE_DIR / "durations.json").read_text())
    tl, t = [], 0.0
    for name, _ in SCENES:
        d = VO + durs[name] + PAD + EXTRA.get(name, 0)
        tl.append((name, t, d))
        t += d
    return tl, t


def frame_at(T, tl):
    for i, (name, start, d) in enumerate(tl):
        if T < start + d or i == len(tl) - 1:
            im = DRAW[name](T - start - VO)
            if i > 0 and T - start < XFADE:
                pn, ps, pd = tl[i - 1]
                prev = DRAW[pn](T - ps - VO)
                im = Image.blend(prev, im, eio((T - start) / XFADE))
            return im
    raise ValueError


# ================================================================== audio
def env(n, a=0.005, r=0.2):
    t = np.arange(n) / SR
    return np.minimum(1, t / max(a, 1e-4)) * np.exp(-t / max(r, 1e-4))


def noise(n, seed=0):
    return np.random.default_rng(seed).normal(0, 1, n)


def lowpass(x, cutoff):
    a = math.exp(-2 * math.pi * cutoff / SR)
    y = np.empty_like(x)
    acc = 0.0
    # vectorised one-pole via lfilter-free recursion in chunks
    from itertools import accumulate  # noqa
    for i in range(len(x)):
        acc = (1 - a) * x[i] + a * acc
        y[i] = acc
    return y


def fast_lp(x, cutoff):
    """One-pole lowpass using an FFT-based exponential kernel (fast for long signals)."""
    a = math.exp(-2 * math.pi * cutoff / SR)
    k = (1 - a) * a ** np.arange(int(SR * 0.05) + 1)
    return np.convolve(x, k)[: len(x)]


def sweep(f0, f1, dur, kind="sin"):
    n = int(dur * SR)
    f = np.geomspace(f0, f1, n)
    ph = 2 * np.pi * np.cumsum(f) / SR
    return np.sin(ph) if kind == "sin" else 2 * ((ph / (2 * np.pi)) % 1) - 1


def sfx(kind):
    if kind in ("pop", "pop_hi"):
        f0 = 1100 if kind == "pop_hi" else 800
        return sweep(f0, 250, 0.12) * env(int(.12 * SR), .002, .04) * 0.5
    if kind == "tick":
        n = int(.04 * SR)
        return np.sin(2 * np.pi * 2400 * np.arange(n) / SR) * env(n, .001, .008) * 0.28
    if kind == "key":
        n = int(.05 * SR)
        return (noise(n, random.randint(0, 999)) * 0.5 + np.sin(2 * np.pi * 1800 * np.arange(n) / SR)) * env(n, .001, .01) * 0.18
    if kind == "soft":
        n = int(.6 * SR)
        t = np.arange(n) / SR
        return (np.sin(2 * np.pi * 660 * t) + .5 * np.sin(2 * np.pi * 990 * t)) * env(n, .01, .25) * 0.16
    if kind in ("whoosh", "whoosh_in", "swipe"):
        dur = {"whoosh": .55, "whoosh_in": .45, "swipe": .3}[kind]
        n = int(dur * SR)
        x = fast_lp(noise(n, 5), 2500 if kind == "swipe" else 1600)
        shape = np.sin(np.pi * np.linspace(0, 1, n)) ** 2
        return x * shape * (1.2 if kind != "swipe" else 0.9)
    if kind in ("thud", "impact", "impact_big"):
        dur = {"thud": .5, "impact": .45, "impact_big": 1.2}[kind]
        n = int(dur * SR)
        t = np.arange(n) / SR
        body = np.sin(2 * np.pi * (45 + 60 * np.exp(-t * 18)) * t) * np.exp(-t * (6 if kind == "impact_big" else 9))
        click = fast_lp(noise(n, 9), 4000) * np.exp(-t * 40) * 0.6
        tail = fast_lp(noise(n, 11), 900) * np.exp(-t * 3) * (0.35 if kind == "impact_big" else 0.1)
        return (body + click + tail) * (0.9 if kind == "impact_big" else 0.7)
    if kind in ("ding", "ding_small"):
        n = int((1.4 if kind == "ding" else .8) * SR)
        t = np.arange(n) / SR
        f = 1318.5 if kind == "ding" else 1760
        y = sum(a * np.sin(2 * np.pi * f * m * t) * np.exp(-t * d) for m, a, d in [(1, 1, 3), (2.01, .4, 5), (3.2, .2, 8)])
        return y * env(n, .002, 10) * (0.22 if kind == "ding" else 0.14)
    if kind == "buzz":
        n = int(.42 * SR)
        t = np.arange(n) / SR
        y = fast_lp(sweep(140, 120, .42, "saw"), 1200) * (0.6 + 0.4 * np.sin(2 * np.pi * 30 * t))
        return y * env(n, .005, .3) * 0.35
    if kind == "hmm":
        n = int(.7 * SR)
        t = np.arange(n) / SR
        y = np.sin(2 * np.pi * 523 * t) * (t < .3) + np.sin(2 * np.pi * 440 * t) * (t >= .3)
        return y * env(n, .01, .4) * 0.15
    if kind == "alert":
        n = int(.5 * SR)
        t = np.arange(n) / SR
        return np.sin(2 * np.pi * 880 * t) * (np.sin(2 * np.pi * 8 * t) > 0) * env(n, .005, .3) * 0.12
    if kind == "flip":
        n = int(.18 * SR)
        return fast_lp(noise(n, 21), 5000) * np.sin(np.pi * np.linspace(0, 1, n)) * 0.45
    if kind in ("riser", "riser_short"):
        dur = 2.3 if kind == "riser" else 1.0
        n = int(dur * SR)
        lin = np.linspace(0, 1, n)
        return (fast_lp(noise(n, 31), 3000) * 0.5 + sweep(200, 1200, dur) * 0.25) * lin ** 2 * 0.6
    if kind == "scrape":
        n = int(1.6 * SR)
        t = np.arange(n) / SR
        x = fast_lp(noise(n, 41), 1800) * (0.6 + 0.4 * np.sin(2 * np.pi * 14 * t))
        return x * np.sin(np.pi * np.linspace(0, 1, n)) * 0.5
    if kind == "shimmer":
        n = int(2.0 * SR)
        t = np.arange(n) / SR
        y = sum(np.sin(2 * np.pi * f * t + i) * np.exp(-t * (1.5 + i * .3)) for i, f in enumerate([1568, 1976, 2349, 2637, 3136]))
        return y * env(n, .02, 10) * 0.07
    raise KeyError(kind)


def note_hz(n):
    return 440 * 2 ** ((n - 69) / 12)


def music(total, tl):
    n = int(total * SR) + SR
    out = np.zeros(n)
    bpm = 96
    beat = 60 / bpm
    bar = beat * 4
    prog_ = [(57, [57, 60, 64]), (53, [53, 57, 60]), (48, [48, 52, 55]), (55, [55, 59, 62])]  # Am F C G
    starts = {name: s for name, s, d in tl}
    groove_on = (starts["pipeline"], starts["close"] + 9.0)
    arp_on = starts["name"]
    t = 0.0
    k = 0
    rng = np.random.default_rng(1)
    while t < total + 1:
        root, chord = prog_[(k // 2) % 4]
        dur = bar
        i0, m = int(t * SR), int(dur * SR)
        tt = np.arange(m) / SR
        pad = np.zeros(m)
        for nn in chord:
            for det in (-0.12, 0.12):
                f = note_hz(nn + 12) * 2 ** (det / 12)
                pad += np.sin(2 * np.pi * f * tt) + 0.3 * np.sin(2 * np.pi * 2 * f * tt)
        pad *= np.minimum(1, tt / 0.6) * np.minimum(1, (dur - tt) / 0.6) * 0.035
        bass = np.sin(2 * np.pi * note_hz(root - 12) * tt) * 0.09 * np.minimum(1, tt / .05)
        seg = pad + (bass if t >= groove_on[0] - 4 else bass * 0.4)
        if t >= arp_on:
            for j in range(8):
                nn = chord[j % 3] + 24 + (12 if j in (3, 7) else 0)
                s0 = int(j * beat / 2 * SR)
                ln = int(0.4 * SR)
                if s0 + ln > m:
                    ln = m - s0
                ta = np.arange(ln) / SR
                seg[s0:s0 + ln] += np.sin(2 * np.pi * note_hz(nn) * ta) * np.exp(-ta * 9) * 0.045
        if groove_on[0] <= t < groove_on[1]:
            for j in range(4):
                s0 = int(j * beat * SR)
                ln = int(.35 * SR)
                ta = np.arange(ln) / SR
                kick = np.sin(2 * np.pi * (50 + 90 * np.exp(-ta * 30)) * ta) * np.exp(-ta * 9) * 0.32
                seg[s0:s0 + ln] += kick[: max(0, min(ln, m - s0))]
                h0 = s0 + int(beat / 2 * SR)
                hl = int(.05 * SR)
                if h0 + hl < m:
                    seg[h0:h0 + hl] += rng.normal(0, 1, hl) * np.exp(-np.arange(hl) / SR * 90) * 0.05
        end = min(n, i0 + m)
        out[i0:end] += seg[: end - i0]
        t += dur
        k += 1
    # fade out the last 3 s
    fo = int(3 * SR)
    e = int(total * SR)
    out[e - fo:e] *= np.linspace(1, 0, fo)
    out[e:] = 0
    return out[: int(total * SR)]


def read_wav(p):
    with wave.open(str(p)) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float64) / 32768
    return x


def build_audio(tl, total):
    n = int(total * SR)
    voice = np.zeros(n)
    fx = np.zeros(n)
    for name, start, d in tl:
        v = read_wav(VOICE_DIR / f"{name}.wav")
        i0 = int((start + VO) * SR)
        voice[i0:i0 + len(v)] += v[: max(0, n - i0)]
        for t0, kind in SFX.get(name, []):
            s = sfx(kind)
            j = int((start + VO + t0) * SR)
            if j < 0:
                s = s[-j:]
                j = 0
            fx[j:j + len(s)] += s[: max(0, n - j)]
    mus = music(total, tl)
    # duck music under the voice
    envv = np.convolve(np.abs(voice), np.ones(int(.3 * SR)) / int(.3 * SR), "same")
    duck = 1 - 0.6 * np.clip(envv / 0.03, 0, 1)
    duck = np.convolve(duck, np.ones(int(.2 * SR)) / int(.2 * SR), "same")
    mixd = voice * 1.0 + fx * 0.75 + mus * duck * 1.1
    peak = np.max(np.abs(mixd))
    mixd = mixd / max(peak, 1e-6) * 0.92
    st = np.stack([mixd, mixd], 1)
    out = OUT / "mix.wav"
    with wave.open(str(out), "w") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((st * 32767).astype(np.int16).tobytes())
    return out


# ================================================================== main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stills", default="")
    ap.add_argument("--out", default=str(OUT / "uraikal_demo.mp4"))
    a = ap.parse_args()
    tl, total = timeline()
    print(f"total {total:.1f} s, {len(tl)} scenes")
    for name, s, d in tl:
        print(f"  {name:9s} {s:6.1f} +{d:5.1f}")
    if a.stills:
        (OUT / "stills").mkdir(parents=True, exist_ok=True)
        for x in a.stills.split(","):
            T = float(x)
            frame_at(T, tl).save(OUT / "stills" / f"t{T:06.1f}.jpg", quality=85)
        print("stills written")
        return
    wav = build_audio(tl, total)
    print("audio:", wav)
    nf = int(total * FPS)
    cmd = [FF, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
           "-i", "-", "-i", str(wav), "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", a.out]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    import time
    t0 = time.time()
    for i in range(nf):
        im = frame_at(i / FPS, tl)
        p.stdin.write(im.convert("RGB").tobytes())
        if i % 150 == 0:
            el = time.time() - t0
            print(f"frame {i}/{nf}  {el:.0f}s elapsed, eta {el / max(1, i) * (nf - i):.0f}s", flush=True)
    p.stdin.close()
    p.wait()
    print("wrote", a.out)


if __name__ == "__main__":
    main()
