
import time
from pathlib import Path
import numpy as np
import pygame
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

# ------------------------------------------------------------------------ config
WIN_W, WIN_H = 1280, 720
SCALE = 4
# Fixed internal pixel-art canvas; the Pygame window can be resized freely.
PW, PH = 320, 180

CX = 160
TX = 220

T_STAR = 2.6
T_HIT = 7.4
TEXT_AT = 8.8
LOOP_DUR = 14.0


def sm(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def bump(t, t0, w):
    return float(np.exp(-((t - t0) / w) ** 2))


def catmull(keys, t):
    ts = [k[0] for k in keys]
    i = int(np.clip(np.searchsorted(ts, t) - 1, 0, len(keys) - 2))
    p0, p1, p2, p3 = (
        np.array(keys[j][1], dtype=np.float32)
        for j in (max(0, i - 1), i, i + 1, min(len(keys) - 1, i + 2))
    )
    u = np.clip((t - ts[i]) / max(ts[i + 1] - ts[i], 1e-4), 0.0, 1.0)
    return 0.5 * (
        2 * p1
        + (-p0 + p2) * u
        + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u ** 2
        + (-p0 + 3 * p1 - 3 * p2 + p3) * u ** 3
    )


def load_serif_font(size):
    candidates = [
        "georgia.ttf",
        "palatino.ttf",
        "times.ttf",
        "C:/Windows/Fonts/georgiab.ttf",
        "C:/Windows/Fonts/georgia.ttf",
        "C:/Windows/Fonts/timesbd.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
        "/System/Library/Fonts/Supplemental/Georgia Bold.ttf",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


# ------------------------------------------------------------------------ procedural audio
class SoundEngine:
    def __init__(self, sr=44100):
        self.sr = sr
        self.enabled = False
        self.muted = False
        self.music_channel = None
        try:
            pygame.mixer.init(frequency=sr, size=-16, channels=2, buffer=1024)
            self.enabled = True
        except pygame.error:
            return
        self.music = self._make_music_loop()
        self.sfx_chime = self._make_chime()
        self.sfx_bell = self._make_bell()
        self.sfx_meow = self._make_meow()

    def _to_sound(self, mono):
        peak = np.max(np.abs(mono))
        if peak > 1.0:
            mono = mono / peak
        pcm = (mono * 32767.0).astype(np.int16)
        return pygame.sndarray.make_sound(np.column_stack([pcm, pcm]))

    def _celesta_note(self, freq, dur, amp=0.22):
        t = np.linspace(0, dur, int(self.sr * dur), endpoint=False, dtype=np.float32)
        env = np.exp(-t * 4.5) * np.minimum(t / 0.008, 1.0)
        wave = (
            0.70 * np.sin(2 * np.pi * freq * t)
            + 0.22 * np.sin(2 * np.pi * freq * 2.0 * t) * np.exp(-t * 6.0)
            + 0.08 * np.sin(2 * np.pi * freq * 3.0 * t) * np.exp(-t * 9.0)
        )
        return wave * env * amp

    def _make_music_loop(self):
        n_samp = int(self.sr * LOOP_DUR)
        buf = np.zeros(n_samp, dtype=np.float32)
        notes = [
            (0.0, 523.25, 0.9), (0.5, 659.25, 0.9), (1.0, 783.99, 1.1),
            (1.6, 659.25, 0.8), (2.2, 587.33, 1.0), (2.8, 523.25, 1.2),
            (3.6, 587.33, 0.9), (4.2, 659.25, 0.9), (4.8, 698.46, 1.1),
            (5.5, 659.25, 0.8), (6.1, 587.33, 1.0), (6.8, 783.99, 1.3),
            (7.6, 880.00, 0.9), (8.2, 783.99, 0.8), (8.8, 698.46, 0.9),
            (9.4, 659.25, 1.0), (10.1, 587.33, 0.9), (10.7, 523.25, 1.1),
            (11.5, 659.25, 0.9), (12.1, 783.99, 1.0), (12.8, 523.25, 1.2),
        ]
        pads = [(0.0, 261.63, 3.5), (3.5, 293.66, 3.5), (7.0, 349.23, 3.5), (10.5, 261.63, 3.5)]
        for st, f, dur in notes:
            seg = self._celesta_note(f, dur, amp=0.16)
            i0 = int(st * self.sr)
            i1 = min(n_samp, i0 + len(seg))
            buf[i0:i1] += seg[: i1 - i0]
        for st, f, dur in pads:
            seg = self._celesta_note(f, dur, amp=0.08)
            i0 = int(st * self.sr)
            i1 = min(n_samp, i0 + len(seg))
            buf[i0:i1] += seg[: i1 - i0]
        return self._to_sound(buf)

    def _make_chime(self):
        dur = 1.4
        buf = np.zeros(int(self.sr * dur), dtype=np.float32)
        for idx, f in enumerate((783.99, 987.77, 1174.66, 1567.98, 1975.53)):
            seg = self._celesta_note(f, 0.8, amp=0.18)
            i0 = int(idx * 0.08 * self.sr)
            i1 = min(len(buf), i0 + len(seg))
            buf[i0:i1] += seg[: i1 - i0]
        return self._to_sound(buf)

    def _make_bell(self):
        dur = 0.75
        t = np.linspace(0, dur, int(self.sr * dur), endpoint=False, dtype=np.float32)
        env = np.exp(-t * 6.5) * np.minimum(t / 0.004, 1.0)
        wave = 0.55 * np.sin(2 * np.pi * 1567.98 * t) + 0.30 * np.sin(2 * np.pi * 2349.32 * t) + 0.15 * np.sin(2 * np.pi * 3135.96 * t)
        return self._to_sound(wave * env * 0.25)

    def _make_meow(self):
        dur = 0.38
        t = np.linspace(0, dur, int(self.sr * dur), endpoint=False, dtype=np.float32)
        freq = 640.0 + 260.0 * np.sin(np.pi * t / dur)
        phase = np.cumsum(2 * np.pi * freq / self.sr)
        env = np.sin(np.pi * t / dur) ** 1.3
        return self._to_sound((0.72 * np.sin(phase) + 0.22 * np.sin(2 * phase)) * env * 0.20)

    def start_music(self):
        if self.enabled and not self.muted:
            self.music_channel = self.music.play(loops=-1)

    def toggle_mute(self):
        if not self.enabled:
            return
        self.muted = not self.muted
        if self.muted:
            pygame.mixer.pause()
        else:
            if self.music_channel is None or not self.music_channel.get_busy():
                self.start_music()
            else:
                pygame.mixer.unpause()

    def play(self, name):
        if not self.enabled or self.muted:
            return
        sfx = getattr(self, f"sfx_{name}", None)
        if sfx is not None:
            sfx.play()


# ------------------------------------------------------------------------ particle system
class ParticlePool:
    def __init__(self, max_n=220):
        self.max_n = max_n
        self.pos = np.zeros((max_n, 2), dtype=np.float32)
        self.vel = np.zeros((max_n, 2), dtype=np.float32)
        self.col = np.zeros((max_n, 3), dtype=np.float32)
        self.life = np.zeros(max_n, dtype=np.float32)
        self.max_life = np.ones(max_n, dtype=np.float32)
        self.grav = np.zeros(max_n, dtype=np.float32)
        self.idx = 0

    def emit(self, x, y, vx, vy, col, life=0.8, grav=18.0):
        i = self.idx % self.max_n
        self.idx += 1
        self.pos[i] = (x, y)
        self.vel[i] = (vx, vy)
        self.col[i] = col
        self.life[i] = life
        self.max_life[i] = life
        self.grav[i] = grav

    def burst(self, x, y, n, speed, colors, life=0.9, grav=22.0, rng=None):
        rng = rng or np.random.default_rng()
        for k in range(n):
            ang = rng.uniform(0, 2 * np.pi)
            spd = rng.uniform(speed * 0.3, speed)
            self.emit(x, y, np.cos(ang) * spd, np.sin(ang) * spd - 6.0, colors[k % len(colors)], rng.uniform(life * 0.6, life), grav)

    def step(self, dt, canvas):
        alive = self.life > 0
        if not np.any(alive):
            return
        self.life[alive] -= dt
        self.vel[alive, 1] += self.grav[alive] * dt
        self.pos[alive] += self.vel[alive] * dt

        vis = self.life > 0
        xs = np.round(self.pos[vis, 0]).astype(int)
        ys = np.round(self.pos[vis, 1]).astype(int)
        ok = (xs >= 0) & (xs < PW) & (ys >= 0) & (ys < PH)
        if np.any(ok):
            a = np.clip(self.life[vis][ok] / self.max_life[vis][ok], 0.0, 1.0)[:, None]
            canvas[ys[ok], xs[ok]] = np.clip(canvas[ys[ok], xs[ok]] + self.col[vis][ok] * a, 0.0, 1.0)


# ------------------------------------------------------------------------ scene setup
def build_scene(asset_dir=None):
    rng = np.random.default_rng(77)

    bg = Image.new("RGB", (PW, PH), (2, 2, 5))
    d = ImageDraw.Draw(bg)
    room_stars = [(int(rng.integers(4, PW - 4)), int(rng.integers(4, 148)), rng.uniform(0, 6.28), rng.uniform(1.5, 4.0)) for _ in range(55)]

    # Perspective wooden floor + baseboard
    d.rectangle([0, 153, PW, 156], fill=(92, 58, 34))
    d.line([(0, 153), (PW, 153)], fill=(125, 82, 48))
    d.line([(0, 156), (PW, 156)], fill=(45, 26, 14))

    floor_arr = np.zeros((PH - 157, PW, 3), dtype=np.float32)
    yy, xx = np.mgrid[0 : PH - 157, 0:PW]
    persp = (xx - PW * 0.5) / (1.0 + yy * 0.035)
    plank_id = np.floor(persp / 14.0)
    plank_seam = np.abs((persp % 14.0) - 0.5) < 0.6
    grain = np.sin(yy * 0.8 + plank_id * 2.1) * 0.03
    base_col = np.array([0.46, 0.28, 0.14], dtype=np.float32)
    shade = 0.85 + 0.12 * ((plank_id % 3) - 1) + grain - 0.008 * yy
    floor_arr[:] = np.clip(base_col * shade[..., None], 0.0, 1.0)
    floor_arr[plank_seam] *= 0.55

    dist_cat = np.hypot((xx - CX) * 0.7, yy - 8)
    dist_tree = np.hypot((xx - TX) * 0.7, yy - 8)
    glow = np.clip(1.0 - dist_cat / 42.0, 0, 1) * 0.18 + np.clip(1.0 - dist_tree / 52.0, 0, 1) * 0.24
    floor_arr = np.clip(floor_arr + glow[..., None] * np.array([0.95, 0.70, 0.30]), 0.0, 1.0)

    cat_sh = np.exp(-(((xx - CX) / 22.0) ** 2 + ((yy - 14) / 5.0) ** 2)) * 0.35
    tree_sh = np.exp(-(((xx - TX) / 36.0) ** 2 + ((yy - 10) / 5.0) ** 2)) * 0.42
    floor_arr *= (1.0 - np.maximum(cat_sh, tree_sh))[..., None]
    bg.paste(Image.fromarray((floor_arr * 255).astype(np.uint8)), (0, 157))
    d = ImageDraw.Draw(bg)

    # 6-pane wooden window
    wx0, wy0, wx1, wy1 = 18, 14, 100, 130
    for wy in range(wy0 + 4, wy1 - 3):
        t_y = (wy - wy0) / (wy1 - wy0)
        d.line([(wx0 + 4, wy), (wx1 - 4, wy)], fill=(int(14 + 26 * t_y), int(24 + 42 * t_y), int(68 + 65 * t_y)))

    houses = [
        (22, 108, 16, 18, (64, 62, 92)),
        (36, 104, 18, 22, (76, 70, 102)),
        (52, 100, 16, 26, (58, 56, 86)),
        (67, 106, 15, 20, (72, 66, 98)),
        (80, 102, 17, 24, (62, 60, 90)),
    ]
    village_wins = []
    chimneys = []
    for hx, hy, hw, hh, hcol in houses:
        d.rectangle([hx, hy, hx + hw, wy1 - 4], fill=hcol)
        d.polygon([(hx - 2, hy), (hx + hw // 2, hy - 9), (hx + hw + 2, hy)], fill=(215, 225, 242))
        cx_ch = hx + hw - 4
        d.rectangle([cx_ch - 1, hy - 7, cx_ch + 2, hy - 2], fill=(95, 75, 85))
        chimneys.append((cx_ch, hy - 8))
        for wy_h in range(hy + 4, wy1 - 8, 6):
            for wx_h in range(hx + 3, hx + hw - 4, 5):
                if rng.random() < 0.68:
                    village_wins.append((wx_h, wy_h, rng.uniform(0, 6.28)))

    mid_x = (wx0 + wx1) // 2
    py_bars = [wy0 + 3, wy0 + (wy1 - wy0) // 3, wy0 + 2 * (wy1 - wy0) // 3, wy1 - 3]
    for pane_y in py_bars[1:]:
        for px0, px1 in ((wx0 + 4, mid_x - 2), (mid_x + 2, wx1 - 4)):
            d.arc([px0, pane_y - 10, px0 + 14, pane_y + 2], 90, 180, fill=(215, 226, 245))
            d.line([(px0, pane_y - 2), (px1, pane_y - 2)], fill=(210, 222, 242), width=2)

    d.rectangle([wx0, wy0, wx1, wy1], outline=(105, 62, 34), width=4)
    d.rectangle([wx0 + 1, wy0 + 1, wx1 - 1, wy1 - 1], outline=(138, 86, 48), width=1)
    d.rectangle([mid_x - 1, wy0 + 3, mid_x + 1, wy1 - 3], fill=(115, 68, 38))
    for py_b in py_bars[1:-1]:
        d.rectangle([wx0 + 3, py_b - 1, wx1 - 3, py_b + 1], fill=(115, 68, 38))
    d.rectangle([wx0 - 3, wy1 - 2, wx1 + 3, wy1 + 2], fill=(125, 76, 44))
    d.line([(wx0 - 3, wy1 - 2), (wx1 + 3, wy1 - 2)], fill=(158, 102, 62))

    # Small wooden side table beneath the window
    d.rectangle([8, 139, 61, 144], fill=(119, 68, 35), outline=(61, 35, 20))
    d.line([(9, 139), (60, 139)], fill=(194, 132, 76), width=2)
    d.rectangle([13, 144, 17, 155], fill=(91, 51, 28))
    d.rectangle([52, 144, 56, 155], fill=(91, 51, 28))
    d.line([(13, 153), (56, 153)], fill=(143, 87, 45), width=2)

    # Christmas Tree
    d.rectangle([TX - 5, 152, TX + 5, 165], fill=(82, 48, 26))
    for tier in range(13):
        frac = tier / 12.0
        y0 = 24 + frac * 112
        y1 = y0 + 20
        hw = 7 + frac * 42
        g_dark = (18, 68 + (tier % 2) * 10, 34)
        g_mid = (30, 102 + (tier % 2) * 14, 48)
        d.polygon([(TX, y0), (TX - hw, y1), (TX + hw, y1)], fill=g_dark)
        d.polygon([(TX, y0 + 2), (TX - hw * 0.78, y1 - 2), (TX + hw * 0.78, y1 - 2)], fill=g_mid)
        for k_b in range(5):
            d.point([(TX - hw + k_b * (hw * 0.22), y1), (TX + hw - k_b * (hw * 0.22), y1)], fill=(64, 148, 74))

    for k in range(7):
        yk = 38 + k * 16
        hw = 7 + (yk - 24) * 0.34
        pts = [(TX + s_v * hw, yk + 4 * (1.0 - s_v ** 2) + s_v * 3.0) for s_v in np.linspace(-0.90, 0.90, 14)]
        d.line(pts, fill=(235, 192, 68), width=1)

    orn_cols = [(218, 42, 46), (52, 178, 236), (242, 198, 60)]
    for k in range(28):
        frac = rng.uniform(0.14, 0.94)
        oy = int(26 + frac * 124)
        ox = int(TX + rng.uniform(-frac * 36, frac * 36))
        d.ellipse([ox - 2, oy - 2, ox + 2, oy + 2], fill=orn_cols[k % 3])
        d.point((ox - 1, oy - 1), fill=(255, 250, 220))

    d.rectangle([205, 158, 219, 169], fill=(205, 34, 42))
    d.rectangle([211, 158, 213, 169], fill=(242, 200, 68))
    d.rectangle([205, 163, 219, 164], fill=(242, 200, 68))
    d.point([(210, 157), (214, 157)], fill=(242, 200, 68))
    d.rectangle([233, 160, 245, 169], fill=(218, 172, 58))
    d.rectangle([238, 160, 240, 169], fill=(205, 34, 42))
    d.rectangle([233, 164, 245, 165], fill=(205, 34, 42))
    d.ellipse([195, 161, 202, 168], fill=(224, 178, 56))
    d.point((236, 163), fill=(255, 245, 200))
    d.ellipse([263, 162, 270, 169], fill=(196, 32, 38))
    d.point((265, 164), fill=(255, 220, 220))

    light_palette = [(255, 80, 80), (255, 230, 90), (80, 225, 255), (255, 130, 240)]
    fairy_lights = [
        (int(TX + rng.uniform(-(f := rng.uniform(0.08, 0.96)) * 38, f * 38)), int(24 + f * 128), light_palette[k % 4], rng.uniform(0, 6.28), rng.uniform(2.2, 4.8))
        for k in range(56)
    ]

    # Title mask for dynamic shimmer wave
    title_im = Image.new("RGBA", (PW, PH), (0, 0, 0, 0))
    td = ImageDraw.Draw(title_im)
    f_merry = load_serif_font(22)
    f_xmas = load_serif_font(21)
    for txt, font, y_pos in [("Merry", f_merry, 18), ("Christmas", f_xmas, 42)]:
        tw = td.textlength(txt, font=font)
        td.text(((PW - tw) / 2.0, y_pos), txt, font=font, fill=(255, 222, 110, 255))

    title_glow = np.asarray(title_im.filter(ImageFilter.GaussianBlur(2.5)), dtype=np.float32) / 255.0
    title_arr = np.asarray(title_im, dtype=np.float32) / 255.0
    t_grad = np.linspace(1.0, 0.78, PH, dtype=np.float32)[:, None, None]
    title_rgb = title_arr[..., :3] * t_grad
    title_alpha = title_arr[..., 3:4]

    # Articulated Cat Sprites: (1) Seated Body + Collar/Bow, (2) Head + Ears
    bw, bh = 56, 62
    body_im = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    bd = ImageDraw.Draw(body_im)
    bc = bw // 2
    bd.ellipse([bc - 18, 6, bc + 18, 50], fill=(238, 139, 48, 255), outline=(126, 67, 24, 255))
    bd.ellipse([bc - 9, 14, bc + 9, 46], fill=(255, 207, 143, 255))
    for sy_f in (18, 26, 34, 41):
        bd.line([(bc - 16, sy_f), (bc - 10, sy_f + 2)], fill=(164, 86, 31, 255), width=2)
        bd.line([(bc + 16, sy_f), (bc + 10, sy_f + 2)], fill=(164, 86, 31, 255), width=2)
    bd.rectangle([bc - 12, 22, bc - 4, 48], fill=(224, 119, 35, 255))
    bd.rectangle([bc + 4, 22, bc + 12, 48], fill=(224, 119, 35, 255))
    bd.ellipse([bc - 13, 45, bc - 3, 52], fill=(255, 224, 183, 255), outline=(151, 79, 31, 255))
    bd.ellipse([bc + 3, 45, bc + 13, 52], fill=(255, 224, 183, 255), outline=(151, 79, 31, 255))
    bd.line([(bc - 12, 9), (bc + 12, 9)], fill=(255, 190, 72, 255), width=2)
    bd.polygon([(bc, 11), (bc - 10, 6), (bc - 10, 16)], fill=(255, 153, 42, 255), outline=(166, 77, 22, 255))
    bd.polygon([(bc, 11), (bc + 10, 6), (bc + 10, 16)], fill=(255, 153, 42, 255), outline=(166, 77, 22, 255))
    bd.ellipse([bc - 3, 9, bc + 3, 14], fill=(255, 213, 122, 255))

    hw_c, hh_c = 54, 48
    head_im = Image.new("RGBA", (hw_c, hh_c), (0, 0, 0, 0))
    hd = ImageDraw.Draw(head_im)
    hc = hw_c // 2
    for sd in (-1, 1):
        hd.polygon([(hc + sd * 6, 18), (hc + sd * 17, 2), (hc + sd * 17, 24)], fill=(244, 151, 59, 255), outline=(126, 67, 24, 255))
        hd.polygon([(hc + sd * 9, 17), (hc + sd * 15, 7), (hc + sd * 15, 22)], fill=(255, 190, 151, 255))
    hd.ellipse([hc - 18, 12, hc + 18, 43], fill=(247, 158, 67, 255), outline=(126, 67, 24, 255))
    for sx_t in (-4, 0, 4):
        hd.line([(hc + sx_t, 14), (hc + sx_t, 21)], fill=(164, 86, 31, 255), width=2)
    for sd in (-1, 1):
        hd.line([(hc + sd * 11, 29), (hc + sd * 16, 28)], fill=(164, 86, 31, 255), width=1)
        hd.line([(hc + sd * 11, 32), (hc + sd * 16, 32)], fill=(164, 86, 31, 255), width=1)
    hd.ellipse([hc - 9, 30, hc + 9, 41], fill=(255, 226, 190, 255))
    hd.polygon([(hc - 2, 31), (hc + 2, 31), (hc, 34)], fill=(242, 132, 152, 255))
    hd.line([(hc - 3, 36), (hc, 35), (hc + 3, 36)], fill=(90, 75, 80, 255))
    for sd in (-1, 1):
        for wy in (31, 34, 37):
            hd.line([(hc + sd * 8, wy), (hc + sd * 24, wy + (wy - 34))], fill=(235, 238, 245, 220))

    # Three large wall frames on the RIGHT side, stacked top-to-bottom.
    # The photo files remain full resolution; they are drawn onto the display
    # after the room is scaled so they never pass through the tiny pixel canvas.
    frame_specs = [
        (276, 10, "2.jpg"),  # top: second uploaded photo
        (276, 52, "1.jpg"),  # middle: first uploaded photo
        (276, 94, "3.jpg"),  # bottom: third uploaded photo
    ]
    frame_rects = []
    frame_images = []
    asset_dir = Path(asset_dir) if asset_dir is not None else Path(__file__).resolve().parent
    for fx, fy, filename in frame_specs:
        fw, fh = 40, 32
        photo_path = asset_dir / filename
        if not photo_path.exists():
            raise FileNotFoundError(f"Missing picture-frame photo: {photo_path}")
        photo = Image.open(photo_path).convert("RGB")
        frame_rects.append((fx, fy, fw, fh))
        frame_images.append(photo.copy())

    bg_arr = np.asarray(bg, dtype=np.float32) / 255.0
    # Warm tree glow mask
    yy_f, xx_f = np.mgrid[0:PH, 0:PW]
    tree_glow = np.exp(-(((xx_f - TX) / 55.0) ** 2 + ((yy_f - 95) / 68.0) ** 2)) * 0.14

    win_snow = np.column_stack([rng.uniform(22, 96, 36), rng.uniform(18, 126, 36), rng.uniform(4, 10, 36), rng.uniform(0, 6.28, 36)])
    room_snow = np.column_stack([rng.uniform(0, PW, 65), rng.uniform(0, PH, 65), rng.uniform(7, 19, 65), rng.uniform(0, 6.28, 65)])
    title_sparkles = [(108, 28, 0.0), (118, 52, 1.4), (195, 22, 2.5), (206, 46, 3.8), (156, 12, 4.9), (126, 14, 2.1), (186, 62, 5.2), (218, 34, 0.9)]
    hearts = np.column_stack([rng.uniform(124, 196, 6), rng.uniform(74, 96, 6), rng.uniform(0, 6.28, 6)])

    return {
        "bg": bg_arr,
        "title_glow": title_glow,
        "title_rgb": title_rgb,
        "title_alpha": title_alpha,
        "title_xx": np.arange(PW, dtype=np.float32)[None, :, None],
        "tree_glow": tree_glow[..., None] * np.array([1.0, 0.78, 0.30], dtype=np.float32),
        "body": np.asarray(body_im, dtype=np.float32) / 255.0,
        "frame_rects": frame_rects,
        "frame_images": frame_images,
        "head_im": head_im,
        "room_stars": room_stars,
        "village_wins": village_wins,
        "chimneys": chimneys,
        "fairy_lights": fairy_lights,
        "win_snow": win_snow,
        "room_snow": room_snow,
        "title_sparkles": title_sparkles,
        "hearts": hearts,
        "rng": rng,
    }


def draw_sparkle(canvas, x, y, r, col):
    x, y = int(round(x)), int(round(y))
    if 0 <= x < PW and 0 <= y < PH:
        canvas[y, x] = np.clip(canvas[y, x] + col, 0, 1)
        for d_s in range(1, r + 1):
            a = 1.0 - d_s / (r + 1.0)
            for dx, dy in ((d_s, 0), (-d_s, 0), (0, d_s), (0, -d_s)):
                nx, ny = x + dx, y + dy
                if 0 <= nx < PW and 0 <= ny < PH:
                    canvas[ny, nx] = np.clip(canvas[ny, nx] + col * a, 0, 1)


def comet_pos(t):
    if t < 0.05 or t > T_STAR + 0.05:
        return None
    keys = [
        (0.05, (28.0, 24.0)),
        (0.70, (78.0, 74.0)),
        (1.40, (148.0, 82.0)),
        (2.05, (212.0, 44.0)),
        (T_STAR, (float(TX), 17.0)),
    ]
    return catmull(keys, min(t, T_STAR))


def paw_offset(t):
    keys = [
        (0.0, (0.0, 0.0)),
        (6.1, (0.0, 0.0)),
        (6.7, (16.0, -14.0)),
        (7.15, (26.0, -22.0)),
        (7.4, (36.0, -26.0)),  # T_HIT boop!
        (7.85, (18.0, -14.0)),
        (8.5, (0.0, 0.0)),
        (14.0, (0.0, 0.0)),
    ]
    return catmull(keys, t)


def bauble_angle(t):
    a = 0.14 * np.sin(2.2 * t)
    if t > T_HIT:
        k = t - T_HIT
        a += 0.78 * np.exp(-k * 0.62) * np.sin(4.4 * k)
    return a


def blit_rgba(canvas, arr, x0, y0):
    h, w = arr.shape[:2]
    x1, y1 = x0 + w, y0 + h
    cx0, cy0 = max(0, x0), max(0, y0)
    cx1, cy1 = min(PW, x1), min(PH, y1)
    if cx0 >= cx1 or cy0 >= cy1:
        return
    sub = arr[cy0 - y0 : cy1 - y0, cx0 - x0 : cx1 - x0]
    a = sub[..., 3:4]
    canvas[cy0:cy1, cx0:cx1] = canvas[cy0:cy1, cx0:cx1] * (1.0 - a) + sub[..., :3] * a


def render_frame(t, dt, s, particles):
    canvas = s["bg"].copy()

    # 1. Warm tree illumination sweep after T_STAR
    if t >= T_STAR:
        pulse = 0.85 + 0.15 * np.sin(t * 2.5)
        canvas = np.clip(canvas + s["tree_glow"] * sm((t - T_STAR) / 0.8) * pulse, 0, 1)

    # 2. Twinkling room stars
    for sx, sy, sp, sf in s["room_stars"]:
        b = 0.35 + 0.65 * (0.5 + 0.5 * np.sin(t * sf + sp))
        canvas[sy, sx] = np.clip(canvas[sy, sx] + b * 0.85, 0, 1)

    # 3. Chimney smoke puffs & smooth glowing village windows
    for idx_c, (cx_c, cy_c) in enumerate(s["chimneys"]):
        for p_i in range(3):
            age = (t * 0.45 + p_i * 0.33 + idx_c * 0.17) % 1.0
            sx_s = int(round(cx_c + np.sin(age * 5.0 + idx_c) * 2.5))
            sy_s = int(round(cy_c - age * 14.0))
            if 18 <= sy_s < 126 and 22 <= sx_s < 96:
                a_s = (1.0 - age) * 0.35
                canvas[sy_s, sx_s] = canvas[sy_s, sx_s] * (1.0 - a_s) + np.array([0.82, 0.86, 0.94]) * a_s

    for wx, wy, wp in s["village_wins"]:
        glow_w = 0.5 + 0.5 * np.sin(t * 0.9 + np.sin(t * 1.3 + wp))
        col_w = np.array([0.24, 0.24, 0.36]) * (1.0 - glow_w) + np.array([0.98, 0.82, 0.40]) * glow_w
        canvas[wy : wy + 3, wx : wx + 3] = col_w

    # 4. Window snowflakes
    ws = s["win_snow"]
    wy_i = (18 + ((ws[:, 1] - 18 + t * ws[:, 2]) % 108)).astype(int)
    wx_i = (22 + ((ws[:, 0] - 22 + 2.5 * np.sin(t * 0.7 + ws[:, 3])) % 74)).astype(int)
    canvas[wy_i, wx_i] = np.clip(canvas[wy_i, wx_i] + 0.75, 0, 1)

    # 5. Shimmering "Merry Christmas" banner
    tk = sm((t - 0.8) / 1.2)
    if tk > 0:
        shimmer_wave = 1.0 + 0.22 * np.exp(-(((s["title_xx"] - (80.0 + ((t * 36.0) % 200.0))) / 18.0) ** 2))
        glow_c = s["title_glow"][..., :3] * s["title_glow"][..., 3:4] * np.array([1.0, 0.65, 0.15]) * tk
        canvas = np.clip(canvas + glow_c, 0, 1)
        t_a = s["title_alpha"] * tk
        canvas = canvas * (1.0 - t_a) + np.clip(s["title_rgb"] * shimmer_wave, 0, 1) * t_a

    # 6. Pastel comet intro + particle trail
    p0 = comet_pos(t)
    if p0 is not None:
        pastel = ([1.0, 0.88, 0.45], [1.0, 0.55, 0.78], [0.55, 0.92, 1.0], [0.75, 1.0, 0.65])
        if t < T_STAR:
            particles.emit(p0[0], p0[1], s["rng"].uniform(-12, 12), s["rng"].uniform(-12, 12), pastel[int(t * 20) % 4], life=0.65, grav=14.0)
        for k in range(14, 0, -1):
            q = comet_pos(t - k * 0.018)
            if q is not None:
                a = 1.0 - k / 15.0
                draw_sparkle(canvas, q[0], q[1], 2, np.array(pastel[k % 4]) * a * 0.85)
        draw_sparkle(canvas, p0[0], p0[1], 4, np.array([1.0, 0.98, 0.78]))

    # 7. 8-ray pulsing golden treetop star & cascading fairy lights
    star_k = sm((t - T_STAR) / 0.45) if t >= T_STAR else 0.35
    twk_star = 0.82 + 0.18 * np.sin(t * 4.5)
    draw_sparkle(canvas, TX, 17, int(6 * star_k) + 2, np.array([1.0, 0.90 * twk_star, 0.40]) * star_k)
    for dx, dy in ((-3, -3), (3, -3), (-3, 3), (3, 3), (-2, -2), (2, -2), (-2, 2), (2, 2)):
        canvas[17 + dy, TX + dx] = np.clip(canvas[17 + dy, TX + dx] + np.array([0.95, 0.78, 0.25]) * star_k, 0, 1)

    for lx, ly, lcol, lp, lf in s["fairy_lights"]:
        t_on = t - T_STAR - (ly - 24) / 110.0
        b = 0.20 if (t < T_STAR or t_on <= 0) else (0.40 + 0.60 * (np.sin(t * lf + lp) ** 2))
        c_arr = np.array(lcol, dtype=np.float32) / 255.0
        canvas[ly, lx] = np.clip(canvas[ly, lx] * 0.3 + c_arr * (0.3 + 0.95 * b), 0, 1)

    # Swinging red & gold bauble
    ang = bauble_angle(t)
    bx = int(round(185 + np.sin(ang) * 12))
    by = int(round(128 + np.cos(ang) * 12))
    canvas[126:by, 185] = [0.80, 0.82, 0.86]
    for dy in range(-4, 5):
        for dx in range(-4, 5):
            if dx * dx + dy * dy <= 16:
                canvas[by + dy, bx + dx] = [0.95, 0.82, 0.32] if dy == 0 else [0.88, 0.14, 0.18]
    canvas[by - 2, bx - 2] = [1.0, 0.94, 0.80]

    # 8. Sinuous S-wave striped tail
    for i in range(20):
        u = i / 19.0
        wave = np.sin(t * 2.6 - u * 3.4) * (1.2 + 2.2 * u)
        tx_p = int(round(CX + 14 + u * 30))
        ty_p = int(round(160 + 5 * np.sin(u * 2.8) + wave))
        tcol = np.array([0.72, 0.31, 0.08]) if i % 3 == 0 else np.array([0.98, 0.55, 0.16])
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                if dx * dx + dy * dy <= 5:
                    canvas[ty_p + dy, tx_p + dx] = tcol

    # 9. Articulated Cat: Breathing Body + Jingle Bell + Tilting Head + Tracking Eyes + Paw Boop
    breath = np.sin(t * 2.4) * 0.8 + bump(t, T_HIT, 0.18) * 1.2
    body_y = int(round(118 - breath * 0.5))
    blit_rgba(canvas, s["body"], CX - s["body"].shape[1] // 2, body_y)

    # Swinging jingle bell on collar
    bell_dx = int(round(np.sin(t * 6.0) * (1.5 * bump(t, T_HIT, 0.6) + 0.3)))
    bx_j, by_j = CX + bell_dx, body_y + 18
    for dy in range(-3, 4):
        for dx in range(-3, 4):
            if dx * dx + dy * dy <= 10:
                canvas[by_j + dy, bx_j + dx] = [0.86, 0.14, 0.16] if dx * dx + dy * dy <= 6 else [0.96, 0.78, 0.28]
    canvas[by_j - 1, bx_j - 1] = [1.0, 0.96, 0.80]

    # Curious head tilt (looking at comet, then bauble, then smiling)
    tilt = 3.5 * np.sin(t * 1.2) + 5.0 * sm((t - 5.2) / 0.8) * (1.0 - sm((t - 8.6) / 0.8))
    head_rot = s["head_im"].rotate(-tilt, resample=Image.Resampling.BILINEAR)
    head_arr = np.asarray(head_rot, dtype=np.float32) / 255.0
    head_y = int(round(81 - breath))
    blit_rgba(canvas, head_arr, CX - head_arr.shape[1] // 2, head_y)

    # Ear twitch accent
    if (4.5 < t < 4.7) or (11.1 < t < 11.3):
        canvas[head_y + 2 : head_y + 5, CX + 14 : CX + 17] = [0.95, 0.48, 0.12]

    # Connected reaching arm + paw with pink beans
    pdx, pdy = paw_offset(t)
    if abs(pdx) > 1.0 or abs(pdy) > 1.0:
        px_end, py_end = CX + 8 + pdx, 164 + pdy
        for step_a in range(10):
            u = step_a / 9.0
            ax = int(round(CX + 10 + (px_end - (CX + 10)) * u))
            ay = int(round(138 + (py_end - 138) * u))
            for dy in range(-2, 3):
                for dx in range(-2, 3):
                    if dx * dx + dy * dy <= 6:
                        canvas[ay + dy, ax + dx] = [0.92, 0.43, 0.10]
        px_i, py_i = int(round(px_end)), int(round(py_end))
        for dy in range(-4, 5):
            for dx in range(-4, 5):
                if dx * dx + dy * dy <= 16:
                    canvas[py_i + dy, px_i + dx] = [0.94, 0.94, 0.96]
        canvas[py_i - 1 : py_i + 1, px_i - 1 : px_i + 2] = [0.96, 0.55, 0.65]

    # Tracking emerald eyes
    blink = (3.75 < t < 3.92) or (10.5 < t < 10.65)
    wink = 7.4 < t < 7.85
    gaze_x = 1 if (5.4 < t < 8.4) else (-1 if (0.5 < t < 2.2) else 0)
    ey = head_y + 27
    for idx, ex in enumerate((CX - 8, CX + 8)):
        if blink or (wink and idx == 1):
            canvas[ey, ex - 3 : ex + 4] = [0.22, 0.24, 0.28]
        else:
            canvas[ey - 2 : ey + 3, ex - 3 : ex + 4] = [0.12, 0.68, 0.32]
            canvas[ey - 1 : ey + 2, ex - 2 : ex + 3] = [0.18, 0.90, 0.44]
            canvas[ey - 2, ex - 3 : ex + 4] = [0.08, 0.10, 0.09]
            canvas[ey - 1 : ey + 2, ex + gaze_x] = [0.04, 0.06, 0.05]
            canvas[ey - 1, ex + 1] = [1.0, 1.0, 1.0]

    # 10. Floating pink hearts above cat
    if t > 8.4:
        hk = sm((t - 8.4) / 0.8)
        for hx, hy, hp in s["hearts"]:
            cy_h = int(round(hy - (t - 8.4) * 5.0))
            cx_h = int(round(hx + 3.0 * np.sin(t * 2.2 + hp)))
            if 4 <= cy_h < PH - 4 and 4 <= cx_h < PW - 4:
                for dx, dy in ((-1, -1), (1, -1), (-2, 0), (-1, 0), (0, 0), (1, 0), (2, 0), (-1, 1), (0, 1), (1, 1), (0, 2)):
                    canvas[cy_h + dy, cx_h + dx] = np.clip(
                        canvas[cy_h + dy, cx_h + dx] * (1.0 - hk * 0.85) + np.array([1.0, 0.46, 0.68]) * hk * 0.85,
                        0, 1,
                    )

    # 11. Twinkling golden 4-point sparkles around "Merry Christmas"
    for sx, sy, sp in s["title_sparkles"]:
        b = 0.4 + 0.6 * (0.5 + 0.5 * np.sin(t * 3.6 + sp))
        draw_sparkle(canvas, sx, sy, 3, np.array([1.0, 0.86, 0.35]) * b)

    # 12. Wind-swept foreground snow + active particle bursts
    rs = s["room_snow"]
    wind = 4.5 * np.sin(t * 0.55)
    ry_i = ((rs[:, 1] + t * rs[:, 2]) % PH).astype(int)
    rx_i = ((rs[:, 0] + wind + 3.0 * np.sin(t * 0.6 + rs[:, 3])) % PW).astype(int)
    canvas[ry_i, rx_i] = np.clip(canvas[ry_i, rx_i] + 0.85, 0, 1)

    particles.step(dt, canvas)
    return (canvas * 255.0).clip(0, 255).astype(np.uint8)


def main():
    pygame.init()
    window_flags = pygame.HWSURFACE | pygame.DOUBLEBUF | pygame.RESIZABLE
    screen = pygame.display.set_mode((WIN_W, WIN_H), window_flags)
    pygame.display.set_caption(
        "Orange Cat Christmas Room — click a frame to enlarge | "
        "Space: Pause | R: Restart | M: Mute | Esc: Close/Quit"
    )
    clock = pygame.time.Clock()

    sfx = SoundEngine()
    sfx.start_music()

    scene = build_scene()
    particles = ParticlePool(240)
    small_surf = pygame.Surface((PW, PH))
    t_accum = 0.0
    prev_t = 0.0
    last_t = time.perf_counter()
    paused = False
    running = True
    selected_photo = None
    photo_surfaces = [
        pygame.image.fromstring(photo.tobytes(), photo.size, "RGB")
        for photo in scene["frame_images"]
    ]

    burst_colors = [
        np.array([1.0, 0.90, 0.35], np.float32),
        np.array([1.0, 0.55, 0.78], np.float32),
        np.array([0.55, 0.92, 1.0], np.float32),
        np.array([1.0, 1.0, 0.85], np.float32),
    ]

    while running:
        now = time.perf_counter()
        dt = min(now - last_t, 0.05)
        last_t = now

        # Fit the 16:9 artwork inside the current window without stretching it.
        win_w, win_h = screen.get_size()
        fit_scale = min(win_w / PW, win_h / PH)
        view_w = max(1, int(round(PW * fit_scale)))
        view_h = max(1, int(round(PH * fit_scale)))
        view_x = (win_w - view_w) // 2
        view_y = (win_h - view_h) // 2
        viewport = pygame.Rect(view_x, view_y, view_w, view_h)

        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.VIDEORESIZE:
                # Keep the user's requested size; the artwork is letterboxed if needed.
                screen = pygame.display.set_mode(
                    (max(480, ev.w), max(270, ev.h)), window_flags
                )
            elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
                if selected_photo is not None:
                    selected_photo = None
                elif viewport.collidepoint(ev.pos):
                    mx, my = ev.pos
                    px = (mx - view_x) / fit_scale
                    py = (my - view_y) / fit_scale
                    for idx_f, (fx, fy, fw, fh) in enumerate(scene["frame_rects"]):
                        if fx <= px <= fx + fw and fy <= py <= fy + fh:
                            selected_photo = idx_f
                            break
            elif ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_ESCAPE:
                    if selected_photo is not None:
                        selected_photo = None
                    else:
                        running = False
                elif ev.key == pygame.K_SPACE:
                    paused = not paused
                elif ev.key == pygame.K_r:
                    t_accum = 0.0
                    prev_t = 0.0
                elif ev.key == pygame.K_m:
                    sfx.toggle_mute()

        if not paused:
            prev_t = t_accum
            t_accum = (t_accum + dt) % LOOP_DUR

            if prev_t < T_STAR <= t_accum:
                sfx.play("chime")
                particles.burst(TX, 17, 45, 42.0, burst_colors, life=1.1, grav=20.0, rng=scene["rng"])
            if prev_t < 3.4 <= t_accum:
                sfx.play("meow")
            if prev_t < T_HIT <= t_accum:
                sfx.play("bell")
                sfx.play("meow")
                particles.burst(185, 138, 32, 34.0, burst_colors, life=0.85, grav=24.0, rng=scene["rng"])

        img = render_frame(t_accum, 0.0 if paused else dt, scene, particles)
        pygame.surfarray.blit_array(small_surf, img.swapaxes(0, 1))
        screen.fill((8, 8, 14))
        scaled_scene = pygame.transform.scale(small_surf, (view_w, view_h))
        screen.blit(scaled_scene, (view_x, view_y))

        # Draw the three photos separately at display resolution. This keeps
        # the original JPEG detail instead of shrinking them into the pixel-art canvas.
        frame_screen_rects = []
        for idx, ((fx, fy, fw, fh), photo) in enumerate(zip(scene["frame_rects"], photo_surfaces)):
            frame_x = int(round(view_x + fx * fit_scale))
            frame_y = int(round(view_y + fy * fit_scale))
            frame_w = max(2, int(round(fw * fit_scale)))
            frame_h = max(2, int(round(fh * fit_scale)))
            outer = pygame.Rect(frame_x, frame_y, frame_w, frame_h)
            frame_screen_rects.append(outer)
            border = max(3, int(round(1.6 * fit_scale)))
            inner = outer.inflate(-2 * border, -2 * border)
            pygame.draw.rect(screen, (58, 32, 19), outer)
            pygame.draw.rect(screen, (145, 83, 43), outer.inflate(-2, -2))
            pygame.draw.rect(screen, (226, 177, 105), outer.inflate(-max(4, border), -max(4, border)), max(2, int(round(fit_scale))))
            photo_area = inner.inflate(-max(4, int(round(3 * fit_scale))), -max(4, int(round(3 * fit_scale))))
            pygame.draw.rect(screen, (18, 14, 12), photo_area)
            # Fit without cropping or distortion; preserve the JPEG's native aspect ratio.
            ratio = min(photo_area.width / photo.get_width(), photo_area.height / photo.get_height())
            draw_size = (max(1, int(photo.get_width() * ratio)), max(1, int(photo.get_height() * ratio)))
            crisp_photo = pygame.transform.smoothscale(photo, draw_size)
            photo_x = photo_area.centerx - draw_size[0] // 2
            photo_y = photo_area.centery - draw_size[1] // 2
            screen.blit(crisp_photo, (photo_x, photo_y))
            pygame.draw.rect(screen, (92, 53, 29), outer, max(2, int(round(1.2 * fit_scale))) )

        # Enlarged photo viewer scales with the current window size.
        if selected_photo is not None:
            shade = pygame.Surface((win_w, win_h), pygame.SRCALPHA)
            shade.fill((8, 8, 18, 225))
            screen.blit(shade, (0, 0))
            photo = photo_surfaces[selected_photo]
            max_w, max_h = int(win_w * 0.84), int(win_h * 0.82)
            photo_scale = min(max_w / photo.get_width(), max_h / photo.get_height())
            shown_size = (
                max(1, int(photo.get_width() * photo_scale)),
                max(1, int(photo.get_height() * photo_scale)),
            )
            enlarged = pygame.transform.smoothscale(photo, shown_size)
            px = (win_w - shown_size[0]) // 2
            py = (win_h - shown_size[1]) // 2
            border = pygame.Rect(px - 10, py - 10, shown_size[0] + 20, shown_size[1] + 20)
            pygame.draw.rect(screen, (220, 174, 105), border, border_radius=8)
            screen.blit(enlarged, (px, py))
            hint_font = pygame.font.SysFont(None, max(18, min(25, win_h // 28)))
            hint = hint_font.render("Click anywhere or press Esc to close", True, (255, 245, 225))
            hint_rect = hint.get_rect(center=(win_w // 2, win_h - max(22, win_h // 24)))
            screen.blit(hint, hint_rect)

        pygame.display.flip()
        clock.tick(60)

    pygame.quit()


# ------------------------------------------------------------------------ Streamlit website
# Automatically loads 1.jpg, 2.jpg and 3.jpg from the same GitHub folder.
# Visitors do not need to upload anything.
import base64 as _base64
import tempfile as _tempfile
from io import BytesIO as _BytesIO
import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(page_title="Orange Cat Christmas Room", page_icon="🐈", layout="wide", initial_sidebar_state="collapsed")
st.title("🐈 Orange Cat Christmas Room")
st.caption("Click any picture frame to see the original photo in full size.")

_ROOT = Path(__file__).resolve().parent
_PHOTO_PATHS = {name: _ROOT / f"{name}.jpg" for name in ("1", "2", "3")}
_missing = [f"{name}.jpg" for name, path in _PHOTO_PATHS.items() if not path.is_file()]
if _missing:
    st.error("The website cannot find these JPG files: " + ", ".join(_missing))
    st.write("Put app.py, 1.jpg, 2.jpg and 3.jpg together in the same GitHub folder.")
    st.stop()

# Original JPEG bytes are retained for sharp enlarged photos.
_photo_bytes = [_PHOTO_PATHS[name].read_bytes() for name in ("1", "2", "3")]

@st.cache_data(show_spinner="Preparing your animated Christmas room…")
def _render_room(p1: bytes, p2: bytes, p3: bytes) -> bytes:
    import numpy as np
    from PIL import Image
    with _tempfile.TemporaryDirectory() as folder_name:
        folder = Path(folder_name)
        for name, raw in zip(("1.jpg", "2.jpg", "3.jpg"), (p1, p2, p3)):
            (folder / name).write_bytes(raw)
        scene = build_scene(folder)
        particles = ParticlePool(240)
        frames = []
        fps = 3
        for i in range(42):
            t = i / fps
            pixels = render_frame(t, 1.0 / fps, scene, particles)
            frame = Image.fromarray(np.asarray(pixels, dtype=np.uint8), mode="RGB")
            frame = frame.resize((960, 540), Image.Resampling.NEAREST)
            frames.append(frame.quantize(colors=160, method=Image.Quantize.MEDIANCUT))
        output = _BytesIO()
        frames[0].save(output, format="GIF", save_all=True, append_images=frames[1:], duration=1000 // fps, loop=0, optimize=True, disposal=2)
        return output.getvalue()

try:
    _gif_bytes = _render_room(*_photo_bytes)
except Exception as exc:
    st.error("The Christmas room could not be rendered.")
    st.exception(exc)
    st.stop()

def _data_uri(raw: bytes, mime: str) -> str:
    return "data:" + mime + ";base64," + _base64.b64encode(raw).decode("ascii")

_gif_uri = _data_uri(_gif_bytes, "image/gif")
# Top = 2.jpg, middle = 1.jpg, bottom = 3.jpg.
_photo_uris = [_data_uri(_photo_bytes[i], "image/jpeg") for i in (1, 0, 2)]

_html = f'''<!doctype html>
<html><head><meta name="viewport" content="width=device-width, initial-scale=1">
<style>
* {{ box-sizing: border-box; }}
html, body {{ margin: 0; padding: 0; background: transparent; }}
.room {{ position: relative; width: 100%; max-width: 1280px; aspect-ratio: 16 / 9; margin: 0 auto; overflow: hidden; background: #050509; }}
.scene {{ position: absolute; inset: 0; width: 100%; height: 100%; object-fit: fill; image-rendering: pixelated; }}
.frame {{ position: absolute; left: 86.25%; width: 12.5%; height: 17.7778%; display: flex; align-items: center; justify-content: center; padding: clamp(3px, .45vw, 7px); background: #704020; border: clamp(2px, .42vw, 6px) solid #a96b3d; box-shadow: inset 0 0 0 2px #e6b46d, 0 2px 8px #0009; cursor: zoom-in; }}
.frame img {{ width: 100%; height: 100%; object-fit: contain; background: #160f0b; display: block; }}
.top {{ top: 5.5556%; }} .middle {{ top: 28.8889%; }} .bottom {{ top: 52.2222%; }}
.modal {{ display: none; position: fixed; z-index: 99; inset: 0; padding: 4vh 4vw; background: rgba(3,4,12,.94); align-items: center; justify-content: center; cursor: zoom-out; }}
.modal.open {{ display: flex; }}
.modal img {{ max-width: 90vw; max-height: 88vh; width: auto; height: auto; object-fit: contain; box-shadow: 0 0 0 8px #a96b3d, 0 12px 45px #000; }}
.close {{ position: absolute; top: 14px; right: 20px; color: white; font: 32px Arial; background: transparent; border: 0; cursor: pointer; }}
</style></head><body>
<div class="room" aria-label="Animated orange cat Christmas room">
<img class="scene" src="{_gif_uri}" alt="Animated Christmas room">
<button class="frame top" onclick="openPhoto(0)" aria-label="Open top photo"><img src="{_photo_uris[0]}" alt="Top photo"></button>
<button class="frame middle" onclick="openPhoto(1)" aria-label="Open middle photo"><img src="{_photo_uris[1]}" alt="Middle photo"></button>
<button class="frame bottom" onclick="openPhoto(2)" aria-label="Open bottom photo"><img src="{_photo_uris[2]}" alt="Bottom photo"></button>
</div>
<div class="modal" id="viewer" onclick="closePhoto()"><button class="close" onclick="closePhoto();event.stopPropagation()">&times;</button><img id="largePhoto" alt="Enlarged photo"></div>
<script>
const photos = {_photo_uris!r};
function openPhoto(i) {{ document.getElementById('largePhoto').src = photos[i]; document.getElementById('viewer').classList.add('open'); }}
function closePhoto() {{ document.getElementById('viewer').classList.remove('open'); }}
document.addEventListener('keydown', e => {{ if (e.key === 'Escape') closePhoto(); }});
</script></body></html>'''
components.html(_html, height=740, scrolling=False)
