"""Génère des photos synthétiques de plaques marocaines (plaque entière, pas un caractère isolé)."""
import os
import random

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

LETTRES = "أبجدهوطش"
NOMS = ["A", "B", "J", "D", "H", "W", "T", "CH"]
H, W = 80, 240                                  # taille d'entrée du réseau

F = "C:/Windows/Fonts/"
CHIFFRES = [("bahnschrift.ttf", 7), ("ARIALNB.TTF", 1), ("ARIALN.TTF", 1), ("arialbd.ttf", 1),
            ("framd.ttf", 1), ("tahoma.ttf", .5), ("arial.ttf", .5), ("trebucbd.ttf", .3)]
ARABE = ["arial.ttf", "arialbd.ttf", "tahoma.ttf", "tahomabd.ttf", "segoeui.ttf", "segoeuib.ttf",
         "times.ttf", "timesbd.ttf", "calibrib.ttf", "calibri.ttf", "DUBAI-BOLD.TTF",
         "DUBAI-REGULAR.TTF", "micross.ttf", "courbd.ttf"]
_dispo = lambda f: os.path.exists(F + f)
_cache = {}


def _police(nom, taille, axes=None):
    cle = (nom, taille, axes)
    if cle not in _cache:
        if len(_cache) > 3000:
            _cache.clear()
        f = ImageFont.truetype(F + nom, taille)
        if axes:
            f.set_variation_by_axes(list(axes))
        _cache[cle] = f
    return _cache[cle]


def etiquette():
    n = "".join(random.choice("0123456789") for _ in range(random.choices([1, 2, 3, 4, 5], [1, 1, 3, 15, 80])[0]))
    n = (random.choice("123456789") + n[1:])
    l = random.choice(LETTRES) if random.random() < .6 else random.choice("أبدهو")
    return n, l, str(random.randint(1, 9) if random.random() < .3 else random.randint(1, 89))


def _glyphe(t, police, coul):
    """Texte rogné au plus près : tuple (masque)."""
    im = Image.new("L", (police.size * (len(t) + 2), police.size * 3), 0)
    ImageDraw.Draw(im).text((police.size, police.size), t, font=police, fill=255)
    a = np.asarray(im)
    ys, xs = np.where(a > 40)
    return a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def _coller(toile, g, x, y, encre):
    h, w = g.shape
    x, y = int(x), int(y)
    y0, x0 = max(y, 0), max(x, 0)
    y1, x1 = min(y + h, toile.shape[0]), min(x + w, toile.shape[1])
    if y1 <= y0 or x1 <= x0:
        return
    m = g[y0 - y:y1 - y, x0 - x:x1 - x].astype(np.float32) / 255
    toile[y0:y1, x0:x1] = toile[y0:y1, x0:x1] * (1 - m) + encre * m


def _plaque(n, l, r):
    """Plaque de face, en niveaux de gris, avec son masque."""
    ph, pw = 110, random.randint(440, 580)
    fond, encre = random.uniform(190, 255), random.uniform(0, 70)
    p = np.full((ph, pw), fond, np.float32)
    hc = random.uniform(.52, .78) * ph                      # hauteur des chiffres
    nom = random.choices([f for f, _ in CHIFFRES], [q for _, q in CHIFFRES])[0]
    axes = (random.randint(300, 700), random.randint(75, 100)) if nom.startswith("bahn") else None
    pol = _police(nom, 100, axes)
    etire = random.uniform(.65, 1.2)
    ref = _glyphe("0", pol, 255).shape[0]
    k = hc / ref

    def bloc(texte):
        esp = random.uniform(.06, .3) * hc
        gs = []
        for c in texte:
            g = _glyphe(c, pol, 255)
            gs.append(cv2.resize(g, (max(3, int(g.shape[1] * k * etire)), max(3, int(g.shape[0] * k))),
                                 interpolation=cv2.INTER_AREA))
        return gs, esp, sum(g.shape[1] for g in gs) + esp * (len(gs) - 1)

    ga, ea, la = bloc(n)
    gd, ed, ld = bloc(r)
    # lettre arabe : forme initiale fréquente pour ه et ج
    forme = {"ه": random.choice("\ufeeb\ufeeb\ufeeb\ufee9"), "ج": random.choice("\ufe9d\ufe9d\ufe9f"),
             "أ": random.choice("أأأا")}.get(l, l)
    gl = _glyphe(forme, _police(random.choice(ARABE), 100), 255)
    hl = {"أ": .85, "ب": .55, "ج": .75, "د": .5, "ه": .5, "و": .65, "ط": .7, "ش": .65}[l] * hc * random.uniform(.75, 1.15)
    kl = hl / gl.shape[0]
    wl = np.clip(gl.shape[1] * kl * random.uniform(.8, 1.2), 5, .17 * pw)
    gl = cv2.resize(gl, (int(wl), max(4, int(hl))), interpolation=cv2.INTER_AREA)

    marge = random.uniform(.02, .06) * pw
    dispo = pw - 2 * marge - la - ld - wl
    if dispo < .12 * pw:                                    # trop serré : on élargit la plaque
        plus = int(.2 * pw - dispo)
        p = np.full((ph, pw + plus), fond, np.float32); pw += plus
        dispo += plus
    base = ph * random.uniform(.46, .54)
    x = marge + dispo * random.uniform(0, .1)
    for g in ga:
        _coller(p, g, x, base - hc / 2, encre); x += g.shape[1] + ea
    fin_g = x - ea
    xd = pw - marge - dispo * random.uniform(0, .15) - ld
    deb_d = xd
    for g in gd:
        _coller(p, g, xd, base - hc / 2, encre); xd += g.shape[1] + ed
    cx = (fin_g + deb_d) / 2 + random.uniform(-.08, .08) * (deb_d - fin_g - wl)
    _coller(p, gl, cx - wl / 2, base - gl.shape[0] / 2 + random.uniform(-.08, .1) * hc, encre)
    # barres de séparation (parfois effacées)
    if random.random() < .92:
        e = random.randint(1, 4)
        for a, b in ((fin_g, cx - wl / 2), (cx + wl / 2, deb_d)):
            xb = a + (b - a) * random.uniform(.25, .75)
            hb = hc * random.uniform(.9, 1.2)
            cv2.line(p, (int(xb), int(base - hb / 2)), (int(xb), int(base + hb / 2)),
                     float(encre + random.uniform(0, 80)), e)
    for _ in range(random.choice([0, 0, 2, 2, 4])):         # vis et rivets
        cv2.circle(p, (random.choice([int(marge * .4), pw - int(marge * .4), int(fin_g + 8)]),
                       int(ph * random.uniform(.3, .7))), random.randint(1, 4), random.uniform(60, 180), -1)
    for _ in range(random.choice([0, 0, 0, 1, 3])):         # salissures
        o = p.copy()
        cv2.ellipse(o, (random.randrange(pw), random.randrange(ph)), (random.randint(5, 50), random.randint(2, 15)),
                    random.uniform(0, 180), 0, 360, random.uniform(60, 220), -1)
        a = random.uniform(.1, .5); p = p * (1 - a) + o * a
    if random.random() < .6:                                # liseré noir
        cv2.rectangle(p, (1, 1), (pw - 2, ph - 2), float(encre), random.randint(1, 5))
    return p


def _fond(h, w):
    base = random.choice([random.uniform(0, 70), random.uniform(0, 255)])
    f = np.full((h, w), base, np.float32)
    g = cv2.resize(np.random.normal(0, random.uniform(3, 30), (random.randint(2, 9), random.randint(2, 9))).astype(np.float32),
                   (w, h), interpolation=cv2.INTER_CUBIC)
    f += g
    for _ in range(random.randint(0, 6)):                   # pare-chocs, reflets, calandre
        y = random.randrange(h)
        cv2.ellipse(f, (w // 2 + random.randint(-w, w), y + random.randint(-h, h)),
                    (random.randint(w // 2, 2 * w), random.randint(10, h)), random.uniform(-20, 20), 0, 360,
                    random.uniform(0, 255), random.randint(1, 12))
    return f


def exemple():
    """Renvoie (image uint8 HxW, (numéro, lettre, région))."""
    n, l, r = etiquette()
    p = _plaque(n, l, r)
    cadre = random.randint(0, 14) if random.random() < .6 else 0
    if cadre:                                               # cadre du concessionnaire
        bas = cadre + (random.randint(8, 22) if random.random() < .4 else 0)
        ton = random.uniform(0, 80)
        q = cv2.copyMakeBorder(p, cadre, bas, cadre, cadre, cv2.BORDER_CONSTANT, value=ton)
        if bas > cadre + 7:
            cv2.putText(q, "".join(random.choice("ABCDEFGHIKLMNOPRSTUVW .") for _ in range(random.randint(5, 24))),
                        (random.randint(10, 200), q.shape[0] - 4), cv2.FONT_HERSHEY_SIMPLEX,
                        random.uniform(.35, .6), random.uniform(120, 255), 1, cv2.LINE_AA)
        p = q
    ph, pw = p.shape
    # perspective + rotation + courbure (plaque pliée sur le pare-chocs)
    ang = np.deg2rad(np.clip(random.gauss(0, 9), -28, 28))
    sx, sy = random.uniform(.6, 1.0), 1.0
    coins = np.float32([[0, 0], [pw, 0], [pw, ph], [0, ph]]) - [pw / 2, ph / 2]
    fuite = random.gauss(0, .1)
    coins[:, 1] *= 1 + fuite * np.sign(coins[:, 0])
    coins[:, 0] *= sx
    coins[:, 0] += coins[:, 1] * random.gauss(0, .12)
    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    q = (coins @ R.T).astype(np.float32)
    fl = random.gauss(0, .05) * pw if random.random() < .5 else 0
    x0, y0 = q.min(0); x1, y1 = q.max(0)
    mx, my = (x1 - x0), (y1 - y0) + abs(fl)
    # recadrage imparfait, comme la boîte d'un détecteur ou un cadrage à la main
    g, d = random.uniform(-.005, .09) * mx, random.uniform(-.005, .09) * mx
    h_, b = random.uniform(-.02, .22) * my, random.uniform(-.02, .22) * my
    cw, ch = int(mx + g + d), int(my + h_ + b)
    q -= [x0 - g, y0 - h_ - max(0, -fl)]
    M = cv2.getPerspectiveTransform(np.float32([[0, 0], [pw, 0], [pw, ph], [0, ph]]), q)
    fond = _fond(ch, cw)
    img = cv2.warpPerspective(p, M, (cw, ch), flags=cv2.INTER_AREA)
    msk = cv2.warpPerspective(np.ones_like(p), M, (cw, ch))
    if fl:
        xs, ys = np.meshgrid(np.arange(cw, dtype=np.float32), np.arange(ch, dtype=np.float32))
        arc = fl * (1 - ((xs - cw / 2) / (cw / 2)) ** 2)
        img = cv2.remap(img, xs, ys - arc, cv2.INTER_LINEAR)
        msk = cv2.remap(msk, xs, ys - arc, cv2.INTER_LINEAR)
    im = fond * (1 - msk) + img * msk
    # éclairage : dégradé, ombre, exposition
    if random.random() < .6:
        a = random.uniform(0, 2 * np.pi)
        xs, ys = np.meshgrid(np.linspace(-1, 1, cw), np.linspace(-1, 1, ch))
        im *= 1 + random.uniform(0, .45) * (np.cos(a) * xs + np.sin(a) * ys)
    if random.random() < .2:
        x = random.randrange(cw); s = random.uniform(.35, .8)
        pts = np.int32([[x, 0], [cw, 0], [cw, ch], [x + random.randint(-150, 150), ch]])
        o = np.ones_like(im, np.float32); cv2.fillPoly(o, [pts], s)
        im *= cv2.GaussianBlur(o, (9, 9), 0)
    im = im * random.uniform(.35, 1.15) + random.uniform(-10, 50)
    # résolution réelle de la photo : flou, réduction, bruit, JPEG
    lw = int(np.exp(random.uniform(np.log(65), np.log(320))))
    im = cv2.resize(np.clip(im, 0, 255).astype(np.float32), (lw, max(16, int(ch * lw / cw))), interpolation=cv2.INTER_AREA)
    if random.random() < .5:
        im = cv2.GaussianBlur(im, (0, 0), random.uniform(.3, 1.3) * max(1, lw / 160))
    if random.random() < .15:                               # flou de bougé
        k = random.choice([3, 5]); im = cv2.blur(im, (k, 1) if random.random() < .5 else (1, k))
    im = np.clip(im + np.random.normal(0, random.uniform(0, 9), im.shape), 0, 255).astype(np.uint8)
    if random.random() < .6:
        im = cv2.imdecode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, random.randint(25, 95)])[1], 0)
    return preparer(im), (n, l, r)


def preparer(im):
    """Prétraitement commun à l'entraînement et à la lecture : gris, 80x240, contraste étalé."""
    if im.ndim == 3:
        im = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    reduit = im.shape[1] > W
    im = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA if reduit else cv2.INTER_LINEAR)
    lo, hi = np.percentile(im, (1, 99))
    return np.clip((im.astype(np.float32) - lo) * 255 / max(hi - lo, 20), 0, 255).astype(np.uint8)
