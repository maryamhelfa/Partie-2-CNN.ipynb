"""Vraies plaques de test, extraites des figures déjà présentes dans le notebook.

Étiquettes relues à l'œil. Elles ne servent JAMAIS à l'entraînement :
  dev  : figures des cellules 7 et 39 (réglages)
  test : figure de la cellule 36, échantillon aléatoire du notebook (mesure finale)
"""
import base64
import json
from pathlib import Path

import cv2
import numpy as np

NOTEBOOK = Path(__file__).with_name("Partie_2_CNN.ipynb")
L = {"A": "أ", "B": "ب", "D": "د", "H": "ه", "W": "و"}

# (cellule, lignes, colonnes, étiquettes « numéro lettre région »)
TEST = (36, 4, 6, """45451 B 40;6143 H 1;25124 W 6;78782 B 40;34246 B 6;26030 A 20;
70072 H 1;30427 B 40;22723 B 40;15785 W 6;72704 B 40;90325 A 40;
43353 H 6;19785 B 40;6723 A 72;1082 A 40;57008 B 40;43773 A 15;
5204 D 8;24929 A 7;64668 B 40;21568 A 4;61138 B 40;91695 A 40""")
DEV = [
    (39, 4, 6, """95207 A 15;75975 B 40;99849 A 72;90325 A 40;35277 A 33;42976 D 1;
77120 B 40;770 A 6;40129 H 6;14459 B 40;51796 B 8;89581 B 6;
5204 D 8;382 B 40;45594 A 6;19495 B 40;56168 B 40;79248 H 1;
35299 B 40;54895 B 40;50502 B 40;40881 B 40;17257 B 72;48305 A 44"""),
    (7, 3, 4, """1749 B 40;14259 A 2;95401 D 6;1930 A 75;
63507 A 40;49454 A 40;49454 A 40;26495 A 26;
67540 A 7;94502 A 7;5940 A 84;27281 A 7"""),
]


def _etiquettes(txt):
    r = []
    for e in txt.replace("\n", "").split(";"):
        n, l, g = e.split()
        r.append((n, L[l], g))
    return r


def _figure(cellule):
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    for o in nb["cells"][cellule]["outputs"]:
        d = o.get("data", {}).get("image/png")
        if d:
            brut = base64.b64decode(d if isinstance(d, str) else "".join(d))
            return cv2.imdecode(np.frombuffer(brut, np.uint8), cv2.IMREAD_COLOR)
    raise ValueError(f"pas de figure dans la cellule {cellule}")


def _plus_long(masque):
    """Début et fin de la plus longue suite de True."""
    m = np.r_[False, masque, False].astype(int)
    d, f = np.where(np.diff(m) == 1)[0], np.where(np.diff(m) == -1)[0]
    k = np.argmax(f - d)
    return d[k], f[k]


def _decouper(fig, lignes, cols):
    H, W = fig.shape[:2]
    encre = (fig.min(axis=2) < 250)
    for i in range(lignes):
        for j in range(cols):
            y0, y1 = i * H // lignes, (i + 1) * H // lignes
            x0, x1 = j * W // cols, (j + 1) * W // cols
            c = encre[y0:y1, x0:x1]
            a, b = _plus_long(c.mean(1) > 0.15)          # le titre est séparé par du blanc
            g, d = _plus_long(c[a:b].mean(0) > 0.10)
            yield fig[y0 + a:y0 + b, x0 + g:x0 + d]


def charger(partie):
    sources = [TEST] if partie == "test" else DEV
    interdits = set() if partie == "test" else set(_etiquettes(TEST[3]))
    res = []
    for cellule, l, c, txt in sources:
        for im, e in zip(_decouper(_figure(cellule), l, c), _etiquettes(txt), strict=True):
            if e not in interdits:                      # même voiture dans test : exclue de dev
                res.append((im, e))
    return res
