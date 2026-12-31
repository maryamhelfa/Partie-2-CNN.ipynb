import os
import numpy as np, cv2, torch, torch.nn as nn
import torch.nn.functional as F

dev = "cpu"

# Lettres arabes reconnues (ordre = classes du CNN des lettres)
NOMS = ["A", "B", "J", "D", "H", "W", "CH", "T"]
LETTRES = dict(zip(NOMS, ["أ", "ب", "ج", "د", "ه", "و", "ش", "ط"]))


class CharCNN(nn.Module):
    def __init__(self, n_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.BatchNorm2d(32),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout(0.25),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.BatchNorm2d(64),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout(0.25))
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(64 * 8 * 8, 128), nn.ReLU(),
            nn.Dropout(0.5), nn.Linear(128, n_classes))

    def forward(self, x):
        return self.classifier(self.features(x))


# CNN 1 : les chiffres (10 classes), écrit et entraîné from scratch
model = CharCNN(10)
model.load_state_dict(torch.load("cnn_scratch.pth", map_location="cpu"))
model.eval()

# CNN 2 : la lettre arabe (8 classes), écrit et entraîné from scratch
model_l = None
if os.path.exists("cnn_lettres.pth"):
    model_l = CharCNN(len(NOMS))
    model_l.load_state_dict(torch.load("cnn_lettres.pth", map_location="cpu"))
    model_l.eval()
else:
    print("ATTENTION : cnn_lettres.pth introuvable, la lettre sera affichée '?'")


def vers_carre(bin_, boite, taille=32, marge=0.15):
    x, y, w, h = boite
    ch = bin_[y:y + h, x:x + w]
    s = int(max(h, w) * (1 + 2 * marge))
    carre = np.zeros((s, s), np.uint8)
    oy, ox = (s - h) // 2, (s - w) // 2
    carre[oy:oy + h, ox:ox + w] = ch
    return cv2.resize(carre, (taille, taille), interpolation=cv2.INTER_AREA)


def _boites(bin_, ph):
    n, _, stats, _ = cv2.connectedComponentsWithStats(bin_, connectivity=8)
    res = []
    for i in range(1, n):
        x, y, w, h, aire = stats[i]
        ratio = w / h
        if (0.25 * ph <= h <= 1.0 * ph and 0.11 <= ratio <= 1.1
                and w >= 0.05 * ph and aire > 0.010 * ph * ph):
            res.append((x, y, w, h))
    return sorted(res, key=lambda b: b[0])


def segmenter(plaque_bgr, H=100):
    h0, w0 = plaque_bgr.shape[:2]
    img = cv2.resize(plaque_bgr, (int(w0 * H / h0), H))
    gris = cv2.createCLAHE(2.0, (4, 4)).apply(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    gris = cv2.GaussianBlur(gris, (3, 3), 0)
    t, _ = cv2.threshold(gris, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    meilleur = (np.zeros_like(gris), [])
    for f in (1.0, 0.85, 1.15, 0.7):
        _, clair = cv2.threshold(gris, t * f, 255, cv2.THRESH_BINARY)
        cnts, _ = cv2.findContours(clair, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        c = max(cnts, key=cv2.contourArea)
        _, _, pw, ph = cv2.boundingRect(c)
        if ph < 0.4 * H:
            continue
        masque = np.zeros_like(gris)
        cv2.drawContours(masque, [c], -1, 255, -1)
        interieur = cv2.erode(masque, np.ones((5, 5), np.uint8))
        chars = cv2.bitwise_and(interieur, cv2.bitwise_not(clair))
        chars = cv2.morphologyEx(chars, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        bx = _boites(chars, ph)
        if 6 <= len(bx) <= 9:
            return img, chars, bx
        if len(bx) <= 9 and len(bx) > len(meilleur[1]):
            meilleur = (chars, bx)
    return img, meilleur[0], meilleur[1]


# ---------------------------------------------------------------- lecture des chiffres
def _lire_groupe(bin_, groupe, seuil):
    s = ""
    for b in groupe:
        t = torch.tensor(vers_carre(bin_, b)).float().div(255)[None, None]
        with torch.no_grad():
            p = F.softmax(model(t), 1)[0]
        conf, cl = p.max(0)
        s += str(cl.item()) if conf.item() >= seuil else "?"
    return s


# ---------------------------------------------------------------- lecture de la lettre
def _carre_lettre(img, boite):
    """Même préparation que pour l'entraînement des lettres : lettre blanche sur noir, 32x32."""
    x, y, w, h = boite
    p, q = int(0.2 * h), int(0.15 * w)                    # marges (garde les points de ب ج ش)
    y0, y1 = max(0, y - p), min(img.shape[0], y + h + p)
    x0, x1 = max(0, x - q), min(img.shape[1], x + w + q)
    g = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    _, b = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ys, xs = np.where(b > 60)
    if len(ys) == 0:
        return None
    b = b[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h2, w2 = b.shape
    c = max(h2, w2) + 8
    f = np.zeros((c, c), np.uint8)
    f[(c - h2) // 2:(c - h2) // 2 + h2, (c - w2) // 2:(c - w2) // 2 + w2] = b
    return cv2.resize(f, (32, 32)).astype(np.float32) / 255


def _lire_lettre(img, boite, seuil_lettre):
    if model_l is None:
        return "?"
    a = _carre_lettre(img, boite)
    if a is None:
        return "?"
    with torch.no_grad():
        p = F.softmax(model_l(torch.tensor(a)[None, None]), 1)[0]
    conf, cl = p.max(0)
    return NOMS[cl.item()] if conf.item() >= seuil_lettre else "?"


def _groupes_avec_lettre(boites, hmed, ecart_rel=0.3):
    """Découpe  numéro | lettre | région  en testant les paires de grands espaces."""
    c = [b for b in boites if 0.4 * hmed <= b[3] <= 1.5 * hmed and b[2] / b[3] >= 0.17]
    c.sort(key=lambda b: b[0])
    if len(c) < 4:
        return None
    ecarts = [c[i + 1][0] - (c[i][0] + c[i][2]) for i in range(len(c) - 1)]
    norme = float(np.percentile(ecarts, 25))               # espace typique entre deux chiffres
    seuil = max(ecart_rel * hmed, 1.8 * norme)
    grands = [i for i, e in enumerate(ecarts) if e >= seuil]
    xmin, xmax = c[0][0], c[-1][0] + c[-1][2]
    meilleur, meilleur_score = None, -1
    for a in range(len(grands)):
        for b in range(a + 1, len(grands)):
            i1, i2 = grands[a], grands[b]
            mid = c[i1 + 1:i2 + 1]
            if len(mid) == 3:                              # | lettre |  -> on garde le centre
                mid = [mid[1]]
            elif len(mid) != 1:
                continue
            frac = (mid[0][0] + mid[0][2] / 2 - xmin) / max(1, xmax - xmin)
            if not (0.4 <= frac <= 0.85):                  # position plausible de la lettre
                continue
            gauche = [x for x in c[:i1 + 1] if 0.6 * hmed <= x[3] <= 1.4 * hmed]
            droite = [x for x in c[i2 + 1:] if 0.6 * hmed <= x[3] <= 1.4 * hmed]
            if not (1 <= len(gauche) <= 5 and 1 <= len(droite) <= 2):
                continue
            score = ecarts[i1] + ecarts[i2]
            if score > meilleur_score:
                meilleur, meilleur_score = (gauche, mid[0], droite), score
    return meilleur


def lire_plaque(plaque_bgr, seuil=0.90, ecart_min=0.8, seuil_lettre=0.80):
    """Renvoie (numero, lettre, region) ; lettre = clé de NOMS ou '?'. None si illisible."""
    img, bin_, boites = segmenter(plaque_bgr)
    if len(boites) < 3:
        return None
    hmed = np.median([b[3] for b in boites])

    # 1) cas complet : numéro | lettre | région
    g3 = _groupes_avec_lettre(boites, hmed)
    if g3 is not None:
        gauche, boite_l, droite = g3
        return (_lire_groupe(bin_, gauche, seuil),
                _lire_lettre(img, boite_l, seuil_lettre),
                _lire_groupe(bin_, droite, seuil))

    # 2) sinon : ancienne méthode (numéro | région), lettre inconnue
    boites = [b for b in boites if 0.6 * hmed <= b[3] <= 1.4 * hmed]
    boites = [b for b in boites if b[2] / b[3] >= 0.17]
    if len(boites) < 3:
        return None
    ecarts = [(boites[i + 1][0] - (boites[i][0] + boites[i][2]), i)
              for i in range(len(boites) - 1)]
    ecart, i = max(ecarts)
    if ecart < ecart_min * hmed:
        return None
    gauche, droite = boites[:i + 1], boites[i + 1:]
    if not (1 <= len(gauche) <= 5 and 1 <= len(droite) <= 2):
        return None
    return _lire_groupe(bin_, gauche, seuil), "?", _lire_groupe(bin_, droite, seuil)


def en_texte(r):
    """('12345', 'A', '40') -> '12345 | A | 40'"""
    return f"{r[0]} | {r[1]} | {r[2]}"
