"""CNN + GRU + CTC : lit la plaque entière d'un coup, sans segmenter les caractères."""
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from synthese import LETTRES, NOMS, preparer

VOCAB = "-0123456789" + LETTRES                 # indice 0 = blanc CTC
POIDS = Path(__file__).with_name("poids") / "lecteur.pt"


def _bloc(a, b, pas=1):
    """Convolution séparable avec raccourci : peu de paramètres, rapide sur CPU."""
    return _Res(a, b, pas)


class _Res(nn.Module):
    def __init__(self, a, b, pas):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(a, a, 3, pas, 1, groups=a, bias=False), nn.BatchNorm2d(a), nn.ReLU(inplace=True),
            nn.Conv2d(a, 2 * b, 1, bias=False), nn.BatchNorm2d(2 * b), nn.ReLU(inplace=True),
            nn.Conv2d(2 * b, 2 * b, 3, 1, 1, groups=2 * b, bias=False), nn.BatchNorm2d(2 * b), nn.ReLU(inplace=True),
            nn.Conv2d(2 * b, b, 1, bias=False), nn.BatchNorm2d(b))
        self.r = nn.Identity() if a == b and pas == 1 else nn.Sequential(
            nn.AvgPool2d(pas, pas) if pas != 1 else nn.Identity(), nn.Conv2d(a, b, 1, bias=False), nn.BatchNorm2d(b))

    def forward(self, x):
        return torch.relu(self.f(x) + self.r(x))


class Lecteur(nn.Module):
    def __init__(self, n=len(VOCAB)):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, 3, (2, 1), 1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True),  # 40x240
            _bloc(32, 48, 2), _bloc(48, 48),                    # 20x120
            _bloc(48, 96, 2), _bloc(96, 96), _bloc(96, 96),     # 10x60
            _bloc(96, 128, (2, 1)), _bloc(128, 128))            # 5x60
        self.plat = nn.Sequential(nn.Conv2d(128, 160, (5, 1), bias=False), nn.BatchNorm2d(160),
                                  nn.ReLU(inplace=True), nn.Dropout(.2))
        self.gru = nn.GRU(160, 128, bidirectional=True, batch_first=True)
        self.tete = nn.Linear(256, n)

    def forward(self, x):                                       # x : N,1,80,240 dans [0,1]
        x = self.plat(self.cnn((x - .5) / .25)).squeeze(2).transpose(1, 2)
        return self.tete(self.gru(x)[0]).log_softmax(-1)        # N,60,classes


def _valide(p, c):
    """Peut-on ajouter c au préfixe p ? Format : 1 à 5 chiffres, 1 lettre, région 1 à 89."""
    k = next((i for i, a in enumerate(p) if a > 10), None)
    if k is None:
        if c > 10:
            return len(p) >= 1
        return len(p) < 5 and not (len(p) == 0 and c == 1)      # pas de zéro en tête
    if c > 10:
        return False
    reg = p[k + 1:]
    if not reg:
        return c != 1
    return len(reg) == 1 and (reg[0] - 1) * 10 + c - 1 <= 89


def _somme(a, b):
    if a < b:
        a, b = b, a
    return a if b == -math.inf else a + math.log1p(math.exp(b - a))


def decoder(lp, largeur=12):
    """Recherche en faisceau CTC limitée aux plaques valides.
    Renvoie [(numéro, lettre, région, probabilité), ...] du plus au moins probable."""
    inf = -math.inf
    f = {(): (0.0, inf)}                                        # préfixe -> (finit par blanc, par un caractère)
    for t in lp:
        cand = [c for c in range(1, len(t)) if t[c] > -9]
        g = {}

        def ajoute(p, b, n):
            x = g.get(p, (inf, inf)); g[p] = (_somme(x[0], b), _somme(x[1], n))
        for p, (b, n) in f.items():
            ajoute(p, _somme(b, n) + t[0], n + t[p[-1]] if p else inf)
            for c in cand:
                if _valide(p, c):
                    ajoute(p + (c,), inf, (b if p and p[-1] == c else _somme(b, n)) + t[c])
        f = dict(sorted(g.items(), key=lambda e: -_somme(*e[1]))[:largeur])
    res = []
    for p, s in f.items():
        k = next((i for i, a in enumerate(p) if a > 10), None)
        if k is not None and k + 1 < len(p):
            t = "".join(VOCAB[c] for c in p)
            res.append((t[:k], t[k], t[k + 1:], math.exp(min(0, _somme(*s)))))
    return res


def charger(chemin=POIDS, appareil="cpu"):
    m = Lecteur()
    m.load_state_dict(torch.load(chemin, map_location="cpu", weights_only=True))
    return m.to(appareil).float().eval()


@torch.inference_mode()
def lire(m, images):
    """Lit une liste d'images BGR ou grises (plaques recadrées)."""
    x = torch.from_numpy(np.stack([preparer(i) for i in images]))[:, None].float().div(255)
    lp = m(x.to(next(m.parameters()).device)).cpu().numpy().tolist()
    return [decoder(l) for l in lp]


__all__ = ["Lecteur", "VOCAB", "NOMS", "LETTRES", "charger", "lire", "decoder", "POIDS"]
