"""Mesure le lecteur sur les vraies plaques étiquetées.  python evaluer.py [dev|test]"""
import sys
import time

import plaques_reelles
from modele import NOMS, LETTRES, charger, lire


def _distance(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (x != y))
    return d[-1]


def mesurer(m, donnees, detail=False):
    lus = lire(m, [i for i, _ in donnees])
    fautes = car = exactes = chiffres = 0
    for r, (_, e) in zip(lus, donnees):
        p = r[0] if r else ("", "", "", 0.)
        ok = p[:3] == e
        exactes += ok; chiffres += (p[0], p[2]) == (e[0], e[2])
        fautes += _distance("".join(p[:3]), "".join(e)); car += len("".join(e))
        if detail and not ok:
            n = lambda t: f"{t[0]} {NOMS[LETTRES.index(t[1])] if t[1] else '?'} {t[2]}"
            print(f"  attendu {n(e):13s} lu {n(p):13s} confiance {p[3]:.2f}")
    return dict(n=len(donnees), exactes=exactes, chiffres=chiffres, caracteres=1 - fautes / car)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    m = charger()
    for partie in sys.argv[1:] or ["dev", "test"]:
        d = plaques_reelles.charger(partie)
        t = time.perf_counter(); r = mesurer(m, d, True); t = time.perf_counter() - t
        print(f"{partie} : plaques exactes {r['exactes']}/{r['n']} ({r['exactes'] / r['n']:.1%}), "
              f"chiffres exacts {r['chiffres']}/{r['n']}, caractères {r['caracteres']:.1%}, {1000 * t / r['n']:.0f} ms/plaque (CPU)")
