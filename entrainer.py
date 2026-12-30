"""Entraîne le lecteur sur des plaques synthétiques.  python entrainer.py [--n 150000] [--epoques 24]"""
import argparse
import multiprocessing as mp
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch

import plaques_reelles
from evaluer import mesurer
from modele import POIDS, VOCAB, Lecteur
from synthese import exemple


def _lot(a):
    graine, n = a
    cv2.setNumThreads(1); random.seed(graine); np.random.seed(graine)
    X, Y = [], []
    for _ in range(n):
        x, (a_, l, r) = exemple()
        y = [VOCAB.index(c) for c in a_ + l + r]
        X.append(x); Y.append(y + [0] * (8 - len(y)))
    return np.stack(X), np.array(Y, np.int64)


def fabriquer(n, graine):
    with mp.Pool(min(10, max(1, mp.cpu_count() // 2))) as p:
        r = p.map(_lot, [(graine + i, 500) for i in range(n // 500)], chunksize=1)
    return np.concatenate([a for a, _ in r]), np.concatenate([b for _, b in r])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150_000)
    ap.add_argument("--epoques", type=int, default=24)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cache = Path(__file__).with_name("donnees") / f"synth_{a.n}.npz"
    t0 = time.time()
    if cache.exists():
        d = np.load(cache); X, Y = d["X"], d["Y"]
    else:
        X, Y = fabriquer(a.n, 1000)
        cache.parent.mkdir(exist_ok=True); np.savez(cache, X=X, Y=Y)
    nv = 2000
    print(f"{len(X)} plaques synthétiques en {time.time() - t0:.0f} s, appareil {dev}", flush=True)
    X, Y = torch.from_numpy(X)[:, None], torch.from_numpy(Y)
    Xv, Yv, X, Y = X[:nv], Y[:nv], X[nv:], Y[nv:]
    torch.manual_seed(0)
    m = Lecteur().to(dev)
    print("paramètres :", sum(p.numel() for p in m.parameters()))
    lot = 256
    pas = len(X) // lot
    opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=pas * a.epoques, pct_start=.15)
    ctc = torch.nn.CTCLoss(zero_infinity=True)
    reel = plaques_reelles.charger("dev")                       # suivi seulement, jamais appris
    for ep in range(a.epoques):
        m.train(); perm = torch.randperm(len(X)); tot = 0.; t0 = time.time()
        for i in range(pas):
            b = perm[i * lot:(i + 1) * lot]
            x = X[b].to(dev, non_blocking=True).float().div(255); y = Y[b].to(dev)
            g = torch.empty(len(b), 1, 1, 1, device=dev).uniform_(-.4, .4).exp()
            x = x.pow(g)                                        # contraste variable
            with torch.autocast(dev, torch.bfloat16, enabled=dev == "cuda"):
                lp = m(x)
            perte = ctc(lp.float().transpose(0, 1), y, torch.full((len(b),), lp.shape[1]), (y > 0).sum(1).cpu())
            opt.zero_grad(set_to_none=True); perte.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 5.)
            opt.step(); sch.step(); tot += perte.detach()
        m.eval()
        with torch.inference_mode():
            q = torch.cat([m(x.to(dev).float().div(255)).argmax(-1).cpu() for x in Xv.split(500)])
        ok = 0
        for s, y in zip(q, Yv):
            s = torch.unique_consecutive(s); ok += s[s > 0].tolist() == y[y > 0].tolist()
        r = mesurer(m, reel)
        print(f"{ep + 1:02d} perte {tot.item() / pas:.3f} | synth. {ok / nv:.3f} | dev réel {r['exactes']}/{r['n']} | {time.time() - t0:.0f} s", flush=True)
    POIDS.parent.mkdir(exist_ok=True)
    torch.save({k: (v.half() if v.is_floating_point() else v).cpu() for k, v in m.state_dict().items()}, POIDS)
    print("enregistré :", POIDS)


if __name__ == "__main__":
    main()
