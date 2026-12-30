"""Interface web du lecteur de plaques.  python app.py  puis ouvrir http://127.0.0.1:8000"""
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response

import plaques_reelles
from modele import LETTRES, NOMS, charger, lire

torch.set_num_threads(4)
app = FastAPI(title="Lecteur de plaques marocaines")
modele = charger()
exemples = [im for im, _ in plaques_reelles.charger("test")]
lire(modele, exemples[:1])                          # préchauffage
MAX = 15 * 1024 * 1024
SEUIL = 0.80                                        # en dessous : à vérifier


@app.get("/")
def page():
    return FileResponse(Path(__file__).with_name("static") / "index.html")


@app.get("/exemples")
def nb_exemples():
    return {"n": len(exemples)}


@app.get("/exemples/{i}")
def exemple(i: int):
    if not 0 <= i < len(exemples):
        raise HTTPException(404)
    return Response(cv2.imencode(".png", exemples[i])[1].tobytes(), media_type="image/png")


@app.post("/lire")
async def lecture(req: Request):
    """Corps de la requête : octets de l'image de la plaque recadrée."""
    brut = bytearray()
    async for bout in req.stream():
        brut += bout
        if len(brut) > MAX:
            raise HTTPException(413, "Image trop lourde (15 Mo maximum).")
    im = cv2.imdecode(np.frombuffer(bytes(brut), np.uint8), cv2.IMREAD_COLOR) if brut else None
    if im is None:
        raise HTTPException(400, "Ce fichier n'est pas une image lisible (JPG, PNG ou WebP).")
    if min(im.shape[:2]) < 8:
        raise HTTPException(400, "Zone trop petite : cadrez toute la plaque.")
    t = time.perf_counter()
    r = lire(modele, [im])[0]
    ms = (time.perf_counter() - t) * 1000
    return {"ms": round(ms, 1), "seuil": SEUIL, "lectures": [
        {"numero": n, "lettre": l, "nom": NOMS[LETTRES.index(l)], "region": g, "confiance": round(c, 4)}
        for n, l, g, c in r[:3]]}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")
