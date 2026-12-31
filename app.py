"""Interface : détection et lecture des plaques marocaines (caméra du téléphone ou vidéo).
Lancer depuis le dossier du projet :  streamlit run app.py
"""
import os, io, csv, tempfile
from datetime import datetime
from collections import Counter

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO
from lecteur import lire_plaque, LETTRES        # CNN chiffres + CNN lettres + segmentation

st.set_page_config(page_title="Lecture de plaques marocaines", page_icon="🚗", layout="wide")

# Police qui contient les lettres arabes (OpenCV ne sait pas les écrire)
POLICE = next((f for f in ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/tahoma.ttf",
                           "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf") if os.path.exists(f)), None)


def ecrire_arabe(frame, textes, taille=30):
    """Dessine [(morceaux, (x, y))] de gauche à droite, morceau par morceau (ordre garanti)."""
    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(img)
    police = ImageFont.truetype(POLICE, taille)
    for morceaux, (x, y) in textes:
        for m in morceaux:
            d.text((x, y), m, font=police, fill=(255, 255, 0))
            x += d.textlength(m, font=police)
    frame[:] = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


@st.cache_resource
def charger_yolo():
    return YOLO("best.pt")


class Suivi:
    """Détection + suivi + lecture : même logique que temps_reel.py."""

    def __init__(self, conf, seuil_fiable, lire_toutes_les):
        self.conf, self.seuil_fiable, self.lire_toutes_les = conf, seuil_fiable, lire_toutes_les
        self.vus, self.infos, self.compteur = set(), {}, {}
        self.votes, self.votes_l = {}, {}
        os.makedirs("plaques_detectees", exist_ok=True)

    def resultat(self, tid):
        if tid not in self.votes:
            return None
        num, reg = self.votes[tid].most_common(1)[0][0]
        lettre = self.votes_l[tid].most_common(1)[0][0] if tid in self.votes_l else "?"
        return num, lettre, reg

    def traiter(self, model, frame, premier):
        res = model.track(frame, persist=not premier, conf=self.conf, imgsz=640,
                          tracker="bytetrack.yaml", verbose=False)[0]
        boxes, a_dessiner = res.boxes, []
        if boxes.id is not None:
            for (x1, y1, x2, y2), tid, c in zip(boxes.xyxy.int().tolist(),
                                                boxes.id.int().tolist(),
                                                boxes.conf.tolist()):
                x1, y1 = max(0, x1), max(0, y1)
                if tid not in self.vus and c >= self.seuil_fiable:       # 1ère apparition fiable
                    self.vus.add(tid)
                    now = datetime.now()
                    nom = f"plaques_detectees/plaque_{tid}_{now:%H%M%S}.jpg"
                    cv2.imwrite(nom, frame[y1:y2, x1:x2])
                    self.infos[tid] = (now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S"), round(c, 3), nom)

                self.compteur[tid] = self.compteur.get(tid, 0) + 1       # lecture 1 image sur N
                if self.compteur[tid] % self.lire_toutes_les == 1:
                    plaque = frame[y1:y2, x1:x2]
                    if plaque.size > 0 and c >= self.seuil_fiable:
                        r = lire_plaque(plaque)
                        if r:
                            num, lettre, reg = r
                            if len(set((num + reg).replace("?", ""))) > 1:
                                self.votes.setdefault(tid, Counter())[(num, reg)] += 1
                                if lettre != "?":
                                    self.votes_l.setdefault(tid, Counter())[lettre] += 1
                fin = self.resultat(tid)

                couleur = (0, 255, 0) if c >= self.seuil_fiable else (0, 165, 255)
                cv2.rectangle(frame, (x1, y1), (x2, y2), couleur, 2)
                cv2.putText(frame, f"plaque #{tid} ({c:.2f})", (x1, max(20, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, couleur, 2)
                if POLICE:
                    morceaux = ["..."] if fin is None else [fin[0], " | ", LETTRES.get(fin[1], "?"), " | ", fin[2]]
                    a_dessiner.append((morceaux, (x1, y2 + 4)))
                else:
                    lu = "..." if fin is None else f"{fin[0]} | {fin[1]} | {fin[2]}"
                    cv2.putText(frame, lu, (x1, y2 + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        if a_dessiner:
            ecrire_arabe(frame, a_dessiner)
        cv2.putText(frame, f"Plaques distinctes : {len(self.vus)}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        return frame

    def lignes(self):
        rows = []
        for tid in sorted(self.infos):
            d, h, conf, img = self.infos[tid]
            fin = self.resultat(tid)
            if fin is None:
                continue                                  # plaque détectée mais non lue
            num, lettre, reg = fin
            rows.append({"id": tid, "date": d, "heure": h, "confiance": conf,
                         "numero": num, "lettre": LETTRES.get(lettre, "?"), "region": reg, "image": img})
        return rows


def csv_octets(rows):
    buf = io.StringIO()
    w = csv.writer(buf, delimiter=";")
    w.writerow(["date", "heure", "id_plaque", "confiance", "numero", "lettre", "region", "image"])
    for r in rows:
        w.writerow([r["date"], r["heure"], r["id"], r["confiance"], r["numero"], r["lettre"], r["region"], r["image"]])
    return buf.getvalue().encode("utf-8-sig")        # utf-8-sig : Excel affiche bien l'arabe


def tableau(rows):
    if not rows:
        return pd.DataFrame(columns=["id", "numero", "lettre", "region", "confiance", "heure"])
    return pd.DataFrame(rows)[["id", "numero", "lettre", "region", "confiance", "heure"]]


# ------------------------------------------------------------------ interface
st.title("🚗 Détection et lecture de plaques marocaines")
st.caption("YOLOv8 (détection) + OpenCV (segmentation) + CNN écrits from scratch (chiffres et lettre arabe)")

with st.sidebar:
    st.header("Source")
    mode = st.radio("Choisir la source", ["📱 Caméra du téléphone (DroidCam)", "🎞️ Charger une vidéo"],
                    label_visibility="collapsed")
    url, fichier, saut, sauver = "", None, 1, False
    if mode.startswith("📱"):
        url = st.text_input("Adresse du flux DroidCam", "http://10.9.8.136:4747/video",
                            help="L'IP et le port sont affichés dans l'application DroidCam du téléphone.")
        st.caption("Téléphone et PC sur le même Wi-Fi. Vérifie l'adresse dans un navigateur avant de démarrer.")
    else:
        fichier = st.file_uploader("Vidéo à analyser", type=["mp4", "avi", "mov", "mkv"])
        saut = st.slider("Analyser 1 image sur", 1, 10, 2, help="Plus grand = plus rapide, moins précis.")
        sauver = st.checkbox("Enregistrer la vidéo annotée", value=False)
    st.header("Réglages")
    conf = st.slider("Confiance de détection", 0.10, 0.90, 0.40, 0.05)
    seuil_fiable = st.slider("Seuil de fiabilité (lecture et comptage)", 0.30, 0.90, 0.60, 0.05)
    lire_n = st.slider("Lire la plaque toutes les N images", 1, 10, 4)
    c1, c2 = st.columns(2)
    demarrer = c1.button("▶ Démarrer", type="primary", width="stretch")
    c2.button("⏹ Arrêter", width="stretch")       # un clic relance le script : la boucle s'arrête

col_video, col_res = st.columns([3, 2])
cadre = col_video.empty()
info = col_video.empty()
col_res.subheader("Plaques lues")
metrique = col_res.empty()
zone_table = col_res.empty()

if "suivi" in st.session_state:                              # résultats de la dernière analyse
    rows = st.session_state.suivi.lignes()
    metrique.metric("Plaques distinctes comptées", len(st.session_state.suivi.vus))
    zone_table.dataframe(tableau(rows), width="stretch", hide_index=True)
else:
    cadre.info("Choisis une source dans le menu de gauche puis clique sur **▶ Démarrer**.")

if demarrer:
    if mode.startswith("🎞️") and fichier is None:
        st.warning("Charge d'abord une vidéo.")
        st.stop()
    source = url
    if fichier is not None and mode.startswith("🎞️"):
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(fichier.name)[1])
        tmp.write(fichier.read()); tmp.close()
        source = tmp.name

    modele = charger_yolo()
    suivi = Suivi(conf, seuil_fiable, lire_n)
    st.session_state.suivi = suivi
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        cadre.error("Impossible d'ouvrir la source. Vérifie l'adresse DroidCam (ou le fichier vidéo).")
        st.stop()
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    est_video = mode.startswith("🎞️")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if est_video else 0
    barre = col_video.progress(0.0) if total > 0 else None
    ecrivain, n, premier = None, 0, True
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            n += 1
            if est_video and saut > 1 and n % saut:
                continue
            frame = suivi.traiter(modele, frame, premier)
            premier = False
            if sauver and est_video:
                if ecrivain is None:
                    h, w = frame.shape[:2]
                    fps = (cap.get(cv2.CAP_PROP_FPS) or 25) / saut
                    ecrivain = cv2.VideoWriter("sortie_annotee.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                ecrivain.write(frame)
            cadre.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), width="stretch")
            if n % 5 == 0:
                metrique.metric("Plaques distinctes comptées", len(suivi.vus))
                zone_table.dataframe(tableau(suivi.lignes()), width="stretch", hide_index=True)
            if barre is not None:
                barre.progress(min(1.0, n / total))
    finally:
        cap.release()
        if ecrivain is not None:
            ecrivain.release()
    metrique.metric("Plaques distinctes comptées", len(suivi.vus))
    zone_table.dataframe(tableau(suivi.lignes()), width="stretch", hide_index=True)
    info.success("Analyse terminée." if est_video else "Flux arrêté.")

# ------------------------------------------------------------------ résultats : images, CSV, vidéo
if "suivi" in st.session_state:
    rows = st.session_state.suivi.lignes()
    if rows:
        st.divider()
        a, b = st.columns([1, 3])
        a.download_button("⬇ Télécharger le journal (CSV)", csv_octets(rows),
                          file_name="journal_plaques.csv", mime="text/csv", width="stretch")
        if os.path.exists("sortie_annotee.mp4"):
            with open("sortie_annotee.mp4", "rb") as f:
                a.download_button("⬇ Vidéo annotée (mp4)", f.read(), file_name="sortie_annotee.mp4",
                                  mime="video/mp4", width="stretch")
        with st.expander("Images des plaques lues", expanded=True):
            imgs = [r["image"] for r in rows if os.path.exists(r["image"])]
            legendes = [f"#{r['id']}  {r['numero']} | {r['lettre']} | {r['region']}"
                        for r in rows if os.path.exists(r["image"])]
            if imgs:
                st.image(imgs, caption=legendes, width=170)
