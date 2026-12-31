import cv2, time, csv, os
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from datetime import datetime
from collections import Counter
from ultralytics import YOLO
from lecteur import lire_plaque, LETTRES          # CNN chiffres + CNN lettres + segmentation

# ---------------- Réglages (une ligne par réglage) ----------------
SOURCE = "http://10.9.8.172:4747/video"  # IP et port affichés par DroidCam
CONF = 0.40                              # seuil d'affichage des détections
SEUIL_FIABLE = 0.60                      # en dessous : on ne lit pas et on n'enregistre pas la plaque
LIRE_TOUTES_LES = 4                      # lire une plaque toutes les 4 images
JOURNAL_SEULEMENT_LUES = True            # le journal ne garde que les plaques dont le texte a été lu
JOURNAL = "journal_lettres.csv"          # nouveau fichier (colonnes différentes de l'ancien journal.csv)
# ------------------------------------------------------------------

model = YOLO("best.pt")                  # détecteur de plaques (YOLO)
os.makedirs("plaques_detectees", exist_ok=True)

vus = set()          # numéros de plaques fiables déjà comptés
infos = {}           # id -> (date, heure, confiance, image) à la première apparition
votes = {}           # id -> Counter des (numero, region) lus (le plus fréquent gagne)
votes_l = {}         # id -> Counter des lettres lues (le plus fréquent gagne)
compteur = {}        # id -> nombre d'images vues


# Police Windows qui contient les lettres arabes (OpenCV ne sait pas les écrire)
POLICE = next((f for f in ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/tahoma.ttf",
                           "C:/Windows/Fonts/segoeui.ttf") if os.path.exists(f)), None)
if POLICE is None:
    print("Police arabe introuvable : la lettre sera affichée en translittération (A, B, ...)")


def ecrire_arabe(frame, textes, taille=30):
    """Dessine [(morceaux, (x, y))] de gauche à droite, morceau par morceau.
    Chaque morceau est dessiné seul : l'ordre  numéro | lettre | région  ne peut pas s'inverser."""
    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(img)
    police = ImageFont.truetype(POLICE, taille)
    for morceaux, (x, y) in textes:
        for m in morceaux:
            d.text((x, y), m, font=police, fill=(255, 255, 0))      # jaune (RGB)
            x += d.textlength(m, font=police)
    frame[:] = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def resultat(tid):
    """(numero, lettre, region) final d'une plaque, ou None si rien n'a été lu."""
    if tid not in votes:
        return None
    num, reg = votes[tid].most_common(1)[0][0]
    lettre = votes_l[tid].most_common(1)[0][0] if tid in votes_l else "?"
    return num, lettre, reg


cap = cv2.VideoCapture(SOURCE)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
t0 = time.time()

try:
    while True:
        ok, frame = cap.read()
        if not ok:
            print("Impossible de lire le flux")
            break

        res = model.track(frame, persist=True, conf=CONF, imgsz=640,
                          tracker="bytetrack.yaml", verbose=False)[0]
        boxes = res.boxes
        a_dessiner = []          # textes avec lettre arabe, dessinés une seule fois par image
        if boxes.id is not None:
            for (x1, y1, x2, y2), tid, c in zip(boxes.xyxy.int().tolist(),
                                                boxes.id.int().tolist(),
                                                boxes.conf.tolist()):
                x1, y1 = max(0, x1), max(0, y1)

                # 1) Première apparition d'une détection fiable : on sauvegarde la plaque
                if tid not in vus and c >= SEUIL_FIABLE:
                    vus.add(tid)
                    now = datetime.now()
                    nom = f"plaques_detectees/plaque_{tid}_{now:%H%M%S}.jpg"
                    cv2.imwrite(nom, frame[y1:y2, x1:x2])
                    infos[tid] = (now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S"),
                                  round(c, 3), nom)

                # 2) Lecture par les CNN, une image sur N, puis vote sur le texte le plus fréquent
                compteur[tid] = compteur.get(tid, 0) + 1
                if compteur[tid] % LIRE_TOUTES_LES == 1:
                    plaque = frame[y1:y2, x1:x2]
                    if plaque.size > 0 and c >= SEUIL_FIABLE:
                        r = lire_plaque(plaque)
                        if r:
                            num, lettre, reg = r
                            if len(set((num + reg).replace("?", ""))) > 1:
                                votes.setdefault(tid, Counter())[(num, reg)] += 1
                                if lettre != "?":
                                    votes_l.setdefault(tid, Counter())[lettre] += 1
                fin = resultat(tid)
                if fin is None:
                    lu = "..."
                elif POLICE:
                    lu = f"{fin[0]} | {LETTRES.get(fin[1], '?')} | {fin[2]}"   # lettre en arabe
                else:
                    lu = f"{fin[0]} | {fin[1]} | {fin[2]}"                      # secours : translittération

                # 3) Affichage : rectangle, numéro de suivi, texte lu
                couleur = (0, 255, 0) if c >= SEUIL_FIABLE else (0, 165, 255)   # orange = détection peu sûre
                cv2.rectangle(frame, (x1, y1), (x2, y2), couleur, 2)
                cv2.putText(frame, f"plaque #{tid} ({c:.2f})", (x1, max(20, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, couleur, 2)
                if POLICE:
                    if fin is None:
                        morceaux = ["..."]
                    else:
                        morceaux = [fin[0], " | ", LETTRES.get(fin[1], "?"), " | ", fin[2]]
                    a_dessiner.append((morceaux, (x1, y2 + 4)))
                else:
                    cv2.putText(frame, lu, (x1, y2 + 28),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        if a_dessiner:
            ecrire_arabe(frame, a_dessiner)

        fps = 1 / max(time.time() - t0, 1e-6)
        t0 = time.time()
        cv2.putText(frame, f"Plaques distinctes : {len(vus)} | {fps:.0f} FPS", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.imshow("Detection de plaques", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()

    # Journal CSV écrit à la fin, avec le texte final de chaque plaque
    nouveau = not os.path.exists(JOURNAL)
    with open(JOURNAL, "a", newline="", encoding="utf-8-sig") as f:
        journal = csv.writer(f, delimiter=";")
        if nouveau:
            journal.writerow(["date", "heure", "id_plaque", "confiance",
                              "numero", "lettre", "region", "texte_lu", "image"])
        for tid in sorted(infos):
            d, h, conf, img = infos[tid]
            fin = resultat(tid)
            if fin is None:
                if JOURNAL_SEULEMENT_LUES:
                    continue                  # on n'écrit pas les plaques non lues
                fin = ("", "", "")
            num, lettre, reg = fin
            arabe = LETTRES.get(lettre, "")   # vraie lettre arabe dans le CSV
            # \u200e = marque invisible gauche-droite : Excel garde l'ordre numéro | lettre | région
            texte_arabe = "\u200e" + f"{num} | \u200e{arabe or '?'}\u200e | {reg}"
            journal.writerow([d, h, tid, conf, num, arabe, reg, texte_arabe, img])
    print("Plaques fiables comptées :", len(vus))
