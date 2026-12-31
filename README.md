# Détection et lecture de plaques marocaines

Projet de vision par ordinateur (sujet n°5) : détection de la plaque (YOLOv8n fine-tuné), segmentation OpenCV,
lecture des chiffres et de la lettre arabe par deux CNN écrits et entraînés from scratch.

## Contenu
- `app.py` : interface Streamlit (caméra du téléphone avec DroidCam, ou vidéo téléversée)
- `temps_reel.py` : version en ligne de commande (fenêtre OpenCV)
- `lecteur.py` : segmentation + CNN (chiffres et lettre arabe)
- `best.pt` : détecteur YOLO ; `cnn_scratch.pth` : CNN des chiffres ; `cnn_lettres.pth` : CNN de la lettre arabe
- `Partie_2_CNN.ipynb`, `modele.py`, `entrainer.py`, `evaluer.py`, `synthese.py`, `plaques_reelles.py` : entraînement et évaluation des CNN

## Installation
    pip install -r requirements.txt

## Lancer l'interface
Depuis le dossier du projet :

    streamlit run app.py

- **Caméra du téléphone** : ouvrir DroidCam sur le téléphone (même Wi-Fi que le PC), recopier l'adresse affichée
  (`http://IP:4747/video`) dans l'interface, puis cliquer sur *Démarrer*.
- **Vidéo** : charger un fichier mp4, avi, mov ou mkv, puis cliquer sur *Démarrer*.

Les résultats (numéro, lettre arabe, région) s'affichent en direct ; le journal se télécharge en CSV.

## Limites
Seule la lettre أ est validée sur de vraies plaques ; les autres lettres sont entraînées avec des données synthétiques.