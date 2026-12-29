import random
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

modele = joblib.load("models/model.pkl")
hog = cv2.HOGDescriptor((48, 48), (16, 16), (8, 8), (8, 8), 9)


def mesurer(visage):
    return {
        "luminosite": float(visage.mean()),
        "contraste": float(visage.std()),
        "nettete": float(cv2.Laplacian(visage, cv2.CV_64F).var()),
        "prediction": str(modele.predict([hog.compute(visage).flatten()])[0]),
    }


def visage_de(chemin):
    photo = cv2.imdecode(np.fromfile(str(chemin), np.uint8), cv2.IMREAD_COLOR)
    if photo is None:
        return None
    echelle = 1200 / max(photo.shape[:2])
    if echelle < 1:
        photo = cv2.resize(photo, None, fx=echelle, fy=echelle)
    haut, large = photo.shape[:2]
    detecteur = cv2.FaceDetectorYN.create("yunet.onnx", "", (large, haut), 0.6)
    _, visages = detecteur.detect(photo)
    if visages is None:
        return None
    x, y, l, h = max(visages, key=lambda v: v[-1])[:4]
    cote = int(min(max(l, h), large, haut))
    x = int(min(max(x + l / 2 - cote / 2, 0), large - cote))
    y = int(min(max(y + h / 2 - cote / 2, 0), haut - cote))
    gris = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gris[y:y+cote, x:x+cote], (48, 48))


# Référence : 1000 images d'entraînement
fichiers = sorted(Path("data/raw").glob("*/*.jpg"))
random.seed(42)
reference = pd.DataFrame(
    [mesurer(cv2.imread(str(f), cv2.IMREAD_GRAYSCALE))
     for f in random.sample(fichiers, 1000)]
)

# Actuel : les nouvelles photos
visages = [visage_de(f) for f in sorted(Path("nouvelles_photos").glob("*"))]
actuel = [mesurer(v) for v in visages if v is not None]
if len(actuel) < 5:
    raise SystemExit("Mettez au moins 5 photos avec un visage dans nouvelles_photos")

rapport = Report([DataDriftPreset()])
resultat = rapport.run(current_data=pd.DataFrame(actuel), reference_data=reference)
resultat.save_html("drift.html")
print(len(actuel), "photos analysées. Rapport : drift.html")