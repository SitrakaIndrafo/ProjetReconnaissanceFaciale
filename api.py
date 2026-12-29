import base64

import cv2
import joblib
import numpy as np
from fastapi import FastAPI, UploadFile
from fastapi.responses import FileResponse

app = FastAPI()
modele = joblib.load("models/model.pkl")
hog = cv2.HOGDescriptor((48, 48), (16, 16), (8, 8), (8, 8), 9)


def trouver_visage(photo):
    haut, large = photo.shape[:2]
    detecteur = cv2.FaceDetectorYN.create("yunet.onnx", "", (large, haut), 0.6)
    _, visages = detecteur.detect(photo)
    if visages is None:
        return None
    # On garde le visage le plus sûr, puis on le met dans un carré
    x, y, l, h = max(visages, key=lambda v: v[-1])[:4]
    cote = int(min(max(l, h), large, haut))
    x = int(min(max(x + l / 2 - cote / 2, 0), large - cote))
    y = int(min(max(y + h / 2 - cote / 2, 0), haut - cote))
    return x, y, cote, cote


@app.get("/")
def accueil():
    return FileResponse("page.html")


@app.post("/predire")
def predire(fichier: UploadFile):
    octets = np.frombuffer(fichier.file.read(), np.uint8)
    photo = cv2.imdecode(octets, cv2.IMREAD_COLOR)
    if photo is None:
        return {"erreur": "Ce fichier n'est pas une image"}

    # Réduire les grandes photos pour économiser la mémoire du serveur
    echelle = 1200 / max(photo.shape[:2])
    if echelle < 1:
        photo = cv2.resize(photo, None, fx=echelle, fy=echelle)

    boite = trouver_visage(photo)
    if boite is None:
        return {"erreur": "Aucun visage trouvé"}

    x, y, l, h = boite
    img = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)
    visage = cv2.resize(img[y:y+h, x:x+l], (48, 48))
    contours = hog.compute(visage).flatten()
    _, png = cv2.imencode(".png", visage)

    return {
        "reponse": str(modele.predict([contours])[0]),
        "visage": base64.b64encode(png.tobytes()).decode(),
        "cadre": [x / img.shape[1], y / img.shape[0],
                  l / img.shape[1], h / img.shape[0]],
        "marge": float(abs(modele.decision_function([contours])[0])),
    }