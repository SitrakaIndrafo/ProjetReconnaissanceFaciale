import base64

import cv2
import joblib
import numpy as np
from fastapi import FastAPI, UploadFile
from fastapi.responses import FileResponse

app = FastAPI()
modele = joblib.load("models/model.pkl")
hog = cv2.HOGDescriptor((48, 48), (16, 16), (8, 8), (8, 8), 9)
detecteur = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_alt2.xml"
)


def trouver_visages(img):
    for exigence in (8, 5, 3):
        visages = detecteur.detectMultiScale(img, 1.05, exigence, minSize=(40, 40))
        if len(visages) > 0:
            return visages
    return []


@app.get("/")
def accueil():
    return FileResponse("page.html")


@app.post("/predire")
def predire(fichier: UploadFile):
    octets = np.frombuffer(fichier.file.read(), np.uint8)
    img = cv2.imdecode(octets, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return {"erreur": "Ce fichier n'est pas une image"}

    # Réduire les grandes photos pour économiser la mémoire du serveur
    echelle = 1200 / max(img.shape)
    if echelle < 1:
        img = cv2.resize(img, None, fx=echelle, fy=echelle)

    visages = trouver_visages(img)
    if len(visages) == 0:
        return {"erreur": "Aucun visage trouvé"}

    x, y, l, h = max(visages, key=lambda v: v[2] * v[3])
    visage = cv2.resize(img[y:y+h, x:x+l], (48, 48))
    contours = hog.compute(visage).flatten()
    _, png = cv2.imencode(".png", visage)

    return {
        "reponse": str(modele.predict([contours])[0]),
        "visage": base64.b64encode(png.tobytes()).decode(),
        # Position du visage, en proportion de la photo
        "cadre": [float(x / img.shape[1]), float(y / img.shape[0]),
                  float(l / img.shape[1]), float(h / img.shape[0])],
        # Distance à la frontière du SVM : ce n'est pas un pourcentage
        "marge": float(abs(modele.decision_function([contours])[0])),
    }