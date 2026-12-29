\# Reconnaissance d'expressions faciales



Application qui estime si un visage sur une photo est souriant ou neutre.

Projet de M1 en intelligence artificielle.



\## Fonctionnement



Photo → détection du visage → image 48×48 → HOG → SVM → sourire ou neutre



\## Outils utilisés



Python, FastAPI, OpenCV, scikit-learn, MLflow, DVC, Docker, GitHub Actions



\## Lancer le projet



&#x20;   pip install -r requirements.txt

&#x20;   uvicorn api:app --reload



Le modèle doit se trouver dans models/model.pkl.

Ouvrir ensuite http://127.0.0.1:8000



\## Limite



Le résultat est une estimation statistique, pas une certitude.

