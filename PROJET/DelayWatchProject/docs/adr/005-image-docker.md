# ADR 005 · Image Docker

**Statut :** accepté · **Date :** 20/12/2026

## Contexte

L'API, l'interface et la base doivent démarrer de la même façon sur toutes les machines, sans
installer Python. L'image publiée est téléchargeable : elle ne doit contenir ni donnée, ni
secret.

## Décision 1 · Une seule image pour l'API et l'interface

Les deux partagent le paquet `delaywatch` et ses dépendances. `compose.yaml` change seulement
la commande de démarrage (`uvicorn` ou `streamlit`).

## Décision 2 · Le modèle arrive par un volume en lecture seule

| Option | Ce qu'elle ferait perdre |
|---|---|
| **Volume `./models:/app/models:ro`** (retenu) | Il faut livrer le dossier `models/` à côté de l'image |
| Modèle dans l'image | La séparation code et modèle : reconstruire et republier l'image à chaque entraînement |
| Téléchargement depuis MLflow au démarrage | La simplicité : un serveur de plus à héberger et à sécuriser |

Sans modèle, l'API démarre quand même : `/health` répond `degraded` et `/v1/predict` 503.

## Décision 3 · Contenu de l'image

- **Dedans** : dépendances d'exécution, `delaywatch/`, `ui/`, `params.yaml` (lu par l'API au
  démarrage) et `README.md` (exigé par `pyproject.toml` à l'installation).
- **Dehors**, par `.dockerignore` : `.env`, `data/`, `models/`, `logs/`, `mlruns/`, `tests/`,
  `docs/`, `notebooks/`. Le Dockerfile ne copie que des chemins nommés, jamais `COPY . .`.
- Les dépendances sont installées **avant** la copie du code : modifier le code ne les
  réinstalle pas.
- Le conteneur tourne avec l'utilisateur `delaywatch` (uid 10001), pas root.

## Décision 4 · Python 3.12 et `xgboost-cpu`

- La conception prévoyait Python 3.11, mais **scikit-learn ≥ 1.10 exige Python 3.12**.
  L'image, la CI et `requires-python` passent donc à 3.12.
- `xgboost-cpu` fournit le même module `xgboost`, sans les bibliothèques GPU, inutiles ici et
  lourdes de plusieurs centaines de Mo.

L'image construite pèse 1,23 Go, surtout à cause des bibliothèques de calcul.

## Conséquences

- **Versions** : les dépendances ont des bornes minimales, pas des versions figées. Un modèle
  entraîné avec une version de scikit-learn peut mal se charger avec une autre. Après une
  montée de version, ré-entraîner le modèle et vérifier `/health`.
- Un fichier `.joblib` peut exécuter du code à l'ouverture : ne monter que des modèles produits
  par l'équipe.
- Sous Linux, `./logs` doit être inscriptible par l'utilisateur du conteneur
  (`DELAYWATCH_UID` et `DELAYWATCH_GID` dans `.env`). Docker Desktop n'a pas ce problème.
