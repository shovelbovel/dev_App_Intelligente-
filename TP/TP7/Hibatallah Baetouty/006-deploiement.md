# ADR 006 : déployer MaintAI par une image publiée sur ghcr.io et un .env

Date : 03/12/2026 · Auteurs : Hibatallah Baetouty (groupe G1) temps:12:15

## Contexte
MaintAI doit tourner sur un PC de déploiement qui n'a ni Python ni le code source, et la version en service doit être une version testée, qu'on peut remplacer par la précédente en une minute. Jusqu'au TP6, l'image n'existait que sur le PC qui l'avait construite.

## Options étudiées
1. **Copier le code et construire sur place** (`git clone` puis `docker compose up --build`) : simple, mais il faut Git sur le serveur, la construction prend plusieurs minutes, et rien ne garantit que le code construit a passé les tests.
2. **Image publiée par la CI sur ghcr.io, choisie dans un `.env`** : l'image est construite une seule fois, par GitHub Actions, uniquement après des tests verts ; le serveur la télécharge. Il faut rendre le paquet public (ou se connecter au registre) et transporter le modèle à part.
3. **Plateforme gérée (Azure ML, Kubeflow/KServe)** : montée en charge et surveillance intégrées, mais un abonnement payant ou un cluster Kubernetes, démesurés pour un seul modèle léger.

## Décision
Option 2.
- **L'image** : un tag `v*` (par exemple `v0.5.0`) déclenche le workflow `ci.yml` ; le job `image` (après `needs: test`) construit l'image et la publie sous `ghcr.io/heba-bl/maintai:<tag>`. Le paquet est public, donc le PC de déploiement peut la télécharger sans identifiants.
- **Le modèle** : il vient de l'artefact `maintai-modele` du même run (`models/` et `data/sensors.csv`), dézippé à côté de `compose.yaml` et monté **en lecture seule** dans le conteneur. Le modèle servi est donc celui qui a été entraîné et testé par la CI.
- **Sur le PC de déploiement** : seulement Docker, le `compose.yaml` du dossier `deploy/`, un `.env` écrit à la main (`MAINTAI_IMAGE`, `MAINTAI_API_KEY`) qui ne passe jamais par Git, et l'artefact.
- **Retour arrière** : remettre l'ancien tag dans `MAINTAI_IMAGE` (par exemple de `v0.5.1` à `v0.5.0`), puis `docker compose up -d`. Mesuré : environ 7 secondes jusqu'à ce que `/docs` affiche l'ancienne version (image déjà présente sur le PC).

## Conséquences
- Facilite : un déploiement reproductible (même image partout), traçable (un tag = un commit testé), et un retour arrière en une ligne et quelques secondes ; aucune compilation ni dépendance Python sur le serveur.
- Rend plus difficile : le modèle voyage à part de l'image, donc il faut veiller à associer le bon artefact à la bonne version ; l'artefact se télécharge à la main depuis la page du run (et expire après 90 jours par défaut) ; un seul PC, sans haute disponibilité ni montée en charge.
- Coût : le paquet est public, donc tout le monde peut télécharger l'image (elle ne doit contenir aucun secret, la clé reste dans `.env`) ; les tags publiés ne doivent jamais être réécrits, sinon le retour arrière ne ramène plus la même version.
- À surveiller : `GET /health`, `docker compose logs api`, `GET /stats` et `python -m maintai.drift` dans le conteneur ; une dérive (code de sortie 1) indique qu'il faut vérifier les capteurs puis réentraîner et publier une nouvelle version.
