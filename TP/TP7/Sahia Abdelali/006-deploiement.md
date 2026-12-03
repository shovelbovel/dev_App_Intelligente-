# ADR 006 : déployer MaintAI depuis une image publiée par la CI

Date : 03/12/2026 · Auteurs : Sahia Abdelali (G1)

## Contexte
MaintAI doit tourner sur le PC d'un membre du groupe qui n'a que Docker : ni Python, ni le code source, ni Git.
Il faut pouvoir passer à une nouvelle version, et revenir à l'ancienne en quelques secondes si elle pose problème.

## Options étudiées
1. Construire l'image sur le PC de déploiement (`git clone` puis `docker compose up --build`) : rien à publier, mais il faut le code et Git sur ce PC, et l'image construite là-bas n'est pas celle que la CI a testée.
2. Copier l'image à la main (`docker save` puis `docker load`, par clé USB ou par fichier) : pas besoin de registre, mais c'est manuel, rien n'indique quelle version tourne, et le retour arrière suppose d'avoir gardé l'ancien fichier.
3. Faire publier l'image par la CI sur ghcr.io à chaque tag `v*`, et la télécharger sur le PC de déploiement par son tag : il faut un registre et des droits d'écriture pour la CI, mais l'image déployée est exactement celle qui a passé les tests.

## Décision
Option 3. L'image (le code et les bibliothèques) vient de `ghcr.io/tid-oni/maintai:<tag>`, publiée par le job `image` seulement quand le job `test` est vert.
Le modèle et les données ne sont pas dans l'image : ils viennent de l'artefact `maintai-modele` du run du même tag, montés en lecture seule (`./models`, `./data`).
La version déployée se choisit dans `.env` avec `MAINTAI_IMAGE`. Pour revenir en arrière, on remet l'ancien tag dans `MAINTAI_IMAGE`, puis on relance `docker compose up -d`.

## Conséquences
- Plus simple : le PC de déploiement n'a besoin que de Docker et d'un dossier (`compose.yaml`, `.env`, `models/`, `data/`). Chaque version a un nom, et le retour arrière est rapide parce que l'ancienne image est encore en cache.
- Plus difficile : la CI doit avoir le droit d'écrire dans le paquet ghcr.io. Chez nous, le premier push a été refusé (`denied`) parce que le paquet `maintai` existait déjà, rattaché à un autre dépôt : il a fallu donner le rôle « Write » à `SEANCE-9-TP` dans « Manage Actions access ».
- À surveiller : rien n'oblige à prendre le modèle du même run que l'image, c'est à nous de garder les deux versions ensemble. L'artefact de la CI expire au bout d'un certain temps : il faut le télécharger avant. Sur le PC de déploiement, le dossier `logs/` garde le journal des prédictions, que `docker compose exec api python -m maintai.drift` compare aux données d'entraînement.
