# ADR 006 : déployer MaintAI par une image publiée sur un tag et un modèle venu de la CI

Date : 03/12/2026 · Auteurs : Chouaib Iktache

## Contexte
Le chef de projet veut que la version en service soit une version testée, et qu'on puisse revenir à la précédente en une minute. Le PC de déploiement n'a ni Python ni le code : seulement Docker.

## Options étudiées
1. **Construire l'image sur le PC de déploiement** (`git clone` puis `docker compose up --build`) : simple, mais il faut Git et le code en production, l'image construite n'est pas celle qui a été testée, et deux PC peuvent obtenir deux images différentes.
2. **Copier l'image à la main** (`docker save` / `docker load`, clé USB) : pas de registre, mais aucune traçabilité et un retour arrière qui dépend des fichiers qu'on a gardés.
3. **Image publiée par la CI sur ghcr.io pour un tag `v*`, modèle livré par l'artefact du même run** : l'image en production est exactement celle que la CI a testée, nommée par sa version ; le PC de déploiement n'a besoin que de `compose.yaml`, d'un `.env` et de `models/`.

## Décision
Option 3. La CI (`.github/workflows/ci.yml`) teste, construit l'image et, pour un tag `v*` seulement, la publie sur `ghcr.io/shovelbovel/maintai:<tag>`. Le modèle n'est pas dans l'image : il arrive par l'artefact `maintai-modele` du run du tag (`models/`, `data/`), dézippé à côté de `compose.yaml` et monté en lecture seule. La version en service est une ligne du `.env` : `MAINTAI_IMAGE=ghcr.io/shovelbovel/maintai:v0.5.0`.

**Retour arrière** : remettre le tag précédent dans `MAINTAI_IMAGE`, puis `docker compose up -d`. L'ancienne image est déjà en cache, le changement prend quelques secondes.

## Conséquences
- Facilite : une version = un tag Git = une image ; on sait toujours ce qui tourne (`/docs` affiche la version) ; mise à jour et retour arrière en une ligne.
- Coûte : il faut un registre (ici ghcr.io, paquet rendu public, sinon un `docker login` sur le PC de déploiement) ; l'artefact se télécharge à la main et expire (90 jours par défaut) ; le modèle et l'image peuvent se désynchroniser si l'on prend l'artefact d'un autre run.
- À surveiller : le retour arrière de l'image ne ramène pas l'ancien modèle — il faut garder l'artefact de chaque version déployée ; le journal `logs/` grossit sur le PC de déploiement ; la dérive n'est vérifiée que si quelqu'un lance `python -m maintai.drift`.
