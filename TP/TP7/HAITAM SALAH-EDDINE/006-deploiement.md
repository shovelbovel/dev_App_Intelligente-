# ADR 006 : déployer MaintAI depuis une image publiée par la CI, la version choisie dans un `.env`

Date : 03/12/2026 · Auteurs : Haitam Salah-eddine

## Contexte
MaintAI doit tourner sur une autre machine que celle du développeur, qui n'a ni Python ni le code
source, et le chef de projet veut que la version en service soit une version **testée**, qu'on peut
remplacer par la précédente en une minute. Il faut donc décider comment l'image et le modèle
arrivent sur le PC de déploiement, et comment on revient en arrière.

## Options étudiées
1. **Copier le code et lancer `docker compose up --build` sur la machine** (comme au TP6) :
   simple, aucun registre ; mais il faut le code, Python pour entraîner et un build local, l'image
   n'est pas celle qui a passé les tests, et chaque machine peut construire une image différente.
2. **Image publiée par la CI sur ghcr.io pour un tag `v*`, tirée par `deploy/compose.yaml`,
   la version écrite dans `MAINTAI_IMAGE` du `.env`** ; le modèle vient de l'artefact
   `maintai-modele` du même run : l'image déployée est celle qui a passé `ruff` et les 50 tests,
   la machine n'a besoin que de Docker, le retour arrière est une ligne du `.env` ; mais il faut
   un registre (package public ou identifiants), et le modèle est copié à la main.
3. **Mettre le modèle dans l'image** : un seul objet à déployer ; mais l'image grossit, change à
   chaque réentraînement, et on ne peut plus changer de modèle sans reconstruire l'image.
4. **Plateforme gérée (Azure ML, Kubeflow)** : déploiement, versions et surveillance intégrés ;
   mais un cluster ou un abonnement payant, beaucoup de configuration, disproportionné pour un
   seul modèle et une seule machine.

## Décision
Option 2. Un tag `v*` sur `main` lance la CI ; si les tests sont verts, le job `image` publie
`ghcr.io/salah-haitam/maintai:<tag>` (authentification par le `GITHUB_TOKEN` du run, aucun mot de
passe écrit). Sur le PC de déploiement, un dossier contient `compose.yaml` (sans `build`), un
`.env` écrit à la main (`MAINTAI_IMAGE`, `MAINTAI_API_KEY`, `MAINTAI_CORS_ORIGINS`), et `models/`
+ `data/` de l'artefact `maintai-modele` du **même run** que l'image, montés en lecture seule.
`docker compose up -d` télécharge l'image et lance l'API (8000) et l'interface (8501), avec
`restart: unless-stopped`. **Retour arrière** : remettre le tag précédent dans `MAINTAI_IMAGE`,
puis `docker compose up -d`. Raison principale : la version en service est exactement l'image
testée par la CI, et la machine de production n'a besoin que de Docker.

## Conséquences
- Facilite : déploiement sans Python ni code ; mise à jour et retour arrière en changeant une
  ligne (mesuré : passage en v0.5.1 en 56 s, image téléchargée ; retour en v0.5.0 en 3,5 s, image
  en cache) ; chaque version est traçable (tag Git = tag d'image = run de CI).
- Rend plus difficile : le modèle voyage à part (artefact à télécharger et dézipper à côté de
  `compose.yaml`, sinon `model_loaded: false`) ; le package ghcr.io doit être public ou la machine
  doit se connecter ; le dépôt doit avoir l'accès en écriture au package (« Manage Actions
  access »), sinon `denied` à la publication ; les artefacts de CI expirent (90 jours par défaut).
- À surveiller : que le modèle déployé corresponde bien à l'image (même run) ; `/health` et
  `docker compose ps` pour le service, `docker compose logs api` et `/stats` pour les requêtes,
  `python -m maintai.drift` dans le conteneur pour la dérive des entrées ; le journal `logs/`
  grandit sans limite et garde les anciens relevés, ce qui dilue la mesure de dérive.
