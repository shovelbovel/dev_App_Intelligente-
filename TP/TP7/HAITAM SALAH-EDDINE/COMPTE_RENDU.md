# Compte rendu · TP7 : intégration continue, surveillance et déploiement

**Groupe :** HAITAM salah-eddine ·  **Date :** 03/12/2026

## 1. Mise en place (dans `TP/TP7`)

Où se trouve votre fichier `ci.yml` dans le dépôt (chemin complet depuis la racine) ?

`.github/workflows/ci.yml`, à la racine du dépôt https://github.com/Salah-Haitam/session9.
Dans ce dépôt, le projet est lui-même à la racine (pas de sous-dossier `TP/TP7`) : nous avons donc
retiré `working-directory: TP/TP7` du workflow et écrit les chemins `requirements.txt`, `models/`
et `data/sensors.csv` sans préfixe.

Dernière ligne de `python -m pytest` après la mise en place :

```
ERROR tests/test_api.py::test_health - ImportError: DLL load failed while importing _immutabledict_cy: An Application Control policy has blocked this file.
=============================================================== 10 failed, 39 passed, 1 warning, 1 error in 7.90s ================================================================
```

Sur notre PC, Windows (Smart App Control / politique de contrôle des applications) bloque
certains fichiers compilés installés dans le `.venv` : ici `_immutabledict_cy`, une extension
de SQLAlchemy chargée par MLflow. Ce n'est pas une erreur du code : les tests qui en dépendent
échouent en plus des tests du sprint 2 (d'où 10 failed + 1 error au lieu des 8 failed attendus).
Sur la machine Linux de GitHub Actions, sans ce blocage, la même suite donne `5 failed, 45 passed`
après le sprint 1 (voir le run ci-dessous) : c'est l'intérêt de la CI, qui teste sur une machine neuve.

## 2. Sprint 1 : le fichier ci.yml

Le fichier `ci.yml` (les deux jobs) :

```yaml
# Intégration continue de MaintAI (TP7).
# GitHub ne lit ce fichier qu'à la racine du dépôt : .github/workflows/ci.yml
# À chaque push sur main et à chaque pull request : lint, entraînement, tests, image Docker.
# À chaque tag v* (v0.5.0, v0.5.1...) : l'image est en plus publiée sur ghcr.io.

name: ci

on:
  push:
    branches: [main]
    tags: ["v*"]
  pull_request:

# Le projet est à la racine du dépôt session9 : pas de working-directory à indiquer.

jobs:
  test:
    runs-on: ubuntu-latest             # une machine Linux neuve, prêtée par GitHub
    steps:
      - uses: actions/checkout@v5      # 1. récupérer le code du commit
      - uses: actions/setup-python@v6  # 2. installer Python, comme sur nos PC
        with:
          python-version: "3.11"
          cache: pip
          cache-dependency-path: requirements.txt
      - run: pip install -r requirements.txt   # 3. les bibliothèques, versions figées
      - run: pip install -e .                  #    puis le package maintai (mode éditable)
      - run: ruff check maintai tests ui       # 4. le style
      - run: python -m maintai.dataset         # 5. les données
      - run: python -m maintai.train           #    puis le modèle
      - run: python -m pytest                  # 6. les tests
      - uses: actions/upload-artifact@v6       # 7. le modèle produit, téléchargeable depuis la page du run
        with:
          name: maintai-modele
          path: |
            models/
            data/sensors.csv

  image:
    needs: test                        # ne démarre que si le job test est vert
    runs-on: ubuntu-latest
    permissions:
      contents: read                   # lire le code du dépôt
      packages: write                  # publier l'image sur ghcr.io
    steps:
      - uses: actions/checkout@v5
      - run: docker build -t maintai:ci .
      - name: Publier l'image (tags v* seulement)
        if: startsWith(github.ref, 'refs/tags/v')   # github.ref vaut refs/tags/v0.5.0 pour un tag
        run: |
          IMAGE=ghcr.io/${GITHUB_REPOSITORY_OWNER,,}/maintai:${GITHUB_REF_NAME}
          echo "${{ secrets.GITHUB_TOKEN }}" | docker login ghcr.io -u "${{ github.actor }}" --password-stdin
          docker tag maintai:ci "$IMAGE"
          docker push "$IMAGE"
          echo "Image publiée : $IMAGE"
```

Le premier run de la pull request (pull request n°1, `tp7` → `main`) :


| Question                                    | Réponse                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| ------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| lien du run (onglet Actions)                | https://github.com/Salah-Haitam/session9/actions/runs/47081596889                                                                                                                                                                                                                                                                                                                                                                                                             |
| durée                                      | 1 min 21 s (job`test` : 1 min 18 s)                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| étape en échec                            | `python -m pytest` (étape 9 du job `test`), code de sortie 1                                                                                                                                                                                                                                                                                                                                                                                                                 |
| étapes et job « skipped »                | l'étape`actions/upload-artifact@v6` (pas d'artefact `maintai-modele`) et tout le job `image` (`needs: test`)                                                                                                                                                                                                                                                                                                                                                                 |
| tests en échec (journal de l'étape rouge) | `5 failed, 45 passed`, tous dans `tests/test_monitoring.py` (sprint 2) : `test_each_request_is_logged_with_its_status_and_duration` (StopIteration : aucune ligne de journal), `test_stats_count_requests_and_server_errors` (`assert 0 == (0 + 3)`), `test_each_prediction_is_written_to_the_log` (FileNotFoundError : `logs/predictions.jsonl` absent), `test_hotter_machines_drift_on_temperature_only` (`assert False`), `test_drift_command_exit_code` (`assert 0 == 1`) |

Les étapes précédentes sont vertes : installation (41 s), `pip install -e .`, `ruff check`,
génération des données et entraînement (7 s).

Remarque : le push du starter sur `main` (avant le sprint 1) avait déjà lancé un run
(https://github.com/Salah-Haitam/session9/actions/runs/47081455050). Le job `test` était vert
car il ne contenait aucune commande, et le job `image`, sans `needs` ni condition `if`, a tenté
de publier l'image avec le tag `main` : refus de ghcr.io (« installation not allowed to Create
organization package ») car le job n'avait pas la permission `packages: write`. C'est exactement
ce que les trois TODO du job `image` empêchent.

**Piège.** Avec `ci.yml` resté dans `TP/TP7/.github/workflows/`, que montre l'onglet Actions ? Pourquoi ?

L'onglet Actions reste vide : aucun run ne démarre après le push. GitHub ne cherche les workflows
que dans `.github/workflows/` à la racine du dépôt ; un `.github` placé dans un sous-dossier est un
dossier ordinaire, jamais lu. En local, `tests/test_ci.py` le signale (10 failed au lieu de 8, avec
le message « déplacez le dossier .github à la racine du dépôt »).

Pourquoi ne faut-il pas fusionner une pull request rouge ?

Parce que `main` doit toujours passer les tests : c'est la branche dont on publie les versions
(les tags `v*`) et sur laquelle tout le groupe repart. Fusionner un run rouge y fait entrer du
code qui ne marche pas (ici, la surveillance non écrite), casse la CI pour tout le monde et
risque de publier puis déployer une image non vérifiée. On corrige sur la branche, on pousse,
et on ne fusionne que quand le run est vert.

## 3. Sprint 2 : surveiller

Trois lignes de `docker compose logs api` :

```
api-1  | 2026-12-03 10:55:35,337 INFO GET /health 200 2.6 ms
api-1  | 2026-12-03 10:56:00,650 INFO POST /v1/predict 401 1.1 ms
api-1  | 2026-12-03 10:56:00,729 INFO POST /v1/predict 422 1.5 ms
```

Réponse de `GET /stats` après vos essais :

```
{"requests":104,"errors":0,"mean_latency_ms":61.9,"by_status":{"200":102,"401":1,"422":1}}
```

Essais : 100 prédictions (deux `simulate`), un `/health`, deux `/stats`, une prédiction sans clé (401)
et `releve.json` avec `temperature_c: 500` (422). `errors` reste à 0 : 401 et 422 sont des erreurs
du client, seules les réponses 5xx comptent comme une panne de notre côté.


| Relevés envoyés | Commande                                                            | Sortie de `python -m maintai.drift` (variable, écart)                                                                                            | Code de sortie |
| ----------------- | ------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------ | -------------- |
| normaux           | `simulate --key ...` (50 relevés, 10 alertes)                      | 50 relevés : `temperature_c` 0.02, `vibration_mm_s` 0.06, `load_pct` 0.02, `runtime_hours` 0.12 : tous « ok », « Pas de dérive. »           | 0              |
| puis plus chauds  | `simulate --key ... --hotter 15 --seed 2` (50 relevés, 19 alertes) | 100 relevés : `temperature_c` **0.76 DÉRIVE**, `vibration_mm_s` 0.03, `load_pct` 0.04, `runtime_hours` 0.13 : « Dérive sur : temperature_c » | 1              |

L'écart de `temperature_c` n'est que de 0,76 et non 1,5 (15 °C pour σ ≈ 10 °C) : le journal
`logs/predictions.jsonl` contient les 50 relevés normaux **et** les 50 chauds, donc la moyenne reçue
n'est décalée que d'environ 7,5 °C. Le nombre d'alertes double (10 puis 19) : le modèle réagit à la
chaleur, mais seul le niveau 3 (la dérive) dit que les entrées ne ressemblent plus à l'entraînement.

Remarque : sur notre PC, `python -m maintai.train` est bloqué par Windows (MLflow, comme les tests de
`test_tracking.py`). Le modèle servi par Docker est donc celui de la CI : l'artefact `maintai-modele`
du run vert (`models/` et `data/sensors.csv`), téléchargé avec `gh run download`.

Le run de la pull request après le sprint 2 : lien, durée, résultat.

- lien : https://github.com/Salah-Haitam/session9/actions/runs/47090054661
- durée : 2 min 37 s (job `test` : 1 min 39 s, job `image` : 53 s)
- résultat : **vert**. `ruff check` : « All checks passed! » ; `python -m pytest` : `50 passed, 4 warnings in 14.29s` ;
  l'artefact `maintai-modele` est produit ; le job `image` construit l'image, et l'étape « Publier l'image »
  est **skipped**, comme prévu, car ce run n'est pas déclenché par un tag `v*`.

En local sur notre PC, la même suite donne `5 failed, 44 passed, 1 error` : les 6 tests de
`test_monitoring.py` passent, et les échecs restants (`test_tracking.py` et une erreur sur `test_health`)
viennent tous du blocage par Windows de `_immutabledict_cy` (SQLAlchemy, utilisé par MLflow), pas du code.

## 4. Sprint 3 : publier et déployer

Le nom complet de l'image publiée (dernière ligne de l'étape « Publier l'image ») :

```
Image publiée : ghcr.io/salah-haitam/maintai:v0.5.0
```

Run du tag : https://github.com/Salah-Haitam/session9/actions/runs/47096468421
(`ruff` ok, `50 passed`, image construite puis publiée, digest `sha256:abc62a58…`). Le package est
public : l'image se télécharge sans se connecter à ghcr.io.

Problème rencontré : la première tentative de ce run a échoué à l'étape « Publier l'image »
(« Login Succeeded » puis `error from registry: denied`). Un package `maintai` existait déjà sur
notre compte GitHub, créé auparavant depuis un autre dépôt : le `GITHUB_TOKEN` du run de `session9`
pouvait se connecter mais pas écrire dans ce package. Correction : dans les « Package settings »
de `maintai`, « Manage Actions access » → ajout du dépôt `session9` avec le rôle **Write**, puis
« Re-run failed jobs » (tentative 2 : verte, sans refaire de tag).

Sur le PC de déploiement (prénom du membre : Haitam), sortie de `docker compose ps` :

```
NAME                 IMAGE                                 COMMAND                  SERVICE   CREATED          STATUS         PORTS
maintai-prod-api-1   ghcr.io/salah-haitam/maintai:v0.5.0   "uvicorn maintai.api…"   api       10 seconds ago   Up 7 seconds   0.0.0.0:8000->8000/tcp, [::]:8000->8000/tcp
maintai-prod-ui-1    ghcr.io/salah-haitam/maintai:v0.5.0   "python -m streamlit…"   ui        9 seconds ago    Up 7 seconds   0.0.0.0:8501->8501/tcp, [::]:8501->8501/tcp
```

Le dossier de déploiement (`%USERPROFILE%\maintai-prod`) ne contient que `compose.yaml`, `.env`,
et `models/` + `data/` de l'artefact `maintai-modele` du run du tag `v0.5.0` : pas de code, pas de
Python ; l'image est téléchargée depuis ghcr.io par `docker compose up -d`.


| Essai                            | Adresse utilisée                   | Réponse                                                              |
| -------------------------------- | ----------------------------------- | --------------------------------------------------------------------- |
| `GET /health`                    | `http://192.168.17.204:8000/health` | `{"status":"ok","model_loaded":true}`                                 |
| l'interface Streamlit            | `http://192.168.17.204:8501`        | page servie (HTTP 200)                                                |
| `simulate --url ... --hotter 15` | `http://192.168.17.204:8000`        | « 50 relevés envoyés à http://192.168.17.204:8000 : 16 alertes » |

Les essais passent par l'IPv4 de la carte Wi-Fi (`192.168.17.204`), et non par `localhost` ni par
l'adresse de WSL : c'est l'adresse qu'un autre PC du même réseau utilise.

Sortie de `docker compose exec api python -m maintai.drift` sur le PC de déploiement :

```
50 relevés reçus, comparés à 5000 relevés d'entraînement
  temperature_c    écart  1.48   DÉRIVE
  vibration_mm_s   écart  0.06   ok
  load_pct         écart  0.02   ok
  runtime_hours    écart  0.12   ok
Dérive sur : temperature_c. Vérifiez les capteurs, puis réentraînez si besoin.
```

Code de sortie : 1.

Pourquoi l'écart de `temperature_c` est-il plus grand ici qu'au sprint 2, pour des relevés aussi chauds ?

L'écart compare la moyenne de **tous** les relevés du journal `logs/predictions.jsonl` à celle de
l'entraînement. Au sprint 2, le journal contenait 50 relevés normaux puis 50 relevés à +15 °C : la
moyenne n'était décalée que d'environ 7,5 °C, soit 0,76 écart-type. Sur le PC de déploiement, le
journal est neuf et ne contient que les 50 relevés chauds : la moyenne est décalée de 15 °C, soit
1,48 écart-type (σ ≈ 10 °C). La dérive mesurée dépend donc de la fenêtre de relevés observée :
les anciens relevés normaux « diluent » la dérive.

Mise à jour puis retour arrière (durée : de la modification du `.env` à la première réponse de l'API) :


| Étape          | Valeur de `MAINTAI_IMAGE`              | Version affichée dans `/docs` | Durée                                                 |
| --------------- | ------------------------------------- | ----------------------------- | ------------------------------------------------------ |
| version 1       | `ghcr.io/salah-haitam/maintai:v0.5.0` | MaintAI API 0.5.0             | premier déploiement                                   |
| version 2       | `ghcr.io/salah-haitam/maintai:v0.5.1` | MaintAI API 0.5.1             | 56,2 s (téléchargement de la nouvelle image compris) |
| retour arrière | `ghcr.io/salah-haitam/maintai:v0.5.0` | MaintAI API 0.5.0             | 3,5 s (image déjà présente sur le PC)               |

La version 0.5.1 a suivi le circuit complet : `__version__ = "0.5.1"`, pull request n°2 verte,
fusion, tag `v0.5.1`, image publiée par la CI (`ghcr.io/salah-haitam/maintai:v0.5.1`). Le retour
arrière est presque instantané car l'ancienne image est déjà dans le cache Docker : il suffit de
changer une ligne du `.env` et de relancer `docker compose up -d`.

Que faut-il sur le PC de déploiement ? Qu'est-ce qui n'y est **pas** ?

Il faut : Docker Desktop, et un dossier avec `compose.yaml`, un `.env` écrit à la main
(`MAINTAI_IMAGE`, la clé API, les origines CORS) et le modèle avec ses données de référence
(`models/` et `data/sensors.csv`, l'artefact `maintai-modele` produit par le même run que l'image).
Il n'y a **pas** : Python, le code source, le dépôt Git, les dépendances (`requirements.txt`),
les tests, MLflow ni DVC. Tout le code et ses bibliothèques sont dans l'image ; la clé n'est jamais
dans Git ni dans l'image, seulement dans le `.env` local.

## 5. Comparaison : MLflow + Docker + GitHub Actions, Kubeflow, Azure ML

Une page au plus. Complétez le tableau avec la démonstration et vos lectures.


| Critère                           | Notre chaîne (MLflow, DVC, Docker, Actions)                                                                                                 | Kubeflow                                                                                                                                     | Azure ML                                                                                                                                                        |
| ---------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Où ça tourne                     | nos PC (entraînement, MLflow, DVC), les machines Linux prêtées par GitHub (CI), un PC avec Docker (service)                               | sur un cluster Kubernetes (chez nous ou chez un fournisseur cloud)                                                                           | dans le cloud Microsoft Azure (espace de travail, clusters de calcul gérés)                                                                                   |
| Ce qu'il faut installer ou payer   | Python, Docker Desktop, un compte GitHub ; gratuit (minutes Actions et ghcr.io gratuits pour un dépôt public)                              | un cluster Kubernetes à installer et administrer, puis Kubeflow ; logiciel gratuit, mais les machines et le temps d'administration coûtent | rien à installer à part le SDK/CLI ; abonnement Azure, payé à la minute de calcul et au stockage                                                            |
| Suivi des expériences             | MLflow (`mlflow ui`, `mlflow.db`) : paramètres, métriques, modèle, `data_md5` ; DVC pour la version des données                          | Kubeflow Pipelines garde les runs et leurs artefacts ; souvent couplé à MLflow ; Katib pour la recherche d'hyperparamètres                | intégré : jobs, métriques, modèles enregistrés (compatible MLflow), datasets versionnés                                                                   |
| Pipeline d'entraînement planifié | pas de planification : on lance `python -m maintai.train` à la main ; la CI réentraîne à chaque push (pour tester), pas sur un calendrier | pipelines Python (`@dsl.component`, `@dsl.pipeline`), runs récurrents planifiés, chaque étape dans un conteneur                           | pipelines et jobs (`az ml job create -f job.yml`), planifications intégrées, sur un `compute` géré                                                          |
| Mise en service du modèle         | une image Docker publiée par la CI (tag `v*`), `docker compose up -d` sur une machine ; version dans le `.env`, retour arrière en 3,5 s     | KServe : modèle servi sur le cluster, montée en charge automatique, déploiements progressifs                                              | endpoints en ligne gérés : un modèle enregistré devient une API, plusieurs versions, répartition du trafic                                                 |
| Surveillance                       | à la main : `/health`, `docker compose logs`, `/stats`, `python -m maintai.drift` sur le journal                                             | les outils de Kubernetes (Prometheus, Grafana) et de KServe, à configurer                                                                   | Azure Monitor, journaux, et surveillance de modèle intégrée (dérive des données, alertes)                                                                  |
| Quand ça vaut la complexité      | un modèle, une petite équipe, une ou quelques machines : notre cas                                                                         | beaucoup de modèles, réentraînement planifié, gros volumes, GPU, plusieurs équipes, et quelqu'un pour faire tourner le cluster          | l'entreprise est déjà sur Azure, personne pour gérer des serveurs, besoin de montée en charge et de surveillance clés en main, budget pour payer le calcul |

Pour MaintAI aujourd'hui, que recommandez-vous, et à partir de quand changeriez-vous d'avis ?

Nous recommandons de **garder notre chaîne** (MLflow, DVC, Docker, GitHub Actions). MaintAI n'a
qu'un modèle léger (une régression logistique entraînée en quelques secondes), une petite équipe
et une seule machine de service : la chaîne actuelle couvre déjà les tests automatiques, une image
testée et versionnée, le déploiement sans code et le retour arrière en quelques secondes, pour un
coût nul. Kubeflow ou Azure ML ajouteraient un cluster ou un abonnement à payer et à maîtriser.

Nous changerions d'avis quand : il faudra **réentraîner régulièrement** (chaque semaine, sur de
nouveaux relevés) et pas seulement à la main ; il y aura **plusieurs modèles** (par type de
machine, par usine) ou de gros volumes de données ; le service devra **tenir la charge** sur
plusieurs machines ou ne jamais s'arrêter ; ou la surveillance manuelle de la dérive ne suffira plus.
Si l'entreprise utilise déjà Azure, Azure ML serait le choix le plus simple ; si elle a déjà un
cluster Kubernetes et une équipe pour l'administrer, Kubeflow.

## 6. Décision : l'ADR 006

Dans `docs/adr/006-deploiement.md` : comment l'image et le modèle arrivent sur le PC de déploiement, et comment revenir en arrière. Résumez en deux phrases :

Un tag `v*` sur `main` fait publier par la CI, seulement si les tests sont verts, l'image
`ghcr.io/salah-haitam/maintai:<tag>`, que le PC de déploiement télécharge avec `docker compose up -d`
(version choisie dans `MAINTAI_IMAGE` du `.env`), le modèle et les données arrivant à part, depuis
l'artefact `maintai-modele` du même run, montés en lecture seule. Pour revenir en arrière, on remet
le tag précédent dans `.env` et on relance `docker compose up -d` (3,5 s mesurées, l'ancienne image
étant encore en cache).

## 7. Questions de compréhension

1. Intégration continue : que vérifie-t-elle, et que ne vérifie-t-elle pas ?
   Elle vérifie, sur une machine neuve et à chaque push ou pull request, que le projet s'installe
   à partir de `requirements.txt`, que le style est correct (`ruff check`), que les données se
   génèrent et que le modèle s'entraîne, que les 50 tests passent (dont « le modèle bat la
   baseline »), et que l'image Docker se construit. Elle ne vérifie pas ce que les tests ne
   couvrent pas : que le modèle soit bon sur de **vraies** données, que les relevés en production
   ressemblent encore à l'entraînement (dérive), que le déploiement marche (réseau, pare-feu,
   `.env`, modèle bien placé), ni les performances sous charge. Elle ne vérifie pas non plus que
   les tests eux-mêmes sont suffisants : un run vert prouve seulement que les tests écrits passent.
2. Pourquoi l'image n'est-elle publiée que pour un tag `v*`, et pas à chaque push ?
   Parce qu'une image publiée est une **version** destinée à être déployée : elle doit être
   choisie, nommée et stable. Un tag `v0.5.0` désigne un commit précis de `main` ; l'image porte
   le même nom, on sait exactement ce qui tourne et on peut y revenir. Publier à chaque push
   remplirait le registre d'images intermédiaires (branches, essais) sans nom clair, et risquerait
   de déployer du code qui n'est pas prêt. À chaque push, la CI construit quand même l'image pour
   vérifier qu'elle se construit, mais ne la publie pas.
3. Le mot de passe de ghcr.io n'apparaît nulle part dans `ci.yml`. D'où vient-il ?
   De GitHub lui-même : à chaque run, GitHub crée un jeton temporaire, `secrets.GITHUB_TOKEN`,
   valable seulement pendant le run et pour ce dépôt. Ses droits sont ceux déclarés dans
   `permissions:` (`contents: read`, `packages: write`) ; il est passé à `docker login` par
   `--password-stdin` et masqué dans les journaux. Nous l'avons vu : quand le dépôt n'avait pas
   l'accès en écriture au package `maintai`, la connexion réussissait mais le push était refusé.
4. `/health` répond `ok` mais les prédictions sont fausses. Lequel des trois niveaux de surveillance peut le voir ?
   Seulement le **niveau 3**, le modèle : le journal des prédictions (`logs/predictions.jsonl`)
   et `python -m maintai.drift`, qui compare les entrées reçues aux données d'entraînement. Le
   niveau 1 (`/health`) dit seulement que le service répond et que le modèle est chargé ; le
   niveau 2 (journal des requêtes, `/stats`) voit des réponses 200 rapides, car une prédiction
   fausse reste une réponse réussie. La dérive ne prouve pas que les prédictions sont fausses, mais
   elle signale que le modèle reçoit des données différentes de celles qu'il a apprises ; pour
   mesurer vraiment l'erreur, il faudrait comparer les prédictions aux pannes réellement observées.

## 8. Le rendu Git

- Lien de la pull request : https://github.com/Salah-Haitam/session9/pull/3
- La CI est verte sur la pull request : oui (jobs `test` et `image` verts, 50 passed)
- Le tag `tp7` existe sur GitHub : oui (posé sur `main` après la fusion de la pull request n°3)
- `git status` avant le commit : `.env`, `models/`, `logs/` ou `data/*.csv` apparaissaient-ils ? non
  (ils sont dans `.gitignore` : `git status --ignored` les montre seulement comme ignorés)

## 9. Ce qui reste flou

- Sur notre PC Windows, une politique de contrôle des applications bloque `pip.exe` et certains
  fichiers compilés (`_immutabledict_cy` de SQLAlchemy, utilisé par MLflow) : il a fallu passer par
  `python -m pip` et prendre le modèle de la CI. Nous ne savons pas bien comment travailler
  normalement sur une machine aussi verrouillée, à part tout faire passer par la CI ou par Docker.
- Comment réentraîner le modèle en production quand la dérive est détectée : la commande `drift`
  le signale, mais rien n'est automatisé (qui décide, avec quelles nouvelles données étiquetées).
- La mesure de dérive dépend de la fenêtre de relevés (0,76 ou 1,48 pour les mêmes relevés
  chauds) : quelle fenêtre choisir en vrai (dernier jour, dernière semaine), et faut-il vider le
  journal ?
- Comment garder ensemble l'image et le modèle quand l'artefact de la CI expire.
