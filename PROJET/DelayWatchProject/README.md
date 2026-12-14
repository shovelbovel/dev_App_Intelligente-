# DelayWatch : prédiction des retards de livraison

Projet MLOps universitaire, **sujet 7** : prédire, dès la validation d'une commande, le risque
qu'elle soit livrée en retard (dataset *DataCo Smart Supply Chain*), puis mettre à jour ce
risque à l'expédition. Le système propose (alerte, retard estimé en jours, facteurs
explicatifs), le responsable logistique décide.

- Spécification : [docs/etude-de-conception.md](docs/etude-de-conception.md)
- Journal d'avancement : [avancement.md](avancement.md)
- Décisions d'architecture : [docs/adr/](docs/adr/)

> État : projet en cours de construction, phase par phase (voir `avancement.md`). Les commandes
> des phases non encore réalisées sont documentées ici à l'avance.

## Architecture

![Architecture DelayWatch](docs/architecture.svg)

| Composant | Rôle |
|---|---|
| `delaywatch/data/` | Ingestion (suppression des données personnelles), agrégation par commande, variables, découpage temporel |
| `delaywatch/models/` | Baselines, classifieurs (variantes A et B), régression du retard, seuil, évaluation, SHAP, clustering |
| `delaywatch/api/` | API FastAPI sécurisée (clé `X-API-Key`, limite de débit, CORS) |
| `delaywatch/db/` | PostgreSQL : prédictions et décisions humaines |
| `ui/app.py` | Tableau de bord Streamlit (passe uniquement par l'API) |
| `delaywatch/drift.py` | Surveillance de dérive des entrées |

Deux variantes de prédiction :

- **Variante A** (validation de la commande) : mode d'expédition, marché, région, pays,
  catégorie, quantités, montants, type de paiement, segment, délai promis, calendrier.
- **Variante B** (expédition) : A + délai de préparation (expédition − commande).
  ⚠️ Sur DataCo, ce délai est égal au délai de livraison réel sur 97,42 % des lignes :
  la variante B contient donc une **fuite de la cible** et ses scores sont surestimés
  (voir `docs/adr/001-donnees-et-fuites.md`).

## Installation

Prérequis : Python 3.11 (3.12 accepté), Git, Docker (pour la partie conteneurs).

PowerShell (Windows) :

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev,mlops,notebook]"
Copy-Item .env.example .env   # puis modifier DELAYWATCH_API_KEY
```

Bash (Linux/macOS) : identique avec `source .venv/bin/activate` et `cp .env.example .env`,
ou simplement `make install`.

Extras disponibles : `dev` (tests, ruff), `mlops` (DVC), `notebook` (Jupyter),
`rag` (embeddings, optionnel).

## Données

1. Télécharger *DataCo SMART SUPPLY CHAIN FOR BIG DATA ANALYSIS* sur Kaggle (shashwatwork).
2. Placer `DataCoSupplyChainDataset.csv` dans `data/raw/` (encodage **latin-1**).
3. Le fichier `tokenized_access_logs.csv` est hors périmètre : ne pas le versionner.

Sans les vraies données (par exemple en CI), un échantillon **synthétique** est généré :

```powershell
python -m delaywatch.data.sample --out data/raw/sample.csv
```

Les colonnes personnelles (noms, e-mails, adresses, coordonnées…) sont supprimées dès
l'ingestion, avant toute écriture dans `data/processed/` et tout versionnage DVC.

## Pipeline et DVC

| Étape | PowerShell | make |
|---|---|---|
| Ingestion | `python -m delaywatch.data.ingest --raw-path data/raw/DataCoSupplyChainDataset.csv` | `make ingest` |
| Agrégation par commande | `python -m delaywatch.data.preprocess` | `make preprocess` |
| Découpage temporel | `python -m delaywatch.data.split` | `make split` |
| Entraînement | `python -m delaywatch.models.train_classifier --variant all`, `python -m delaywatch.models.train_regressor`, puis `python -m delaywatch.tracking --write-model-info` | `make train` |
| Segmentation (K-means) | `python -m delaywatch.models.clustering` | `make cluster` |
| Évaluation (test, une seule fois) | `python -m delaywatch.models.evaluate` | `make evaluate` |
| Tout le pipeline | `dvc repro` | `make repro` |

Chaque commande accepte des options (`--processed-dir`, `--models-dir`, `--no-mlflow`…) :
`python -m delaywatch.models.train_classifier --help`.

Sorties principales : `models/classifier_{A,B}.joblib`, `models/regressor_A.joblib`,
`models/model_info.json` (version, seuils, métriques de validation), `reports/metrics.json`,
`reports/acceptance.json` (critères de l'étude), figures dans `reports/figures/`.
Comparaison des modèles : [docs/choix-modele.md](docs/choix-modele.md).

Avec DVC (le fichier `.dvc` est créé par la commande, jamais à la main) :

```powershell
dvc init                                         # une seule fois, à la racine du dépôt Git
dvc add data/raw/DataCoSupplyChainDataset.csv    # crée data/raw/DataCoSupplyChainDataset.csv.dvc
dvc repro                                        # rejoue les étapes de dvc.yaml
dvc remote add -d stockage <url-du-remote>       # à configurer (dossier partagé, S3, Drive…)
dvc push                                         # envoie données et modèles
dvc pull                                         # les récupère sur une autre machine
```

Les paramètres (dates de découpage, seuils d'acceptation, graine…) sont dans `params.yaml`.
Les expériences sont suivies dans MLflow, dans le dossier `mlruns/` (base SQLite
`mlruns/mlflow.db`, artefacts `mlruns/artifacts` ; MLflow 3 n'accepte plus le magasin
« fichiers » brut). Interface : `mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db`
puis http://localhost:5000.

DVC n'est pour l'instant pas relié à Git (`dvc init --no-scm`). Après le `git init` (ou dans
le dépôt existant), lancer `dvc config core.no_scm false` pour réactiver l'intégration Git.

## Lancer l'API et l'interface en local

```powershell
$env:DELAYWATCH_API_KEY = "une-cle-secrete"
python -m uvicorn delaywatch.api.main:app --reload --port 8000   # make api
python -m streamlit run ui/app.py --server.port 8501              # make ui
```

- Documentation de l'API : http://localhost:8000/docs
- Interface : http://localhost:8501

Exemple d'appel avec la commande en ligne :

```powershell
delaywatch-predict --json commande.json --api-url http://localhost:8000
```

## Docker

```powershell
docker compose up -d --build    # make up : api (8000), ui (8501), db (PostgreSQL)
docker compose down             # make down
```

L'image ne contient ni données ni modèle : `./models` est monté en lecture seule
(cf. `docs/adr/005-image-docker.md`). L'interface appelle l'API à `http://api:8000`.

## Tests et qualité

```powershell
ruff check .      # make lint
pytest -q         # make test
```

Marqueurs : `slow`, `docker` (ignoré sans Docker), `needs_data` (ignoré sans le vrai CSV).

## Intégration continue

`.github/workflows/ci.yml` : installation → `ruff` → échantillon synthétique → entraînement →
`pytest`, puis construction de l'image Docker ; publication sur `ghcr.io` uniquement pour
un tag `v*`. GitHub ne lit les workflows qu'à la racine du dépôt (régler `working-directory`
si le projet est dans un sous-dossier).

## Déploiement et retour arrière

Le dossier `deploy/` permet de déployer **sans Python ni code source** :

```powershell
cd deploy
Copy-Item .env.example .env     # régler DELAYWATCH_IMAGE, la clé, la base
docker compose up -d
```

La version en service est une ligne du `.env` :
`DELAYWATCH_IMAGE=ghcr.io/<owner>/delaywatch:v0.5.0`. Retour arrière : remettre le tag
précédent puis `docker compose up -d` (cf. `docs/adr/006-deploiement.md`).

## Structure du projet

```
DelayWatchProject/
├── data/            raw/ (CSV, hors Git), processed/ (parquet), rag_docs/
├── delaywatch/      paquet Python (config, data, models, api, db, rag, client, cli, drift…)
├── deploy/          compose de déploiement à partir de l'image publiée
├── docs/            étude de conception, ADR, choix du modèle, rapport de validation
├── logs/            journaux JSONL des requêtes et prédictions (hors Git)
├── models/          modèles entraînés et model_info.json (hors Git)
├── notebooks/       exploration
├── reports/         métriques, critères d'acceptation, figures
├── tests/           pytest
├── ui/              interface Streamlit
├── params.yaml      paramètres du projet
└── dvc.yaml         pipeline DVC
```

## Licences et citation des données

- Copie Kaggle « DataCo SMART SUPPLY CHAIN FOR BIG DATA ANALYSIS » (shashwatwork) :
  licence **CC0** (domaine public).
- Source originale : Constante, F., Silva, F., Pereira, A. *DataCo Smart Supply Chain for
  Big Data Analysis*, Mendeley Data, DOI
  [10.17632/8gx2fvg2k6.5](https://doi.org/10.17632/8gx2fvg2k6.5), licence **CC BY 4.0**.

Les données personnelles du dataset (fictives) ne sont jamais utilisées par le projet.
