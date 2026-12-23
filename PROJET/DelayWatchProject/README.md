# DelayWatch : prédiction des retards de livraison

Projet MLOps universitaire, **sujet 7** : prédire, dès la validation d'une commande, le risque
qu'elle soit livrée en retard (dataset *DataCo Smart Supply Chain*), puis mettre à jour ce
risque à l'expédition. Le système propose (alerte, retard estimé en jours, facteurs
explicatifs), le responsable logistique décide.

- Spécification : [docs/etude-de-conception.md](docs/etude-de-conception.md)
- Journal d'avancement : [avancement.md](avancement.md)
- Décisions d'architecture : [docs/adr/](docs/adr/)
- Résultats et limites : [docs/rapport-validation.md](docs/rapport-validation.md)

> État : phases 0 à 8 réalisées (voir `avancement.md`). Les critères de performance ne sont pas
> atteints : voir le [rapport de validation](docs/rapport-validation.md).

## Architecture

![Architecture DelayWatch](docs/architecture.svg)

| Composant | Rôle |
|---|---|
| `delaywatch/data/` | Ingestion (suppression des données personnelles), agrégation par commande, variables, découpage temporel |
| `delaywatch/models/` | Baselines, classifieurs (variantes A et B), régression du retard, seuil, évaluation, SHAP, clustering |
| `delaywatch/api/` | API FastAPI sécurisée (clé `X-API-Key`, limite de débit, CORS) |
| `delaywatch/db/` | PostgreSQL : prédictions et décisions humaines |
| `ui/app.py` | Tableau de bord Streamlit (passe uniquement par l'API) |
| `delaywatch/client.py`, `delaywatch/cli.py` | Client Python et commande `delaywatch-predict` |
| `delaywatch/drift.py`, `delaywatch/simulate.py` | Surveillance de dérive des entrées, simulation de trafic |
| `delaywatch/rag/` | Assistant procédures : index TF-IDF de documents fictifs, LLM facultatif |

Deux variantes de prédiction :

- **Variante A** (validation de la commande) : mode d'expédition, marché, région, pays,
  catégorie, quantités, montants, type de paiement, segment, délai promis, calendrier.
- **Variante B** (expédition) : A + délai de préparation (expédition − commande).
  ⚠️ Sur DataCo, ce délai est égal au délai de livraison réel sur 97,42 % des lignes :
  la variante B contient donc une **fuite de la cible** et ses scores sont surestimés
  (voir `docs/adr/001-donnees-et-fuites.md`).

## Installation

Prérequis : **Python 3.12** (scikit-learn ≥ 1.10 ne s'installe pas sur 3.11), Git, Docker (pour la partie conteneurs).

PowerShell (Windows) :

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev,mlops,notebook]"
Copy-Item .env.example .env   # puis modifier DELAYWATCH_API_KEY et POSTGRES_PASSWORD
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

Avec DVC, déjà initialisé et relié à Git :

```powershell
dvc status                                       # ce qui a changé depuis la dernière exécution
dvc repro                                        # rejoue seulement les étapes concernées
```

Partager données préparées et modèles entre machines demande un stockage distant, **non
configuré à ce jour** :

```powershell
dvc remote add -d stockage <url-ou-dossier-partage>   # écrit dans .dvc/config, à committer
dvc remote modify --local stockage <option> <valeur>  # identifiants : .dvc/config.local, hors Git
dvc push                                              # envoie données préparées et modèles
dvc pull                                              # les récupère sur une autre machine
```

⚠️ Ne pas lancer `dvc add` sur le CSV brut : il contient les colonnes personnelles, et
`dvc push` les enverrait au stockage distant. Chacun le télécharge depuis Kaggle.

`.gitattributes` impose les mêmes fins de ligne (LF) partout : sans cela, DVC croirait le code
modifié en passant de Windows à Linux.

Les paramètres (dates de découpage, seuils d'acceptation, graine…) sont dans `params.yaml`.
Les expériences sont suivies dans MLflow, dans le dossier `mlruns/` (base SQLite
`mlruns/mlflow.db`, artefacts `mlruns/artifacts` ; MLflow 3 n'accepte plus le magasin
« fichiers » brut). Interface : `mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db`
puis http://localhost:5000.

## Lancer l'API et l'interface en local

Les réglages sont lus dans `.env` ; sans PostgreSQL, l'API utilise un fichier SQLite.

```powershell
python -m uvicorn delaywatch.api.main:app --reload --port 8000   # make api
python -m streamlit run ui/app.py --server.port 8501              # make ui
```

- Documentation de l'API : http://localhost:8000/docs
- Interface : http://localhost:8501 (file des commandes à risque, nouvelle commande, pilotage,
  assistant procédures)

Exemple d'appel avec la commande en ligne :

```powershell
delaywatch-predict --json commande.json --api-url http://localhost:8000
```

## Docker

Il faut un `.env` (voir Installation) et un dossier `models/` complet, produit par `dvc repro`
(voir Pipeline) : modèles, `reference_stats.json` (dérive) et `rag_index/` (assistant).

```powershell
docker compose up -d --build    # make up : api (8000), ui (8501), db (PostgreSQL)
docker compose ps               # les trois services doivent être « healthy »
docker compose logs api         # en cas de problème
docker compose down             # make down (les données de la base sont conservées)
```

L'image ne contient ni données ni modèle : `./models` est monté en lecture seule
(cf. `docs/adr/005-image-docker.md`). L'interface appelle l'API à `http://api:8000`. Les ports
ne sont ouverts que sur la machine locale et la base n'est pas exposée.

| Problème | Solution |
|---|---|
| `/health` répond `degraded`, `/v1/predict` répond 503 | `models/` est vide : lancer `dvc repro` |
| `/v1/assistant` répond 503, page « Assistant procédures » absente | `models/rag_index/` manque : `python -m delaywatch.rag.index`, puis `docker compose restart api` |
| Docker Desktop : `unable to allocate … MB of RAM` | Pas assez de mémoire libre : baisser la mémoire de Docker (Settings > Resources, 4 Go suffisent) |
| `error during connect … EOF` au premier lancement (Windows) | Docker Desktop vient d'autoriser un nouveau dossier partagé : relancer la commande (deux ou trois fois si besoin) |
| `password authentication failed` | Le mot de passe a changé après la création de la base : remettre l'ancien |
| `Permission denied` sur `/app/logs` (Linux) | Régler `DELAYWATCH_UID` et `DELAYWATCH_GID` dans `.env` |

### Surveillance sous Docker

```powershell
python -m delaywatch.simulate --n 100 --source train   # trafic sans changement (make simulate)
python -m delaywatch.simulate --n 100 --shift           # trafic décalé
docker compose exec api python -m delaywatch.drift      # rapport logs/drift_latest.json, repris par /stats
```

La simulation lit `DELAYWATCH_API_URL` (ici `http://localhost:8000`) et `DELAYWATCH_API_KEY`.
Les résultats sur les vraies données sont dans le [rapport de validation](docs/rapport-validation.md).

## Tests et qualité

```powershell
ruff check .      # make lint
pytest -q         # make test
```

Marqueurs : `slow`, `docker` (ignoré sans Docker), `needs_data` (ignoré sans le vrai CSV).

## Intégration continue

Étapes : installation → `ruff` → données synthétiques → entraînement → `pytest`, puis
construction de l'image Docker et démarrage d'essai de l'API. L'image est publiée sur
`ghcr.io` uniquement pour un tag `v*`.

Le workflow est `/.github/workflows/delaywatch-ci.yml`, à la **racine du dépôt** : GitHub ne lit
pas ceux des sous-dossiers.

## Déploiement et retour arrière

Le dossier `deploy/` permet de déployer **sans Python ni code source** :

```powershell
cd deploy
Copy-Item .env.example .env     # régler DELAYWATCH_IMAGE, la clé et le mot de passe
# copier le dossier models/ entraîné (avec rag_index/ et reference_stats.json) dans deploy/models/
docker compose up -d
```

La version en service est une ligne du `.env` :
`DELAYWATCH_IMAGE=ghcr.io/<owner>/delaywatch:v0.1.0`. Retour arrière : remettre le tag
précédent, puis `docker compose up -d` (cf. `docs/adr/006-deploiement.md`).

L'interface n'a pas de page de connexion : ne pas l'ouvrir au réseau sans proxy avec
authentification et HTTPS (cf. `docs/adr/003-securite.md`).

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
