# Avancement — DelayWatch

Journal des étapes réalisées sur la structure du projet.

> **Correction (14/12/2026)** : les étapes 1 à 7 ci-dessous n'ont créé que des **fichiers
> vides** (0 octet). Elles décrivent la conception prévue de ces fichiers, qui sont remplis
> dans les phases indiquées à partir de l'étape 8 (phase 0 : configuration ; phase 1 :
> données ; phase 2 : modèles ; phase 3 : API ; phase 4 : client, CLI, interface ;
> phase 5 : surveillance ; phase 6 : Docker, CI, déploiement ; phase 7 : RAG ;
> phase 8 : documentation).

## Étape 0 — Arborescence initiale (03/12/2026)
- Création de l'arborescence vide à partir de l'étude de conception (sujet 7, DataCo) : `data/`, `delaywatch/` (data, models, api, db, rag), `ui/`, `tests/`, `docs/adr/`, `notebooks/`, `reports/`, fichiers de configuration.

## Étape 1 — Docker aligné sur la séance 8 (03/12/2026)
- `docker/Dockerfile.api` déplacé en `Dockerfile` à la racine (une seule image pour l'API et l'interface) ; `docker/Dockerfile.ui` et le dossier `docker/` supprimés.
- `docker-compose.yml` renommé en `compose.yaml` (services `api`, `ui`, et `db` PostgreSQL en plus du cours).
- Ajout de `requirements-docker.txt` (installé avant la copie du code, pour le cache des couches).
- À retenir : le modèle arrive par un volume en lecture seule, la clé par `--env-file .env` ; l'interface appelle `http://api:8000`.

## Étape 2 — Client Python et commande en ligne (séance 6) (03/12/2026)
- `delaywatch/client.py` : client httpx de l'API (`POST /v1/predict`, en-tête `X-API-Key`, `APIError`), utilisé par Streamlit.
- `delaywatch/cli.py` : commande `delaywatch-predict`, à déclarer dans `[project.scripts]` du `pyproject.toml`.

## Étape 3 — Surveillance (séance 9) (03/12/2026)
- `delaywatch/drift.py` : détection de dérive (`mean_shift` = |écart des moyennes| / écart-type de référence, au moins 30 requêtes, message « DÉRIVE »).
- `delaywatch/simulate.py` : envoi de commandes simulées à l'API, dont des commandes décalées pour tester la dérive.
- `logs/` : journal des requêtes et des prédictions (hors Git). À ajouter dans l'API : middleware de journalisation, `log_prediction`, route `/stats`.

## Étape 4 — Tests complémentaires (séances 6 à 9) (03/12/2026)
- Ajout de `test_client.py`, `test_ui.py` (AppTest), `test_package.py`, `test_tracking.py` (MLflow, `data_md5`), `test_docker.py`, `test_ci.py`, `test_monitoring.py`.

## Étape 5 — Intégration continue (séance 9) (03/12/2026)
- `.github/workflows/ci.yml` : job `test` (installation → ruff → entraînement → pytest) puis job `image` (docker build ; publication sur ghcr.io pour un tag `v*` ; modèle gardé en artefact).
- Attention : GitHub ne lit les workflows qu'à la racine du dépôt ; si le projet vit dans un sous-dossier, régler `working-directory`.

## Étape 6 — Déploiement et retour arrière (séance 9) (03/12/2026)
- `deploy/compose.yaml` et `deploy/.env.example` : déploiement sans Python ni code ; la version en service est une ligne du `.env` (`DELAYWATCH_IMAGE=...:v0.5.0`), retour arrière en changeant cette ligne.

## Étape 7 — Documentation et décisions (03/12/2026)
- Ajout de `docs/adr/005-image-docker.md` (modèle dans l'image ou par volume, contenu du `.dockerignore`), `docs/adr/006-deploiement.md` (arrivée de l'image et du modèle, retour arrière, coût) et `docs/choix-modele.md` (tableau de comparaison des modèles, séance 3).
- ADR 001 (données et fuites) et 002 (découpage temporel) conservés : propres au projet, ils ne contredisent pas la numérotation du cours (003 sécurité, 004 modèle, 005 Docker, 006 déploiement).
- Non créés exprès : `models/model_info.json` (écrit par l'entraînement) et `data/raw/*.csv.dvc` (écrit par `dvc add`).

## Étape 8 — Phase 0 : configuration du projet (14/12/2026)
- Vérification préalable sur le vrai CSV (180 519 lignes × 53 colonnes, latin-1) : le délai
  de préparation (expédition − commande, en jours) est égal à `Days for shipping (real)` sur
  **97,42 %** des lignes, et la règle « préparation > délai promis » reproduit
  `Late_delivery_risk` sur **95,19 %** des lignes → la variante B contient une fuite de la
  cible. **Décision du groupe : variante B conservée**, fuite documentée (ADR 001, choix du
  modèle, rapport) ; ses scores seront présentés comme surestimés.
- Remplis : `pyproject.toml` (paquet `delaywatch`, extras `dev`, `mlops`, `notebook`, `rag`,
  commande `delaywatch-predict`, config ruff), `requirements.txt`, `requirements-docker.txt`,
  `pytest.ini` (marqueurs `slow`, `docker`, `needs_data`), `.gitignore`, `.dockerignore`,
  `.dvcignore`, `.env.example`, `params.yaml`, `Makefile`, `README.md`.
- `delaywatch/config.py` : chargement validé de `params.yaml` et des variables
  d'environnement ; listes uniques des colonnes (53 colonnes brutes, fuites, données
  personnelles, géographie fine, exclusions, `FEATURES_A`, `FEATURES_B`).
- `delaywatch/__init__.py` (version 0.1.0), `delaywatch/cli.py` (analyse des arguments,
  appel API en phase 4).
- Tests : `tests/conftest.py` (saut automatique `docker` / `needs_data`),
  `tests/test_package.py`, `tests/test_config.py` (nouveau) : 9 tests verts, ruff propre.
- Choix : XGBoost comme modèle de boosting (cohérent avec le schéma d'architecture ; à
  justifier dans l'ADR 004). Environnement local : Python 3.12.10 (CI et Docker en 3.11).
- Reste : phases 1 à 8.

## Étape 9 — Phase 1 : données (14/12/2026)
- `delaywatch/data/ingest.py` : lecture latin-1 + contrôle des 53 colonnes, suppression des
  15 colonnes personnelles et de la géographie fine (`Customer Country`, `Order City`,
  `Order State`), retrait des commandes annulées / fraude (commande entière), rapport JSON.
- `delaywatch/data/preprocess.py` : dates au format explicite, agrégation par commande
  (sommes, nombre d'articles, catégorie principale = plus forte valeur, égalité → ordre
  alphabétique), contrôle de constance (erreur si violation), cibles `late` et `delay_days`.
- `delaywatch/data/features.py` : calendrier (jour, mois, trimestre, année — l'année n'est pas
  une entrée), `prep_days` (variante B), `FrequencyEncoder` (pays), `build_preprocessor`.
- `delaywatch/data/split.py` : découpage temporel depuis `params.yaml` + `split_report.json`.
- `delaywatch/data/sample.py` (nouveau) : CSV DataCo synthétique pour la CI (même structure,
  y compris la fuite de la date d'expédition).
- `notebooks/01_exploration.ipynb` (nouveau, exécuté sur les vraies données) → 3 figures dans
  `reports/figures/` et `reports/exploration_summary.json`.
- Tests : `conftest.py` (fixtures `raw_sample_df`, `orders_df`, `tmp_project`),
  `test_ingest.py`, `test_preprocess.py`, `test_split.py`, `test_schema_no_leak.py`
  (partie données) : 37 tests verts (dont 1 `needs_data` sur le vrai CSV), ruff propre.
- **Chiffres réels** : 180 519 lignes / 65 752 commandes → 172 765 lignes / **62 897
  commandes** après retrait de 2 855 commandes annulées (7 754 lignes) ; 0 violation de
  constance. Taux de retard : 57,31 %. Découpage : train 39 950 commandes (57,39 % de
  retards), validation 9 876 (56,66 %), test 13 071 (57,56 %).
- Constats : le délai promis est entièrement déterminé par le mode (Same Day 0, First Class 1,
  Second Class 2, Standard 4) ; taux de retard par mode : First Class 100 %, Second Class
  80,0 %, Same Day 48,4 %, Standard 39,9 % ; par marché, quasi identique (56,6 % à 57,7 %).
  `real > scheduled` ⇔ `Late_delivery_risk` sur 100 % des lignes non annulées.
- Variante B : délai de préparation = délai réel sur 97,42 % des lignes ; « préparation >
  délai promis » reproduit la cible sur 97,42 % des lignes non annulées (fuite confirmée,
  variante conservée par décision du groupe).
- Dérive : taux de retard mensuel stable (55,0 % à 59,9 %), mais forte dérive des catégories :
  de oct. 2017 à janv. 2018, 21 catégories absentes de l'entraînement et 14 catégories
  de l'entraînement disparues ; volume mensuel en hausse (≈ 2 000 commandes/mois contre ≈ 1 650).
- Reste : phases 2 à 8.

## Étape 10 — Phase 2 : modèles, suivi, DVC (14/12/2026)
- **Décision du groupe (seuil)** : le meilleur F1 sur la validation revient à alerter presque
  toutes les commandes (≈ 57 % de retards). Seuil **opérationnel** = meilleur F1 à précision
  ≥ 0,70 (`max_f1_min_precision`) ; seuil de **référence** (définition de l'étude, meilleur
  F1) conservé pour les critères d'acceptation. À justifier dans l'ADR 004.
- `delaywatch/models/` : `baselines.py` (tout en retard, taux mode × marché avec replis,
  retard moyen par mode, règle préparation > 2 j), `threshold.py` (deux stratégies),
  `train_classifier.py` (logistique → forêt → XGBoost, grilles dans `params.yaml`),
  `train_regressor.py` (linéaire → XGBoost), `evaluate.py` (test unique, coûts, marchés,
  `metrics.json`, `acceptance.json`, figures), `explain.py` (SHAP / contributions
  linéaires regroupées par variable), `clustering.py` (K-means marché × mode).
- `delaywatch/data/features.py` : `LeakageGuard` — tout pipeline **refuse** une colonne
  interdite (fuite, cible, donnée personnelle). `delaywatch/tracking.py` : MLflow
  (`mlruns/mlflow.db` : MLflow 3 refuse le magasin fichiers brut), `data_md5`, commit Git,
  `model_info.json`. `params.yaml` : chemins, MLflow, grilles, seuils.
  scikit-learn ≥ 1.10 (paramètre `alpha` de la logistique).
- `dvc.yaml` : ingest → preprocess → split → train_classifier / train_regressor →
  model_info → cluster → evaluate. `dvc init --no-scm` (à relier à Git plus tard).
  `dvc repro` complet sur les vraies données : 8 min 14 s ; relancé, résultats identiques.
- Tests : `test_baselines.py`, `test_models.py`, `test_tracking.py` + fixture
  `prepared_project` : **58 tests verts** (≈ 48 s), ruff propre.
  Chaîne complète sur l'échantillon synthétique : ≈ 1 min 30 (MLflow compris).
- `docs/choix-modele.md` : tableaux complets validation / test (vrais chiffres).
- **Résultats réels (test)** — variante A retenue : forêt aléatoire, seuil 0,42 → F1 0,7148,
  précision 0,6930, rappel 0,7379, ROC-AUC 0,7473 ; baseline tout en retard F1 0,7307 ;
  régression linéaire MAE 0,9940 contre 0,9823 pour la baseline par mode ; variante B
  (fuite) F1 0,9780. Critères : A F1 ≥ 0,75 ❌ (0,7313 au seuil de réf.), gain +0,05 ❌
  (+0,0006), régression ❌ (baseline non battue), B ✅ mais non valide.
- Constats : les modèles n'apprennent que le mode d'expédition (ROC-AUC égal à la baseline
  mode × marché ; K-means : 4 groupes = 4 modes, silhouette 0,726). Les marchés arrivent par
  blocs de temps : le test ne contient que Europe et Asie-Pacifique.
- Reste : phases 3 à 8 ; relier DVC à Git (`dvc config core.no_scm false`).

## Étape 11 — Phase 3 : API et base de données (14/12/2026, personne 1)
- `delaywatch/db/` : modèles SQLAlchemy `predictions` / `decisions` (`models.py`), session et
  création des tables (`session.py`, SQLite par défaut, PostgreSQL via `DATABASE_URL`),
  `init.sql` (DDL PostgreSQL, contraintes CHECK, index ; un test vérifie l'accord avec l'ORM).
- `delaywatch/predict.py` : chargement des artefacts (`model_info.json`), choix A/B (B si
  `shipping_date` fourni, avec avertissement de fuite), probabilité, alerte au seuil
  **opérationnel**, retard estimé (régression), priorité = probabilité × `order_total`,
  3 facteurs principaux (SHAP / contributions linéaires).
- `delaywatch/api/schemas.py` : schéma strict (`extra="forbid"`), dates converties en UTC
  sans fuseau, `shipping_date ≥ order_date`. Aucune colonne de fuite ni personnelle.
- `delaywatch/api/main.py` : `GET /health` (public), `POST /v1/predict`,
  `GET /v1/predictions` (filtres, tri par priorité), `GET /v1/predictions/{id}`,
  `POST /v1/decisions`, `GET /v1/model-info`, `GET /stats` ; erreurs JSON propres (pas de
  trace), Swagger sur `/docs`.
- `delaywatch/api/security.py` : clé `X-API-Key` comparée par `secrets.compare_digest` ;
  démarrage **refusé** si clé absente ou `change-me` (sauf `DELAYWATCH_ENV=test`) ;
  limite de débit par clé valide, sinon par IP (une clé invalide ne contourne pas la limite) ;
  CORS limité à `DELAYWATCH_CORS_ORIGINS`.
- **Correction** : le middleware slowapi laissait passer toutes les routes `/v1/*` sans limite
  (FastAPI 0.168 imbrique les routeurs inclus, slowapi ne les voit pas) — détecté par le test
  429. Remplacé par une dépendance FastAPI explicite sur la bibliothèque `limits`
  (`slowapi` retiré des dépendances, `limits>=3.13` ajouté).
- **Contrat des journaux** (`DELAYWATCH_LOG_DIR`, pour la phase 5) :
  `requests.jsonl` = `{timestamp, method, path, status, latency_ms, key_id}` (empreinte de
  12 caractères, jamais la clé) ; `predictions.jsonl` =
  `{timestamp, prediction_id, variant, input, output}` avec `input` limité aux champs du
  schéma ; `/stats` lit `drift_latest.json` s'il existe (écrit par la phase 5).
- Test manuel sur les vrais modèles : prédiction A 0,7839 (alerte, seuil 0,42), B 0,9537 ;
  explication SHAP de la forêt ≈ 147 ms par commande, B ≈ 7 ms.
- Tests : `test_api.py`, `test_security.py`, partie API de `test_schema_no_leak.py`
  (schéma sans champ interdit, 422 sur tout champ interdit, journal sans champ interdit) :
  **133 tests verts**, ruff propre.
- Notes pour les personnes 2 et 3 : l'image Docker de l'API a besoin de `params.yaml`
  (préfixe `/v1`) et de `models/` ; la réponse contient aussi `computation_ms` et `warning`.
- Reste : phases 4 à 8.

## Étape 12 — Git, DVC, Docker, CI et documentation (20/12/2026, personne 3)

Réalisé **avant** les phases 4, 5 et 7 (personne 2), encore vides : tout ce qui n'en dépend pas.

### Git et DVC
- DVC relié au dépôt Git (`core.no_scm false`) ; `dvc status` et `dvc repro` fonctionnent
  depuis le sous-dossier.
- `.gitattributes` (nouveau) : fins de ligne LF partout. Le `dvc.lock` mélangeait des
  empreintes LF et CRLF, donc DVC voyait du code « modifié » d'une machine à l'autre.
- README : ne plus faire `dvc add` sur le CSV brut, qui contient les colonnes personnelles.
- Aucun stockage DVC distant n'est configuré : commandes documentées, choix à faire en groupe.

### Phase 6 : Docker, CI, déploiement
- `Dockerfile`, `compose.yaml`, `deploy/compose.yaml`, `deploy/.env.example`,
  `/.github/workflows/delaywatch-ci.yml` (racine du dépôt), `tests/test_docker.py`, `tests/test_ci.py`.
- **Python 3.12 au lieu de 3.11** : scikit-learn ≥ 1.10 ne s'installe pas sur 3.11
  (`pyproject.toml`, image, CI, README).
- `xgboost-cpu` dans l'image : même module, sans les bibliothèques GPU.
- `.env.example` ne contient plus de valeurs propres aux conteneurs (base, chemins `/app`),
  qui cassaient le lancement local ; `compose.yaml` les règle. **Chacun doit recréer son
  `.env`** à partir du nouvel exemple.
- Testé avec des modèles **synthétiques** : trois services « healthy » ; prédictions A et B,
  décision, 401, 422 et 429 ; écriture dans PostgreSQL ; `models/` en lecture seule ; clé
  absente des journaux ; déploiement sans code source et retour arrière sans perte de données.

### Phase 8 : documentation
- ADR 000 à 006, `docs/rapport-validation.md`, étude de conception (§6 et §7), README.

### Correction hors périmètre
- `delaywatch/tracking.py` : la version du modèle ne regarde que les tags `v*`. Sinon, dans ce
  dépôt partagé, elle valait `tp6-46-g…`, d'après un tag de TP.

### Vérification sur les vraies données
- CSV téléchargé depuis Kaggle, MD5 identique à celui de `dvc.lock`. `dvc repro` complet, puis
  `dvc status` propre ; version du modèle `0.1.0+72440eaa`.
- **Modèles retenus : résultats identiques** à ceux du 14/12 (`acceptance.json` inchangé).
- Seul XGBoost, non retenu, change légèrement (variante A, F1 test : 0,7135 → 0,7156). Cause
  probable, non vérifiée : une version différente de la bibliothèque. Tableaux mis à jour dans
  `choix-modele.md`, `rapport-validation.md` et l'ADR 004.
- Le test a donc été relu une deuxième fois, sans aucun changement de modèle ni de seuil.
- `docker compose up -d --build` avec les vrais modèles : trois services « healthy », prédiction A
  0,7839 (même valeur qu'à l'étape 11), B avec avertissement de fuite, décision enregistrée,
  401, 422 et 429. L'interface répond, mais sa page est vide (phase 4).
- ruff propre ; 150 tests réussis, dont celui sur le vrai CSV et la construction de l'image.

### Écarts avec `docs/DelayWatch_prompt.md`
- Python 3.12 au lieu de 3.11 ; `limits` au lieu de `slowapi` (étape 11).
- Ports ouverts sur `127.0.0.1` seulement.
- La CI est à la racine du dépôt ; le `ci.yml` du projet n'est plus qu'un renvoi.

### Pour la personne 2
- Garder ces noms, utilisés par Docker : `ui/app.py` (port 8501), `DELAYWATCH_API_URL`,
  `DELAYWATCH_API_KEY`, `models/reference_stats.json`, `models/rag_index/`.
- Le conteneur `ui` ne reçoit que l'adresse et la clé de l'API. Toute autre variable est à
  ajouter dans les deux fichiers compose.
- `models/` est en lecture seule dans les conteneurs ; seul `logs/` est inscriptible.
- Toute nouvelle dépendance d'exécution va aussi dans `requirements-docker.txt`.
- La dérive observée porte sur les catégories de produits : une comparaison de moyennes
  numériques ne la verra pas (ADR 006).

## Étape 13 — Phase 4 : client, CLI et interface Streamlit (21/12/2026, personne 2)
> L'étape 12 (phases 6 et 8) est celle de la personne 3, sur sa branche
> `personne-3/phases-6-8` ; cette branche-ci (`personne-2/phases-4-5-7`) part de `main`.
- **Environnement** : Python 3.12 obligatoire — `scikit-learn>=1.10` ne s'installe pas en
  3.11, alors que le `pyproject.toml` de `main` indique encore `>=3.11` (déjà corrigé sur la
  branche de la personne 3).
- `delaywatch/client.py` : `DelayWatchClient` (httpx) — `health`, `predict(payload)`,
  `predictions(only_alerts, limit, market, shipping_mode)`, `prediction(id)`, `decide`,
  `stats`, `model_info` ; `from_settings()` (variables `DELAYWATCH_*` ou `.env`) ; préfixe
  `/v1` lu dans `params.yaml`. Toute erreur devient `APIError` en français (API injoignable,
  délai dépassé, 4xx/5xx avec le détail de l'API, clé non ASCII, NaN ou infini), sans jamais
  la clé. Dates, scalaires NumPy/pandas et `NaT` (→ `null`) sont convertis, pour la
  simulation de la phase 5.
- `delaywatch/labels.py` (nouveau) : libellés français des champs, des variables et des
  actions, partagés par l'interface et la CLI (aucun nom technique anglais affiché seul).
- `delaywatch/cli.py` : `delaywatch-predict` remplace l'ébauche. `--json` et/ou une option
  par champ de `PredictRequest` (les options l'emportent) ; validation locale par le schéma,
  messages français ; sortie texte (virgule décimale, facteurs en français, avertissement de
  la variante B) ou `--format json`. Sortie forcée en UTF-8 (accents corrects sous Windows).
  Codes de sortie : 0 ; 1 = erreur de l'API ; 2 = saisie ou configuration invalide (dont
  `.env` non UTF-8, `params.yaml` illisible, clé non ASCII) ; 130 = Ctrl+C. Jamais de trace
  Python ni de clé affichée (valeurs des options mal tapées masquées, abréviations refusées).
- `ui/app.py` : interface en français qui ne passe que par `DelayWatchClient` :
  - « File des commandes à risque » : filtres (marché, mode, alertes, nombre), tableau trié
    par priorité, lignes de la variante B signalées, détail et décision (enregistrée même si
    la commande sort de la file rechargée ; formulaire propre à chaque prédiction) ;
  - « Nouvelle commande » : formulaire (bornes lues dans le schéma), résultat avec les champs
    du critère d'acceptation (probabilité, alerte et seuil opérationnel, retard estimé,
    variante, priorité, 3 facteurs, version du modèle, temps de calcul), avertissement visible
    pour B, décision ;
  - « Pilotage » : indicateurs de `/stats`, taux d'alerte par marché, résultat de dérive
    (`drift_latest.json`, phase 5) ou la commande à lancer s'il n'existe pas encore ;
  - erreurs affichées en français sans trace (barre latérale comprise), horodatages de l'API
    affichés en UTC, texte venu de l'API échappé avant l'affichage Markdown.
- **Tests** : `test_client.py` (faux transport httpx et API en mémoire), `test_cli.py` et
  `test_labels.py` (nouveaux), `test_ui.py` (`streamlit.testing.v1.AppTest`),
  `test_package.py` complété (commande installée, UTF-8 forcé, API injoignable sans ouvrir de
  socket). Aucun accès réseau ; les tests ne lisent pas le `.env` local.
- **Revue** : 29 constats confirmés, dont 5 moyens (décision perdue ou appliquée à la mauvaise
  commande, état de l'API hors du filet de sécurité, clé accentuée, trace Python sur un
  `.env` non UTF-8). Tous corrigés avec un test de non-régression, puis revérifiés.
- **Écarts entre le code et le prompt** (le code existant fait foi) : `/stats` est à la racine,
  pas sous `/v1` ; la route `GET /v1/predictions/{id}` (en plus du prompt) sert au détail ;
  la réponse contient aussi `computation_ms` et `warning`, affichés ; `tests/test_cli.py` et
  `tests/test_labels.py` s'ajoutent aux fichiers de test prévus.
- Résultats : ruff propre ; **514 tests verts, 1 ignoré** (CSV DataCo réel absent), en
  ≈ 2 min 20 (`test_client.py` 199, `test_cli.py` 77, `test_ui.py` 62, `test_labels.py` 42,
  `test_package.py` 5).
- Non vérifié : l'interface n'a pas été ouverte à la main avec les vrais modèles (CSV DataCo
  absent de `data/raw/`, `dvc repro` pas encore lancé).
- Reste : phase 5 (statistiques de référence, dérive, simulation), phase 7 (RAG), passation
  vers la personne 3.

## Étape 14 — Phase 5 : surveillance de la dérive et simulation (21/12/2026, personne 2)
- **Statistiques de référence** : `train_classifier.run` écrit aussi
  `models/reference_stats.json` (un appel en fin de `run`, plus deux lignes qui gardent le
  meilleur pipeline A et son seuil). Contenu, calculé sur l'entraînement : moyennes et
  écarts-types de `scheduled_days`, `quantity_total`, `order_total`, `sales`, `n_items` ;
  parts des modes d'expédition et des marchés ; catégories de produit connues. Par marché :
  taux de retard réel de l'entraînement et taux d'alerte de la variante A sur la validation
  (seuil opérationnel). Agrégats seulement, aucune ligne ni donnée personnelle.
  `dvc.yaml` : fichier ajouté aux sorties de `train_classifier`, `delaywatch/drift.py` à ses
  dépendances.
- **Paramètres** (modification minimale de `config.py`) : nouvelle clé
  `drift.new_category_share_max: 0.10` dans `params.yaml` et champ correspondant dans
  `DriftParams`. Les trois seuils de la dérive sont lus dans `params.yaml`.
- `delaywatch/drift.py` lit `logs/predictions.jsonl` (format de la phase 3, inchangé) :
  - écart normalisé |moyenne récente − moyenne de référence| / écart-type de référence sur
    les 5 variables numériques ;
  - même formule pour la part de chaque mode d'expédition et de chaque marché (écart-type
    √(p(1−p))) ;
  - part des commandes dont la catégorie de produit est absente de l'entraînement ;
  - taux d'alerte par marché (variante A seulement, la B fuit), comparé au taux de
    validation du marché s'il compte au moins `min_requests` commandes, sinon au taux de
    validation global ;
  - moins de `min_requests` (30) prédictions : « Pas assez de requêtes », pas de verdict ;
    un écart au-delà de 0,5 (ou plus de 10 % de catégories inconnues) : message « DÉRIVE ».

  Rapport `logs/drift_latest.json`, repris tel quel par `/stats` et la page « Pilotage ».
  Écriture atomique, avec de nouveaux essais sous Windows si l'API lit le fichier au même
  moment. Commande : `python -m delaywatch.drift [--log] [--reference] [--out] [--last N]`,
  code 0 si le rapport est écrit, 2 si un fichier ou la configuration est invalide (message
  français, jamais de trace).
- `delaywatch/simulate.py` : `python -m delaywatch.simulate --n 100 [--shift]
  [--source test|val|train|synthetic] [--b-share PART] [--seed GRAINE]`. Les commandes sont
  tirées de la partie de test, ou du générateur synthétique si elle est absente, et envoyées
  par `DelayWatchClient` (champs du schéma seulement). `--shift` : montants × 3 et 50 % de
  commandes en Same Day. Sous limite de débit (429), la simulation attend la durée
  `Retry-After` de l'API et s'arrête si elle est trop longue. À la fin, elle affiche la
  commande de dérive, en local et sous Docker Compose.
- `delaywatch/console.py` (nouveau) : outils communs aux commandes (analyseur d'options en
  français, sortie UTF-8, nombres à la française), sortis de `cli.py` ; l'entraînement
  n'importe plus le client HTTP. `delaywatch/client.py` : `APIError.retry_after`.
- **Tests** : `test_monitoring.py` couvre les 4 cas du prompt (moins de 30 prédictions :
  pas de verdict ; même distribution : pas de dérive ; décalage : « DÉRIVE » ; journaux avec
  les clés attendues, sans champ interdit ni clé d'API), les seuils, les cas limites, la
  commande, `/stats` et la page « Pilotage ». `test_simulate.py` est nouveau. La chaîne
  complète simulation → dérive → `/stats` → interface est testée.
- **Revue** : 16 constats confirmés, dont 5 moyens (trace Python sur une configuration
  invalide ou sur des montants énormes, attente sans fin sous limite de débit, commande de
  dérive fausse avec le `.env` de Docker, seuils non testés). Tous corrigés avec un test,
  puis revérifiés.
- **Seuils, à reprendre dans l'ADR 006** : `min_requests` 30 et `mean_shift_threshold` 0,5
  viennent du prompt (un écart d'un demi écart-type). `new_category_share_max` 0,10 est un
  ajout : le modèle ignore les catégories inconnues (encodage « inconnu »), donc au-delà
  d'une commande sur dix, une part notable des prédictions repose sur une information
  incomplète.
- **Limites connues** :
  - le taux d'alerte par marché n'est fiable que si la validation est grande. Sur les
    données synthétiques des tests (84 commandes de validation), il donne de fausses
    alertes ; c'est pourquoi le test « pas de dérive » simule depuis la validation. Sur
    DataCo, la validation compte 9 876 commandes ;
  - sur les vraies données, la partie de test (source par défaut de la simulation) ne
    contient que l'Europe et l'Asie-Pacifique, et 21 catégories absentes de l'entraînement
    (`docs/choix-modele.md` §7). Une simulation sans `--shift` signalera donc probablement
    déjà une dérive (parts de marché, nouvelles catégories) : c'est une vraie dérive des
    données. Non vérifié, faute du CSV réel ;
  - le message 429 de l'API est en partie en anglais (« 3 per 1 hour », `security.py`,
    phase 3, non modifié). La simulation affiche son propre message ; la CLI et l'interface
    reprennent celui de l'API.
- **Écarts entre le code et le prompt** : `test_simulate.py` s'ajoute aux tests prévus ;
  `reference_stats.json` contient aussi les taux de retard et d'alerte par marché,
  nécessaires au suivi des alertes par marché ; la simulation a des options en plus
  (`--source`, `--b-share`, `--shift-factor`, `--same-day-share`, `--timeout`).
- Résultats : ruff propre ; **618 tests verts, 1 ignoré** (CSV DataCo réel absent), en
  ≈ 3 min 20 (`test_monitoring.py` 52, `test_simulate.py` 43).
- Non vérifié : `dvc repro` et les statistiques de référence réelles (CSV DataCo absent) ;
  `dvc.lock` sera mis à jour au prochain `dvc repro`, car l'étape `train_classifier` a
  changé.
- Reste : phase 7 (RAG), passation vers la personne 3.

## Étape 15 — Phase 7 : assistant procédures (RAG) (23/12/2026, personne 2)
- **Documents** : 8 procédures logistiques **fictives** en français dans `data/rag_docs/`
  (surclassement, priorisation en entrepôt, notification client, retards par marché,
  remboursement des frais de port, escalade, utilisation des alertes, confidentialité des
  données client). Chacune est marquée « Document fictif ». Aucune entreprise, personne,
  adresse ni métrique de modèle réelle : les procédures renvoient au « seuil opérationnel
  affiché par DelayWatch » sans citer de valeur.
- `delaywatch/rag/index.py` : lecture des documents (titre, sections `##`), découpage en
  passages (120 mots, recouvrement de 20), index TF-IDF hors ligne par défaut (mots
  racinisés et n-grammes de caractères, sans accents ni mots vides). Backend `embeddings`
  (sentence-transformers + FAISS, extra `rag`) en option. Index écrit dans
  `models/rag_index/` (ignoré par Git) ; commande `python -m delaywatch.rag.index`
  (8 documents, 42 passages) ; étape DVC `rag_index`. Un index absent ou corrompu donne une
  erreur française (`RagIndexError`), jamais une trace.
- `delaywatch/rag/assistant.py` : `answer(question)` → `{answer, mode, sources[doc, title,
  section, passage, score], llm_model, notice}`. Les sources sont toujours présentes dès
  qu'un passage atteint `rag.min_score` ; sinon « aucune procédure ne correspond », sources
  vides, aucun appel au modèle.
  - **Mode extractif** (défaut, sans clé) : la réponse cite le meilleur passage.
  - **Mode génératif** (seulement si `RAG_LLM_API_KEY` est définie et l'extra `llm`
    installé) : Claude (`claude-opus-5-6`, SDK officiel `anthropic`) reçoit **uniquement**
    la question et les extraits retrouvés. Effort `medium`, repli côté serveur activé
    (`fallbacks="default"`) si le modèle refuse, aucune nouvelle tentative
    (`max_retries: 0`). Toute panne (clé refusée, 429, délai, refus, réponse tronquée)
    donne la réponse extractive avec un avertissement.
  - **Garde-fou « données personnelles »** (heuristique, pas une garantie) : une question
    qui semble contenir un identifiant (« commande 4521 », « n° 9876 », « #4521 »,
    « CMD-2018-0042 », UUID, nombre de 5 chiffres ou plus), un e-mail ou un téléphone
    n'est pas envoyée au modèle. Les noms et adresses postales ne sont pas détectables de
    façon fiable : l'interface demande de n'en saisir aucun.
  - La question et les clés ne sont jamais journalisées. Le journal DEBUG du SDK, qui
    écrirait le corps des requêtes, est limité à INFO.
- **API** : `POST /v1/assistant` derrière la même clé et la même limite de débit que les
  autres routes ; 503 en français si l'index est absent. `/health` gagne le champ
  `assistant_available`. Une erreur au chargement de l'assistant ne bloque jamais le
  démarrage de l'API.
- **Client et interface** : `DelayWatchClient.assistant()` attend jusqu'à
  `rag.answer_timeout_seconds` (100 s). Page « Assistant procédures » affichée seulement si
  `/health` indique `assistant_available` ; elle affiche l'avertissement sur les données,
  la réponse échappée (ni lien masqué, ni image, ni lien automatique), le mode et les
  sources.
- **Modifications minimales hors phase 7, toutes additives** :
  - section `rag` de `params.yaml` ;
  - `RagParams` et `RagLlmParams` dans `config.py`, avec un contrôle : temps du modèle ×
    (nouvelles tentatives + 1) < attente du client ;
  - champ `HealthResponse.assistant_available` et une ligne de `test_api.py::test_health` ;
  - fixture automatique de `tests/conftest.py`, qui vide `RAG_LLM_API_KEY` et le cache de
    `get_settings()` : aucun test n'appelle un modèle externe ;
  - extra `llm` (`anthropic`) dans `pyproject.toml` et `requirements.txt` ;
    `.env.example` reformulé.
- **Calibrage de `rag.min_score` = 0,13** (mesuré).
  - Sur 26 questions de procédure, le bon document est en tête et le meilleur score est
    ≥ 0,150. Sur 14 questions hors sujet, le meilleur score est ≤ 0,112. Avant correction
    de la norme des termes inconnus, les deux groupes se chevauchaient (0,131 contre 0,172).
  - Ces mesures portent sur les seules questions de calibrage. Sur des questions
    nouvelles, les deux erreurs restent possibles : « Quelle heure est-il ? » obtient 0,26
    (passage hors sujet retenu) et « Que signifie une alerte ? » 0,12 (aucune procédure).
    C'est une limite d'un index TF-IDF.
- **Tests** : `test_rag_index.py` 152, `test_rag_assistant.py` 127,
  `test_api_assistant.py` 32, `test_rag_e2e.py` 2 (des documents réels à la page Streamlit,
  en mode extractif et génératif avec un faux client Claude), plus des ajouts dans
  `test_client.py`, `test_ui.py` et `test_config.py`. Les 3 questions connues du prompt
  trouvent le bon document ; les sources sont toujours présentes.
- **Revue** : 17 constats confirmés, tous corrigés avec un test, puis revérifiés.
  - Garde-fou trop étroit : les identifiants de moins de 5 chiffres passaient. Il était
    aussi trop large : les dates et « COVID-19 » étaient bloqués.
  - La procédure de confidentialité promettait de filtrer les noms et adresses.
  - Un index corrompu pouvait empêcher l'API de démarrer.
  - Le SDK pouvait attendre un `Retry-After` sans plafond.
  - Des liens automatiques s'affichaient dans l'interface.
  - Le cache de réglages était hors de la fixture de test.
- **Non vérifié** :
  - le mode génératif n'a jamais appelé la vraie API Anthropic (testé avec un faux client
    et le vrai SDK sur un transport simulé) ;
  - le backend `embeddings` n'est testé qu'avec de faux modules ;
  - `dvc.lock` n'a pas d'entrée `rag_index` (pas de `dvc repro`).
- **Remarques** :
  - Claude Opus 5.6 exige une conservation des données de 30 jours côté Anthropic (pas
    de « zero data retention »).
  - `docs/etude-de-conception.md` l. 182 affirme encore qu'aucune donnée client n'est
    jamais envoyée au LLM ; à reformuler comme ci-dessus (document de phase 0, non
    modifié).
- **Écarts entre le code et le prompt** :
  - la réponse contient aussi `mode`, `llm_model` et `notice`, et chaque source porte
    `title`, `section` et `score` ;
  - `/health` expose `assistant_available` pour masquer la page ;
  - 8 documents au lieu de 6 au minimum.
- Résultats : ruff propre ; **993 tests verts, 1 ignoré** (CSV DataCo réel absent), en
  ≈ 5 min 50.
- Reste : passation vers la personne 3.

## Passation vers la personne 3 (23/12/2026, personne 2)
- **Fait** :
  - phase 4 : client Python, CLI et interface Streamlit en français ;
  - phase 5 : statistiques de référence, dérive et simulation ;
  - phase 7 : assistant procédures (RAG).

  Les détails sont aux étapes 13 à 15. Ruff est propre ; 993 tests verts, 1 ignoré (CSV
  DataCo réel absent).
- **Lancer en local** (venv Python 3.12, `pip install -e ".[dev,mlops,notebook]"`, `.env`
  copié depuis `.env.example` avec une vraie `DELAYWATCH_API_KEY`) :
  - API : `make api` (`uvicorn delaywatch.api.main:app --port 8000`) ;
  - interface : `make ui` (`streamlit run ui/app.py --server.port 8501`) ; elle lit
    `DELAYWATCH_API_URL` et `DELAYWATCH_API_KEY` ;
  - simulation : `make simulate` ou `python -m delaywatch.simulate --n 100 [--shift]` ;
  - dérive : `make drift` ou `python -m delaywatch.drift` ; le rapport
    `logs/drift_latest.json` est repris par `/stats` ;
  - index RAG : `python -m delaywatch.rag.index` (ou l'étape DVC `rag_index`) ; question
    en ligne de commande : `python -m delaywatch.rag.assistant "question"`.
- **Fichiers à compléter par la personne 3** (`Dockerfile` et `compose.yaml` sont vides) :
  - l'image de l'API doit contenir `params.yaml`, lu à l'exécution (seuils, dérive, RAG),
    et accéder à `models/` en volume : `models/reference_stats.json` pour la dérive,
    `models/rag_index/` pour l'assistant ;
  - le service interface doit embarquer `ui/` et recevoir `DELAYWATCH_API_URL=http://api:8000`
    et `DELAYWATCH_API_KEY` ;
  - mode génératif de l'assistant (facultatif) : ajouter `anthropic>=2.24` à
    `requirements-docker.txt` et transmettre `RAG_LLM_API_KEY` au service API. Sans cela,
    l'assistant reste en mode extractif ;
  - dérive sous Docker : `docker compose exec api python -m delaywatch.drift` ;
  - index RAG : à construire avant le démarrage (`python -m delaywatch.rag.index`) ou dans
    l'image ; une cible `make rag-index` peut être ajoutée au `Makefile`.
- **Problèmes connus** :
  - CSV DataCo absent : `dvc repro` n'a pas été lancé. `dvc.lock` est donc à régénérer
    (étapes `train_classifier` et `rag_index` modifiées ou nouvelles), et les vraies
    statistiques de référence restent à produire ;
  - les seuils de dérive sont à reprendre dans l'ADR 006 (étape 14) ;
  - le message 429 de `security.py` est en partie en anglais (« 3 per 1 hour ») ;
  - `docs/etude-de-conception.md` l. 182 est à reformuler (étape 15) ;
  - le mode génératif n'a pas été essayé contre la vraie API Anthropic ;
  - le backend `embeddings` n'est testé qu'avec de faux modules.

## Étape 16 — Assemblage des phases 4 à 8 (23/12/2026, personne 3)
- **Fusion** : `main` (phases 4, 5 et 7 de la personne 2) fusionné dans
  `personne-3/phases-6-8`. Deux conflits, résolus en gardant les deux parties : `.env.example`
  (valeurs des conteneurs dans `compose.yaml`, commentaire RAG repris) et ce fichier (étape 12,
  puis étapes 13 à 15). CI verte sur la fusion.
- **`dvc repro` sur le vrai CSV** (MD5 `354eb3cd…`) : tout le pipeline est rejoué, car
  `config.py` a changé. `dvc.lock` contient maintenant `rag_index` et `reference_stats.json`.
  `reports/metrics.json` et `reports/acceptance.json` sont **identiques** à ceux de l'étape 12.
- **Docker** : `anthropic>=2.24` ajouté à `requirements-docker.txt`, pour le mode génératif
  facultatif de l'assistant ; sans `RAG_LLM_API_KEY`, l'assistant reste extractif. Avec les vrais
  modèles, les trois services sont `healthy` et `/health` indique `assistant_available: true`.
- **Interface dans Docker** : parcours des 4 pages avec `streamlit.testing`, lancé dans le
  conteneur `ui` contre `http://api:8000`, sans aucune erreur. Nouvelle commande : risque 78,4 %,
  alerte (seuil 42 %), retard estimé 2,0 jours, variante A, version `0.1.0+72440eaa`.
  « Pilotage » affiche les statistiques et la dérive. L'assistant répond avec la procédure de
  surclassement.
- **Assistant (API)** : bonne procédure trouvée (score 0,40). Question hors sujet ou avec un
  numéro de commande : « Aucune procédure ne correspond », sans source. Sans clé : 401. Les
  questions n'apparaissent ni dans `logs/` ni dans les journaux du conteneur.
- **Seuil de dérive confirmé** (ADR 006, rapport de validation §8) : 0 alerte sur 3 × 50
  commandes de l'entraînement (écart max 0,24). « DÉRIVE » sur la validation (parts de marché,
  LATAM 1,65), sur le test (7 indicateurs, 67 % de catégories inconnues) et avec `--shift`.
  Les alertes de la validation et du test sont de vraies dérives : le découpage est chronologique.
- **Incident non expliqué** : une simulation de 100 commandes s'est bloquée après une réponse
  429, sans nouvelle requête pendant 17 minutes, et a été arrêtée. La cause n'est pas trouvée :
  le code attend au plus 100 s. Les essais suivants, par lots de 50 (sous la limite de 60 par
  minute), se sont déroulés normalement.
- **Docker Desktop** : la VM n'a pas démarré (`unable to allocate 7168 MB`) ; mémoire ramenée à
  4 Go, ce qui suffit. Ajouté au tableau des problèmes du README.
- **Documentation** : README (état, composants, surveillance sous Docker, dossier `models/`
  complet), rapport de validation (§8 dérive, limites), ADR 006 (statut accepté), étude de
  conception (§6.4 et §8 Q7 : en mode génératif, la question de l'utilisateur part chez le
  fournisseur du LLM).
- **Résultats** : ruff propre ; **1011 tests verts, 0 ignoré** (vrai CSV et Docker présents).
- **Non fait** : message 429 en partie en anglais (`security.py`, phase 3, non modifié) ; mode
  génératif non essayé avec une vraie clé ; aucun stockage DVC distant configuré.

## Livraison finale (23/12/2026) — checklist §5 de `docs/DelayWatch_prompt.md`
- [x] Fichiers remplis. Restent vides, volontairement : les `.gitkeep` et les `__init__.py` de
  `api`, `data`, `db`, `models` et `tests` (marqueurs de paquet Python).
- [x] `ruff check .` : 0 erreur ; `pytest -q` : 1011 verts, 0 ignoré.
- [x] Pipeline sur l'échantillon synthétique dans la CI, `dvc repro` sur le vrai CSV en local.
- [x] Aucune colonne de fuite ni personnelle dans les variables, le schéma de l'API, la base
  et les journaux (`test_schema_no_leak.py`, `test_security.py`, `test_monitoring.py`).
- [x] Fuite de la variante B vérifiée et documentée (ADR 001, rapport §7).
- [x] Seuil choisi sur la validation, test utilisé une fois, `reports/acceptance.json` produit.
  **Échecs reportés tels quels** : F1 A 0,7313 < 0,75 ; gain +0,0006 ; MAE 0,994 contre 0,9823
  pour la référence ; B 0,978 atteint grâce à la fuite.
- [x] API : `/health`, `/v1/predict`, `/v1/predictions`, `/v1/decisions`, `/v1/model-info`,
  `/stats`, `/docs`, ainsi que `/v1/assistant` ; `X-API-Key`, limite de débit, CORS, journal.
- [x] L'interface affiche le risque, le retard estimé, la variante, les variables connues, la
  version du modèle et le temps de calcul.
- [x] `docker compose up` lance api, ui et db ; l'interface joint l'API à `http://api:8000`.
- [x] CI valide (verte sur les commits `b29f4ed`, `1135424` et `4065228`) ; l'image n'est publiée
  que sur un tag `v*`.
- [x] Déploiement depuis `deploy/` sans code source ; retour arrière par une ligne du `.env`
  (essayé à l'étape 12).
- [x] ADR 000 à 006, `choix-modele.md`, `rapport-validation.md`, README et `avancement.md` en
  français, avec des chiffres réels uniquement.

## Prochaines étapes
- [x] Phases 4, 5 et 7 (personne 2).
- [x] Vérifier la première exécution de la CI sur GitHub.
- [ ] Configurer un stockage DVC distant (`dvc remote add`, voir README).
- [x] Après la phase 5 : confirmer le seuil de dérive (ADR 006) et mettre à jour le rapport.
- [x] Après la phase 4 : test complet de l'interface dans Docker.
- [ ] Pull request de `personne-3/phases-6-8` vers `main`, fusion, puis tag `v0.1.0`
  (publication de l'image sur ghcr.io), avec l'accord du groupe.
