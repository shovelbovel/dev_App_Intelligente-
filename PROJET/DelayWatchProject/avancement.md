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

## Prochaines étapes
- [ ] Phases 4, 5 et 7 (personne 2).
- [ ] Vérifier la première exécution de la CI sur GitHub.
- [ ] Configurer un stockage DVC distant.
- [ ] Après la phase 5 : confirmer le seuil de dérive (ADR 006) et mettre à jour le rapport.
- [ ] Après la phase 4 : test complet de l'interface dans Docker.
- [ ] Livraison finale : checklist §5 de `docs/DelayWatch_prompt.md`, puis tag `v0.1.0`.
