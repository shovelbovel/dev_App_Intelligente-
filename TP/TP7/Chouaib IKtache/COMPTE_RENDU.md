# Compte rendu · TP7 : intégration continue, surveillance et déploiement

**Groupe :** …  ·  **Membres :** Chouaib Iktache  ·  **Date :** 03/12/2026

> Les parties marquées **[à compléter]** se remplissent avec les sorties obtenues sur le PC de déploiement.

---

## 1. Mise en place (dans `TP/TP7`)

Où se trouve votre fichier `ci.yml` dans le dépôt (chemin complet depuis la racine) ?

`.github/workflows/ci.yml`, à la racine du dépôt (et non dans `TP/TP7/.github/`) : GitHub ne lit les workflows qu'à cet endroit.

Dernière ligne de `python -m pytest` après la mise en place :

```
8 failed, 42 passed
```

## 2. Sprint 1 : le fichier ci.yml

Votre fichier `ci.yml` (les deux jobs) :

```yaml
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v5
      - uses: actions/setup-python@v6
        with:
          python-version: "3.11"
          cache: pip
          cache-dependency-path: TP/TP7/requirements.txt
      - run: pip install -r requirements.txt
      - run: pip install -e .
      - run: ruff check maintai tests ui
      - run: python -m maintai.dataset
      - run: python -m maintai.train
      - run: python -m pytest
      - uses: actions/upload-artifact@v6
        with:
          name: maintai-modele
          path: |
            TP/TP7/models/
            TP/TP7/data/sensors.csv

  image:
    needs: test
    runs-on: ubuntu-latest
    permissions:
      contents: read
      packages: write
    steps:
      - uses: actions/checkout@v5
      - run: docker build -t maintai:ci .
      - name: Publier l'image (tags v* seulement)
        if: startsWith(github.ref, 'refs/tags/v')
        run: |
          IMAGE=ghcr.io/${GITHUB_REPOSITORY_OWNER,,}/maintai:${GITHUB_REF_NAME}
          echo "${{ secrets.GITHUB_TOKEN }}" | docker login ghcr.io -u "${{ github.actor }}" --password-stdin
          docker tag maintai:ci "$IMAGE"
          docker push "$IMAGE"
          echo "Image publiée : $IMAGE"
```

Le premier run de la pull request :

| Question | Réponse |
|---|---|
| lien du run (onglet Actions) | https://github.com/shovelbovel/App_Int_S9/actions/runs/47087811313 |
| durée | 1 min 24 s |
| étape en échec | `Run python -m pytest` (job `test`) |
| étapes et job « skipped » | l'étape `actions/upload-artifact` (pas de modèle publié) et tout le job `image` (`needs: test`) |
| tests en échec (journal de l'étape rouge) | 5 failed, 45 passed : les 5 tests de `tests/test_monitoring.py` (journal des requêtes, `/stats`, journal des prédictions, dérive en température, code de sortie de `drift`) |

**Piège.** Avec `ci.yml` resté dans `TP/TP7/.github/workflows/`, que montre l'onglet Actions ? Pourquoi ?

Rien : aucun workflow, aucun run. GitHub ne cherche les workflows que dans `.github/workflows/` à la racine du dépôt ; ailleurs, le fichier est un fichier ordinaire. Le test `test_ci.py` le détecte (10 failed au lieu de 8).

Pourquoi ne faut-il pas fusionner une pull request rouge ?

`main` doit toujours passer les tests : c'est de là que partent les tags, donc les images publiées. Fusionner du rouge casse `main` pour toute l'équipe et peut finir en production.

## 3. Sprint 2 : surveiller

Trois lignes du journal de l'API (une ligne par requête : méthode, chemin, code, durée) :

```
2026-12-03 10:48:04,798 INFO GET /health 200 2.5 ms
2026-12-03 10:48:08,987 INFO POST /v1/predict 200 11.8 ms
2026-12-03 10:48:12,202 INFO GET /stats 200 1.0 ms
```

Réponse de `GET /stats` après les deux séries de relevés :

```
{"requests":101,"errors":0,"mean_latency_ms":3.1,"by_status":{"200":101}}
```

| Relevés envoyés | Commande | Sortie de `python -m maintai.drift` (variable, écart) | Code de sortie |
|---|---|---|---|
| normaux | `simulate --key ...` | temperature_c 0.02, vibration_mm_s 0.06, load_pct 0.02, runtime_hours 0.12 : pas de dérive | 0 |
| puis plus chauds | `simulate --key ... --hotter 15 --seed 2` | **temperature_c 0.76 DÉRIVE**, vibration_mm_s 0.03, load_pct 0.04, runtime_hours 0.13 | 1 |

Le run de la pull request après le sprint 2 : https://github.com/shovelbovel/App_Int_S9/actions/runs/47088401742, 2 min 19 s, **vert** (50 passed, image construite, non publiée car ce n'est pas un tag).

## 4. Sprint 3 : publier et déployer

Le nom complet de l'image publiée (dernière ligne de l'étape « Publier l'image ») :

```
ghcr.io/shovelbovel/maintai:v0.5.0      [à confirmer après le run du tag v0.5.0]
```

Sur le PC de déploiement (prénom du membre : …), sortie de `docker compose ps` :

```
[à compléter]
```

| Essai, depuis un **autre** PC | Adresse utilisée | Réponse |
|---|---|---|
| `GET /health` | `http://<IP>:8000/health` | [à compléter] — attendu : `{"status":"ok","model_loaded":true}` |
| l'interface Streamlit | `http://<IP>:8501` | [à compléter] |
| `simulate --url ... --hotter 15` | `http://<IP>:8000` | [à compléter] — attendu : « 50 relevés envoyés » |

Sortie de `docker compose exec api python -m maintai.drift` sur le PC de déploiement :

```
[à compléter]
```

Pourquoi l'écart de `temperature_c` est-il plus grand ici qu'au sprint 2, pour des relevés aussi chauds ?

Le journal du conteneur ne contient que les 50 relevés chauds (+15 °C, soit 1,5 écart-type), donc l'écart des moyennes est proche de 1,5. Au sprint 2, le journal mélangeait 50 relevés normaux et 50 relevés chauds : la moyenne n'était décalée que de moitié environ (0,76). La dérive se mesure sur ce qu'il y a dans le journal, pas sur la dernière série.

Mise à jour puis retour arrière :

| Étape | Valeur de `MAINTAI_IMAGE` | Version affichée dans `/docs` | Durée |
|---|---|---|---|
| version 1 | `ghcr.io/shovelbovel/maintai:v0.5.0` | 0.5.0 | — |
| version 2 | `ghcr.io/shovelbovel/maintai:v0.5.1` | 0.5.1 | [à compléter] |
| retour arrière | `ghcr.io/shovelbovel/maintai:v0.5.0` | 0.5.0 | [à compléter] (l'image est déjà en cache : quelques secondes) |

Que faut-il sur le PC de déploiement ? Qu'est-ce qui n'y est **pas** ?

Il faut Docker, `compose.yaml`, un `.env` écrit à la main (image, clé, CORS) et l'artefact de la CI (`models/`, `data/`). Il n'y a ni Python, ni le code source, ni Git, ni les tests : l'image contient le code et ses bibliothèques, déjà testés par la CI.

## 5. Comparaison : MLflow + Docker + GitHub Actions, Kubeflow, Azure ML

| Critère | Notre chaîne (MLflow, DVC, Docker, Actions) | Kubeflow | Azure ML |
|---|---|---|---|
| Où ça tourne | nos PC + une machine Linux prêtée par GitHub ; un PC avec Docker en production | un cluster Kubernetes (chez soi ou dans un cloud) | le cloud Microsoft Azure (service géré) |
| Ce qu'il faut installer ou payer | rien de payant : Docker Desktop, Python, un dépôt GitHub (minutes Actions gratuites dans une limite) | Kubernetes + Kubeflow à installer et maintenir ; le coût des nœuds (dont GPU) | un abonnement Azure ; paiement à la minute de calcul et au stockage |
| Suivi des expériences | MLflow (local : `mlflow.db`, `mlruns/`) | Kubeflow Pipelines garde les runs et artefacts ; souvent couplé à MLflow | intégré (jobs, métriques, registre de modèles, compatible MLflow) |
| Pipeline d'entraînement planifié | `ci.yml` à chaque push ; planifiable avec `schedule:` mais sur une petite machine | pipelines (`@dsl.pipeline`) planifiés, étapes en conteneurs, sur le cluster | jobs et pipelines planifiés sur un cluster de calcul géré |
| Mise en service du modèle | image Docker publiée sur ghcr.io sur un tag, `docker compose up -d` | KServe : déploiement, montée en charge, versions côte à côte | endpoints gérés (en ligne ou batch), déploiement progressif |
| Surveillance | journal + `/stats` + `python -m maintai.drift` lancé à la main | Prometheus / Grafana sur le cluster, à monter soi-même | surveillance de modèle intégrée (dérive, qualité des données, alertes) |
| Quand ça vaut la complexité | un modèle, une petite équipe, un seul serveur | beaucoup de modèles, réentraînements planifiés, gros volumes, plusieurs équipes, et une équipe pour faire tourner Kubernetes | l'entreprise est déjà sur Azure et ne veut pas gérer de serveurs |

Pour MaintAI aujourd'hui, que recommandez-vous, et à partir de quand changeriez-vous d'avis ?

Notre chaîne : un seul petit modèle (scikit-learn), quelques usines, une équipe de quelques personnes ; tout est gratuit, versionné dans le dépôt, et une version se remplace en une ligne de `.env`. On changerait d'avis quand il faudra réentraîner automatiquement et souvent sur de gros volumes, servir plusieurs modèles ou plusieurs sites avec de la montée en charge, ou alerter sur la dérive sans intervention humaine : Azure ML si l'entreprise est déjà chez Microsoft et ne veut pas d'équipe infrastructure, Kubeflow si elle a déjà un cluster Kubernetes et des gens pour l'exploiter.

## 6. Décision : l'ADR 006

L'image est construite et testée par la CI, puis publiée sur ghcr.io uniquement pour un tag `v*` ; le modèle arrive par l'artefact `maintai-modele` du même run, monté en lecture seule dans le conteneur. Revenir en arrière consiste à remettre l'ancien tag dans `MAINTAI_IMAGE` (`.env`) et relancer `docker compose up -d`.

## 7. Questions de compréhension

1. **Intégration continue : que vérifie-t-elle, et que ne vérifie-t-elle pas ?**
   Elle vérifie, sur une machine neuve, que le projet s'installe, respecte le style (ruff), que les données et le modèle se produisent, que les 50 tests passent et que l'image se construit. Elle ne vérifie pas que le modèle est bon sur les vraies données, que le service tourne bien en production (réseau, pare-feu, clé, `.env`), ni ce que les tests ne couvrent pas.
2. **Pourquoi l'image n'est-elle publiée que pour un tag `v*`, et pas à chaque push ?**
   Une image publiée est une version livrable : elle doit être testée, identifiable (`v0.5.0`) et stable pour qu'on puisse y revenir. Publier à chaque push remplirait le registre de versions sans nom, dont certaines non relues.
3. **Le mot de passe de ghcr.io n'apparaît nulle part dans `ci.yml`. D'où vient-il ?**
   De `secrets.GITHUB_TOKEN`, un jeton créé par GitHub pour chaque run, valable le temps du run, avec les droits déclarés dans `permissions:` (`packages: write`).
4. **`/health` répond `ok` mais les prédictions sont fausses. Lequel des trois niveaux de surveillance peut le voir ?**
   Le troisième, le modèle : le journal des prédictions et `python -m maintai.drift` montrent que les entrées ne ressemblent plus à l'entraînement. `/health` (le service) et `/stats` (les requêtes) restent au vert. La dérive est un signal, pas une preuve : pour savoir si les prédictions sont fausses, il faut aussi comparer aux pannes réellement observées.

## 8. Le rendu Git

- Lien de la pull request : https://github.com/shovelbovel/App_Int_S9/pull/1
- La CI est verte sur la pull request : oui
- Le tag `tp7` existe sur GitHub : [à compléter]
- `git status` avant le commit : `.env`, `models/`, `logs/` ou `data/*.csv` apparaissaient-ils ? non (ils sont dans `.gitignore`)

## 9. Ce qui reste flou

…
