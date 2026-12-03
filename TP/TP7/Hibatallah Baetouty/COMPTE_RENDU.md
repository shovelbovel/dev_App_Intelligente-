# Compte rendu · TP7 : intégration continue, surveillance et déploiement

**Groupe :** G1  ·  **Membres :** Hibatallah Baetouty  ·  **Date :** 03/12/2026 . temps : 12:15

> Remplissez chaque partie dans ce fichier, puis rendez-le avec la pull request du TP7.
> Collez les sorties du terminal entre les lignes ``` (trois accents graves).

---

## 1. Mise en place (dans `TP/TP7`)

Où se trouve votre fichier `ci.yml` dans le dépôt (chemin complet depuis la racine) ?

`.github/workflows/ci.yml`, à la racine du dépôt `heba-bl/Seance-9`, au même niveau que le dossier `TP/` (le projet est dans `TP/TP7`).

Dernière ligne de `python -m pytest` après la mise en place :

```
========================================== 8 failed, 42 passed, 4 warnings in 87.06s (0:01:27) ===========================================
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
| lien du run (onglet Actions) | https://github.com/heba-bl/Seance-9/actions/runs/47092030124 (run #2) |
| durée | 1 min 21 s |
| étape en échec | `Run python -m pytest` (job `test`) |
| étapes et job « skipped » | étape `actions/upload-artifact` (pas d'artefact) ; job `image` entier (à cause de `needs: test`) |
| tests en échec (journal de l'étape rouge) | 5 failed, 45 passed : les 5 tests de `tests/test_monitoring.py` (journal des requêtes, `/stats`, journal des prédictions, dérive sur la température, code de sortie de `drift`) |

**Piège.** Avec `ci.yml` resté dans `TP/TP7/.github/workflows/`, que montre l'onglet Actions ? Pourquoi ?

Rien : l'onglet Actions reste vide, aucun run ne démarre. GitHub ne cherche les workflows que dans `.github/workflows/` **à la racine** du dépôt ; un `.github` placé dans un sous-dossier est un dossier ordinaire.

Pourquoi ne faut-il pas fusionner une pull request rouge ?

Parce que `main` contiendrait alors du code qui ne passe pas les tests (ou le style) : tout le groupe repartirait d'une base cassée, et un tag posé sur `main` publierait une image non testée. Le rouge est justement le signal « ne pas fusionner ».

## 3. Sprint 2 : surveiller

Trois lignes de `docker compose logs api` :

```
api-1  | 2026-12-03 11:18:43,567 INFO POST /v1/predict 200 17.9 ms
api-1  | 2026-12-03 11:18:43,590 INFO POST /v1/predict 200 18.3 ms
api-1  | 2026-12-03 11:18:45,722 INFO GET /stats 200 1.1 ms
```

Réponse de `GET /stats` après vos essais :

```
{"requests":101,"errors":0,"mean_latency_ms":21.0,"by_status":{"200":101}}
```

| Relevés envoyés | Commande | Sortie de `python -m maintai.drift` (variable, écart) | Code de sortie |
|---|---|---|---|
| normaux | `simulate --key ...` | 50 relevés ; temperature_c 0.02 ok, vibration_mm_s 0.06 ok, load_pct 0.02 ok, runtime_hours 0.12 ok → « Pas de dérive. » | 0 |
| puis plus chauds | `simulate --key ... --hotter 15 --seed 2` | 100 relevés ; **temperature_c 0.76 DÉRIVE**, vibration_mm_s 0.03 ok, load_pct 0.04 ok, runtime_hours 0.13 ok | 1 |

Le run de la pull request après le sprint 2 : lien, durée, résultat.

https://github.com/heba-bl/Seance-9/actions/runs/47093403194 (run #3) · 2 min 28 s · **vert** (jobs `test` et `image` réussis ; l'étape « Publier l'image » est sautée, ce n'est pas un tag).

## 4. Sprint 3 : publier et déployer

Le nom complet de l'image publiée (dernière ligne de l'étape « Publier l'image ») :

```
ghcr.io/heba-bl/maintai:v0.5.0
```

Sur le PC de déploiement (prénom du membre : Hibatallah), sortie de `docker compose ps` :

```
NAME                 IMAGE                            COMMAND                  SERVICE   CREATED         STATUS         PORTS
maintai-prod-api-1   ghcr.io/heba-bl/maintai:v0.5.0   "uvicorn maintai.api…"   api       5 minutes ago   Up 5 minutes   0.0.0.0:8000->8000/tcp, [::]:8000->8000/tcp
maintai-prod-ui-1    ghcr.io/heba-bl/maintai:v0.5.0   "python -m streamlit…"   ui        5 minutes ago   Up 5 minutes   0.0.0.0:8501->8501/tcp, [::]:8501->8501/tcp
```

| Essai, depuis un **autre** PC | Adresse utilisée | Réponse |
|---|---|---|
| `GET /health` | `http://192.168.31.71:8000/health` | `{"status":"ok","model_loaded":true}` |
| l'interface Streamlit | `http://192.168.31.71:8501` | l'interface MaintAI s'affiche et donne les résultats attendus |
| `simulate --url ... --hotter 15` | `http://192.168.31.71:8000` | 50 relevés envoyés : 16 alertes |

Sortie de `docker compose exec api python -m maintai.drift` sur le PC de déploiement :

```
50 relevés reçus, comparés à 5000 relevés d'entraînement
  temperature_c    écart  1.48   DÉRIVE
  vibration_mm_s   écart  0.06   ok
  load_pct         écart  0.02   ok
  runtime_hours    écart  0.12   ok
Dérive sur : temperature_c. Vérifiez les capteurs, puis réentraînez si besoin.
```

Pourquoi l'écart de `temperature_c` est-il plus grand ici qu'au sprint 2, pour des relevés aussi chauds ?

Au sprint 2, le journal contenait 50 relevés normaux **puis** 50 relevés chauds : la moyenne des 100 relevés n'est montée que d'environ 7,5 °C (0,76 écart-type). Sur le PC de déploiement, le journal est neuf et ne contient que les 50 relevés à +15 °C : la moyenne monte de ~15 °C, soit ~1,5 écart-type (σ ≈ 10 °C). La dérive se calcule sur tout le journal, donc les anciens relevés normaux « diluent » l'écart.

Mise à jour puis retour arrière :

| Étape | Valeur de `MAINTAI_IMAGE` | Version affichée dans `/docs` | Durée |
|---|---|---|---|
| version 1 | `ghcr.io/heba-bl/maintai:v0.5.0` | 0.5.0 | (premier lancement) |
| version 2 | `ghcr.io/heba-bl/maintai:v0.5.1` | 0.5.1 | 6 s (image déjà téléchargée) |
| retour arrière | `ghcr.io/heba-bl/maintai:v0.5.0` | 0.5.0 | 7 s |

Que faut-il sur le PC de déploiement ? Qu'est-ce qui n'y est **pas** ?

Il faut : Docker, `compose.yaml` (copié de `deploy/`), un `.env` écrit à la main (`MAINTAI_IMAGE`, clé API), et l'artefact de la CI (`models/` et `data/sensors.csv`). Il n'y a **pas** : Python, le code source, le dépôt Git, `requirements.txt`, ni de `docker build` (l'image est téléchargée depuis ghcr.io).

## 5. Comparaison : MLflow + Docker + GitHub Actions, Kubeflow, Azure ML

| Critère | Notre chaîne (MLflow, DVC, Docker, Actions) | Kubeflow | Azure ML |
|---|---|---|---|
| Où ça tourne | PC des membres + machines Linux prêtées par GitHub ; n'importe quel PC avec Docker pour le service | Sur un cluster Kubernetes (sur site ou dans un cloud) | Dans le cloud Microsoft Azure (espace de travail Azure ML) |
| Ce qu'il faut installer ou payer | Rien à payer pour un dépôt public ; Docker, Python, outils open source | Un cluster Kubernetes à installer et maintenir (gratuit, mais coûteux en compétences et en machines) | Un abonnement Azure : paiement à l'usage des machines de calcul, du stockage et des points de terminaison |
| Suivi des expériences | MLflow (local, `mlflow.db`), données versionnées par DVC | Kubeflow Pipelines garde les runs et artefacts ; souvent couplé à MLflow ou Katib (réglage d'hyperparamètres) | Intégré (jobs, métriques, registre de modèles), compatible MLflow |
| Pipeline d'entraînement planifié | Possible avec un `schedule:` (cron) dans GitHub Actions, sur une petite machine | Pipelines en conteneurs, planifiables, distribués sur le cluster (GPU possibles) | Pipelines Azure ML planifiables, sur des clusters de calcul qui s'allument à la demande |
| Mise en service du modèle | Image Docker publiée sur ghcr.io, `docker compose up -d` ; version choisie dans `.env` | KServe : service sur Kubernetes, montée en charge automatique, déploiement progressif | Points de terminaison gérés (en ligne ou batch), en quelques clics ou commandes |
| Surveillance | Fait main : journal des requêtes, `/stats`, `maintai.drift` | Prometheus/Grafana du cluster, à assembler | Intégrée : Azure Monitor, détection de dérive des données |
| Quand ça vaut la complexité | Petite équipe, un modèle, peu de trafic : c'est notre cas | Plusieurs équipes et modèles, gros entraînements, entreprise qui a déjà Kubernetes | Entreprise déjà sur Azure, besoin de calcul à la demande et de services gérés sans administrer de cluster |

Pour MaintAI aujourd'hui, que recommandez-vous, et à partir de quand changeriez-vous d'avis ?

Nous recommandons de garder notre chaîne : un seul modèle léger, un entraînement de quelques secondes, un seul serveur ; elle est gratuite, nous la comprenons entièrement et le retour arrière prend moins de 10 secondes. Nous changerions d'avis si MaintAI devait servir de nombreux sites (montée en charge, haute disponibilité), réentraîner souvent sur de gros volumes ou gérer plusieurs modèles : Azure ML si l'entreprise est déjà cliente d'Azure, Kubeflow si elle exploite déjà un cluster Kubernetes.

## 6. Décision : l'ADR 006

Dans `docs/adr/006-deploiement.md` : comment l'image et le modèle arrivent sur le PC de déploiement, et comment revenir en arrière. Résumez en deux phrases :

L'image est construite et publiée sur ghcr.io par la CI pour chaque tag `v*`, et le modèle arrive avec l'artefact `maintai-modele` du même run, monté en lecture seule ; le PC de déploiement n'a besoin que de Docker, de `compose.yaml` et d'un `.env`. Pour revenir en arrière, on remet l'ancien tag dans `MAINTAI_IMAGE` puis `docker compose up -d` (environ 7 secondes).

## 7. Questions de compréhension

1. Intégration continue : que vérifie-t-elle, et que ne vérifie-t-elle pas ?
   Elle vérifie, à chaque push et pull request, sur une machine neuve, que le projet s'installe, que le style est correct (ruff), que les données et le modèle se produisent, que les tests passent et que l'image Docker se construit. Elle ne vérifie pas ce que les tests ne couvrent pas, ni la qualité réelle du modèle en production, ni que le service tourne bien chez le client (réseau, pare-feu, `.env`), ni la dérive des données réelles.
2. Pourquoi l'image n'est-elle publiée que pour un tag `v*`, et pas à chaque push ?
   Un tag désigne une version stable, numérotée et choisie volontairement : on sait exactement quel code est dans `v0.5.0` et on peut y revenir. Publier à chaque push remplirait le registre de versions intermédiaires sans nom clair et rendrait le retour arrière flou.
3. Le mot de passe de ghcr.io n'apparaît nulle part dans `ci.yml`. D'où vient-il ?
   De `secrets.GITHUB_TOKEN` : un jeton temporaire créé automatiquement par GitHub pour chaque run, qui expire à la fin du run ; ses droits sont limités par `permissions:` (`packages: write`).
4. `/health` répond `ok` mais les prédictions sont fausses. Lequel des trois niveaux de surveillance peut le voir ?
   Le troisième : la surveillance du modèle (journal des prédictions et `python -m maintai.drift`), qui compare les relevés reçus aux données d'entraînement. `/health` (niveau 1) et les journaux et `/stats` (niveau 2) ne voient que des réponses 200.

## 8. Le rendu Git

- Lien de la pull request : https://github.com/heba-bl/Seance-9/pull/1
- La CI est verte sur la pull request : oui (run #3)
- Le tag `tp7` existe sur GitHub : oui
- `git status` avant le commit : `.env`, `models/`, `logs/` ou `data/*.csv` apparaissaient-ils ? non (exclus par `.gitignore`)

## 9. Ce qui reste flou

Rien ne reste flou.
