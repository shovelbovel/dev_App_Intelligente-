# Compte rendu · TP7 : intégration continue, surveillance et déploiement

**Groupe :** G1  ·  **Membres :** Sahia Abdelali  ·  **Date :** 3 décembre 2026, 12 h 28

> Remplissez chaque partie dans ce fichier, puis rendez-le avec la pull request du TP7.
> Collez les sorties du terminal entre les lignes ``` (trois accents graves).

---

## 1. Mise en place (dans `TP/TP7`)

Où se trouve votre fichier `ci.yml` dans le dépôt (chemin complet depuis la racine) ?

`.github/workflows/ci.yml`, à la racine du dépôt, à côté du dossier `TP/`. Le projet est dans `TP/TP7` : c'est pour ça que le workflow fixe `working-directory: TP/TP7`.

Dernière ligne de `python -m pytest` après la mise en place :

```
8 failed, 42 passed, 4 warnings in 63.82s (0:01:03)
```

Les 8 échecs étaient attendus : 3 dans `test_ci.py` (le `ci.yml` du sprint 1 pas encore écrit) et 5 dans `test_monitoring.py` (le code du sprint 2).

## 2. Sprint 1 : le fichier ci.yml

Votre fichier `ci.yml` (les deux jobs) :

```yaml
jobs:
  test:
    runs-on: ubuntu-latest             # une machine Linux neuve, prêtée par GitHub
    steps:
      - uses: actions/checkout@v5      # 1. récupérer le code du commit
      - uses: actions/setup-python@v6  # 2. installer Python, comme sur nos PC
        with:
          python-version: "3.11"
          cache: pip
          cache-dependency-path: TP/TP7/requirements.txt
      - run: pip install -r requirements.txt   # 3. les bibliothèques, puis le package
      - run: pip install -e .
      - run: ruff check maintai tests ui       # 4. le lint
      - run: python -m maintai.dataset         # 5. les données, puis le modèle
      - run: python -m maintai.train
      - run: pytest                            # 6. les tests
      - uses: actions/upload-artifact@v6       # 7. le modèle produit, téléchargeable depuis la page du run
        with:
          name: maintai-modele
          path: |
            TP/TP7/models/
            TP/TP7/data/sensors.csv

  image:
    needs: test                        # ne démarre que si le job test est vert
    runs-on: ubuntu-latest
    permissions:
      contents: read                   # lire le code
      packages: write                  # publier l'image sur ghcr.io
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
| lien du run (onglet Actions) | https://github.com/tid-oni/SEANCE-9-TP/actions/runs/47098654176 |
| durée | 2 min 23 s (job `test` : 1 min 12 s, puis job `image` : 1 min 04 s) |
| étape en échec | aucune |
| étapes et job « skipped » | l'étape « Publier l'image (tags v* seulement) » : normal, une pull request n'est pas un tag. Aucun job sauté. |
| tests en échec (journal de l'étape rouge) | aucun, 50 tests passés |

On a mis les sprints 1 et 2 dans la même pull request (#1), donc on n'a pas vu le run rouge prévu par l'énoncé. Avec le sprint 1 seul, ces 5 tests de `test_monitoring.py` auraient échoué (c'est ce qu'on avait en local) :

- `test_each_request_is_logged_with_its_status_and_duration`
- `test_stats_count_requests_and_server_errors`
- `test_each_prediction_is_written_to_the_log`
- `test_hotter_machines_drift_on_temperature_only`
- `test_drift_command_exit_code`

L'étape `pytest` aurait été rouge, et le job `image` aurait été « skipped » à cause de `needs: test`.

**Piège.** Avec `ci.yml` resté dans `TP/TP7/.github/workflows/`, que montre l'onglet Actions ? Pourquoi ?

Rien : aucun run, seulement la page qui propose de créer un premier workflow. GitHub ne cherche les workflows que dans `.github/workflows/` à la racine du dépôt. Un dossier `.github` rangé dans `TP/TP7/` est pour lui un dossier comme un autre, il ne le lit pas.

Pourquoi ne faut-il pas fusionner une pull request rouge ?

Parce que `main` est la version que toute l'équipe récupère. Une pull request rouge contient du code qui ne passe pas ses propres tests. En la fusionnant, on le donne à tout le monde au prochain `git pull`, et un tag posé ensuite sur `main` publierait une image cassée. Si on fusionne quand même, la CI ne sert plus à rien.

## 3. Sprint 2 : surveiller

Trois lignes de `docker compose logs api` :

```
api-1  | 2026-12-03 11:36:50,484 INFO GET /health 200 4.6 ms
api-1  | 2026-12-03 11:37:16,164 INFO POST /v1/predict 401 5.2 ms
api-1  | 2026-12-03 11:56:16,125 INFO POST /v1/predict 200 42.6 ms
```

Une ligne par requête : la méthode, le chemin, le code de réponse et la durée. Le 401 vient d'un premier essai envoyé sans la bonne clé.

Réponse de `GET /stats` après vos essais :

```
{"requests":102,"errors":0,"mean_latency_ms":54.8,"by_status":{"200":101,"401":1}}
```

102 requêtes : le `/health`, l'essai refusé (401) et les 100 prédictions. `errors` reste à 0, car un 401 est une erreur du client et pas une panne du serveur : seuls les codes 5xx comptent.

| Relevés envoyés | Commande | Sortie de `python -m maintai.drift` (variable, écart) | Code de sortie |
|---|---|---|---|
| normaux | `simulate --key ...` | `temperature_c` 0.02 · `vibration_mm_s` 0.06 · `load_pct` 0.02 · `runtime_hours` 0.12 → « Pas de dérive. » | 0 |
| puis plus chauds | `simulate --key ... --hotter 15 --seed 2` | `temperature_c` **0.76 DÉRIVE** · `vibration_mm_s` 0.03 · `load_pct` 0.04 · `runtime_hours` 0.13 | 1 |

Seule la température dérive, comme prévu. L'écart n'est que de 0,76 et pas de 1,5, parce que le journal mélange les 50 relevés normaux et les 50 relevés chauds : la moyenne ne monte que d'environ 7,5 °C. On remarque aussi que les machines plus chaudes déclenchent presque deux fois plus d'alertes (19 contre 10 pour 50 relevés).

Le run de la pull request après le sprint 2 : lien, durée, résultat.

C'est le même run que plus haut, puisque les deux sprints sont dans la même pull request (https://github.com/tid-oni/SEANCE-9-TP/pull/1) : https://github.com/tid-oni/SEANCE-9-TP/actions/runs/47098654176, 2 min 23 s, vert. La pull request a ensuite été fusionnée dans `main`.

## 4. Sprint 3 : publier et déployer

Le nom complet de l'image publiée (dernière ligne de l'étape « Publier l'image ») :

```
Image publiée : ghcr.io/tid-oni/maintai:v0.5.0
```

Le premier essai de publication a échoué à la toute fin (`error from registry: denied`). Le paquet `maintai` existait déjà sur ghcr.io, rattaché à un autre de nos dépôts, et le jeton de la CI n'avait pas le droit d'y écrire. Après avoir ajouté `SEANCE-9-TP` avec le rôle « Write » dans « Manage Actions access », on a relancé le job et l'image a été publiée.

Sur le PC de déploiement (prénom du membre : Sahia Abdelali), sortie de `docker compose ps` :

```
NAME                 IMAGE                            COMMAND                  SERVICE   CREATED         STATUS         PORTS
maintai-prod-api-1   ghcr.io/tid-oni/maintai:v0.5.0   "uvicorn maintai.api…"   api       5 seconds ago   Up 4 seconds   0.0.0.0:8000->8000/tcp, [::]:8000->8000/tcp
maintai-prod-ui-1    ghcr.io/tid-oni/maintai:v0.5.0   "python -m streamlit…"   ui        4 seconds ago   Up 3 seconds   0.0.0.0:8501->8501/tcp, [::]:8501->8501/tcp
```

| Essai, depuis un **autre** PC | Adresse utilisée | Réponse |
|---|---|---|
| `GET /health` | `http://172.20.10.7:8000/health` | `{"status":"ok","model_loaded":true}` |
| l'interface Streamlit | `http://172.20.10.7:8501` | la page répond (HTTP 200) |
| `simulate --url ... --hotter 15` | `http://172.20.10.7:8000` | `50 relevés envoyés à http://172.20.10.7:8000 : 16 alertes` |

À noter : ces essais ont été faits depuis le PC de déploiement lui-même, en passant par son adresse Wi-Fi (172.20.10.7) et pas par `localhost`. Ça montre que l'API répond sur le réseau, mais pas qu'un autre PC peut l'atteindre (pare-feu, isolation du Wi-Fi).

Sortie de `docker compose exec api python -m maintai.drift` sur le PC de déploiement :

```
50 relevés reçus, comparés à 5000 relevés d'entraînement
  temperature_c    écart  1.48   DÉRIVE
  vibration_mm_s   écart  0.06   ok
  load_pct         écart  0.02   ok
  runtime_hours    écart  0.12   ok
Dérive sur : temperature_c. Vérifiez les capteurs, puis réentraînez si besoin.
```

Code de sortie : 1. Côté API, `/stats` donnait `{"requests":52,"errors":0,"mean_latency_ms":6.4,"by_status":{"200":52}}`.

Pourquoi l'écart de `temperature_c` est-il plus grand ici qu'au sprint 2, pour des relevés aussi chauds ?

Parce que le journal n'est pas le même. Au sprint 2, `logs/predictions.jsonl` contenait 50 relevés normaux puis 50 relevés chauds : la moyenne ne montait que de 7,5 °C environ, soit un écart de 0,76. Sur le PC de déploiement, le journal est neuf et ne contient que les 50 relevés chauds : la moyenne monte de tout le +15 °C, soit à peu près 1,5 écart-type (σ ≈ 10 °C), d'où 1,48.

Mise à jour puis retour arrière :

| Étape | Valeur de `MAINTAI_IMAGE` | Version affichée dans `/docs` | Durée |
|---|---|---|---|
| version 1 | `ghcr.io/tid-oni/maintai:v0.5.0` | 0.5.0 | déploiement initial, non chronométré |
| version 2 | `ghcr.io/tid-oni/maintai:v0.5.1` | pas encore fait | |
| retour arrière | `ghcr.io/tid-oni/maintai:v0.5.0` | pas encore fait | |

La version 0.5.1 est prête : `__version__` passe à `0.5.1` dans la pull request #2 (https://github.com/tid-oni/SEANCE-9-TP/pull/2), et sa CI est verte. Elle n'était pas encore fusionnée ni publiée au moment du rendu, donc la mise à jour et le retour arrière restent à faire. Le principe : mettre `v0.5.1` dans `MAINTAI_IMAGE`, lancer `docker compose up -d` et vérifier la version dans `/docs`, puis remettre `v0.5.0` et relancer.

Que faut-il sur le PC de déploiement ? Qu'est-ce qui n'y est **pas** ?

Il faut Docker Desktop et un seul dossier, `maintai-prod`, avec `compose.yaml`, le `.env` (`MAINTAI_IMAGE` et la clé) et l'artefact de la CI dézippé (`models/` et `data/sensors.csv`). Le dossier `logs/` est créé par le conteneur.

Il n'y a **pas** Python, pas d'environnement virtuel, pas le code source, pas Git, et on n'y entraîne rien. L'image ne contient ni le modèle, ni les données, ni la clé : tout ça arrive au lancement, par les volumes et le `.env`.

## 5. Comparaison : MLflow + Docker + GitHub Actions, Kubeflow, Azure ML

Une page au plus. Complétez le tableau avec la démonstration et vos lectures.

| Critère | Notre chaîne (MLflow, DVC, Docker, Actions) | Kubeflow | Azure ML |
|---|---|---|---|
| Où ça tourne | nos PC, les machines de GitHub Actions, le registre ghcr.io | un cluster Kubernetes (dans le cloud ou chez soi) | le cloud Microsoft Azure |
| Ce qu'il faut installer ou payer | des outils libres et gratuits ; Actions est gratuit pour un dépôt public | gratuit, mais il faut un cluster Kubernetes et quelqu'un pour l'installer et le maintenir | rien à installer, mais un abonnement Azure : on paie le calcul (machines, points de terminaison) |
| Suivi des expériences | MLflow, en local (`mlflow.db`) | les runs de Kubeflow Pipelines (paramètres, métriques, artefacts) | intégré à l'espace de travail, compatible MLflow |
| Pipeline d'entraînement planifié | pas vraiment : on entraîne à la main ou dans la CI ; DVC versionne les données | Kubeflow Pipelines, avec des runs récurrents | les pipelines Azure ML, avec des planifications |
| Mise en service du modèle | une image Docker et `docker compose` sur un PC | KServe sur le cluster, avec montée en charge automatique | des points de terminaison gérés, en ligne ou par lots |
| Surveillance | le journal, `/stats` et `python -m maintai.drift`, lancé à la main | rien de prêt pour la dérive : on ajoute Prometheus et Grafana | une surveillance des modèles intégrée (dont la dérive), avec Azure Monitor |
| Quand ça vaut la complexité | un modèle, une petite équipe, quelques utilisateurs : maintenant | beaucoup de modèles et d'équipes, Kubernetes déjà en place, données qui doivent rester chez soi | entreprise déjà sur Azure, besoin de monter en charge sans équipe d'exploitation |

Pour MaintAI aujourd'hui, que recommandez-vous, et à partir de quand changeriez-vous d'avis ?

On garde notre chaîne. MaintAI, c'est un seul modèle, un petit jeu de données et un seul PC de déploiement : tout tient dans un dépôt, ne coûte rien, et toute l'équipe comprend chaque étape. Kubeflow ou Azure ML nous demanderaient plus de temps d'installation que le projet entier.

On changerait d'avis si on devait réentraîner souvent plusieurs modèles, servir beaucoup d'utilisateurs avec une vraie disponibilité, ou surveiller la dérive en continu plutôt qu'à la main. Ce serait Azure ML si l'entreprise est déjà sur Azure, et Kubeflow si elle a déjà Kubernetes et veut garder ses données chez elle.

## 6. Décision : l'ADR 006

Dans `docs/adr/006-deploiement.md` : comment l'image et le modèle arrivent sur le PC de déploiement, et comment revenir en arrière. Résumez en deux phrases :

L'image est publiée par la CI sur `ghcr.io/tid-oni/maintai:<tag>` à chaque tag `v*`, une fois les tests verts, et le PC de déploiement la télécharge. Le modèle et les données arrivent à part, par l'artefact `maintai-modele` du même run. Pour revenir en arrière, on remet l'ancien tag dans `MAINTAI_IMAGE` (`.env`) et on relance `docker compose up -d`.

## 7. Questions de compréhension

1. Intégration continue : que vérifie-t-elle, et que ne vérifie-t-elle pas ?
   Sur une machine neuve, à chaque push et à chaque pull request, elle vérifie que le projet s'installe, que `ruff` ne trouve rien, que le modèle s'entraîne, que les tests passent et que l'image se construit. Elle ne vérifie pas que le modèle est bon sur de vraies données, ni ce que nos tests ne couvrent pas, ni que le déploiement marche sur le PC cible (réseau, pare-feu, `.env`, droits sur ghcr.io).
2. Pourquoi l'image n'est-elle publiée que pour un tag `v*`, et pas à chaque push ?
   Un tag, c'est une version qu'on choisit de livrer et qui porte un nom stable : on sait ce qui tourne, et on peut y revenir. Publier à chaque push remplirait le registre d'images intermédiaires, et on ne saurait plus laquelle est déployée.
3. Le mot de passe de ghcr.io n'apparaît nulle part dans `ci.yml`. D'où vient-il ?
   De `secrets.GITHUB_TOKEN`, un jeton que GitHub crée automatiquement pour chaque run et qui expire à la fin du job. Ses droits sont ceux qu'on donne dans `permissions:` : ici `packages: write` pour publier l'image.
4. `/health` répond `ok` mais les prédictions sont fausses. Lequel des trois niveaux de surveillance peut le voir ?
   Seulement le troisième, celui du modèle (`logs/predictions.jsonl` et `python -m maintai.drift`). Le service répond et les requêtes renvoient 200, donc les niveaux 1 et 2 ne voient rien. Et même le niveau 3 ne le voit qu'indirectement : la dérive signale que les entrées ont changé, mais pour prouver que les prédictions sont fausses, il faut les comparer aux vraies pannes.

## 8. Le rendu Git

- Lien de la pull request : https://github.com/tid-oni/SEANCE-9-TP/pull/1
- La CI est verte sur la pull request : oui
- Le tag `tp7` existe sur GitHub : non (seul le tag de version `v0.5.0` a été posé)
- `git status` avant le commit : `.env`, `models/`, `logs/` ou `data/*.csv` apparaissaient-ils ? non, ils sont tous dans le `.gitignore`

## 9. Ce qui reste flou

- Le refus `denied` de ghcr.io : on a compris qu'il venait d'un paquet déjà rattaché à un autre dépôt, mais pas comment savoir à l'avance à quel dépôt un paquet est rattaché, ni comment le détacher proprement.
- La dérive ne compare que les moyennes. Si les relevés devenaient beaucoup plus dispersés sans que la moyenne bouge, `maintai.drift` ne verrait rien. On ne sait pas quel test utiliser dans ce cas.
- Rien ne lie l'image et le modèle : on pourrait déployer l'image `v0.5.1` avec le modèle de `v0.5.0` sans s'en rendre compte. On se demande s'il faudrait vérifier la version du modèle au démarrage de l'API.
