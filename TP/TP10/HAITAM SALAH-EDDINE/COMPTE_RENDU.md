# Compte rendu · TP10 : MaintAI 1.0, mesuré, expliqué, documenté

**Groupe :** G1  ·  **Membres :** Haitam Salah-Eddine   ·  **Date :** 24/12/2026

## 1. Mise en place (dans `TP/TP10`)

Dernière ligne de `python -m pytest` avant d'écrire le moindre code :

```
27 failed, 106 passed, 4 warnings in 12.01s
```

## 2. Sprint 1 : mesurer, puis choisir le seuil par le coût

**Prédiction.** Avec une panne ratée à 10 000 DH et une fausse alerte à 1 500 DH, le seuil le moins cher sera-t-il plus haut ou plus bas que 0,3 ? Pourquoi ?

Plus bas que 0,3. Rater une panne coûte presque 7 fois plus cher qu'une fausse alerte (10 000 / 1 500 ≈ 6,7). On préfère donc alerter trop souvent que pas assez, et pour alerter plus souvent, il faut baisser le seuil. Une alerte vaut la peine dès que p dépasse 1 500 / 11 500 ≈ 0,13 : j'attends un résultat proche de cette valeur.

Vos fonctions `matrice_confusion`, `metriques`, `cout`, `meilleur_seuil` et `seuil_theorique` :

```python
def matrice_confusion(y_vrai, proba, seuil: float) -> dict:
    """Les quatre cases : vrais positifs, faux positifs, faux négatifs, vrais négatifs."""
    m = {"vp": 0, "fp": 0, "fn": 0, "vn": 0}
    for y, p in zip(y_vrai, proba, strict=True):
        alerte = p >= seuil              # la même règle que Predictor.predict
        if alerte and y == 1:
            m["vp"] += 1                 # panne vue à temps
        elif alerte:
            m["fp"] += 1                 # fausse alerte
        elif y == 1:
            m["fn"] += 1                 # panne ratée
        else:
            m["vn"] += 1                 # machine saine, pas d'alerte
    return m


def metriques(m: dict) -> dict:
    """Rappel, précision et F1 à partir de la matrice ; 0 quand la division est impossible."""
    vp, fp, fn = m["vp"], m["fp"], m["fn"]
    rappel = vp / (vp + fn) if vp + fn else 0.0              # la part des pannes que le modèle voit
    precision = vp / (vp + fp) if vp + fp else 0.0           # la part des alertes qui sont de vraies pannes
    somme = rappel + precision
    f1 = 2 * rappel * precision / somme if somme else 0.0
    return {"rappel": round(rappel, 3), "precision": round(precision, 3), "f1": round(f1, 3)}


def cout(m: dict, cout_panne: float, cout_alerte: float) -> float:
    """Une panne ratée coûte cout_panne ; une fausse alerte coûte cout_alerte."""
    return m["fn"] * cout_panne + m["fp"] * cout_alerte


def meilleur_seuil(lignes: list[dict]) -> dict:
    """Le seuil de plus faible coût ; à coût égal, le plus haut (moins d'alertes)."""
    return min(lignes, key=lambda ligne: (ligne["cout"], -ligne["seuil"]))


def seuil_theorique(cout_panne: float, cout_alerte: float) -> float:
    """Le seuil qui minimise le coût si les probabilités du modèle sont justes (bien calibrées)."""
    # Alerter vaut la peine quand p × cout_panne > (1 - p) × cout_alerte,
    # donc quand p > cout_alerte / (cout_alerte + cout_panne).
    return cout_alerte / (cout_alerte + cout_panne)
```

Sortie de `python -m maintai.evaluation` :

```
 seuil   VP   FP   FN   VN  rappel précision     F1   coût (DH)
  0.05  132  229    4  635   0.971     0.366  0.531     383,500
  0.10  125  163   11  701   0.919     0.434  0.590     354,500
  0.15  119  119   17  745   0.875     0.500  0.636     348,500  <- le moins cher
  0.20  114   96   22  768   0.838     0.543  0.659     364,000
  0.25  108   78   28  786   0.794     0.581  0.671     397,000
  0.30  102   62   34  802   0.750     0.622  0.680     433,000
  0.35   98   53   38  811   0.721     0.649  0.683     459,500
  0.40   93   47   43  817   0.684     0.664  0.674     500,500
  0.45   87   37   49  827   0.640     0.702  0.669     545,500
  0.50   78   28   58  836   0.574     0.736  0.645     622,000
  0.55   72   22   64  842   0.529     0.766  0.626     673,000
  0.60   65   18   71  846   0.478     0.783  0.594     737,000
  0.65   62   15   74  849   0.456     0.805  0.582     762,500
  0.70   55   10   81  854   0.404     0.846  0.547     825,000
  0.75   49    5   87  859   0.360     0.907  0.516     877,500
  0.80   37    4   99  860   0.272     0.902  0.418     996,000
  0.85   33    2  103  862   0.243     0.943  0.386   1,033,000
  0.90   22    1  114  863   0.162     0.957  0.277   1,141,500
  0.95   13    0  123  864   0.096     1.000  0.174   1,230,000
Seuil théorique : 0.130 ; seuil mesuré le moins cher : 0.15
Pour l'adopter : python -m maintai.train --threshold 0.15
```


|                                | Seuil 0,3 (avant) | Meilleur F1   | Le moins cher |
| ------------------------------ | ----------------- | ------------- | ------------- |
| seuil                          | 0,30              | 0,35          | 0,15          |
| rappel / précision            | 0,750 / 0,622     | 0,721 / 0,649 | 0,875 / 0,500 |
| coût pour 1 000 relevés (DH) | 433 000           | 459 500       | 348 500       |

Pourquoi le seuil du meilleur F1 n'est-il pas le moins cher ?

Le F1 fait la moyenne du rappel et de la précision : pour lui, une panne ratée et une fausse alerte ont la même gravité. Pour l'atelier, non. En passant de 0,35 à 0,15, on accepte 66 fausses alertes de plus (66 × 1 500 = 99 000 DH), mais on évite 21 pannes ratées (21 × 10 000 = 210 000 DH). On gagne 111 000 DH, alors que le F1 baisse de 0,683 à 0,636.

## 3. Sprint 2 : expliquer le modèle

Sortie de `python -m maintai.explain` :

```
Coefficients (effet d'un écart-type sur le logit) : {'temperature_c': 1.37, 'vibration_mm_s': 2.164, 'load_pct': 1.248, 'runtime_hours': 0.718}
Importance par permutation (baisse de l'average precision) : {'temperature_c': 0.171, 'vibration_mm_s': 0.519, 'load_pct': 0.162, 'runtime_hours': 0.055}
Relevé : {'temperature_c': 72.5, 'vibration_mm_s': 6.1, 'load_pct': 85.0, 'runtime_hours': 15000}
  base (relevé moyen) : -3.728
  vibration_mm_s   +3.125
  temperature_c    +1.733
  load_pct         +1.313
  runtime_hours    +0.619
  logit = +3.062  ->  probabilité 0.9553
  le modèle donne : 0.9553
```

L'ordre des variables (coefficients, puis permutation) est-il le même ? Est-il celui que vous attendiez en lisant `maintai/dataset.py` ?

Oui, l'ordre est le même avec les deux méthodes : vibration, température, charge, heures. La température et la charge sont presque à égalité par permutation (0,171 et 0,162).

C'est l'ordre attendu, à condition de ne pas lire seulement les nombres de la règle : ils dépendent de l'unité. Il faut multiplier chaque nombre par l'écart-type de sa variable :


| Variable     | Dans la règle | × écart-type | = effet attendu | Coefficient du modèle |
| ------------ | -------------- | -------------- | --------------- | ---------------------- |
| vibration    | 0,6            | 2,12           | 1,27            | 2,164                  |
| température | 0,08           | 10             | 0,80            | 1,370                  |
| charge       | 0,03           | 23,1           | 0,69            | 1,248                  |
| heures       | 0,00008        | 5 774          | 0,46            | 0,718                  |

Les valeurs ne sont pas égales, car le modèle travaille sur une autre échelle (le logit), mais l'ordre est le même.

Vos fonctions `importance_globale`, `contributions` et la route `/v1/explain` :

```python
def importance_globale(model) -> dict:
    """Le coefficient de chaque variable standardisée : l'effet d'un écart-type sur le logit."""
    coefs = model.named_steps["clf"].coef_[0]
    return {f: round(float(c), 3) for f, c in zip(FEATURES, coefs, strict=True)}


def contributions(model, releve: dict) -> dict:
    """Valeurs SHAP exactes d'un relevé, sur l'échelle du logit."""
    clf = model.named_steps["clf"]
    # Le relevé standardisé, avec le scaler du modèle et dans l'ordre de FEATURES
    z = model.named_steps["scale"].transform(pd.DataFrame([releve])[FEATURES])[0]
    contrib = {f: float(c * v) for f, c, v in zip(FEATURES, clf.coef_[0], z, strict=True)}
    base = float(clf.intercept_[0])
    logit = base + sum(contrib.values())
    probabilite = 1 / (1 + math.exp(-logit))
    # On arrondit seulement à la fin, pour ne pas fausser la somme
    triees = sorted(contrib.items(), key=lambda fv: abs(fv[1]), reverse=True)
    return {
        "base": round(base, 3),
        "contributions": {f: round(v, 3) for f, v in triees},
        "logit": round(logit, 3),
        "probabilite": round(probabilite, 4),
    }


# maintai/api/main.py
@router.post("/explain", response_model=ExplicationOut)
def explain(reading: SensorReading) -> ExplicationOut:
    """TP10 : la probabilité, et ce que chaque variable y a contribué."""
    predictor = state.get("predictor")
    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Modèle non chargé : lancez python -m maintai.train puis redémarrez l'API",
        )
    return ExplicationOut(**contributions(predictor.model, reading.model_dump()))
```

Un relevé de votre choix envoyé à `/v1/explain` (dans `/docs`), et ce que vous diriez au chef d'équipe en une phrase :

```
Envoyé :
{"temperature_c": 78, "vibration_mm_s": 4.5, "load_pct": 70, "runtime_hours": 12000}

Reçu (200) :
{"probabilite":0.736,"base":-3.728,"contributions":{"temperature_c":2.487,"vibration_mm_s":1.506,"load_pct":0.514,"runtime_hours":0.246}}

/v1/predict sur le même relevé (200) :
{"failure_probability":0.736,"alert":true,"threshold":0.15,"model_version":"2026-12-24T10:36:25Z"}
```

« Cette machine est signalée avec 74 % de risque, surtout à cause de sa température (78 °C), puis de sa vibration (4,5 mm/s) : commencez le contrôle par là. »

Vérification : −3,728 + 2,487 + 1,506 + 0,514 + 0,246 = 1,025, et 1 / (1 + e^(−1,025)) = 0,736. En général, la vibration compte le plus, mais pour cette machine c'est la température : l'explication globale et l'explication d'une alerte ne disent pas la même chose.

## 4. Sprint 3 : tester le comportement, documenter, livrer

Vos tests de `tests/test_comportement.py` :

```python
@pytest.mark.parametrize("variable", FEATURES)
def test_plus_d_usure_ne_fait_jamais_baisser_le_risque(model, variable):
    # Test de direction : une seule variable augmente, les trois autres ne bougent pas.
    use = {**NORMAL, variable: NORMAL[variable] + HAUSSES[variable]}
    assert proba(model, use) > proba(model, NORMAL)


def test_l_ordre_des_champs_ne_change_rien(model):
    # Test d'invariance : le même relevé, avec ses champs dans l'ordre inverse.
    inverse = dict(reversed(list(NORMAL.items())))
    assert list(inverse) != list(NORMAL)          # l'ordre a vraiment changé
    assert proba(model, inverse) == pytest.approx(proba(model, NORMAL))


def test_une_machine_tres_usee_declenche_une_alerte(model):
    usee = {"temperature_c": 85.0, "vibration_mm_s": 9.0, "load_pct": 95.0, "runtime_hours": 19000}
    assert proba(model, usee) >= get_settings().threshold
```

Classez les fichiers de `tests/` par niveau (un fichier peut apparaître deux fois) :


| Niveau                                                                                     | Fichiers                                                                                                |
| ------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------- |
| données (colonnes attendues, fichier refusé, découpage stratifié)                      | `test_data.py`                                                                                          |
| modèle (meilleur que la baseline, qualité minimale, direction, invariance, explications) | `test_train.py`, `test_tracking.py`, `test_evaluation.py`, `test_explain.py`, `test_comportement.py`    |
| API (une requête HTTP, son code et sa réponse : 200, 401, 403, 422, 503)                 | `test_api.py`, `test_security.py`, `test_explain_api.py`, `test_assistant_api.py`, `test_monitoring.py` |
| client et interface (le client Python, l'application Streamlit)                            | `test_client.py`, `test_cli.py`, `test_ui.py`                                                           |
| RAG et LLM (recherche, réponses citées, injections, avec un faux LLM)                    | `test_llm.py`, `test_rag.py`, `test_answer.py`, `test_securite_rag.py`, `test_assistant_api.py`         |
| livraison (paquet, Docker, CI, fiche du modèle)                                           | `test_package.py`, `test_docker.py`, `test_ci.py`, `test_model_card.py`                                 |

La fiche `docs/model_card.md` est remplie (`tests/test_model_card.py` passe) : **oui**.

Dernière ligne de `python -m pytest` à la fin :

```
133 passed, 4 warnings in 12.38s
```

Le tag `v1.0.0` et l'image publiée sur `ghcr.io` (lien) :

- Tag : [`v1.0.0`](https://github.com/Salah-Haitam/tp10/releases/tag/v1.0.0), sur le commit `184578a` de `main`
- Image : `ghcr.io/salah-haitam/maintai:v1.0.0` (https://github.com/users/Salah-Haitam/packages/container/package/maintai)
- Run qui l'a publiée : https://github.com/Salah-Haitam/tp10/actions/runs/51576634019

La première publication a échoué avec `permission_denied: write_package`. Le paquet `maintai` existait déjà (versions `v0.5.0` et `v0.5.1`, publiées depuis le dépôt `session9`), et le nouveau dépôt n'avait pas le droit d'y écrire. Il a fallu ajouter `tp10` avec le rôle Write dans « Manage Actions access », dans les réglages du paquet, puis relancer le job `image`.

## 5. Décision : l'ADR 009 « le seuil par le coût »

Copiez `docs/adr/000-modele.md` en `docs/adr/009-seuil-par-le-cout.md`. Les coûts retenus, le seuil choisi, ce qu'il coûte et ce qu'il change pour l'atelier (nombre d'alertes, pannes encore ratées).

L'ADR complet est dans `docs/adr/009-seuil-par-le-cout.md`. En résumé :

- coûts retenus : 10 000 DH pour une panne ratée, 1 500 DH pour une fausse alerte ;
- seuil choisi : **0,15**, au lieu de 0,30 ;
- coût pour 1 000 relevés : 348 500 DH, au lieu de 433 000 DH ;
- pour l'atelier : 238 alertes au lieu de 164, et 17 pannes ratées au lieu de 34.

## 6. Questions de compréhension

1. Le modèle a une exactitude de 0,864, exactement comme la méthode qui ne prédit jamais de panne. Est-il inutile ?

   Non. La méthode « jamais de panne » obtient 0,864 parce que 86,4 % des machines du test sont saines, mais elle rate les 136 pannes. Au seuil 0,15, le modèle en voit 119. Il a la même exactitude parce que ses 119 fausses alertes compensent exactement ses 119 pannes trouvées. Mais ces erreurs n'ont pas le même prix : 348 500 DH pour le modèle, 1 360 000 DH pour la méthode qui ne prédit rien.
2. Un collègue propose le seuil 0,5 « parce que c'est le milieu ». Que lui répondez-vous, chiffres à l'appui ?

   0,5 serait le bon seuil si les deux erreurs coûtaient pareil. Ici, il coûte 622 000 DH pour 1 000 relevés, contre 348 500 DH à 0,15, soit 273 500 DH de plus. Il rate 58 pannes sur 136 au lieu de 17. Il a pourtant une meilleure exactitude (0,914 contre 0,864) : encore une preuve qu'elle trompe.
3. Pour ce modèle, base + contributions = logit. Pourquoi ce calcul exact ne marcherait-il pas tel quel pour une forêt aléatoire ?

   Une régression logistique est une simple addition : chaque variable a un seul coefficient, et sa part vaut coefficient × valeur standardisée. Une forêt fait voter 200 arbres de questions « si… alors… » : elle n'a ni coefficient, ni intercept, et l'effet d'une variable dépend des autres (une vibration de 6 peut compter beaucoup sur une machine chaude et peu sur une machine froide). Il faut alors un autre algorithme, comme TreeSHAP, qui répartit la prédiction en tenant compte de ces combinaisons.
4. Un test de comportement échoue après un nouvel entraînement, alors que tous les tests unitaires passent. Que s'est-il probablement passé ?

   Le code n'a pas changé, c'est le modèle qui a changé, sans doute à cause des données : colonnes inversées, mauvaise unité, étiquettes fausses, ou trop peu de pannes. Le modèle a alors appris une relation absurde, par exemple « plus ça vibre, moins c'est risqué ». Les tests unitaires vérifient que les fonctions calculent bien, pas que le modèle a appris quelque chose de sensé. Il ne faut pas livrer ce modèle, mais comparer les données (`data_md5` dans MLflow) avec celles du run précédent.

## 7. Le rendu Git

Branche, commits, lien de la pull request, état de la CI (verte ?), tag :

- Dépôt : https://github.com/Salah-Haitam/tp10 (le projet est dans `TP/TP10`, le workflow dans `.github/workflows/ci.yml` à la racine)
- Branche : `tp10`, partie de `main`
- Commits :
  - `17359d7` Initialise le dépôt du TP10 (sur `main`)
  - `1904e12` TP10 : seuil par le coût, explications, tests de comportement et fiche du modèle
- Pull request : https://github.com/Salah-Haitam/tp10/pull/1
- CI : **verte**. Job `test` (ruff, entraînement, 133 tests) en 1 min 51 s, puis job `image` (`docker build`) en 53 s : https://github.com/Salah-Haitam/tp10/actions/runs/51574966726
- Pull request #2 : https://github.com/Salah-Haitam/tp10/pull/2. Elle ajoute ce compte rendu, poussé sur `tp10` juste après la fusion de la #1.
- Tag `v1.0.0` sur `main` (commit `184578a`). Il a publié l'image `ghcr.io/salah-haitam/maintai:v1.0.0` (voir la partie 4).

## 8. Ce qui reste flou

- **Le seuil est choisi sur les données de test.** `python -m maintai.evaluation` balaie les seuils sur les 1 000 relevés de test, puis on garde le moins cher. Le test a donc servi à régler le modèle, et le coût de 348 500 DH est sans doute un peu optimiste. Il faudrait choisir le seuil sur un jeu de validation à part, et garder le test pour la mesure finale. Je ne sais pas si l'écart serait grand ici, sachant que 0,15 est très proche du seuil théorique (0,13).
- **La calibration.** Le seuil théorique 1 500 / 11 500 ne vaut que si les probabilités du modèle sont justes. Que 0,13 et 0,15 soient proches laisse penser que le modèle est assez bien calibré, mais je ne l'ai pas vérifié (par exemple avec une courbe de calibration).
- **Les coûts sont des estimations.** Tout le choix repose sur 10 000 DH et 1 500 DH. Je ne sais pas à partir de quel changement de ces coûts le meilleur seuil bougerait, ni comment le présenter au chef d'atelier s'il n'est pas sûr de ses chiffres.
- **Expliquer n'est pas diagnostiquer.** `/v1/explain` dit comment le modèle a compté, pas quelle pièce est en cause. Je ne vois pas encore bien comment éviter qu'un technicien lise « température +2,5 » comme « le problème vient de la température ».
