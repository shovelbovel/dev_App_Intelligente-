# Compte rendu · TP10 : MaintAI 1.0, mesuré, expliqué, documenté

**Groupe :** G1 ·  **Membres :**  Hibatallah BAETOUTY  ·  **Date :** 24/12/2026  ·  **Heure :** 12:30

> Remplissez chaque partie dans ce fichier, puis rendez-le avec la pull request du TP10.
> Collez les sorties du terminal entre les lignes ``` (trois accents graves).
> Quand une partie demande une **prédiction**, écrivez-la **avant** d'exécuter, et ne la corrigez pas ensuite.

---

## 1. Mise en place (dans `TP/TP10`)

Dernière ligne de `python -m pytest` avant d'écrire le moindre code :

```
27 failed, 106 passed, 4 warnings in 12.01s
```

## 2. Sprint 1 : mesurer, puis choisir le seuil par le coût

**Prédiction.** Avec une panne ratée à 10 000 DH et une fausse alerte à 1 500 DH, le seuil le moins cher sera-t-il plus haut ou plus bas que 0,3 ? Pourquoi ?

Je m'attends à un seuil inférieur à 0,3. Les deux erreurs n'ont pas du tout le même prix : une panne non détectée revient à 10 000 DH, une fausse alerte à 1 500 DH, soit un rapport d'environ 6,7. Mieux vaut donc quelques contrôles inutiles qu'une panne manquée, ce qui revient à abaisser le seuil. Le calcul donne un point d'équilibre à 1 500 / 11 500 ≈ 0,13 : au-delà de cette probabilité, alerter est rentable. Le seuil mesuré devrait se situer dans ces eaux-là.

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

| | Seuil 0,3 (avant) | Meilleur F1 | Le moins cher |
|---|---|---|---|
| seuil | 0,30 | 0,35 | 0,15 |
| rappel / précision | 0,750 / 0,622 | 0,721 / 0,649 | 0,875 / 0,500 |
| coût pour 1 000 relevés (DH) | 433 000 | 459 500 | 348 500 |

Pourquoi le seuil du meilleur F1 n'est-il pas le moins cher ?

Parce que le F1 ignore les prix. Il combine rappel et précision en leur donnant le même poids, comme si manquer une panne et déranger l'équipe pour rien étaient équivalents. Avec les coûts de l'atelier, le calcul change : descendre de 0,35 à 0,15 ajoute 66 fausses alertes, soit 66 × 1 500 = 99 000 DH, mais supprime 21 pannes ratées, soit 21 × 10 000 = 210 000 DH. Le bilan est une économie de 111 000 DH, même si le F1 recule de 0,683 à 0,636.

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

Les deux méthodes donnent le même classement : d'abord la vibration, ensuite la température, puis la charge, et enfin les heures de fonctionnement. Seule nuance : avec la permutation, température (0,171) et charge (0,162) se tiennent de très près.

Ce classement correspond bien à la règle de `maintai/dataset.py`, mais on ne le voit pas en comparant directement ses nombres, puisque chacun est exprimé dans l'unité de sa variable. Pour les rendre comparables, on multiplie chaque nombre par l'écart-type de la variable concernée :

| Variable | Dans la règle | × écart-type | = effet attendu | Coefficient du modèle |
|---|---|---|---|---|
| vibration | 0,6 | 2,12 | 1,27 | 2,164 |
| température | 0,08 | 10 | 0,80 | 1,370 |
| charge | 0,03 | 23,1 | 0,69 | 1,248 |
| heures | 0,00008 | 5 774 | 0,46 | 0,718 |

Les deux dernières colonnes diffèrent en valeur, ce qui est normal : le modèle raisonne en logit, pas dans l'échelle de la règle. Le classement, lui, est identique.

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

« Le modèle estime à 74 % le risque de panne sur cette machine. La cause principale est sa température (78 °C), suivie de sa vibration (4,5 mm/s) : ce sont les deux points à contrôler en premier. »

Contrôle du calcul : −3,728 + 2,487 + 1,506 + 0,514 + 0,246 = 1,025, puis 1 / (1 + e^(−1,025)) = 0,736, soit la probabilité renvoyée par l'API. On remarque aussi que la température passe ici devant la vibration, alors que la vibration domine sur l'ensemble des données : ce qui est vrai pour le modèle en général ne l'est pas forcément pour une alerte précise.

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

| Niveau | Fichiers |
|---|---|
| données (colonnes attendues, fichier refusé, découpage stratifié) | `test_data.py` |
| modèle (meilleur que la baseline, qualité minimale, direction, invariance, explications) | `test_train.py`, `test_tracking.py`, `test_evaluation.py`, `test_explain.py`, `test_comportement.py` |
| API (une requête HTTP, son code et sa réponse : 200, 401, 403, 422, 503) | `test_api.py`, `test_security.py`, `test_explain_api.py`, `test_assistant_api.py`, `test_monitoring.py` |
| client et interface (le client Python, l'application Streamlit) | `test_client.py`, `test_cli.py`, `test_ui.py` |
| RAG et LLM (recherche, réponses citées, injections, avec un faux LLM) | `test_llm.py`, `test_rag.py`, `test_answer.py`, `test_securite_rag.py`, `test_assistant_api.py` |
| livraison (paquet, Docker, CI, fiche du modèle) | `test_package.py`, `test_docker.py`, `test_ci.py`, `test_model_card.py` |

La fiche `docs/model_card.md` est remplie (`tests/test_model_card.py` passe) : **oui**.

Dernière ligne de `python -m pytest` à la fin : `133 passed`.

Le tag `v1.0.0` et l'image publiée sur `ghcr.io` (lien) :

(à compléter après le `git push --tags`)

## 5. Décision : l'ADR 009 « le seuil par le coût »

Copiez `docs/adr/000-modele.md` en `docs/adr/009-seuil-par-le-cout.md`. Les coûts retenus, le seuil choisi, ce qu'il coûte et ce qu'il change pour l'atelier (nombre d'alertes, pannes encore ratées).

La version complète se trouve dans `docs/adr/009-seuil-par-le-cout.md`. Les points essentiels :

- les prix utilisés : 10 000 DH par panne ratée et 1 500 DH par fausse alerte ;
- le seuil adopté : **0,15**, qui remplace 0,30 ;
- la dépense pour 1 000 relevés : elle passe de 433 000 DH à 348 500 DH ;
- l'effet sur l'atelier : les alertes montent de 164 à 238, et les pannes ratées descendent de 34 à 17.

## 6. Questions de compréhension

1. Le modèle a une exactitude de 0,864, exactement comme la méthode qui ne prédit jamais de panne. Est-il inutile ?

   Non, c'est l'exactitude qui est un mauvais indicateur ici. Comme 86,4 % des machines du test sont saines, il suffit de toujours répondre « pas de panne » pour obtenir 0,864, tout en manquant les 136 pannes. Le modèle, au seuil 0,15, en détecte 119. L'égalité des scores est une coïncidence : ses 119 détections correctes sont annulées par ses 119 fausses alertes. En argent, l'écart est net : 1 360 000 DH si l'on ne prédit rien, 348 500 DH avec le modèle.

2. Un collègue propose le seuil 0,5 « parce que c'est le milieu ». Que lui répondez-vous, chiffres à l'appui ?

   Que le milieu n'a de sens que si les deux erreurs ont le même prix, ce qui n'est pas le cas ici. À 0,5, la facture atteint 622 000 DH pour 1 000 relevés ; à 0,15, elle est de 348 500 DH, donc 273 500 DH de moins. Côté pannes, 58 sur 136 passent inaperçues à 0,5, contre 17 à 0,15. L'exactitude est pourtant plus élevée à 0,5 (0,914 contre 0,864), ce qui confirme qu'il ne faut pas s'y fier pour choisir.

3. Pour ce modèle, base + contributions = logit. Pourquoi ce calcul exact ne marcherait-il pas tel quel pour une forêt aléatoire ?

   Le calcul repose sur la forme de la régression logistique : une somme dans laquelle chaque variable apporte son coefficient × sa valeur standardisée, indépendamment des autres. Une forêt aléatoire n'a pas cette forme. Elle combine les votes de 200 arbres faits de conditions « si… alors… », sans coefficient ni intercept à lire. De plus, les variables y interagissent : une vibration de 6 peut peser lourd si la machine est chaude, et presque rien si elle est froide. Pour répartir la prédiction entre les variables, il faut une méthode adaptée à ces interactions, par exemple TreeSHAP.

4. Un test de comportement échoue après un nouvel entraînement, alors que tous les tests unitaires passent. Que s'est-il probablement passé ?

   Le problème vient très probablement des données d'entraînement, et non du code, qui est resté le même. Des colonnes interverties, une unité erronée, de mauvaises étiquettes ou un nombre de pannes trop faible suffisent pour que le modèle apprenne une relation contraire au bon sens, du type « une machine qui vibre plus est moins à risque ». Les tests unitaires ne le voient pas : ils contrôlent les calculs des fonctions, pas la logique de ce qui a été appris. La bonne réaction est de bloquer la livraison, puis de comparer le `data_md5` enregistré dans MLflow à celui du run précédent.


## 7. Le rendu Git

Branche, commits, lien de la pull request, état de la CI (verte ?), tag :

(à compléter : branche `tp10`, lien de la pull request, état de la CI, tag `v1.0.0`)

## 8. Ce qui reste flou

(à compléter personnellement)
