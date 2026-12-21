# Choix du modèle — DelayWatch

Comparaison des modèles et des baselines (séance 3), sur les **vraies données DataCo**.
Exécution du 14/12/2026 (`dvc repro`), version du modèle `0.1.0+72440eaa`, données
d'entraînement `data_md5 = 72440eaa8564ec516bd0f6189a941718`. Tous les chiffres ci-dessous
viennent de `models/classifier_info.json`, `models/regressor_info.json`,
`reports/metrics.json` et `reports/acceptance.json` ; deux exécutions successives ont donné
des résultats identiques (graine 42).

> **Mise à jour du 20/12/2026** : pipeline rejoué sur une autre machine. Les modèles retenus et
> les critères d'acceptation donnent exactement les mêmes chiffres. Seules les lignes XGBoost
> ont changé légèrement (cause probable, non vérifiée : une version différente de la
> bibliothèque) ; les tableaux ci-dessous contiennent les nouvelles valeurs. Le choix des
> modèles, fait sur la validation, reste le même.

## 1. Protocole

- Découpage temporel par date de commande : entraînement 2015–2016 (39 950 commandes),
  validation S1 2017 (9 876), test 01/07/2017–31/01/2018 (13 071).
- Échelle de complexité : baselines → régression logistique → forêt aléatoire → XGBoost,
  chaque modèle dans un `Pipeline` (garde anti-fuite → préprocesseur → modèle). 8
  configurations par variante (grille de `params.yaml`).
- Choix du modèle et du seuil sur la **validation uniquement** ; le test n'est lu qu'une
  fois, par `evaluate`.
- Deux seuils, tous deux choisis sur la validation :
  - **opérationnel** (API, interface) : meilleur F1 parmi les seuils de précision ≥ 0,70
    (`max_f1_min_precision`, décision du groupe en phase 2) ;
  - **référence** (définition de l'étude, critères d'acceptation) : meilleur F1
    (`max_f1_on_val`).

  Pourquoi deux seuils : sur DataCo, environ 57 % des commandes sont en retard. Le meilleur
  F1 est atteint en alertant presque tout (98 à 100 % des commandes, F1 ≈ 0,72) : c'est la
  baseline « tout en retard » que l'étude (§5) juge inutilisable. Le seuil opérationnel
  impose une précision minimale pour que les alertes restent exploitables.

## 2. Ce que montrent les données (phase 1)

- Le délai promis est **entièrement déterminé** par le mode : Same Day → 0 jour, First Class
  → 1, Second Class → 2, Standard Class → 4.
- Le taux de retard dépend presque uniquement du mode (entraînement) : First Class 100 %,
  Second Class ≈ 80 %, Same Day ≈ 43–52 %, Standard Class ≈ 40 %, quasi identique d'un
  marché à l'autre.
- Le clustering K-means des 20 couples marché × mode (entraînement) retrouve exactement
  **4 groupes = les 4 modes** (k = 4, silhouette 0,726) : le marché n'apporte pas de
  segmentation supplémentaire.
- Importance globale (variante A, modèle retenu) : `shipping_mode` 0,138 et
  `scheduled_days` 0,071, toutes les autres variables < 0,006.

## 3. Variante A (validation de la commande)

### Validation

| Modèle | Seuil op. | F1 | Précision | Rappel | Alertes | ROC-AUC | F1 au seuil de réf. |
|---|---|---|---|---|---|---|---|
| Baseline « tout en retard » | — | 0,7234 | 0,5666 | 1,0000 | 100 % | 0,500 | 0,7234 |
| Baseline taux mode × marché | 0,40 | 0,6956 | 0,7421 | 0,6546 | 50,0 % | 0,7405 | 0,7234 |
| Baseline taux mode × marché, seuil 0,5 | 0,50 | 0,6791 | 0,8377 | 0,5709 | 38,6 % | 0,7405 | — |
| Régression logistique (alpha = 10) | 0,41 | 0,6992 | 0,7336 | 0,6678 | 51,6 % | 0,7391 | 0,7237 |
| Forêt aléatoire (200 arbres, prof. 20, feuilles ≥ 10) | 0,42 | **0,6996** | 0,7117 | 0,6878 | 54,8 % | 0,7415 | 0,7237 |
| XGBoost (300 arbres, prof. 4, lr 0,05) | 0,42 | 0,6968 | 0,7211 | 0,6741 | 53,0 % | 0,7396 | 0,7235 |

(Meilleure configuration de chaque famille ; toutes les configurations sont dans
`models/classifier_info.json`. Écart entre les 8 configurations : F1 de 0,6884 à 0,6996.)

### Test (évaluation unique)

| Modèle | Seuil | F1 | Précision | Rappel | Alertes | ROC-AUC | Retards manqués | Fausses alertes |
|---|---|---|---|---|---|---|---|---|
| Baseline « tout en retard » | — | 0,7307 | 0,5756 | 1,0000 | 100 % | 0,500 | 0 | 5 547 |
| Baseline taux mode × marché | 0,40 | 0,7307 | 0,5756 | 1,0000 | 100 % | 0,7477 | 0 | 5 547 |
| Baseline taux mode × marché, seuil 0,5 | 0,50 | 0,6715 | 0,8897 | 0,5392 | 34,9 % | 0,7477 | 3 467 | 503 |
| Régression logistique | 0,41 | 0,7098 | 0,7248 | 0,6955 | 55,2 % | 0,7492 | 2 291 | 1 987 |
| **Forêt aléatoire (retenue)** | 0,42 | 0,7148 | 0,6930 | 0,7379 | 61,3 % | 0,7473 | 1 972 | 2 459 |
| XGBoost | 0,42 | 0,7156 | 0,6818 | 0,7529 | 63,6 % | 0,7450 | 1 859 | 2 644 |
| Forêt aléatoire au seuil de réf. (0,34) | 0,34 | 0,7313 | 0,5774 | 0,9969 | 99,4 % | 0,7473 | — | — |

Remarque : au seuil opérationnel appris sur la validation (0,40), la baseline mode × marché
alerte **toutes** les commandes du test. Les taux appris pour Standard Class (0,395 à
0,404 selon le marché) sont juste au-dessus ou au-dessous de 0,40, et les marchés du test
(Europe, Asie-Pacifique) sont au-dessus. Le seuil de cette baseline est donc fragile.

### Choix

**Forêt aléatoire** (`n_estimators=200, max_depth=20, min_samples_leaf=10`), seuil
opérationnel **0,42**, choisie sur le F1 de validation au seuil opérationnel. L'avance sur
la régression logistique (0,6996 contre 0,6992) est négligeable : les trois familles ont
le même pouvoir de séparation (ROC-AUC 0,74–0,75), égal à celui de la baseline mode ×
marché. Les modèles **n'apprennent rien au-delà du mode d'expédition** ; une régression
logistique serait aussi défendable et plus simple à expliquer.

## 4. Variante B (expédition) — fuite de la cible

⚠️ Sur DataCo, le délai de préparation (expédition − commande) est égal au délai de
livraison réel sur 97,42 % des lignes : la variante B reçoit la cible déguisée. Variante
conservée par décision du groupe ; ses scores **ne mesurent pas un vrai gain
d'information** (ADR 001).

| Modèle (test) | Seuil | F1 | Précision | Rappel | ROC-AUC |
|---|---|---|---|---|---|
| Règle « préparation > 2 j » | — | 0,6534 | 0,6244 | 0,6853 | 0,5631 |
| **Régression logistique (alpha = 10, retenue)** | 0,43 | 0,9780 | 0,9694 | 0,9867 | 0,9986 |
| Forêt aléatoire | 0,51 | 0,9730 | 0,9978 | 0,9495 | 0,9983 |
| XGBoost | 0,25 | 0,9778 | 0,9585 | 0,9979 | 0,9984 |

En validation, les 8 configurations donnent un F1 de 0,9771 à 0,9779. La règle de l'étude
(« préparation > 2 jours ») fait moins bien que les modèles parce qu'elle ignore le délai
promis ; « préparation > délai promis » reproduirait la cible sur 97,42 % des lignes.
Variables les plus importantes : `prep_days` puis `scheduled_days`, ce qui confirme la fuite.

## 5. Régression du retard (jours)

| Modèle | MAE validation | MAE test | Biais test |
|---|---|---|---|
| **Baseline retard moyen par mode** | 0,9801 | **0,9823** | +0,004 |
| Régression linéaire (retenue) | 0,9880 | 0,9940 | +0,004 |
| XGBoost (300 arbres, prof. 4) | 0,9971 | 1,0063 | +0,042 |

Variables de la variante A seulement (la variante B contiendrait la cible). Aucun modèle ne
bat la baseline par mode : le retard en jours, comme le retard binaire, ne dépend en
pratique que du mode.

## 6. Critères d'acceptation (test, `reports/acceptance.json`)

| Critère | Valeur (seuil de réf.) | Valeur (seuil op.) | Cible | Résultat |
|---|---|---|---|---|
| Variante A : F1 ≥ 0,75 | 0,7313 | 0,7148 | ≥ 0,75 | ❌ |
| Variante A : gain ≥ +0,05 sur la baseline mode × marché | +0,0006 | −0,0159 | ≥ +0,05 | ❌ |
| Régression : MAE ≤ 1,5 j et < baseline | 0,9940 (baseline 0,9823) | — | ≤ 1,5 et < baseline | ❌ (seuil de 1,5 j atteint, baseline non battue) |
| Variante B : F1 ≥ 0,80 et > A | 0,9780 | 0,9780 | ≥ 0,80 | ✅ mais **non valide** (fuite) |

Les critères n'ont pas été modifiés. Les échecs viennent des données : l'information
disponible à la validation de la commande se résume au mode d'expédition, qui fixe à la fois
le délai promis et le taux de retard.

## 7. Limites observées

- **Marchés par blocs de temps** : les commandes de chaque marché sont concentrées sur
  certaines périodes. Le test (S2 2017–janv. 2018) ne contient que **Europe (7 691
  commandes) et Asie-Pacifique (5 380)** ; LATAM, USCA et Afrique en sont absents. L'analyse
  par marché du test ne couvre donc que ces deux marchés (F1 variante A : Europe 0,7105,
  Asie-Pacifique 0,7207).
- Dérive des catégories : 21 catégories du T4 2017–janv. 2018 sont absentes de
  l'entraînement (encodage « inconnu » ignoré).
- Explications : contributions en log-odds (logistique, XGBoost) ou en probabilité (forêt)
  — les ordres de grandeur ne se comparent pas d'une famille à l'autre.
