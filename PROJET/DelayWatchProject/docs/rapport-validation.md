# Rapport de validation — DelayWatch

Modèle `0.1.0+72440eaa`, entraîné et évalué le 14/12/2026 sur les vraies données DataCo, puis
reproduit le 20/12/2026 puis le 23/12/2026 (après les phases 4, 5 et 7) sur une autre machine :
mêmes résultats pour les modèles retenus.
Sources des chiffres : `reports/metrics.json`, `reports/acceptance.json`,
`reports/exploration_summary.json` et [choix-modele.md](choix-modele.md).

## 1. Conclusion

**Aucun critère de performance n'est atteint de façon valide.** Trois critères échouent ; le
quatrième (variante B) réussit seulement grâce à une fuite de la cible.

- Le système classe les commandes par risque (ROC-AUC 0,747), mais **pas mieux qu'un simple
  tableau des taux de retard par mode et par marché** (0,748).
- La cause vient des données : à la validation de la commande, seul le mode d'expédition
  renseigne vraiment sur le retard.
- Le système peut servir de démonstration et d'aide au tri. Il ne justifie pas, en l'état, des
  surclassements payants automatiques.

## 2. Critères d'acceptation

Évalués sur le test, au seuil de référence, comme défini dans l'étude. Ils n'ont pas été
modifiés après coup.

| Critère | Obtenu | Cible | Résultat |
|---|---|---|---|
| Variante A : F1 (retard) | 0,7313 | ≥ 0,75 | ❌ |
| Variante A : gain sur la baseline mode × marché | +0,0006 | ≥ +0,05 | ❌ |
| Régression : erreur moyenne (MAE) | 0,994 jour | ≤ 1,5 jour **et** < 0,982 (moyenne par mode) | ❌ baseline non battue |
| Variante B : F1 (retard), supérieur à A | 0,9780 | ≥ 0,80 | ⚠️ atteint mais **non valide** (fuite) |

Critères techniques de l'étude :

| Critère | Résultat | Preuve |
|---|---|---|
| Aucune variable post-livraison ni personnelle dans l'API | ✅ | `tests/test_schema_no_leak.py` |
| API documentée, sécurisée et testée | ✅ | `/docs`, `tests/test_api.py`, `tests/test_security.py` |
| Déploiement Docker | ✅ API et base ; interface à tester | `compose.yaml`, `tests/test_docker.py` |
| Interface : risque, retard estimé, variante, version… | ⏳ phase 4 non réalisée | `ui/app.py` est vide |

## 3. Données et protocole

- 180 519 lignes, soit 65 752 commandes ; **62 897** après retrait des commandes annulées.
- 57,31 % des commandes sont en retard.
- Découpage temporel : entraînement 2015–2016 (39 950 commandes), validation S1 2017 (9 876),
  test du 01/07/2017 au 31/01/2018 (**13 071**).
- Modèles et seuils choisis sur la validation ; le test n'a servi qu'à l'évaluation finale.

Détails : [ADR 001](adr/001-donnees-et-fuites.md) et [ADR 002](adr/002-decoupage-temporel.md).

## 4. Variante A : à la validation de la commande

Résultats sur le test, au seuil opérationnel (celui de l'API) :

| Modèle | F1 | Précision | Rappel | ROC-AUC | Commandes en alerte |
|---|---|---|---|---|---|
| Baseline « tout en retard » | 0,7307 | 0,5756 | 1,0000 | 0,500 | 100 % |
| Baseline mode × marché, seuil 0,5 | 0,6715 | 0,8897 | 0,5392 | 0,7477 | 34,9 % |
| Régression logistique | 0,7098 | 0,7248 | 0,6955 | 0,7492 | 55,2 % |
| **Forêt aléatoire (retenue)** | **0,7148** | **0,6930** | **0,7379** | **0,7473** | **61,3 %** |
| XGBoost | 0,7156 | 0,6818 | 0,7529 | 0,7450 | 63,6 % |

Sur le test, XGBoost dépasse la forêt de 0,0008. Le choix n'est pas modifié : il a été fait sur
la validation (0,6996 contre 0,6968), et choisir d'après le test fausserait l'évaluation.

### Pourquoi le F1 ne suffit pas

La baseline « tout en retard » a un meilleur F1 que le modèle. Avec 57 % de retards, tout
signaler est récompensé, mais n'aide personne à décider. En nombre de commandes :

| | Forêt aléatoire (seuil 0,42) | Tout en retard |
|---|---|---|
| Retards détectés | 5 552 | 7 524 |
| Retards manqués | 1 972 | 0 |
| Fausses alertes | 2 459 | 5 547 |

Le modèle évite 3 088 fausses alertes (−56 %), mais manque 1 972 retards (26 %). Le bon choix
dépend du coût réel d'un surclassement et d'un client mécontent, absent des données.

### Pourquoi le modèle plafonne

| Mode d'expédition | Taux de retard | Délai promis |
|---|---|---|
| First Class | 100 % | 1 jour |
| Second Class | 80,0 % | 2 jours |
| Same Day | 48,4 % | 0 jour |
| Standard Class | 39,9 % | 4 jours |

D'un marché à l'autre, le taux varie seulement de 56,6 % à 57,7 %. L'importance du mode est de
0,138 et celle du délai promis, qui dépend entièrement du mode, de 0,071 ; toutes les autres
variables sont sous 0,006.

## 5. Résultats par marché

Forêt aléatoire, variante A, seuil opérationnel :

| Marché | Commandes | Retards réels | En alerte | F1 | Précision | Rappel |
|---|---|---|---|---|---|---|
| Europe | 7 691 | 57,3 % | 59,8 % | 0,7105 | 0,6954 | 0,7262 |
| Asie-Pacifique | 5 380 | 58,0 % | 63,4 % | 0,7207 | 0,6898 | 0,7544 |

Les deux marchés sont traités de façon proche. **LATAM, USCA et l'Afrique sont absents du
test** : aucune conclusion n'est possible pour eux.

## 6. Retard en jours

| Modèle | MAE (test) | Biais |
|---|---|---|
| **Moyenne par mode (baseline)** | **0,9823** | +0,004 |
| Régression linéaire (retenue) | 0,9940 | +0,004 |
| XGBoost | 1,0063 | +0,042 |

L'erreur est d'environ un jour, sous la limite de 1,5 jour, mais une simple moyenne par mode
fait légèrement mieux. Le retard affiché est donc un ordre de grandeur.

## 7. Variante B : à l'expédition

F1 de 0,978 et ROC-AUC de 0,999, **à ne pas utiliser comme preuve de qualité**. Le délai de
préparation fourni au modèle est égal au délai réel de livraison sur 97,42 % des lignes. La
variante B connaît donc presque la réponse. Voir l'[ADR 001](adr/001-donnees-et-fuites.md).

## 8. Surveillance de la dérive

Mesures du 23/12/2026, avec l'API sous Docker et le modèle `0.1.0+72440eaa`. Chaque essai
envoie des commandes avec `delaywatch/simulate.py`, puis calcule la dérive sur les dernières
prédictions avec `delaywatch/drift.py`. Les références sont `models/reference_stats.json`, calculées sur
l'entraînement (2015-2016). L'écart mesuré est |moyenne récente − moyenne de référence| /
écart-type de référence, et le seuil vaut 0,5 (`params.yaml`, ADR 006).

| Commandes envoyées | Nombre | Statut | Indicateurs au-delà de 0,5 | Plus grand écart |
|---|---|---|---|---|
| Entraînement, graines 1, 2 et 3 (sans changement) | 3 × 50 | pas de dérive (×3) | 0 | 0,24 (Same Day) |
| Validation (1er semestre 2017) | 100 | DÉRIVE | 3 (parts de marché) | 1,65 (LATAM : 20 % → 87 %) |
| Test (2e semestre 2017) | 100 | DÉRIVE | 7, plus 67 % de catégories inconnues | 1,02 (quantité totale) |
| Validation avec `--shift` (montants × 3, 50 % Same Day) | 100 | DÉRIVE | 8, plus le taux d'alerte LATAM (54 % → 82 %) | 3,89 (ventes) |

- **Pas de fausse alerte** dans les trois essais sans changement : le plus grand écart (0,24)
  reste loin du seuil. Trois essais seulement : c'est une indication, pas une mesure du taux
  de fausses alertes.
- Les alertes sur la validation et le test sont **de vraies dérives** : le découpage est
  chronologique, et la répartition des marchés change d'une période à l'autre (LATAM 20 % de
  l'entraînement, 83 % de la validation ; le test ne contient que l'Europe et l'Asie-Pacifique).
- La part de catégories inconnues détecte la dérive des catégories (ADR 002), que les seules
  moyennes ne voyaient pas.
- Le taux d'alerte par marché n'est comparé qu'à partir de 30 commandes du marché : il n'est
  donc pas évalué sur de petits échantillons.

## 9. Limites

- Données d'une entreprise fictive, arrêtées début 2018, avec des délais en jours entiers.
- Aucune information sur le transporteur, le stock, la météo ou le trafic.
- Test limité à deux marchés ; 21 catégories de produits récentes absentes de l'entraînement.
- Précision de 0,693 sur le test, juste sous le minimum de 0,70 visé sur la validation.
- La dérive est surveillée sur les entrées et le taux d'alerte, pas sur l'erreur réelle : le
  vrai retard n'est connu qu'après la livraison et ne revient pas dans le système.
- Assistant procédures : documents fictifs ; en mode génératif, la question part chez le
  fournisseur du LLM (filtre des identifiants heuristique, voir l'étude de conception §8).

## 10. Suites possibles

1. Obtenir des données plus riches : transporteur, stock, distance, événements de suivi.
2. Obtenir la vraie date de remise au transporteur, puis réévaluer la variante B.
3. Chiffrer un retard manqué et une fausse alerte, puis choisir le seuil sur ce coût.
4. Comparer en conditions réelles le modèle à la règle simple « taux par mode ».
