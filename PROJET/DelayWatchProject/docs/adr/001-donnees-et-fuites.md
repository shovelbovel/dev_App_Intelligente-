# ADR 001 · Données, colonnes exclues et fuite de la variante B

**Statut :** accepté · **Date :** 14/12/2026

## Contexte

Le CSV DataCo (180 519 lignes, 53 colonnes) contient des données personnelles et des
colonnes connues seulement **après** la livraison. Utiliser ces dernières donnerait de très
bons scores, inutilisables en réalité : au moment de prédire, elles n'existent pas encore.

## Décision 1 · Colonnes exclues dès l'ingestion

| Groupe | Colonnes | Traitement |
|---|---|---|
| Fuite de la cible | `Days for shipping (real)`, `Delivery Status`, `Late_delivery_risk` | Servent à construire les cibles ou à filtrer, jamais en entrée |
| Données personnelles | 15 colonnes (noms, e-mail, mot de passe, adresse, coordonnées…) | Supprimées avant toute écriture dans `data/processed/` et tout versionnage DVC |
| Géographie fine | `Customer Country`, `Order City`, `Order State` | Supprimées : seuls marché, région et pays sont gardés |
| Résultat financier et statut | bénéfices, `Order Status` | Exclues des entrées (étude §4.1) |

L'année de commande est calculée mais n'est pas une entrée : le modèle ne doit pas
apprendre une période passée.

Trois protections, chacune testée :
- `LeakageGuard`, en tête de chaque pipeline, refuse toute colonne interdite ;
- le schéma de l'API refuse tout champ inconnu (`extra="forbid"`, HTTP 422) ;
- `tests/test_schema_no_leak.py` vérifie le schéma, les refus et les journaux.

## Décision 2 · Commandes annulées retirées

Une commande annulée n'est jamais livrée : son étiquette de retard n'a pas de sens.
2 855 commandes (7 754 lignes) sont retirées. Il reste **62 897 commandes**, dont 57,31 % en
retard.

## Décision 3 · Variante B conservée malgré sa fuite

La variante B ajoute le délai de préparation (expédition − commande). Vérification sur les
vraies données (`reports/exploration_summary.json`) :

| Vérification | Lignes concernées |
|---|---|
| Délai de préparation = délai réel de livraison (toutes les lignes) | **97,42 %** |
| « préparation > délai promis » donne exactement la cible (hors annulées) | **97,42 %** |
| Même règle, toutes les lignes | 95,19 % |

Dans DataCo, la date d'expédition contient donc déjà le délai réel : **la réponse est dans la
question**. Le groupe garde la variante B, prévue par l'étude, à trois conditions : la fuite
est écrite partout où ses scores apparaissent, son critère d'acceptation est marqué non
valide, et l'API joint un avertissement à chaque réponse en variante B.

| Option | Ce qu'elle ferait perdre |
|---|---|
| **Garder B, fuite documentée** (retenu) | La simplicité : il faut rappeler partout que ses scores ne valent rien |
| Supprimer B | Le parcours « mise à jour à l'expédition » prévu par l'étude, prêt pour de vraies dates |
| Présenter B sans avertir | L'honnêteté : F1 de 0,978 impossible à retrouver sur de vraies données |

## Conséquences

- Seule la variante A mesure la qualité réelle du système.
- Avec une vraie date d'expédition, B devrait être ré-entraînée et réévaluée avant usage.
- Le régresseur n'utilise que les variables de A, pour ne pas hériter de la fuite.
