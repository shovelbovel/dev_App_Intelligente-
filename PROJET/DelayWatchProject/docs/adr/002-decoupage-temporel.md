# ADR 002 · Découpage temporel des données

**Statut :** accepté · **Date :** 14/12/2026

## Contexte

En service, le modèle prédit des commandes **futures** à partir d'un historique. L'évaluation
doit reproduire cette situation et montrer l'effet du temps qui passe.

## Décision

Découpage par date de commande, défini dans `params.yaml` :

| Jeu | Période | Commandes | Taux de retard | Usage |
|---|---|---|---|---|
| Entraînement | 2015–2016 | 39 950 | 57,39 % | Apprendre modèles et encodages |
| Validation | 01/01/2017 – 30/06/2017 | 9 876 | 56,66 % | Choisir modèle et seuils |
| Test | 01/07/2017 – 31/01/2018 | 13 071 | 57,56 % | Évaluer, une seule fois |

## Alternatives

| Option | Ce qu'elle ferait perdre |
|---|---|
| **Découpage temporel** (retenu) | Des marchés absents du test (voir plus bas) |
| Tirage aléatoire | Le réalisme : le modèle verrait des commandes postérieures à celles qu'il prédit, et la dérive serait cachée |
| Validation croisée temporelle | Du temps de calcul et de la lisibilité, pour des modèles déjà tous au même niveau |

## Ce que ce découpage révèle

- **Le taux de retard est stable** : de 55,0 % à 59,9 % selon le mois.
- **Les catégories de produits dérivent fortement** : d'octobre 2017 à janvier 2018,
  21 catégories sont absentes de l'entraînement et 14 catégories de l'entraînement ont
  disparu. L'encodage traite une catégorie inconnue sans erreur, mais sans information.
- **Le volume augmente** : environ 2 000 commandes par mois à partir d'octobre 2017, contre
  1 650 auparavant.
- **Les marchés arrivent par blocs de temps** : le test ne contient que l'Europe
  (7 691 commandes) et l'Asie-Pacifique (5 380).

## Conséquences

- Les scores de test **ne disent rien** sur LATAM, USCA et l'Afrique. C'est une limite à
  rappeler avec les résultats.
- La dérive observée touche surtout les catégories de produits. La surveillance prévue sur les
  moyennes numériques ne la verrait pas (cf. ADR 006).
