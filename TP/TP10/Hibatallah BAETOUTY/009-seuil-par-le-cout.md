# ADR 009 : le seuil d'alerte choisi par le coût

Date : 24/12/2026 · Heure : 12:30 · Auteurs : Hibatallah BAETOUTY

## Contexte
Le modèle ne dit pas « panne » ou « pas de panne » : il donne une probabilité, et c'est à nous de fixer la valeur qui déclenche une alerte. Le code utilisait 0,3 par défaut, tandis que l'ADR 004 (TP5) avait préféré 0,2 après un compromis estimé à l'œil. Or le chef d'atelier se plaint de pannes imprévues trop nombreuses, et chaque type d'erreur a son propre prix :

- 10 000 DH quand une panne est ratée ;
- 1 500 DH quand l'alerte est fausse et que le contrôle ne sert à rien.

Autrement dit, il faut 6,7 fausses alertes pour atteindre le prix d'une seule panne ratée.

## Options étudiées
Résultats de `python -m maintai.evaluation` sur le jeu de test (1 000 relevés, dont 136 pannes) :

| Option | Seuil | Alertes | Fausses alertes | Pannes ratées | Rappel | Précision | Coût (DH) |
|---|---|---|---|---|---|---|---|
| 1. Garder le seuil actuel | 0,30 | 164 | 62 | 34 | 0,750 | 0,622 | 433 000 |
| 2. Le meilleur F1 | 0,35 | 151 | 53 | 38 | 0,721 | 0,649 | 459 500 |
| 3. Le choix de l'ADR 004 | 0,20 | 210 | 96 | 22 | 0,838 | 0,543 | 364 000 |
| 4. Le moins cher | 0,15 | 238 | 119 | 17 | 0,875 | 0,500 | **348 500** |

1. **0,30** : l'équipe est peu dérangée pour rien, mais 25 % des pannes échappent au modèle.
2. **0,35** : c'est ici que rappel et précision s'équilibrent le mieux, mais ce critère ne tient aucun compte de la différence de prix entre les erreurs.
3. **0,20** : une solution correcte, qui revient à 15 500 DH de plus que la moins chère.
4. **0,15** : les pannes ratées sont divisées par deux par rapport à 0,30, au prix d'une alerte sur deux injustifiée.

La théorie confirme cette mesure : 1 500 / (1 500 + 10 000) = 0,130. Comme les seuils ont été essayés par pas de 0,05, 0,15 est la valeur testée la plus proche.

## Décision
Nous retenons **0,15** comme nouveau seuil par défaut, car c'est l'option la moins coûteuse : par rapport à 0,30, l'économie est de 84 500 DH pour 1 000 relevés (−19,5 %). Ce choix va aussi dans le sens de l'atelier, qui souhaite moins de pannes imprévues.

## Conséquences
- **Plus facile** : sur 1 000 relevés, les pannes ratées passent de 34 à 17.
- **Plus difficile** : les alertes passent de 164 à 238. Cela fait 74 contrôles supplémentaires, dont 57 inutiles. Si l'équipe n'a pas les moyens de les traiter, elle risque de ne plus prêter attention aux alertes.
- **À surveiller** :
  - Les prix. Le meilleur seuil en dépend : il monte à 0,20 si une panne coûte 5 000 DH, et descend à 0,05 si elle en coûte 20 000.
  - La précision du choix. Entre 0,10 et 0,20, les coûts varient peu (354 500, 348 500 et 364 000 DH). Il faut donc voir 0,15 comme un bon ordre de grandeur, pas comme un optimum exact.
  - Le jeu de test a servi à choisir le seuil : une vérification sur de nouveaux relevés reste nécessaire.
- Garde-fou : la CI échoue avec `test_qualite_minimale_au_seuil_choisi` dès que le rappel descend sous 0,85 ou la précision sous 0,45.
