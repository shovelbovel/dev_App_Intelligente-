# ADR 009 : le seuil d'alerte choisi par le coût

Date : 24/12/2026 · Auteurs : ZAKI RIM

## Contexte

Comme le modèle renvoie une probabilité, nous devons définir le seuil à partir duquel cette probabilité déclenche une alerte. La valeur configurée par défaut dans le code était jusque-là de 0,3. Au TP5, l'ADR 004 avait retenu 0,2, en jugeant le compromis à l'œil. L'atelier souhaite limiter les pannes inattendues. Il faut aussi tenir compte du fait qu'une panne manquée et une fausse alerte n'ont pas le même impact financier :

- une panne ratée : 10 000 DH ;
- une fausse alerte (un contrôle pour rien) : 1 500 DH.

Le coût d'une panne non repérée représente ainsi près de 6,7 fois celui d'une fausse alerte.

## Options étudiées

Mesures sur les 1 000 relevés de test (136 pannes), avec `python -m maintai.evaluation` :


| Option                    | Seuil | Alertes | Fausses alertes | Pannes ratées | Rappel | Précision | Coût (DH)  |
| ------------------------- | ----- | ------- | --------------- | -------------- | ------ | ---------- | ----------- |
| 1. Garder le seuil actuel | 0,30  | 164     | 62              | 34             | 0,750  | 0,622      | 433 000     |
| 2. Le meilleur F1         | 0,35  | 151     | 53              | 38             | 0,721  | 0,649      | 459 500     |
| 3. Le choix de l'ADR 004  | 0,20  | 210     | 96              | 22             | 0,838  | 0,543      | 364 000     |
| 4. Le moins cher          | 0,15  | 238     | 119             | 17             | 0,875  | 0,500      | **348 500** |

1. **0,30** : moins de fausses alertes, mais une panne sur quatre est ratée.
2. **0,35** : le meilleur équilibre entre rappel et précision, mais le F1 fait comme si les deux erreurs coûtaient pareil.
3. **0,20** : déjà bon, 15 500 DH de plus que le moins cher.
4. **0,15** : deux fois moins de pannes ratées qu'à 0,30, mais une alerte sur deux est fausse.

La formule théorique aboutit à une conclusion similaire : 1 500 / (1 500 + 10 000) = 0,130. Les seuils testés avancent de 0,05 en 0,05, et 0,15 est le plus proche.

## Décision

La décision consiste à fixer le seuil par défaut à **0,15**, car cette valeur minimise le coût mesuré : 84 500 DH de moins que 0,30 pour 1 000 relevés (−19,5 %). La décision est cohérente avec la demande de l'atelier, qui cherche à anticiper davantage de pannes.

## Conséquences

- **Bénéfice attendu** : sur 1 000 relevés, seules 17 pannes sont manquées au lieu de 34.
- **Effort supplémentaire** : 238 alertes seront émises au lieu de 164. Cela représente 74 contrôles additionnels, dont 57 ne correspondront pas à une panne. L'équipe doit pouvoir absorber cette charge ; sinon elle finira par ignorer les alertes.
- **Éléments à suivre** :
  - Les prix. Avec une panne à 5 000 DH, le seuil le moins cher passe à 0,20 ; à 20 000 DH, il passe à 0,05.
  - La précision du choix. De 0,10 à 0,20, les coûts sont proches (354 500, 348 500 et 364 000 DH) : 0,15 est un bon choix, pas une valeur exacte.
  - Le seuil a été choisi sur le jeu de test ; il faudra le confirmer sur de nouveaux relevés.
- Le test `test_qualite_minimale_au_seuil_choisi` fait échouer la CI si le rappel passe sous 0,85 ou la précision sous 0,45.
