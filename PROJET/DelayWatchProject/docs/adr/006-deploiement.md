# ADR 006 · Déploiement, retour arrière et seuil de dérive

**Statut :** accepté pour le déploiement ; seuil de dérive **à confirmer après la phase 5** ·
**Date :** 20/12/2026

## Contexte

Il faut mettre le système en service sur une machine qui n'a ni Python ni le code source, et
revenir vite à la version précédente en cas de problème.

## Décision 1 · Image publiée sur ghcr.io par la CI

Un tag Git `v*` déclenche tests, construction, démarrage d'essai, puis publication de
`ghcr.io/<owner>/delaywatch:<tag>`. Aucune image n'est publiée sans tests réussis ni tag.

| Option | Ce qu'elle ferait perdre |
|---|---|
| **ghcr.io** (retenu) | L'indépendance vis-à-vis de GitHub, où se trouve déjà le code |
| Docker Hub | Un compte et un secret de plus à gérer |
| Construire sur le serveur | Le déploiement sans code source, et la garantie d'exécuter l'image testée |

## Décision 2 · Trois éléments suffisent sur le serveur

`deploy/compose.yaml`, `.env` et le dossier `models/`. L'image vient de ghcr.io, le modèle est
copié à la main ou récupéré par `dvc pull` si un stockage DVC distant est configuré.

La base part vide : l'API crée les tables au démarrage. Les contraintes `CHECK` de `init.sql`
n'existent alors pas en base ; les valeurs restent contrôlées par le schéma de l'API.

## Décision 3 · Retour arrière par une ligne

```
DELAYWATCH_IMAGE=ghcr.io/<owner>/delaywatch:v0.1.0   # remettre l'ancien tag
docker compose up -d
```

L'API et l'interface utilisent la même variable et changent ensemble. Le volume de la base
n'est pas touché.

Le tag `latest` est publié par commodité, mais ne doit pas servir au déploiement : il ne dit
pas quelle version tourne.

## Décision 4 · Seuil de dérive

`params.yaml` fixe `min_requests: 30` et `mean_shift_threshold: 0.5`. La mesure est
|moyenne récente − moyenne de référence| / écart-type de référence.

Avec 30 commandes, la moyenne varie naturellement d'environ 1/√30 ≈ 0,18 écart-type. Le seuil
de 0,5 représente donc environ 2,7 fois cette variation : une fausse alerte est rare
(≈ 0,6 % par variable, si la moyenne suit une loi normale), au prix d'une moindre sensibilité
aux petites dérives.

**À confirmer** : ce raisonnement est théorique. Il devra être vérifié avec
`delaywatch/drift.py` et `delaywatch/simulate.py` (phase 5), non réalisés à ce jour.

**Limite connue** : la dérive observée dans DataCo touche les **catégories de produits**
(ADR 002). Une comparaison de moyennes numériques ne la détecte pas.

## Coût

- ghcr.io est gratuit pour une image publique ; GitHub Actions l'est pour un dépôt public.
- Une seule machine suffit. Son coût dépend de l'hébergeur et n'a pas été chiffré.

## Conséquences

- Le retour arrière ne concerne que le code. Pour revenir à un ancien **modèle**, il faut aussi
  remettre l'ancien dossier `models/` : garder une copie avant chaque remplacement.
- Il n'y a pas d'outil de migration de base : changer les tables demandera une étape manuelle.
- Les volumes `db_data` et `api_logs` ne sont pas sauvegardés automatiquement.
