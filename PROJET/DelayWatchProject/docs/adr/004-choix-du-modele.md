# ADR 004 · Choix des modèles et des seuils

**Statut :** accepté · **Date :** 14/12/2026

## Contexte

Il faut prédire si une commande sera en retard, et de combien de jours. Règle de l'étude :
partir du plus simple et ne monter en complexité que si le gain est réel. Les tableaux
complets sont dans [choix-modele.md](../choix-modele.md).

## Décision 1 · Une échelle de complexité, choix sur la validation

Baselines → régression logistique → forêt aléatoire → XGBoost, soit 8 configurations par
variante.

| Tâche | Modèle retenu | Raison |
|---|---|---|
| Variante A | Forêt aléatoire (200 arbres, profondeur 20, feuilles ≥ 10) | Meilleur F1 de validation au seuil opérationnel : 0,6996 |
| Variante B | Régression logistique | Les 8 configurations se valent (F1 de validation de 0,9771 à 0,9779) ; score non valide, cf. ADR 001 |
| Retard en jours | Régression linéaire | Meilleure MAE de validation des modèles appris (0,9880), mais elle **ne bat pas** la moyenne par mode (0,9801) |

L'avance de la forêt sur la régression logistique est négligeable (0,6996 contre 0,6992). La
régression logistique, plus simple à expliquer, aurait été aussi défendable.

## Décision 2 · XGBoost plutôt que LightGBM

Les deux bibliothèques conviennent à ce volume. XGBoost figure déjà dans le schéma
d'architecture et SHAP l'explique directement. Une seule est gardée pour limiter les
dépendances. LightGBM n'a pas été essayé ; comme les trois familles testées plafonnent au même
niveau, nous n'en attendons pas de gain notable.

## Décision 3 · Deux seuils d'alerte

| Seuil | Règle (sur la validation) | Valeur (A) | Usage |
|---|---|---|---|
| **Opérationnel** | Meilleur F1 parmi les seuils de précision ≥ 0,70 | 0,42 | API et interface |
| **Référence** | Meilleur F1, définition de l'étude | 0,34 | Critères d'acceptation |

Avec 57 % de retards, le meilleur F1 seul revient à **tout signaler** : au seuil de référence,
99,4 % des commandes du test sont en alerte. Une alerte permanente n'aide personne à décider.
Au seuil opérationnel, 61,3 % des commandes sont signalées.

La précision minimale de 0,70 est garantie sur la validation seulement : sur le test, elle
descend à **0,693**.

## Conséquences

- **Les modèles n'apprennent que le mode d'expédition.** Leur ROC-AUC sur le test (0,745 à
  0,749) est celui de la baseline mode × marché (0,748), et le K-means retrouve 4 groupes qui
  sont les 4 modes.
- Un modèle plus complexe n'est pas la solution : il faudrait d'autres données (transporteur,
  stock, météo, trafic).
- Les explications affichées citeront presque toujours le mode d'expédition et le délai promis.
