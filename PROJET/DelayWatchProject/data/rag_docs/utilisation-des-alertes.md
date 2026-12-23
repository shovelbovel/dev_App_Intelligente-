# Utilisation des alertes DelayWatch

> **Document fictif** — rédigé pour le projet pédagogique DelayWatch ; il ne décrit aucune entreprise ni procédure réelle.

## Objet

Ce document explique comment lire une alerte de DelayWatch et ce qu'elle permet de décider. Pour chaque commande, DelayWatch estime la probabilité d'une livraison en retard et le retard probable en jours, puis propose une action. L'outil ne décide jamais : le responsable logistique reste responsable de la décision et peut toujours choisir « Aucune action ».

## Lire une alerte

Une commande est en alerte lorsque sa probabilité de retard atteint ou dépasse le seuil opérationnel affiché par DelayWatch, dans l'interface et dans les informations du modèle. Ce seuil est fixé à l'entraînement et peut changer d'une version du modèle à l'autre : ne jamais réutiliser un seuil noté ailleurs. La file des commandes à risque trie les commandes par priorité. Les facteurs affichés indiquent les variables qui ont le plus pesé dans le score : ce sont des indices, pas des causes prouvées.

## Variantes A et B

La variante A calcule le risque à la validation de la commande, avec les seules informations connues à ce moment-là. La variante B est utilisée lorsque la date d'expédition est fournie. Attention : sur les données d'entraînement, la date d'expédition contient en pratique le délai réel, si bien que les scores de la variante B sont surestimés par une fuite de la cible. DelayWatch affiche alors un avertissement. Une décision coûteuse ne doit jamais reposer sur le seul score de la variante B.

## Enregistrer une décision

Chaque décision est enregistrée dans DelayWatch : action choisie (Surclasser l'expédition, Prioriser en entrepôt, Prévenir le client ou Aucune action), identifiant du décideur et note facultative. La note résume le motif en quelques mots, sans nom, adresse, téléphone ni e-mail du client. Ces enregistrements permettent de mesurer après coup l'utilité des alertes et de vérifier que les propositions de l'outil restent pertinentes.

## Limites et signalement

DelayWatch peut se tromper : un score élevé n'est pas une certitude et un score faible n'exclut pas un retard. Si de nombreuses alertes paraissent injustifiées, ou si le taux d'alerte d'un marché change brusquement, le signaler à l'équipe DelayWatch : la page de pilotage indique si une dérive des données est détectée. En cas d'indisponibilité de l'outil, appliquer les procédures habituelles sans attendre son rétablissement.
