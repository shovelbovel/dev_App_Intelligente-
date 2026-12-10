# ADR 007 : taille des morceaux pour la recherche dans les documents

Date : 10/12/2026, 11 h 35 · Auteurs : Sahia Abdelali (G1)

## Contexte
Avant de calculer les vecteurs, la recherche découpe les 17 documents de `corpus/` en morceaux de N mots. Ce choix décide de ce qu'on peut retrouver : un morceau trop court sépare la réponse de son contexte, un morceau trop long mélange plusieurs sujets. Plus tard, ces morceaux seront donnés au LLM (`qwen2.5:1.5b`), donc leur taille compte aussi pour lui.

On a mesuré le hit@k sur les 15 questions de `rag_eval/questions.jsonl`, avec `qwen3-embedding:0.6b`. Un « hit » veut dire que le bon document **et** la réponse attendue sont dans les k premiers morceaux.

## Options étudiées
1. **30 mots, chevauchement 10** : 118 morceaux, index en 6 s, **hit@1 = 0,53 (8/15), hit@3 = 0,80 (12/15)**.
   - Pour : chaque morceau ne parle que d'une chose, et on enverrait peu de texte au LLM (3 × 30 mots).
   - Contre : la réponse est souvent coupée de ce qui la rend reconnaissable. Exemple : pour « Pourquoi la presse 3 est-elle tombée en panne ? », on trouve bien le début du rapport (score 0,705), mais « graissage » est dans un autre morceau. Il reste 3 questions ratées même avec k = 3.
2. **150 mots, chevauchement 30** : 22 morceaux, index en 4 s, **hit@1 = 0,67 (10/15), hit@3 = 0,87 (13/15)**.
   - Pour : le contexte reste avec la réponse. C'est meilleur sur les deux mesures, avec un index 5 fois plus petit.
   - Contre : un morceau peut mélanger plusieurs sujets (air comprimé, électricité et déchets dans le même morceau du manuel). Les 2 questions encore ratées viennent toutes les deux d'une réponse coupée juste avant la zone de chevauchement (« fût rouge », « 14 avril »). Il faudra aussi envoyer 3 × 150 = 450 mots au LLM.

## Décision
On retient **150 mots, avec un chevauchement de 30**. C'est la meilleure option sur les deux mesures : 2 bonnes réponses de plus en hit@1 et 1 de plus en hit@3. La contrainte du projet est qu'un technicien doit avoir la bonne procédure dans les tout premiers résultats, et c'est en hit@1 que l'écart est le plus net.

L'écart reste petit (1 à 2 questions sur 15) : on le prend comme une tendance, pas comme une preuve.

## Conséquences
- **Plus simple** : 22 morceaux seulement, un index reconstruit en quelques secondes, et une recherche instantanée.
- **Plus difficile** : environ 450 mots de contexte à faire lire au LLM, donc des réponses plus lentes et plus de texte hors sujet à ignorer.
- **À surveiller** : les réponses coupées à la frontière de deux morceaux, cause des 2 échecs restants. Pistes à mesurer : un chevauchement plus grand (par exemple 50 mots), ou un découpage sur les titres `##` et les fins de phrase plutôt qu'au mot près.
- **À refaire** : la même mesure si on change de modèle d'embedding (l'index doit de toute façon être reconstruit) ou si on ajoute des documents. Avec 15 questions, une seule question vaut 0,07 de hit@k : il faudrait ajouter des questions avant de trancher sur des écarts plus fins.
