# ADR 007 : taille des morceaux de l'index de recherche

Date : 10/12/2026 · Auteurs : Hibatallah BAETOUTY **Temps:** 12:00

## Contexte
La recherche par le sens découpe les 17 documents du corpus (2367 mots) en morceaux, puis compare chaque morceau à la question. La taille des morceaux décide à la fois de la qualité de la recherche (hit@1, hit@3 sur les 15 questions de `rag_eval/questions.jsonl`) et de la quantité de texte que le LLM devra lire en séance 11.

## Options étudiées (mesures avec qwen3-embedding:0.6b, k = 3)

| Taille, chevauchement | Morceaux | Index (s) | hit@1 | hit@3 |
|---|---|---|---|---|
| 30, 10  | 118 | 4 | 0.53 | 0.80 |
| 60, 15  | 55  | 5 | 0.60 | 0.87 |
| 150, 30 | 22  | 3 | 0.67 | 0.87 |

1. **30 mots** : texte court à lire pour le LLM, mais une idée est souvent coupée (la question et sa réponse tombent dans deux morceaux différents). C'est le moins bon partout : 0.53 / 0.80.
2. **60 mots** : hit@3 de 0.87, et 3 morceaux font environ 180 mots à lire pour le LLM.
3. **150 mots** : meilleur hit@1 (0.67), même hit@3 (0.87), mais 3 morceaux font environ 450 mots. Les morceaux mélangent plusieurs sujets, et deux questions précises sont ratées (chiffons pleins d'huile, courroie du compresseur C1).

## Décision
**60 mots, chevauchement 15.** Ce choix a le même hit@3 que 150 mots (0.87) pour une consigne 2,5 fois plus courte. C'est ce qui compte en séance 11 : qwen2.5:1.5b tourne sur un portable sans carte graphique, et chaque mot de la consigne coûte du temps de réponse.

## Conséquences
- En séance 11, le LLM lira environ 180 mots de contexte (3 morceaux) : la réponse reste rapide.
- hit@1 est seulement de 0.60 : il faudra passer **3 morceaux** au LLM, pas un seul.
- Questions encore ratées : la vidange de la presse (« 4 000 heures » se trouve dans la notice mais pas dans les 3 premiers morceaux) et le moteur brûlant. À surveiller : un jeu de questions plus grand, ou un découpage par titre de section.
- Si le corpus change, il faut reconstruire l'index (`python -m maintai.rag.index`) et relancer `evaluate`.
