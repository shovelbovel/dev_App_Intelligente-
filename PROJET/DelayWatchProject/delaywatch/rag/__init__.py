"""Assistant procédures de DelayWatch (phase 7, RAG optionnel).

- :mod:`delaywatch.rag.index` : lecture des procédures logistiques **fictives** de
  ``data/rag_docs/``, découpage en passages, index de recherche (TF-IDF hors ligne par
  défaut, embeddings ``sentence-transformers`` + FAISS en option via l'extra ``rag``)
  persisté dans ``models/rag_index/`` ;
- :mod:`delaywatch.rag.assistant` : réponse à une question à partir des passages retrouvés,
  en mode extractif (sans modèle de langage) ou génératif (Claude d'Anthropic, seulement si
  ``RAG_LLM_API_KEY`` est définie ; le modèle ne reçoit que la question et les extraits).

Seules les procédures fictives sont indexées ; le modèle de langage ne reçoit que la question
et les extraits retrouvés. Un garde-fou heuristique retient les questions qui semblent
contenir un identifiant, un e-mail ou un téléphone, mais les noms et adresses postales ne
sont pas détectés de façon fiable : l'utilisateur ne doit saisir aucune donnée de commande
ni de client (avertissement affiché dans l'interface).
Ce paquet n'importe rien à son chargement : ``python -m delaywatch.rag.index`` reste rapide.
"""
