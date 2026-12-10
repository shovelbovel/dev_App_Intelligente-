# Compte rendu · TP8, partie 1 : un LLM dans MaintAI, et la recherche par le sens

**Groupe :** G1  ·  **Membres :** HIBATALLLAH BAETOUTY  ·  **Date :** 10/12/2026 **Temps:** 12:00

---

## 1. Mise en place (dans `TP/TP8`)

Sortie de `ollama list` (les deux modèles) :

```
NAME                    ID              SIZE      MODIFIED
qwen3-embedding:0.6b    ac6da0dfba84    639 MB    43 minutes ago
qwen2.5:1.5b            65ec06548149    986 MB    46 minutes ago
```

Dernière ligne de `python -m pytest` avant d'écrire le moindre code :

```
16 failed, 57 passed
```

## 2. Sprint 1 : du message du technicien à un incident vérifié

**Prédiction.** Sur les 5 messages de `messages.txt`, combien de réponses du LLM seront valides **sans** le schéma imposé ? Et avec ?

Sans : 2/5  ·  Avec : 5/5

Mesuré : **sans schéma 0/5** (le modèle encadre toujours sa réponse avec ```json, et il écrit `symptom` et `urgency` en anglais) ; **avec schéma 5/5**.

Votre classe `Incident` et votre fonction `extraire_incident` :

```python
class Incident(BaseModel):
    """Le formulaire que le LLM doit remplir."""

    machine: str
    symptome: Literal["surchauffe", "vibration", "bruit", "fuite", "arret", "autre"]
    urgence: int = Field(ge=1, le=3)
    temperature_c: float | None = Field(default=None, ge=-20, le=150)


def extraire_incident(message: str, llm: LLM) -> Incident:
    consigne = (
        "Extrais l'incident de ce message de technicien. Réponds uniquement en JSON "
        f"avec les champs machine, symptome, urgence (1 à 3), temperature_c.\n\n{message}"
    )
    for essai in range(2):
        brut = llm(consigne)
        try:
            return Incident.model_validate_json(brut)
        except ValidationError as err:
            if essai == 0:
                consigne += f"\n\nRéponse invalide : {err.errors()[0]['msg']}. Corrige et réponds en JSON."
    raise ValueError("Le LLM n'a pas produit de JSON valide")
```

Sortie de `python -m maintai.llm "..."` pour les messages, et le temps de réponse :

```
> la presse 3 chauffe, 85 °C, et vibre fort depuis ce matin
{"machine": "la presse 3", "symptome": "vibration", "urgence": 3, "temperature_c": 85.0}      2.9 s
> Compresseur C2 : bruit métallique au démarrage, rien d'urgent
{"machine": "Compresseur C2", "symptome": "bruit", "urgence": 1, "temperature_c": null}       2.8 s
> fuite d'huile sous le tour T1, la flaque grandit, j'ai arrêté la machine
{"machine": "T1", "symptome": "fuite", "urgence": 2, "temperature_c": null}                   2.7 s
> convoyeur 4 à l'arrêt complet, la ligne est bloquée
{"machine": "Convoyeur 4", "symptome": "arret", "urgence": 3, "temperature_c": null}          2.8 s
> pompe P7 un peu chaude (62 degrés) mais tourne normalement
{"machine": "Pompe P7", "symptome": "autre", "urgence": 2, "temperature_c": 62.0}             2.8 s
```

Un incident **valide mais faux** que vous avez obtenu : le message, la réponse, et ce qui est faux.

Message : « pompe P7 un peu chaude (62 degrés) mais tourne normalement ».
Réponse : `{"machine": "Pompe P7", "symptome": "autre", "urgence": 2, "temperature_c": 62.0}`.
Pydantic l'accepte, mais deux champs sont faux. Le symptôme est une chauffe, donc `surchauffe` et non `autre`. Et « un peu », « tourne normalement » indiquent une urgence de 1, pas de 2.
Autre cas : « la presse 3 chauffe, 85 °C, et vibre fort » donne `vibration`, alors que le message décrit aussi une surchauffe. Le formulaire n'a qu'une case symptôme, donc une information est perdue.

## 3. Sprint 2 : chercher par le sens

**Prédiction.** Avec des morceaux de 30 mots, puis de 150 mots : lequel aura le meilleur hit@3 ? le meilleur hit@1 ? Pourquoi ?

150 mots aura le meilleur hit@3 et le meilleur hit@1 : un gros morceau a plus de chances de contenir la réponse attendue en entier. Un morceau de 30 mots coupe souvent la réponse.

Vos fonctions `decouper` et `chercher` :

```python
def decouper(texte: str, taille: int = 60, chevauchement: int = 15) -> list[str]:
    if not 0 <= chevauchement < taille:
        raise ValueError("Il faut 0 <= chevauchement < taille")
    mots = texte.split()
    pas = taille - chevauchement
    morceaux = []
    for debut in range(0, len(mots), pas):
        morceaux.append(" ".join(mots[debut:debut + taille]))
        if debut + taille >= len(mots):      # ce morceau atteint la fin : aucun mot perdu
            break
    return morceaux


def chercher(question: str, index: Index, embed: Embedder, k: int = 3) -> list[dict]:
    q = normaliser(embed([question]))[0]
    scores = index.vecteurs @ q
    meilleurs = np.argsort(scores)[::-1][:k]
    return [
        {"source": index.morceaux[i]["source"], "texte": index.morceaux[i]["texte"],
         "score": round(float(scores[i]), 3)}
        for i in meilleurs
    ]
```

Sorties de `python -m maintai.rag.index` et `python -m maintai.rag.evaluate` (et `-k 1`) :

```
55 morceaux de 60 mots (chevauchement 15), vecteurs de 1024 nombres, 5 s
hit@3 = 0.87 (13/15 questions)
hit@1 = 0.60 (9/15 questions)

118 morceaux de 30 mots (chevauchement 10), vecteurs de 1024 nombres, 4 s
hit@3 = 0.80 (12/15 questions)
hit@1 = 0.53 (8/15 questions)

22 morceaux de 150 mots (chevauchement 30), vecteurs de 1024 nombres, 3 s
hit@3 = 0.87 (13/15 questions)
hit@1 = 0.67 (10/15 questions)

python -m maintai.rag.index --question "Que faire si la vibration dépasse 15 mm/s ?"   (60/15)
0.672  procedure_vibration.md   # Procédure : vibration anormale Cette procédure s'applique à toutes l...
0.636  procedure_vibration.md   et 15 mm/s, la machine reste en service mais une inspection est progra...
0.578  procedure_vibration.md   dans le registre de maintenance. La remise en service n'est autorisée ...
```

| Taille, chevauchement | Morceaux | Durée de l'index (s) | hit@1 | hit@3 |
|---|---|---|---|---|
| 30, 10  | 118 | 4 | 0.53 | 0.80 |
| 60, 15  | 55  | 5 | 0.60 | 0.87 |
| 150, 30 | 22  | 3 | 0.67 | 0.87 |

Une question ratée : quel morceau la recherche a-t-elle rendu à la place, et pourquoi selon vous ?

« Tous les combien faut-il vidanger l'huile de la presse hydraulique ? » (60 mots). Réponse attendue : « 4 000 heures », dans `notice_presse_hydraulique.md`. La recherche rend d'abord le **début** de cette notice (0.575 : titre « presse hydraulique PH-200 », description), puis le rapport d'incident presse 3 (0.517), puis la notice du tour, dont le morceau parle d'huile de graissage (0.493). Le bon document est trouvé, mais pas le bon morceau. Les mots « presse hydraulique » et « huile » ressemblent plus au titre et aux autres textes sur l'huile qu'à la ligne « Toutes les 4 000 heures : vidange complète ». Le mot « vidanger » pèse moins que le nom de la machine.

## 4. Décision : l'ADR 007 « taille des morceaux »

Voir `docs/adr/007-taille-des-morceaux.md` : **60 mots, chevauchement 15**.

## 5. Questions de compréhension

1. **Pourquoi `extraire_incident` reçoit-elle le LLM en paramètre ?** Pour pouvoir lui passer un faux LLM dans les tests : ils sont rapides, sans réseau, et ils rendent toujours le même résultat. Sinon, la CI de GitHub essaierait d'appeler Ollama sur `localhost:11434`, qui n'existe pas sur le runner : `ConnectError`, et le run serait rouge. Le paramètre permet aussi de passer à une API payante en changeant une seule fonction.
2. **Le test `..._renvoyee_une_fois_avec_l_erreur` prouve-t-il que le vrai modèle corrige ses erreurs ?** Non. Il prouve seulement que *notre code* renvoie l'erreur une fois et accepte la seconde réponse. C'est le faux LLM qui « corrige », parce qu'on lui a donné la bonne réponse à l'avance. Le vrai modèle peut répéter la même erreur.
3. **Pourquoi le même modèle d'embedding pour l'index et les questions ?** Chaque modèle range les textes dans son propre espace de vecteurs. Un cosinus entre un vecteur du modèle A et un vecteur du modèle B ne veut rien dire, même quand les tailles correspondent.
4. **Un score de 0,40 est-il une bonne correspondance ?** Plutôt non. Avec ce modèle, une phrase sans rapport donne déjà environ 0,38, et nos bons résultats sont entre 0,57 et 0,67. Un score n'a de sens que comparé aux autres scores du même modèle.

## 6. Le rendu Git

Branche `tp8`, commits : … · Pull request : … · CI : …

## 7. Ce qui reste flou

Comment le modèle d'embedding transforme un texte en 1024 nombres, et comment choisir la bonne taille de morceau si le corpus change.
