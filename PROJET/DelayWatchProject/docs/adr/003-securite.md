# ADR 003 · Sécurité de l'API

**Statut :** accepté · **Date :** 14/12/2026

## Contexte

L'API reçoit des commandes et enregistre des décisions. L'étude (§8) cite trois détournements
possibles : requêtes massives, manipulation des priorités et usage du score contre certains
marchés. Aucun secret ne doit se trouver dans le code, Git ou les journaux.

## Décisions

| Sujet | Choix | Où |
|---|---|---|
| Authentification | Clé dans l'en-tête `X-API-Key`, comparée en temps constant (`secrets.compare_digest`) ; 401 sinon | `api/security.py` |
| Clé par défaut | L'API **refuse de démarrer** si la clé est absente ou vaut `change-me` (sauf environnement de test) | `api/security.py` |
| Limite de débit | 60 requêtes par minute par défaut, par clé valide, sinon par adresse IP ; 429 au-delà | bibliothèque `limits` |
| CORS | Liste explicite d'origines (`DELAYWATCH_CORS_ORIGINS`), méthodes GET et POST seulement | `.env` |
| Validation | Schéma strict : types, bornes, valeurs autorisées, champ inconnu refusé (422) | `api/schemas.py` |
| Journaux | Empreinte de 12 caractères de la clé, jamais la clé ; seulement les champs autorisés | `api/main.py` |
| Réseau Docker | Base sans port publié ; API et interface sur `127.0.0.1` par défaut | `compose.yaml` |

`/health` reste public, car Docker l'interroge, et ne donne que l'état du service.

## Alternatives

| Option | Ce qu'elle ferait perdre |
|---|---|
| **Clé d'API unique** (retenu) | La distinction entre clients : pas de droits différents ni de révocation individuelle |
| JWT avec comptes utilisateurs | Du temps : gestion des comptes, expiration et renouvellement, pour un seul client (l'interface) |
| Middleware `slowapi` | La protection elle-même : un test a montré que les routes `/v1/*` passaient sans limite avec notre version de FastAPI |
| CORS `*` | Le contrôle : n'importe quelle page web pourrait appeler l'API depuis un navigateur |

## Conséquences

- CORS protège l'utilisateur d'un navigateur, pas l'API : la clé reste indispensable.
- Le compteur de débit est en mémoire : avec plusieurs instances de l'API, il faudrait un
  stockage partagé (Redis, par exemple).
- L'interface possède la clé et n'a **pas de page de connexion** : qui ouvre l'interface peut
  prédire et décider. Elle ne doit pas être exposée sans proxy avec authentification et HTTPS.
- Une clé commitée par erreur doit être changée : elle reste dans l'historique Git.
- `/stats` donne le taux d'alerte par marché, pour repérer un biais géographique.
