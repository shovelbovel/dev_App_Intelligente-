"""Client Python de l'API DelayWatch (``httpx``).

Utilisé par l'interface Streamlit, la commande ``delaywatch-predict`` et la simulation : c'est
le **seul** chemin d'accès à l'API pour ces programmes.

- la clé d'API est envoyée dans l'en-tête ``X-API-Key`` ;
- toute réponse non 2xx, tout délai dépassé et toute API injoignable lèvent :class:`APIError`
  avec un message en français (jamais de trace technique) ;
- les routes suivent le code de l'API (phase 3) : ``/health`` et ``/stats`` à la racine, les
  autres sous le préfixe de version de ``params.yaml`` (``api.version_prefix``, ``/v1``) ;
- :meth:`DelayWatchClient.assistant` (assistant procédures, phase 7) attend plus longtemps
  que les autres requêtes : ``rag.answer_timeout_seconds`` de ``params.yaml`` (le mode
  génératif interroge un modèle de langage), ou le délai du client s'il est plus long.

Exemple ::

    with DelayWatchClient.from_settings() as client:
        result = client.predict(commande)
"""

from __future__ import annotations

import json
from datetime import date, datetime
from types import TracebackType
from typing import Any, Self
from urllib.parse import quote

import httpx

from delaywatch.config import Settings, get_params

#: En-tête de la clé d'API (identique à ``delaywatch.api.security.API_KEY_HEADER``, vérifié
#: par un test ; redéfini ici pour que le client ne dépende pas du code du serveur).
API_KEY_HEADER = "X-API-Key"
#: Délai d'attente par défaut d'une requête (secondes).
DEFAULT_TIMEOUT = 10.0


class APIError(Exception):
    """Erreur renvoyée par l'API, ou API injoignable.

    ``status_code`` vaut ``None`` quand aucune réponse n'a été reçue (API arrêtée, délai
    dépassé, adresse invalide). ``retry_after`` : attente en secondes demandée par l'API
    (en-tête ``Retry-After`` d'une réponse 429), sinon ``None``.
    """

    def __init__(
        self, status_code: int | None, detail: str, retry_after: float | None = None
    ) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail
        self.retry_after = retry_after

    def __str__(self) -> str:
        if self.status_code is None:
            return self.detail
        return f"Erreur {self.status_code} : {self.detail}"


def _json_default(value: Any) -> Any:
    """Sérialise les dates (formulaire, CLI) au format ISO 8601 et les scalaires NumPy /
    pandas (simulation à partir d'un DataFrame) en valeurs Python."""
    if isinstance(value, datetime | date):
        # pandas.NaT (date absente, ex. shipping_date d'une commande non expédiée) → null.
        return None if value != value else value.isoformat()
    # Scalaires NumPy seulement (ndim == 0) : un tableau ou une Series d'un élément reste
    # refusé, pour ne pas masquer une erreur de l'appelant.
    item = getattr(value, "item", None)
    if callable(item) and getattr(value, "ndim", None) == 0:
        if str(getattr(value, "dtype", "")).endswith(("[ns]", "[ps]", "[fs]", "[as]")):
            # .item() d'un datetime64 plus fin que la microseconde renvoie un entier.
            value = value.astype("datetime64[us]")
        try:
            return value.item()
        except (TypeError, ValueError):
            pass
    raise TypeError(f"Valeur non sérialisable en JSON : {type(value).__name__}")


def to_jsonable(payload: Any) -> Any:
    """Copie JSON d'un objet (dates → chaînes ISO, scalaires NumPy → Python).

    Lève ``ValueError`` pour NaN ou l'infini (non représentables en JSON) et ``TypeError``
    pour un type inconnu.
    """
    return json.loads(json.dumps(payload, default=_json_default, allow_nan=False))


def retry_after_seconds(response: httpx.Response) -> float | None:
    """Attente demandée par l'en-tête ``Retry-After`` (en secondes), si elle est lisible."""
    try:
        seconds = float(response.headers.get("Retry-After", ""))
    except ValueError:
        return None
    return seconds if seconds >= 0 and seconds != float("inf") else None


def _format_validation_errors(errors: list[Any]) -> str:
    """Erreurs 422 de FastAPI → texte lisible (« champ : message ; … »)."""
    parts = []
    for err in errors:
        if not isinstance(err, dict):
            parts.append(str(err))
            continue
        loc = [str(x) for x in err.get("loc", []) if x not in ("body", "query", "path")]
        field = ".".join(loc) or "requête"
        parts.append(f"{field} : {err.get('msg', 'valeur invalide')}")
    return " ; ".join(parts) or "Requête invalide."


def error_detail(response: httpx.Response) -> str:
    """Message d'erreur lisible extrait d'une réponse non 2xx."""
    try:
        body = response.json()
    except ValueError:
        body = None
    if isinstance(body, dict) and "detail" in body:
        detail = body["detail"]
        if isinstance(detail, list):
            return _format_validation_errors(detail)
        return str(detail)
    text = response.text.strip()
    return text[:200] if text else (response.reason_phrase or "Réponse inattendue de l'API.")


class DelayWatchClient:
    """Client de l'API DelayWatch.

    Paramètres :
        base_url : adresse de l'API (ex. ``http://localhost:8000``, ``http://api:8000`` dans
            Docker).
        api_key : clé d'API (en-tête ``X-API-Key``) ; ``None`` → requêtes refusées (401) sauf
            ``/health``.
        timeout : délai d'attente par requête, en secondes.
        version_prefix : préfixe des routes versionnées (défaut : ``params.yaml``).
        transport : transport ``httpx`` (tests : ``httpx.MockTransport``).
        http_client : client ``httpx`` déjà construit (tests : ``TestClient`` de FastAPI) ;
            il n'est pas fermé par :meth:`close`.
    """

    def __init__(
        self,
        base_url: str,
        api_key: str | None,
        timeout: float = DEFAULT_TIMEOUT,
        *,
        version_prefix: str | None = None,
        transport: httpx.BaseTransport | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        prefix = version_prefix if version_prefix is not None else get_params().api.version_prefix
        self.version_prefix = "/" + prefix.strip("/") if prefix.strip("/") else ""
        self._owns_http = http_client is None
        self._http = http_client or httpx.Client(
            base_url=self.base_url, timeout=timeout, transport=transport
        )

    @classmethod
    def from_settings(cls, settings: Settings | None = None, **overrides: Any) -> Self:
        """Client configuré par l'environnement (``DELAYWATCH_API_URL``,
        ``DELAYWATCH_API_KEY``) ou le fichier ``.env`` ; ``overrides`` remplace ces valeurs."""
        settings = settings or Settings()
        values: dict[str, Any] = {"base_url": settings.api_url, "api_key": settings.api_key}
        values.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**values)

    # -- cycle de vie -------------------------------------------------------------------

    def close(self) -> None:
        """Ferme la connexion (sauf client ``httpx`` fourni de l'extérieur)."""
        if self._owns_http:
            self._http.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    # -- requêtes -----------------------------------------------------------------------

    def _headers(self) -> dict[str, str]:
        return {API_KEY_HEADER: self.api_key} if self.api_key else {}

    def _url(self, path: str, versioned: bool = True) -> str:
        return f"{self.version_prefix if versioned else ''}{path}"

    def _request(
        self,
        method: str,
        path: str,
        *,
        versioned: bool = True,
        params: dict[str, Any] | None = None,
        json_body: Any = None,
        timeout: float | None = None,
    ) -> Any:
        """Envoie une requête et retourne le JSON de la réponse ; lève :class:`APIError`.

        ``timeout`` : délai propre à cette requête (secondes) ; ``None`` → délai du client.
        """
        try:
            body = to_jsonable(json_body) if json_body is not None else None
        except (TypeError, ValueError) as exc:
            raise APIError(
                None,
                "Requête non envoyée : valeur non représentable en JSON (NaN, infini ou type "
                "inconnu).",
            ) from exc
        # Délai propre à la requête : passé seulement s'il est fourni, pour laisser sinon le
        # délai du client httpx (y compris un client fourni de l'extérieur, ex. TestClient).
        per_request: dict[str, Any] = {} if timeout is None else {"timeout": timeout}
        effective_timeout = self.timeout if timeout is None else timeout
        try:
            response = self._http.request(
                method,
                self._url(path, versioned),
                params={k: v for k, v in (params or {}).items() if v is not None} or None,
                json=body,
                headers=self._headers(),
                **per_request,
            )
        except UnicodeEncodeError:
            # httpx encode les en-têtes en ASCII : clé accentuée. Le texte de l'exception
            # (qui cite un caractère de la clé) n'est jamais repris.
            raise APIError(
                None,
                "Clé d'API invalide : caractères ASCII uniquement (vérifier DELAYWATCH_API_KEY).",
            ) from None
        except httpx.TimeoutException as exc:
            raise APIError(
                None,
                f"Délai dépassé ({effective_timeout:g} s) en attendant l'API {self.base_url}.",
            ) from exc
        except httpx.RequestError as exc:
            raise APIError(
                None,
                f"API injoignable à l'adresse {self.base_url} : vérifier qu'elle est démarrée "
                "et la variable DELAYWATCH_API_URL.",
            ) from exc
        if not response.is_success:
            raise APIError(
                response.status_code, error_detail(response), retry_after_seconds(response)
            )
        try:
            return response.json()
        except ValueError as exc:
            raise APIError(response.status_code, "Réponse de l'API illisible (JSON).") from exc

    def health(self) -> dict[str, Any]:
        """``GET /health`` : état du service (sans authentification)."""
        return self._request("GET", "/health", versioned=False)

    def predict(self, payload: dict[str, Any]) -> dict[str, Any]:
        """``POST /v1/predict`` : risque de retard d'une commande (champs de
        ``PredictRequest`` ; variante B si ``shipping_date`` est fournie)."""
        return self._request("POST", "/predict", json_body=payload)

    def predictions(
        self,
        only_alerts: bool = False,
        limit: int = 100,
        market: str | None = None,
        shipping_mode: str | None = None,
    ) -> list[dict[str, Any]]:
        """``GET /v1/predictions`` : file des commandes, triée par priorité décroissante."""
        params = {
            "only_alerts": str(only_alerts).lower(),
            "limit": limit,
            "market": market,
            "shipping_mode": shipping_mode,
        }
        return self._request("GET", "/predictions", params=params)

    def prediction(self, prediction_id: str) -> dict[str, Any]:
        """``GET /v1/predictions/{id}`` : détail d'une prédiction (entrées et décisions)."""
        return self._request("GET", f"/predictions/{quote(prediction_id, safe='')}")

    def decide(
        self, prediction_id: str, action: str, decided_by: str, note: str | None = None
    ) -> dict[str, Any]:
        """``POST /v1/decisions`` : enregistre la décision humaine sur une prédiction."""
        body = {
            "prediction_id": prediction_id,
            "action": action,
            "decided_by": decided_by,
            "note": note or None,
        }
        return self._request("POST", "/decisions", json_body=body)

    def stats(self) -> dict[str, Any]:
        """``GET /stats`` : volume, taux d'alerte, latence, dernière dérive."""
        return self._request("GET", "/stats", versioned=False)

    def model_info(self) -> dict[str, Any]:
        """``GET /v1/model-info`` : version, seuils et métriques du modèle en service."""
        return self._request("GET", "/model-info")

    def assistant(self, question: str) -> dict[str, Any]:
        """``POST /v1/assistant`` : réponse de l'assistant procédures (phase 7) à une question
        sur les procédures logistiques fictives (réponse, mode, sources, avertissement).

        Délai d'attente : le plus long du délai du client et de
        ``rag.answer_timeout_seconds`` (``params.yaml``), car le mode génératif interroge un
        modèle de langage.
        """
        timeout = max(self.timeout, get_params().rag.answer_timeout_seconds)
        return self._request(
            "POST", "/assistant", json_body={"question": question}, timeout=timeout
        )
