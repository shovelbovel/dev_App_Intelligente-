"""Sécurité de l'API (étude §7 et §8 Q8) : clé d'API, limite de débit, CORS.

- clé dans l'en-tête ``X-API-Key``, comparée en temps constant (``secrets.compare_digest``)
  à ``DELAYWATCH_API_KEY`` ;
- l'API **refuse de démarrer** si la clé est absente ou vaut ``change-me`` (sauf
  ``DELAYWATCH_ENV=test``) ;
- limite de débit ``DELAYWATCH_RATE_LIMIT`` (bibliothèque ``limits``, fenêtre glissante) par
  clé valide (empreinte) ou, à défaut, par adresse IP → HTTP 429. C'est une dépendance
  FastAPI explicite : le middleware slowapi ne voit pas les routes d'un ``APIRouter`` inclus
  avec FastAPI ≥ 0.16x (routeurs imbriqués), il les laissait donc passer sans limite ;
- CORS limité à ``DELAYWATCH_CORS_ORIGINS``.

La clé n'est jamais journalisée : seule une empreinte courte (``key_id``) l'est.
"""

from __future__ import annotations

import hashlib
import secrets

from fastapi import FastAPI, HTTPException, Request, Security, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import APIKeyHeader
from limits import RateLimitItem, parse
from limits.storage import MemoryStorage
from limits.strategies import MovingWindowRateLimiter

from delaywatch.config import Settings

API_KEY_HEADER = "X-API-Key"
#: Valeurs de clé refusées hors environnement de test.
INSECURE_KEYS = frozenset({"", "change-me"})

api_key_header = APIKeyHeader(
    name=API_KEY_HEADER,
    auto_error=False,
    description="Clé d'API (variable DELAYWATCH_API_KEY côté serveur).",
)


class InsecureConfigurationError(RuntimeError):
    """Configuration de sécurité inacceptable : l'API ne démarre pas."""


def check_startup_settings(settings: Settings) -> None:
    """Refuse une clé absente ou par défaut, sauf en environnement de test."""
    if settings.env == "test":
        return
    if settings.api_key is None or settings.api_key.strip() in INSECURE_KEYS:
        raise InsecureConfigurationError(
            "DELAYWATCH_API_KEY absente ou égale à la valeur par défaut « change-me » : "
            "définir une vraie clé dans .env avant de démarrer l'API."
        )


def key_id(api_key: str | None) -> str | None:
    """Empreinte courte et non réversible d'une clé (pour les journaux)."""
    if not api_key:
        return None
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:12]


def _valid_key(request: Request, api_key: str | None) -> bool:
    expected = request.app.state.settings.api_key
    return bool(api_key) and bool(expected) and secrets.compare_digest(
        api_key.encode("utf-8"), expected.encode("utf-8")
    )


def require_api_key(request: Request, api_key: str | None = Security(api_key_header)) -> str:
    """Dépendance : vérifie l'en-tête ``X-API-Key`` ; retourne l'empreinte de la clé."""
    if not _valid_key(request, api_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Clé d'API manquante ou invalide (en-tête X-API-Key).",
            headers={"WWW-Authenticate": "API-Key"},
        )
    return key_id(api_key) or ""


def client_ip(request: Request) -> str:
    """Adresse du client (``127.0.0.1`` si inconnue)."""
    return request.client.host if request.client else "127.0.0.1"


def rate_limit_key(request: Request) -> str:
    """Clé de limitation : empreinte d'une clé valide, sinon adresse IP.

    Une clé invalide compte sur l'IP : changer de clé à chaque essai ne contourne pas la limite.
    """
    api_key = request.headers.get(API_KEY_HEADER)
    if _valid_key(request, api_key):
        return f"key:{key_id(api_key)}"
    return f"ip:{client_ip(request)}"


class RateLimiter:
    """Limiteur en mémoire (un processus) : ``DELAYWATCH_RATE_LIMIT``, ex. ``60/minute``."""

    def __init__(self, rate: str) -> None:
        self.item: RateLimitItem = parse(rate)
        self.strategy = MovingWindowRateLimiter(MemoryStorage())

    def hit(self, key: str) -> bool:
        """Compte une requête ; ``False`` si la limite est dépassée."""
        return self.strategy.hit(self.item, key)


def enforce_rate_limit(request: Request) -> None:
    """Dépendance : HTTP 429 (en français) si la limite de débit est dépassée."""
    limiter: RateLimiter = request.app.state.rate_limiter
    if not limiter.hit(rate_limit_key(request)):
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Trop de requêtes : limite {limiter.item} dépassée, réessayer plus tard.",
            headers={"Retry-After": str(limiter.item.get_expiry())},
        )


def install_security(app: FastAPI, settings: Settings) -> RateLimiter:
    """Installe CORS et le limiteur de débit sur l'application ; retourne le limiteur.

    Les routes protégées déclarent ``Depends(enforce_rate_limit)`` ; ``/health`` ne le fait
    pas (supervision).
    """
    limiter = RateLimiter(settings.rate_limit)
    app.state.rate_limiter = limiter
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_methods=["GET", "POST"],
        allow_headers=[API_KEY_HEADER, "Content-Type"],
    )
    return limiter
