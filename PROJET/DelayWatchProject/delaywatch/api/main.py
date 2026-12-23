"""API FastAPI de DelayWatch.

Lancement : ``uvicorn delaywatch.api.main:app --port 8000`` (documentation sur ``/docs``).

Au démarrage (lifespan), une seule fois : contrôle de sécurité, chargement de
``model_info.json`` et des modèles depuis ``DELAYWATCH_MODEL_DIR``, construction des
explicateurs, création des tables si besoin, chargement (facultatif) de l'index des
procédures de l'assistant (``DELAYWATCH_MODEL_DIR/<rag.index_subdir>``, phase 7).

Routes :
- ``GET /health`` (sans authentification) ;
- ``POST /v1/predict``, ``GET /v1/predictions``, ``GET /v1/predictions/{id}``,
  ``POST /v1/decisions``, ``GET /v1/model-info``, ``POST /v1/assistant``, ``GET /stats``
  (clé ``X-API-Key``, limite de débit commune).

Assistant procédures (``POST /v1/assistant``) : facultatif, il ne change jamais le
« status » de ``/health`` (champ ``assistant_available``) ; sans index, la route répond 503.
En mode génératif (``RAG_LLM_API_KEY``), seuls la question et les extraits retrouvés sont
envoyés au modèle de langage ; un garde-fou heuristique retient les questions qui semblent
contenir un identifiant, un e-mail ou un téléphone (noms et adresses postales ne sont pas
détectés de façon fiable). La question n'est jamais journalisée.

Journaux (``DELAYWATCH_LOG_DIR``) — contrat utilisé par la surveillance (phase 5) :
- ``requests.jsonl`` : une ligne par requête ``{timestamp, method, path, status,
  latency_ms, key_id}`` (jamais la clé ni le corps de la requête, donc jamais la question
  posée à l'assistant) ;
- ``predictions.jsonl`` : une ligne par prédiction ``{timestamp, prediction_id, variant,
  input: <champs autorisés de PredictRequest>, output: {late_probability, alert, threshold,
  estimated_delay_days, priority_score, model_version}}`` ;
- ``drift_latest.json`` (écrit par la surveillance, phase 5) : repris tel quel dans
  ``/stats``.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from collections import deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query, Request, status
from fastapi.responses import JSONResponse
from sqlalchemy import Integer, cast, func, select
from sqlalchemy.orm import Session, selectinload

from delaywatch import __version__
from delaywatch.api.schemas import (
    AssistantRequest,
    AssistantResponse,
    DecisionRequest,
    DecisionResponse,
    HealthResponse,
    Market,
    ModelInfoResponse,
    PredictionDetail,
    PredictionItem,
    PredictRequest,
    PredictResponse,
    ShippingMode,
    StatsResponse,
)
from delaywatch.api.security import (
    API_KEY_HEADER,
    check_startup_settings,
    enforce_rate_limit,
    install_security,
    key_id,
    require_api_key,
)
from delaywatch.config import Settings, get_params, get_settings
from delaywatch.db.models import Decision, Prediction
from delaywatch.db.session import (
    create_tables,
    database_reachable,
    get_session,
    make_engine,
    make_session_factory,
)
from delaywatch.predict import Artefacts, ModelNotLoadedError, load_artefacts, predict_order
from delaywatch.rag.assistant import Assistant
from delaywatch.rag.index import RagIndexError

logger = logging.getLogger("delaywatch.api")

REQUESTS_LOG = "requests.jsonl"
PREDICTIONS_LOG = "predictions.jsonl"
DRIFT_FILE = "drift_latest.json"
LATENCY_WINDOW = 1000

#: Détail de la réponse 503 de ``POST /v1/assistant`` quand l'index n'est pas chargé.
ASSISTANT_UNAVAILABLE = (
    "Assistant procédures indisponible : index des procédures absent ou illisible "
    "(construire l'index : python -m delaywatch.rag.index)."
)

DESCRIPTION = """
API de **prédiction des retards de livraison** (sujet 7, dataset DataCo).

- **Variante A** (validation de la commande) : informations connues à la commande.
- **Variante B** (expédition) : A + date d'expédition. ⚠️ Sur DataCo, la date d'expédition
  contient le délai réel : les scores de B sont surestimés (fuite documentée, ADR 001).

Le système **propose** (probabilité, alerte, retard estimé, facteurs), le responsable
logistique **décide** (`POST /v1/decisions`). Toutes les routes sauf `/health` exigent
l'en-tête `X-API-Key`. Aucune variable post-livraison ni donnée personnelle n'est acceptée.

**Assistant procédures** (`POST /v1/assistant`, facultatif) : réponses tirées de procédures
logistiques **fictives**, avec leurs sources ; en mode génératif, seuls la question et les
extraits retrouvés sont envoyés au modèle de langage. Un garde-fou heuristique retient les
questions qui semblent contenir un identifiant, un e-mail ou un téléphone, mais les noms et
adresses postales ne sont pas détectés de façon fiable : n'y saisir aucune donnée de
commande ni de client.
"""

TAGS = [
    {"name": "Prédiction", "description": "Risque de retard d'une commande."},
    {"name": "File", "description": "Commandes à risque triées par priorité."},
    {"name": "Décisions", "description": "Actions décidées par un humain."},
    {"name": "Modèle", "description": "Version et seuils du modèle en service."},
    {
        "name": "Assistant",
        "description": "Questions sur les procédures logistiques fictives (sources citées).",
    },
    {"name": "Supervision", "description": "État du service et statistiques."},
]


# ---------------------------------------------------------------------------
# Journaux
# ---------------------------------------------------------------------------


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    """Ajoute une ligne JSON (UTF-8) à un journal."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def log_prediction(
    log_dir: Path, request: PredictRequest, result: dict[str, Any], prediction_id: str
) -> None:
    """Journalise les champs autorisés de la requête et la sortie (utilisé par la dérive)."""
    append_jsonl(
        log_dir / PREDICTIONS_LOG,
        {
            "timestamp": datetime.now(UTC).isoformat(),
            "prediction_id": prediction_id,
            "variant": result["variant"],
            "input": request.model_dump(mode="json"),
            "output": {
                k: result[k]
                for k in (
                    "late_probability",
                    "alert",
                    "threshold",
                    "estimated_delay_days",
                    "priority_score",
                    "model_version",
                )
            },
        },
    )


def read_latest_drift(log_dir: Path) -> dict[str, Any] | None:
    """Dernier résultat de dérive écrit par la surveillance (phase 5), s'il existe."""
    path = log_dir / DRIFT_FILE
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text("utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


# ---------------------------------------------------------------------------
# Dépendances
# ---------------------------------------------------------------------------


def get_artefacts(request: Request) -> Artefacts:
    """Modèles chargés au démarrage ; 503 s'ils sont absents."""
    artefacts = getattr(request.app.state, "artefacts", None)
    if artefacts is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Modèle non chargé : vérifier DELAYWATCH_MODEL_DIR et model_info.json.",
        )
    return artefacts


def get_assistant(request: Request) -> Assistant:
    """Assistant procédures chargé au démarrage ; 503 si l'index est absent ou illisible."""
    assistant = getattr(request.app.state, "assistant", None)
    if assistant is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=ASSISTANT_UNAVAILABLE
        )
    return assistant


def load_assistant(settings: Settings) -> Assistant | None:
    """Assistant procédures (index ``DELAYWATCH_MODEL_DIR/<rag.index_subdir>``) ou ``None``.

    L'assistant est facultatif : un index absent ou illisible est seulement signalé au
    journal, en français (jamais la clé ``RAG_LLM_API_KEY`` ; le message d'une erreur
    autre que celle de l'index n'est pas repris). Aucune erreur de chargement, même
    inattendue, n'empêche l'API de démarrer (``/health`` et ``/v1/predict`` restent servis).
    """
    try:
        assistant = Assistant.from_settings(settings, get_params())
    except RagIndexError as exc:
        logger.warning("Assistant procédures indisponible : %s", exc)
        return None
    except (OSError, ValueError) as exc:
        logger.warning(
            "Assistant procédures indisponible : erreur de chargement (%s).",
            type(exc).__name__,
        )
        return None
    except Exception as exc:  # filet de sécurité : index corrompu (TypeError, RecursionError…)
        logger.warning(
            "Assistant procédures indisponible : erreur inattendue au chargement (%s).",
            type(exc).__name__,
        )
        return None
    logger.info("Assistant procédures disponible : mode %s.", assistant.mode)
    return assistant


def _item(p: Prediction) -> dict[str, Any]:
    return {
        "prediction_id": p.id,
        "order_ref": p.order_ref,
        "created_at": p.created_at,
        "variant": p.variant,
        "late_probability": p.probability,
        "alert": p.alert,
        "threshold": p.threshold,
        "estimated_delay_days": p.estimated_delay_days,
        "priority_score": p.priority_score,
        "model_version": p.model_version,
        "market": p.market,
        "shipping_mode": p.shipping_mode,
        "last_decision": p.decisions[-1].action if p.decisions else None,
    }


def _decision(d: Decision) -> dict[str, Any]:
    return {
        "id": d.id,
        "prediction_id": d.prediction_id,
        "action": d.action,
        "decided_by": d.decided_by,
        "note": d.note,
        "created_at": d.created_at,
    }


# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Démarrage : sécurité, base, modèles, explicateurs et assistant procédures (une seule
    fois)."""
    settings: Settings = app.state.settings
    check_startup_settings(settings)
    settings.log_dir.mkdir(parents=True, exist_ok=True)
    engine = make_engine(settings.database_url)
    app.state.engine = engine
    app.state.session_factory = make_session_factory(engine)
    try:
        create_tables(engine)
    except Exception as exc:  # base injoignable : l'API démarre, /health le signale
        logger.error("Création des tables impossible : %s", exc)
    try:
        app.state.artefacts = load_artefacts(settings.model_dir)
        logger.info("Modèle chargé : version %s", app.state.artefacts.version)
    except (ModelNotLoadedError, OSError, ValueError) as exc:
        app.state.artefacts = None
        logger.error("Modèle non chargé : %s", exc)
    app.state.assistant = load_assistant(settings)
    yield
    engine.dispose()


def create_app(settings: Settings | None = None) -> FastAPI:
    """Construit l'application (réglages injectables pour les tests)."""
    settings = settings or get_settings()
    app = FastAPI(
        title="DelayWatch API",
        description=DESCRIPTION,
        version=__version__,
        openapi_tags=TAGS,
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.artefacts = None
    app.state.assistant = None
    app.state.request_count = 0
    app.state.predict_latencies = deque(maxlen=LATENCY_WINDOW)
    install_security(app, settings)

    @app.middleware("http")
    async def log_requests(request: Request, call_next: Any) -> Any:
        """Journal JSON de chaque requête (sans clé ni corps)."""
        start = time.perf_counter()
        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
            return response
        finally:
            latency = (time.perf_counter() - start) * 1000
            app.state.request_count += 1
            if request.url.path.endswith("/predict") and status_code == 200:
                app.state.predict_latencies.append(latency)
            append_jsonl(
                settings.log_dir / REQUESTS_LOG,
                {
                    "timestamp": datetime.now(UTC).isoformat(),
                    "method": request.method,
                    "path": request.url.path,
                    "status": status_code,
                    "latency_ms": round(latency, 2),
                    "key_id": key_id(request.headers.get(API_KEY_HEADER)),
                },
            )

    @app.exception_handler(Exception)
    async def internal_error(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Erreur interne sur %s", request.url.path)
        return JSONResponse(status_code=500, content={"detail": "Erreur interne du serveur."})

    @app.get("/health", response_model=HealthResponse, tags=["Supervision"])
    def health(request: Request) -> dict[str, Any]:
        """État du service : modèle chargé, version, base joignable, assistant procédures
        disponible (sans authentification). L'assistant, facultatif, ne change pas
        « status »."""
        artefacts = request.app.state.artefacts
        db_ok = database_reachable(request.app.state.engine)
        return {
            "status": "ok" if artefacts is not None and db_ok else "degraded",
            "model_loaded": artefacts is not None,
            "model_version": artefacts.version if artefacts is not None else None,
            "db_reachable": db_ok,
            "assistant_available": request.app.state.assistant is not None,
        }

    protected = [Depends(enforce_rate_limit), Depends(require_api_key)]
    router = APIRouter(prefix=get_params().api.version_prefix, dependencies=protected)

    @router.post("/predict", response_model=PredictResponse, tags=["Prédiction"])
    def predict(
        payload: PredictRequest,
        request: Request,
        artefacts: Artefacts = Depends(get_artefacts),
        session: Session = Depends(get_session),
    ) -> dict[str, Any]:
        """Risque de retard d'une commande (variante B si `shipping_date` est fournie)."""
        result = predict_order(payload.model_dump(), artefacts)
        prediction_id = str(uuid.uuid4())
        session.add(
            Prediction(
                id=prediction_id,
                order_ref=payload.order_ref,
                created_at=result["computed_at"],
                variant=result["variant"],
                probability=result["late_probability"],
                alert=result["alert"],
                threshold=result["threshold"],
                estimated_delay_days=result["estimated_delay_days"],
                priority_score=result["priority_score"],
                model_version=result["model_version"],
                market=payload.market,
                shipping_mode=payload.shipping_mode,
                input_json=payload.model_dump(mode="json"),
            )
        )
        session.commit()
        log_prediction(request.app.state.settings.log_dir, payload, result, prediction_id)
        return {"prediction_id": prediction_id, **result}

    @router.get("/predictions", response_model=list[PredictionItem], tags=["File"])
    def list_predictions(
        only_alerts: bool = Query(False, description="Seulement les commandes en alerte."),
        limit: int = Query(100, ge=1, le=1000),
        market: Market | None = Query(None),
        shipping_mode: ShippingMode | None = Query(None),
        session: Session = Depends(get_session),
    ) -> list[dict[str, Any]]:
        """File des commandes, triée par score de priorité décroissant."""
        query = select(Prediction).options(selectinload(Prediction.decisions))
        if only_alerts:
            query = query.where(Prediction.alert.is_(True))
        if market:
            query = query.where(Prediction.market == market)
        if shipping_mode:
            query = query.where(Prediction.shipping_mode == shipping_mode)
        query = query.order_by(Prediction.priority_score.desc(), Prediction.created_at.desc())
        return [_item(p) for p in session.scalars(query.limit(limit))]

    @router.get("/predictions/{prediction_id}", response_model=PredictionDetail, tags=["File"])
    def get_prediction(prediction_id: str, session: Session = Depends(get_session)) -> dict:
        """Détail d'une prédiction : entrées et décisions."""
        p = session.get(Prediction, prediction_id, options=[selectinload(Prediction.decisions)])
        if p is None:
            raise HTTPException(status_code=404, detail="Prédiction introuvable.")
        return {**_item(p), "input": p.input_json,
                "decisions": [_decision(d) for d in p.decisions]}

    @router.post("/decisions", response_model=DecisionResponse, status_code=201,
                 tags=["Décisions"])
    def create_decision(payload: DecisionRequest, session: Session = Depends(get_session)) -> dict:
        """Enregistre la décision du responsable logistique (le système propose, l'humain
        décide)."""
        if session.get(Prediction, payload.prediction_id) is None:
            raise HTTPException(status_code=404, detail="Prédiction introuvable.")
        decision = Decision(**payload.model_dump())
        session.add(decision)
        session.commit()
        session.refresh(decision)
        return _decision(decision)

    @router.get("/model-info", response_model=ModelInfoResponse, tags=["Modèle"])
    def model_info(artefacts: Artefacts = Depends(get_artefacts)) -> dict[str, Any]:
        """Fiche du modèle en service : version, date, seuils, métriques de validation."""
        return artefacts.info

    @router.post("/assistant", response_model=AssistantResponse, tags=["Assistant"])
    def ask_assistant(
        payload: AssistantRequest, assistant: Assistant = Depends(get_assistant)
    ) -> dict[str, Any]:
        """Réponse à une question sur les procédures logistiques **fictives**, avec ses
        sources (passages les plus proches, score cosinus).

        Mode extractif par défaut (sans modèle de langage). Mode génératif si
        `RAG_LLM_API_KEY` est définie côté serveur : Claude d'Anthropic reçoit seulement la
        question et les extraits retrouvés. Un garde-fou heuristique n'envoie pas une question
        qui semble contenir un identifiant, un e-mail ou un téléphone (réponse extractive avec
        avertissement) ; les noms et adresses postales ne sont pas détectés de façon fiable :
        ne saisir aucune donnée de commande ni de client. La question n'est jamais journalisée.
        """
        try:
            return assistant.answer(payload.question)
        except RagIndexError:  # index incohérent découvert à la recherche
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=ASSISTANT_UNAVAILABLE
            ) from None

    app.include_router(router)

    @app.get("/stats", response_model=StatsResponse, tags=["Supervision"],
             dependencies=protected)
    def stats(request: Request, session: Session = Depends(get_session)) -> dict[str, Any]:
        """Volume, taux d'alerte (global et par marché), latence, dernière dérive."""
        alert_int = cast(Prediction.alert, Integer)
        n, alert_rate, mean_p = session.execute(
            select(func.count(Prediction.id), func.avg(alert_int), func.avg(Prediction.probability))
        ).one()
        by_market = {
            m: {"n_predictions": c, "alert_rate": round(float(a), 4),
                "mean_probability": round(float(p), 4)}
            for m, c, a, p in session.execute(
                select(Prediction.market, func.count(Prediction.id), func.avg(alert_int),
                       func.avg(Prediction.probability)).group_by(Prediction.market)
            )
        }
        by_variant = dict(
            session.execute(
                select(Prediction.variant, func.count(Prediction.id)).group_by(Prediction.variant)
            ).all()
        )
        latencies = list(request.app.state.predict_latencies)
        p50, p95 = (np.percentile(latencies, [50, 95]) if latencies else (None, None))
        return {
            "n_predictions": int(n),
            "n_requests_since_start": int(request.app.state.request_count),
            "alert_rate": round(float(alert_rate), 4) if n else None,
            "mean_probability": round(float(mean_p), 4) if n else None,
            "by_market": by_market,
            "by_variant": by_variant,
            "latency_ms_p50": round(float(p50), 1) if p50 is not None else None,
            "latency_ms_p95": round(float(p95), 1) if p95 is not None else None,
            "drift": read_latest_drift(request.app.state.settings.log_dir),
        }

    return app


app = create_app()
