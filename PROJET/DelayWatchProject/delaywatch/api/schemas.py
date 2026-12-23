"""Schémas Pydantic de l'API (contrat entre l'API, le client, l'interface et la CLI).

Règle anti-fuite (étude §2.1 et §8) : le schéma d'entrée ne contient **aucune** variable
connue seulement après la livraison (délai réel, statut de livraison, risque de retard) ni
aucune donnée personnelle. ``extra="forbid"`` : un champ inconnu est refusé (HTTP 422).

Variante : si ``shipping_date`` est fournie, l'API utilise la variante B (expédition),
sinon la variante A (validation de la commande).

Assistant procédures (phase 7) : ``AssistantRequest`` ne contient que la question (même règle
``extra="forbid"``) ; la réponse ``AssistantResponse`` cite ses sources, des extraits de
procédures logistiques **fictives**.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ShippingMode = Literal["Standard Class", "Second Class", "First Class", "Same Day"]
Market = Literal["Africa", "Europe", "LATAM", "Pacific Asia", "USCA"]
PaymentType = Literal["DEBIT", "TRANSFER", "CASH", "PAYMENT"]
CustomerSegment = Literal["Consumer", "Corporate", "Home Office"]
Action = Literal["upgrade_shipping", "prioritize_warehouse", "notify_customer", "no_action"]
VariantName = Literal["A", "B"]
AssistantMode = Literal["extractive", "generative"]

#: Longueur maximale d'une question posée à l'assistant procédures (caractères).
QUESTION_MAX_CHARS = 500

PREDICT_EXAMPLE: dict[str, Any] = {
    "order_ref": "CMD-2018-0042",
    "order_date": "2018-01-14T10:30:00",
    "scheduled_days": 2,
    "shipping_mode": "Second Class",
    "market": "LATAM",
    "order_region": "South America",
    "order_country": "Brasil",
    "category_name": "Cleats",
    "department_name": "Apparel",
    "quantity_total": 3,
    "sales": 179.97,
    "order_total": 161.97,
    "n_items": 2,
    "payment_type": "DEBIT",
    "customer_segment": "Consumer",
}


def to_naive_utc(value: datetime) -> datetime:
    """Date sans fuseau, en UTC si un fuseau est fourni (données d'entraînement sans fuseau)."""
    if value.tzinfo is not None:
        return value.astimezone(UTC).replace(tzinfo=None)
    return value


class _Input(BaseModel):
    """Base des schémas d'entrée : tout champ inconnu est refusé."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class PredictRequest(_Input):
    """Commande à évaluer. Seules des informations connues avant la livraison."""

    model_config = ConfigDict(json_schema_extra={"examples": [PREDICT_EXAMPLE]})

    order_ref: str | None = Field(
        default=None, max_length=64, description="Référence interne de la commande (facultatif)."
    )
    order_date: datetime = Field(description="Date et heure de validation de la commande.")
    scheduled_days: int = Field(ge=0, le=10, description="Délai de livraison promis (jours).")
    shipping_mode: ShippingMode
    market: Market
    order_region: str = Field(min_length=1, max_length=64)
    order_country: str = Field(min_length=1, max_length=64)
    category_name: str = Field(min_length=1, max_length=64)
    department_name: str = Field(min_length=1, max_length=64)
    quantity_total: int = Field(gt=0, le=10_000, description="Nombre total d'articles.")
    sales: float = Field(ge=0, description="Montant des ventes avant remise.")
    order_total: float = Field(ge=0, description="Montant total de la commande.")
    n_items: int = Field(ge=1, le=1_000, description="Nombre de lignes de la commande.")
    payment_type: PaymentType
    customer_segment: CustomerSegment
    shipping_date: datetime | None = Field(
        default=None,
        description="Date d'expédition réelle : si fournie, la variante B est utilisée.",
    )

    @field_validator("order_date", "shipping_date")
    @classmethod
    def _naive_utc(cls, value: datetime | None) -> datetime | None:
        return to_naive_utc(value) if value is not None else None

    @model_validator(mode="after")
    def _shipping_after_order(self) -> PredictRequest:
        if self.shipping_date is not None and self.shipping_date < self.order_date:
            raise ValueError("shipping_date doit être postérieure ou égale à order_date.")
        return self

    @property
    def variant(self) -> VariantName:
        """Variante utilisée : B si la date d'expédition est connue."""
        return "B" if self.shipping_date is not None else "A"


class Factor(BaseModel):
    """Variable qui pèse le plus dans la prédiction."""

    feature: str
    value: str | float | int | bool | None
    contribution: float = Field(
        description="Contribution à la prédiction (log-odds ou probabilité selon le modèle)."
    )


class PredictResponse(BaseModel):
    """Résultat d'une prédiction."""

    prediction_id: str
    variant: VariantName
    late_probability: float = Field(ge=0, le=1)
    alert: bool
    threshold: float
    estimated_delay_days: float = Field(description="Retard estimé (réel − promis), en jours.")
    priority_score: float = Field(description="Probabilité de retard × montant de la commande.")
    top_factors: list[Factor]
    known_features: list[str] = Field(description="Variables utilisées par la variante.")
    model_version: str
    computed_at: datetime
    computation_ms: float = Field(description="Durée du calcul de la prédiction (ms).")
    warning: str | None = Field(default=None, description="Avertissement (ex. fuite en B).")


class DecisionRequest(_Input):
    """Décision humaine sur une prédiction."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "prediction_id": "0b6f2c1e-1d2a-4c1b-9a51-2f7d3c9e8a10",
                    "action": "upgrade_shipping",
                    "decided_by": "resp.logistique",
                    "note": "Surclassement en First Class",
                }
            ]
        }
    )

    prediction_id: str = Field(min_length=1, max_length=36)
    action: Action
    decided_by: str = Field(min_length=1, max_length=64)
    note: str | None = Field(default=None, max_length=500)


class DecisionResponse(BaseModel):
    """Décision enregistrée."""

    id: int
    prediction_id: str
    action: Action
    decided_by: str
    note: str | None
    created_at: datetime


class PredictionItem(BaseModel):
    """Prédiction enregistrée (file des commandes à risque)."""

    prediction_id: str
    order_ref: str | None
    created_at: datetime
    variant: VariantName
    late_probability: float
    alert: bool
    threshold: float
    estimated_delay_days: float
    priority_score: float
    model_version: str
    market: str
    shipping_mode: str
    last_decision: Action | None = None


class PredictionDetail(PredictionItem):
    """Prédiction avec ses entrées et ses décisions."""

    input: dict[str, Any]
    decisions: list[DecisionResponse]


class HealthResponse(BaseModel):
    """État du service (sans authentification)."""

    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_version: str | None
    db_reachable: bool
    assistant_available: bool = Field(
        description="Index des procédures chargé (assistant facultatif : sans effet sur "
        "« status »)."
    )


class ModelInfoResponse(BaseModel):
    """Fiche du modèle en service (``model_info.json``)."""

    model_config = ConfigDict(protected_namespaces=())

    version: str
    trained_at: str
    data_md5: str
    variants: dict[str, dict[str, Any]]
    regressor: dict[str, Any] | None


class MarketStats(BaseModel):
    """Statistiques d'un marché."""

    n_predictions: int
    alert_rate: float
    mean_probability: float


class StatsResponse(BaseModel):
    """Statistiques de service et de surveillance."""

    n_predictions: int = Field(description="Prédictions enregistrées en base.")
    n_requests_since_start: int = Field(description="Requêtes reçues depuis le démarrage.")
    alert_rate: float | None
    mean_probability: float | None
    by_market: dict[str, MarketStats]
    by_variant: dict[str, int]
    latency_ms_p50: float | None = Field(description="Latence médiane de /predict (ms).")
    latency_ms_p95: float | None = Field(description="Latence p95 de /predict (ms).")
    drift: dict[str, Any] | None = Field(
        default=None, description="Dernier résultat de dérive (phase 5)."
    )


# ---------------------------------------------------------------------------
# Assistant procédures (phase 7)
# ---------------------------------------------------------------------------


class AssistantRequest(_Input):
    """Question sur les procédures logistiques fictives.

    Seule la question est acceptée (tout autre champ : HTTP 422). Elle ne doit contenir
    aucune donnée de commande ni de client : en mode génératif, elle est envoyée au modèle
    de langage avec les seuls extraits retrouvés (sauf si elle semble contenir un
    identifiant, un e-mail ou un téléphone).
    """

    model_config = ConfigDict(
        json_schema_extra={"examples": [{"question": "Comment rembourser les frais de port ?"}]}
    )

    question: str = Field(
        min_length=3,
        max_length=QUESTION_MAX_CHARS,
        description="Question en français (espaces de début et de fin ignorés).",
    )


class AssistantSource(BaseModel):
    """Passage d'une procédure fictive retenu comme source de la réponse."""

    doc: str = Field(description="Fichier de la procédure (dossier data/rag_docs).")
    title: str = Field(description="Titre de la procédure.")
    section: str | None = Field(description="Section du passage (None : introduction).")
    passage: str = Field(description="Texte du passage.")
    score: float = Field(ge=0, le=1, description="Similarité cosinus avec la question.")


class AssistantResponse(BaseModel):
    """Réponse de l'assistant procédures et ses sources (rangées par score décroissant)."""

    answer: str
    mode: AssistantMode = Field(
        description="extractive : passages les plus proches, sans modèle de langage ; "
        "generative : réponse rédigée par le modèle à partir des seuls passages cités."
    )
    sources: list[AssistantSource] = Field(
        description="Passages utilisés (liste vide si aucune procédure ne correspond)."
    )
    llm_model: str | None = Field(
        default=None, description="Modèle de langage qui a rédigé la réponse (mode génératif)."
    )
    notice: str | None = Field(
        default=None,
        description="Avertissement (mode génératif indisponible, question non envoyée…).",
    )
