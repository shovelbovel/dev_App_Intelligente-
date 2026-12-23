"""Configuration centrale de DelayWatch.

Ce module est la **seule** source :
- des paramètres du projet (``params.yaml``), via :func:`get_params` ;
- des réglages d'environnement (variables ``DELAYWATCH_*``, ``DATABASE_URL``…), via
  :func:`get_settings` ;
- des listes de colonnes : cibles, fuites, données personnelles, exclusions et variables
  d'entrée des variantes A et B. Aucun autre module ne doit redéfinir ces listes.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# ---------------------------------------------------------------------------
# Racine du projet
# ---------------------------------------------------------------------------


def _find_project_root() -> Path:
    """Retourne la racine du projet.

    Ordre : variable ``DELAYWATCH_PROJECT_ROOT``, puis dossier parent du paquet s'il contient
    ``params.yaml`` (installation éditable), sinon le répertoire courant (image Docker).
    """
    env_root = os.environ.get("DELAYWATCH_PROJECT_ROOT")
    if env_root:
        return Path(env_root).resolve()
    package_parent = Path(__file__).resolve().parent.parent
    if (package_parent / "params.yaml").exists():
        return package_parent
    return Path.cwd().resolve()


PROJECT_ROOT: Path = _find_project_root()

# ---------------------------------------------------------------------------
# Colonnes du CSV brut DataCo (53 colonnes, ordre du fichier)
# ---------------------------------------------------------------------------

RAW_COLUMNS: list[str] = [
    "Type",
    "Days for shipping (real)",
    "Days for shipment (scheduled)",
    "Benefit per order",
    "Sales per customer",
    "Delivery Status",
    "Late_delivery_risk",
    "Category Id",
    "Category Name",
    "Customer City",
    "Customer Country",
    "Customer Email",
    "Customer Fname",
    "Customer Id",
    "Customer Lname",
    "Customer Password",
    "Customer Segment",
    "Customer State",
    "Customer Street",
    "Customer Zipcode",
    "Department Id",
    "Department Name",
    "Latitude",
    "Longitude",
    "Market",
    "Order City",
    "Order Country",
    "Order Customer Id",
    "order date (DateOrders)",
    "Order Id",
    "Order Item Cardprod Id",
    "Order Item Discount",
    "Order Item Discount Rate",
    "Order Item Id",
    "Order Item Product Price",
    "Order Item Profit Ratio",
    "Order Item Quantity",
    "Sales",
    "Order Item Total",
    "Order Profit Per Order",
    "Order Region",
    "Order State",
    "Order Status",
    "Order Zipcode",
    "Product Card Id",
    "Product Category Id",
    "Product Description",
    "Product Image",
    "Product Name",
    "Product Price",
    "Product Status",
    "shipping date (DateOrders)",
    "Shipping Mode",
]

# Noms bruts utilisés par le code
COL_ORDER_ID = "Order Id"
COL_ORDER_DATE = "order date (DateOrders)"
COL_SHIPPING_DATE = "shipping date (DateOrders)"
COL_DAYS_REAL = "Days for shipping (real)"
COL_DAYS_SCHEDULED = "Days for shipment (scheduled)"
COL_DELIVERY_STATUS = "Delivery Status"
COL_LATE_RISK = "Late_delivery_risk"
COL_ORDER_STATUS = "Order Status"

# Filtrage des commandes annulées (étude §4.2)
CANCELLED_DELIVERY_STATUS: frozenset[str] = frozenset({"Shipping canceled"})
CANCELLED_ORDER_STATUS: frozenset[str] = frozenset({"CANCELED", "SUSPECTED_FRAUD"})

# ---------------------------------------------------------------------------
# Cibles, fuites, données personnelles, exclusions
# ---------------------------------------------------------------------------

#: Cible de classification (construite depuis ``Late_delivery_risk``).
TARGET_CLASSIF = "late"
#: Cible de régression : ``Days for shipping (real) − Days for shipment (scheduled)``.
TARGET_REGRESSION = "delay_days"

#: Colonnes connues seulement après la livraison : jamais en entrée d'un modèle ni de l'API.
LEAKAGE_COLUMNS: list[str] = [COL_DAYS_REAL, COL_DELIVERY_STATUS, COL_LATE_RISK]

#: Données personnelles supprimées dès l'ingestion (étude §4.2 et §8).
PERSONAL_COLUMNS: list[str] = [
    "Customer Fname",
    "Customer Lname",
    "Customer Email",
    "Customer Password",
    "Customer Street",
    "Customer Zipcode",
    "Customer City",
    "Customer State",
    "Customer Id",
    "Order Customer Id",
    "Latitude",
    "Longitude",
    "Order Zipcode",
    "Product Image",
    "Product Description",
]

#: Géographie plus fine que marché / région / pays : supprimée aussi à l'ingestion
#: (on ne garde que marché, région et pays de la commande, étude §8 Q2).
PRECISE_GEO_COLUMNS: list[str] = ["Customer Country", "Order City", "Order State"]

#: Colonnes supprimées à l'ingestion (personnelles + géographie fine).
DROPPED_AT_INGESTION: list[str] = PERSONAL_COLUMNS + PRECISE_GEO_COLUMNS

#: Colonnes comptables ou de statut exclues des entrées (étude §4.1).
EXCLUDED_COLUMNS: list[str] = [
    "Benefit per order",
    "Order Profit Per Order",
    "Order Item Profit Ratio",
    COL_ORDER_STATUS,
]

# ---------------------------------------------------------------------------
# Niveau commande : renommage des colonnes constantes par commande
# ---------------------------------------------------------------------------

#: Colonnes brutes constantes au sein d'une commande -> nom au niveau commande.
ORDER_LEVEL_COLUMNS: dict[str, str] = {
    COL_ORDER_DATE: "order_date",
    COL_SHIPPING_DATE: "shipping_date",
    "Shipping Mode": "shipping_mode",
    "Market": "market",
    "Order Region": "order_region",
    "Order Country": "order_country",
    "Customer Segment": "customer_segment",
    "Type": "payment_type",
    COL_DAYS_SCHEDULED: "scheduled_days",
    COL_DAYS_REAL: "days_real",
    COL_LATE_RISK: "late_delivery_risk",
    COL_DELIVERY_STATUS: "delivery_status",
}

#: Variables catégorielles encodées en one-hot (faible cardinalité).
ONEHOT_FEATURES: list[str] = [
    "shipping_mode",
    "market",
    "payment_type",
    "customer_segment",
    "department_name",
    "order_region",
    "category_name",
]
#: Variables catégorielles encodées par fréquence (forte cardinalité).
FREQUENCY_FEATURES: list[str] = ["order_country"]
#: Variables numériques connues à la validation de la commande.
NUMERIC_FEATURES_A: list[str] = [
    "scheduled_days",
    "quantity_total",
    "sales",
    "order_total",
    "n_items",
    "order_weekday",
    "order_month",
]
#: Variable ajoutée à l'expédition (variante B) : délai de préparation en jours.
PREP_FEATURE = "prep_days"

#: Entrées de la variante A (validation de la commande).
FEATURES_A: list[str] = ONEHOT_FEATURES + FREQUENCY_FEATURES + NUMERIC_FEATURES_A
#: Entrées de la variante B (expédition) = A + délai de préparation.
FEATURES_B: list[str] = FEATURES_A + [PREP_FEATURE]

#: Noms interdits en entrée d'un modèle : fuites (noms bruts et renommés), cibles,
#: données personnelles et colonnes exclues. Un pipeline qui en reçoit une lève une erreur.
FORBIDDEN_INPUT_COLUMNS: frozenset[str] = frozenset(
    LEAKAGE_COLUMNS
    + [ORDER_LEVEL_COLUMNS[c] for c in LEAKAGE_COLUMNS]
    + [TARGET_CLASSIF, TARGET_REGRESSION]
    + DROPPED_AT_INGESTION
    + EXCLUDED_COLUMNS
)

Variant = Literal["A", "B"]


def features_for(variant: Variant) -> list[str]:
    """Retourne la liste des variables d'entrée d'une variante."""
    return list(FEATURES_A if variant == "A" else FEATURES_B)


# ---------------------------------------------------------------------------
# params.yaml
# ---------------------------------------------------------------------------


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DataParams(_Strict):
    raw_path: Path
    encoding: str
    date_format: str
    processed_dir: Path


class SplitParams(_Strict):
    train_end: str
    val_start: str
    val_end: str
    test_start: str

    @model_validator(mode="after")
    def _check_order(self) -> SplitParams:
        if not (self.train_end < self.val_start <= self.val_end < self.test_start):
            raise ValueError("Dates de découpage incohérentes : train < val < test attendu.")
        return self


class PathParams(_Strict):
    models_dir: Path
    reports_dir: Path


class MlflowParams(_Strict):
    experiment: str
    store_dir: Path


ClassifierFamily = Literal["logreg", "random_forest", "xgboost"]
RegressorFamily = Literal["linear", "xgboost"]


class ModelParams(_Strict):
    classifier: Literal["xgboost"]
    classifier_params: dict = Field(default_factory=dict)
    regressor: Literal["xgboost"]
    regressor_params: dict = Field(default_factory=dict)
    classifier_candidates: dict[ClassifierFamily, list[dict]]
    regressor_candidates: dict[RegressorFamily, list[dict]]

    def classifier_grid(self) -> dict[str, list[dict]]:
        """Grille effective : ``classifier_params`` remplace la grille XGBoost s'il est rempli."""
        grid = {k: list(v) for k, v in self.classifier_candidates.items()}
        if self.classifier_params:
            grid["xgboost"] = [dict(self.classifier_params)]
        return grid

    def regressor_grid(self) -> dict[str, list[dict]]:
        """Grille effective du régresseur (``regressor_params`` remplace la grille XGBoost)."""
        grid = {k: list(v) for k, v in self.regressor_candidates.items()}
        if self.regressor_params:
            grid["xgboost"] = [dict(self.regressor_params)]
        return grid


ThresholdStrategy = Literal["max_f1_on_val", "max_f1_min_precision"]


class ThresholdParams(_Strict):
    strategy: ThresholdStrategy
    min_precision: float = Field(ge=0.0, le=1.0)
    reference_strategy: ThresholdStrategy


class AcceptanceParams(_Strict):
    f1_variant_a_min: float
    f1_variant_a_gain_vs_baseline: float
    mae_regression_max_days: float
    f1_variant_b_min: float


class BaselineBParams(_Strict):
    prep_days_threshold: float


class ClusteringParams(_Strict):
    k_range: tuple[int, int]


class DriftParams(_Strict):
    min_requests: int
    mean_shift_threshold: float
    #: Part maximale des prédictions récentes dont la catégorie de produit est absente de
    #: l'entraînement (phase 5) ; au-delà, dérive signalée.
    new_category_share_max: float = Field(ge=0.0, le=1.0)


class ApiParams(_Strict):
    version_prefix: str


RagBackend = Literal["tfidf", "embeddings"]
LlmEffort = Literal["low", "medium", "high", "xhigh", "max"]


class RagLlmParams(_Strict):
    """Mode génératif de l'assistant procédures (phase 7).

    Utilisé seulement si ``RAG_LLM_API_KEY`` est définie : le modèle de langage (Claude
    d'Anthropic) ne reçoit que la question et les extraits de procédures retrouvés.
    """

    model: str = Field(min_length=1)
    effort: LlmEffort
    max_tokens: int = Field(gt=0)
    #: Attente maximale d'un appel au modèle (secondes).
    timeout_seconds: float = Field(gt=0)
    #: Nouvelles tentatives du client en cas d'erreur transitoire (0 : aucune).
    max_retries: int = Field(ge=0)


class RagParams(_Strict):
    """Assistant procédures (phase 7) : documents, index de recherche et réponse.

    L'attente maximale du serveur auprès du modèle de langage,
    ``llm.timeout_seconds * (llm.max_retries + 1)``, doit rester strictement inférieure à
    ``answer_timeout_seconds`` : le serveur répond (au besoin en mode extractif) avant que
    le client cesse d'attendre. Ce budget est un minimum : avec ``llm.max_retries`` > 0,
    chaque nouvelle tentative peut en plus attendre le délai ``Retry-After`` demandé par le
    service (non plafonné par le SDK), d'où ``max_retries: 0`` dans ``params.yaml``.
    """

    docs_dir: Path
    #: Sous-dossier du dossier des modèles où l'index est écrit (``models/rag_index``).
    index_subdir: str = Field(min_length=1)
    backend: RagBackend
    embedding_model: str = Field(min_length=1)
    chunk_max_words: int = Field(gt=0)
    chunk_overlap_words: int = Field(ge=0)
    top_k: int = Field(gt=0)
    #: Score cosinus minimal d'un passage pour être retenu comme source.
    min_score: float = Field(ge=0.0, le=1.0)
    #: Attente maximale du client (interface) pour ``POST /v1/assistant`` (secondes).
    answer_timeout_seconds: float = Field(gt=0)
    llm: RagLlmParams

    @model_validator(mode="after")
    def _check_values(self) -> RagParams:
        if self.chunk_overlap_words >= self.chunk_max_words:
            raise ValueError(
                "rag.chunk_overlap_words doit être strictement inférieur à rag.chunk_max_words."
            )
        subdir = Path(self.index_subdir)
        if subdir.is_absolute() or subdir.anchor or ".." in subdir.parts:
            raise ValueError(
                "rag.index_subdir doit être un sous-dossier relatif du dossier des modèles."
            )
        llm_budget = self.llm.timeout_seconds * (self.llm.max_retries + 1)
        if llm_budget >= self.answer_timeout_seconds:
            raise ValueError(
                "rag.llm.timeout_seconds * (rag.llm.max_retries + 1) "
                f"({llm_budget:g} s) doit être strictement inférieur à "
                f"rag.answer_timeout_seconds ({self.answer_timeout_seconds:g} s) : le serveur "
                "doit répondre (au besoin en mode extractif) avant que le client cesse "
                "d'attendre."
            )
        return self


class Params(_Strict):
    """Contenu typé de ``params.yaml``."""

    seed: int
    data: DataParams
    split: SplitParams
    paths: PathParams
    mlflow: MlflowParams
    model: ModelParams
    threshold: ThresholdParams
    acceptance: AcceptanceParams
    baseline_b: BaselineBParams
    clustering: ClusteringParams
    drift: DriftParams
    api: ApiParams
    rag: RagParams

    def resolve(self, path: Path) -> Path:
        """Rend un chemin de ``params.yaml`` absolu par rapport à la racine du projet."""
        return path if path.is_absolute() else PROJECT_ROOT / path


def params_path() -> Path:
    """Chemin de ``params.yaml`` (surchargeable par ``DELAYWATCH_PARAMS``)."""
    return Path(os.environ.get("DELAYWATCH_PARAMS", PROJECT_ROOT / "params.yaml"))


def load_params(path: Path | None = None) -> Params:
    """Lit et valide un fichier ``params.yaml``."""
    path = path or params_path()
    with open(path, encoding="utf-8") as fh:
        return Params.model_validate(yaml.safe_load(fh))


@lru_cache(maxsize=1)
def get_params() -> Params:
    """Paramètres du projet (mis en cache ; ``get_params.cache_clear()`` pour relire)."""
    return load_params()


# ---------------------------------------------------------------------------
# Réglages d'environnement
# ---------------------------------------------------------------------------


class Settings(BaseSettings):
    """Réglages lus dans l'environnement (préfixe ``DELAYWATCH_``) ou dans ``.env``."""

    model_config = SettingsConfigDict(
        env_prefix="DELAYWATCH_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    env: Literal["dev", "test", "prod"] = "dev"
    api_key: str | None = None
    model_dir: Path = PROJECT_ROOT / "models"
    log_dir: Path = PROJECT_ROOT / "logs"
    api_url: str = "http://localhost:8000"
    cors_origins: str = "http://localhost:8501"
    rate_limit: str = "60/minute"
    database_url: str = Field(
        default="sqlite:///./delaywatch.db", validation_alias="DATABASE_URL"
    )
    rag_llm_api_key: str | None = Field(default=None, validation_alias="RAG_LLM_API_KEY")

    @property
    def cors_origin_list(self) -> list[str]:
        """Origines CORS autorisées (liste séparée par des virgules)."""
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Réglages d'environnement (mis en cache ; ``get_settings.cache_clear()`` pour relire)."""
    return Settings()
