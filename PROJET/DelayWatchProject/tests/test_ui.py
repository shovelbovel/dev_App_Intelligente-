"""Tests de l'interface Streamlit (``ui/app.py``) avec ``streamlit.testing.v1.AppTest``.

- Un client factice (mêmes méthodes que ``DelayWatchClient``, réponses en mémoire validées
  contre les schémas de l'API, aucun réseau) est placé dans ``st.session_state["client"]``
  avant le premier rendu ; chaque méthode peut échouer séparément.
- Un test de bout en bout utilise un vrai ``DelayWatchClient`` relié à l'API en mémoire
  (fixture ``api_client`` : petits modèles synthétiques, SQLite).
- Assistant procédures (phase 7) : page proposée seulement si ``/health`` annonce
  ``assistant_available``, question, réponse, mode, avertissement, sources, erreurs de
  l'API, échappement Markdown et retour à la première page quand l'assistant disparaît.
"""

from __future__ import annotations

import copy
import importlib.util
import re
from collections.abc import Callable, Iterable
from datetime import date, datetime, timedelta
from pathlib import Path
from types import ModuleType
from typing import Any, get_args

import httpx
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel
from streamlit.testing.v1 import AppTest

from delaywatch import labels
from delaywatch.api.schemas import (
    PREDICT_EXAMPLE,
    QUESTION_MAX_CHARS,
    Action,
    AssistantResponse,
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
from delaywatch.client import APIError, DelayWatchClient, to_jsonable
from delaywatch.config import get_params
from delaywatch.rag.index import build_index
from tests.conftest import TEST_API_KEY

APP_PATH = Path(__file__).resolve().parent.parent / "ui" / "app.py"
TIMEOUT = 60

PAGE_QUEUE = "File des commandes à risque"
PAGE_NEW_ORDER = "Nouvelle commande"
PAGE_MONITORING = "Pilotage"
PAGE_ASSISTANT = "Assistant procédures"
DRIFT_COMMAND = "python -m delaywatch.drift --log logs/predictions.jsonl"
LATE_RATE_COLUMN = "Taux de retard réel (entraînement)"

#: Clé du client factice : ne doit jamais apparaître à l'écran.
FAKE_API_KEY = "cle-factice-a-ne-jamais-afficher"
MODEL_VERSION = "v-test-2026"
B_WARNING = "Fuite de la cible : les scores de la variante B sont surestimés (cf. ADR 001)."
DOWN = APIError(
    None,
    "API injoignable à l'adresse http://api-factice:8000 : vérifier qu'elle est démarrée et "
    "la variable DELAYWATCH_API_URL.",
)

HEALTH_OK = {
    "status": "ok",
    "model_loaded": True,
    "model_version": MODEL_VERSION,
    "db_reachable": True,
    "assistant_available": False,
}
#: API avec l'index des procédures chargé : page « Assistant procédures » proposée.
HEALTH_ASSISTANT = {**HEALTH_OK, "assistant_available": True}
# File renvoyée par l'API, déjà triée par priorité : A passe avant B malgré une probabilité
# plus faible (montant plus élevé) ; l'interface doit garder cet ordre.
ITEM_A: dict[str, Any] = {
    "prediction_id": "pred-a",
    "order_ref": "CMD-A",
    "created_at": "2026-12-21T09:00:00",
    "variant": "A",
    "late_probability": 0.784,
    "alert": True,
    "threshold": 0.42,
    "estimated_delay_days": 2.3,
    "priority_score": 300.0,
    "model_version": MODEL_VERSION,
    "market": "LATAM",
    "shipping_mode": "Second Class",
    "last_decision": "notify_customer",
}
ITEM_B: dict[str, Any] = {
    "prediction_id": "pred-b",
    "order_ref": "CMD-B",
    "created_at": "2026-12-21T09:05:00",
    "variant": "B",
    "late_probability": 0.95,
    "alert": True,
    "threshold": 0.5,
    "estimated_delay_days": 1.0,
    "priority_score": 50.0,
    "model_version": MODEL_VERSION,
    "market": "Europe",
    "shipping_mode": "Standard Class",
    "last_decision": None,
}
EXISTING_DECISION = {
    "id": 1,
    "prediction_id": "pred-a",
    "action": "notify_customer",
    "decided_by": "chef.quai",
    "note": "Client prévenu par courriel",
    "created_at": "2026-12-21T09:30:00",
}
#: Entrées d'une commande telles que l'API les renvoie dans le détail d'une prédiction.
EXAMPLE_INPUT = PredictRequest.model_validate(PREDICT_EXAMPLE).model_dump(mode="json")
FACTORS = [
    {"feature": "shipping_mode", "value": "Second Class", "contribution": 0.31},
    {"feature": "scheduled_days", "value": 2, "contribution": -0.12},
    {"feature": "order_total", "value": 161.97, "contribution": 0.05},
    {"feature": "market", "value": "LATAM", "contribution": 0.01},
]
KNOWN_FEATURES_A = ["shipping_mode", "market", "scheduled_days", "order_total"]

STATS: dict[str, Any] = {
    "n_predictions": 12,
    "n_requests_since_start": 40,
    "alert_rate": 0.5,
    "mean_probability": 0.61,
    "by_market": {
        "Europe": {"n_predictions": 8, "alert_rate": 0.625, "mean_probability": 0.66},
        "LATAM": {"n_predictions": 4, "alert_rate": 0.25, "mean_probability": 0.51},
    },
    "by_variant": {"A": 9, "B": 3},
    "latency_ms_p50": 12.5,
    "latency_ms_p95": 48.0,
    "drift": None,
}
# Format du résultat de dérive (contrat de la phase 5).
DRIFT: dict[str, Any] = {
    "computed_at": "2026-12-21T10:00:00+00:00",
    "status": "drift",
    "message": "DÉRIVE détectée sur shipping_mode=Same Day.",
    "n_predictions": 42,
    "min_requests": 30,
    "mean_shift_threshold": 0.5,
    "new_category_share_max": 0.1,
    "numeric": [
        {
            "feature": "order_total",
            "mean_ref": 1.0,
            "std_ref": 1.0,
            "mean_recent": 1.0,
            "mean_shift": 0.1,
            "drift": False,
        }
    ],
    "categorical": [
        {
            "feature": "shipping_mode",
            "value": "Same Day",
            "share_ref": 0.05,
            "share_recent": 0.3,
            "mean_shift": 1.1,
            "drift": True,
        }
    ],
    "new_categories": {"share": 0.0, "values": [], "drift": False},
    "markets": [
        {
            "market": "Europe",
            "n_predictions": 20,
            "alert_rate_recent": 0.6,
            "alert_rate_ref": 0.55,
            "late_rate_train": 0.57,
            "mean_shift": 0.1,
            "drift": False,
        }
    ],
    "drifted": ["shipping_mode=Same Day"],
}
DRIFT_NOT_ENOUGH_DATA: dict[str, Any] = {
    "computed_at": "2026-12-21T10:00:00+00:00",
    "status": "not_enough_data",
    "message": "Pas assez de requêtes : 12 prédictions récentes, 30 nécessaires.",
    "n_predictions": 12,
    "min_requests": 30,
    "mean_shift_threshold": 0.5,
    "new_category_share_max": 0.1,
    "numeric": [],
    "categorical": [],
    "new_categories": None,
    "markets": [],
    "drifted": [],
}
# Réponses de ``POST /v1/assistant`` (contrat de la phase 7).
ASSISTANT_EXTRACTIVE: dict[str, Any] = {
    "answer": (
        "D'après « Surclassement d'expédition » (Quand appliquer) : surclasser une commande en "
        "alerte vers First Class.\nLe responsable logistique décide."
    ),
    "mode": "extractive",
    "sources": [
        {
            "doc": "surclassement-expedition.md",
            "title": "Surclassement d'expédition",
            "section": "Quand appliquer",
            "passage": "Surclasser une commande en alerte.\nVérifier le coût du transporteur.",
            "score": 0.4213,
        },
        {
            "doc": "escalade.md",
            "title": "Escalade",
            "section": None,
            "passage": "Prévenir le responsable transport Europe.",
            "score": 0.1834,
        },
    ],
    "llm_model": None,
    "notice": None,
}
ASSISTANT_GENERATIVE: dict[str, Any] = {
    **ASSISTANT_EXTRACTIVE,
    "answer": "Surclasser la commande en First Class si elle est en alerte [1].",
    "mode": "generative",
    "llm_model": "claude-opus-5-6",
}
ASSISTANT_NO_MATCH: dict[str, Any] = {
    "answer": "Aucune procédure ne correspond à cette question : essayer d'autres mots-clés.",
    "mode": "extractive",
    "sources": [],
    "llm_model": None,
    "notice": None,
}
LLM_NOTICE = "Modèle de langage indisponible (délai dépassé) : réponse extractive."
QUESTION = "Quand faut-il surclasser une expédition ?"
EXTRACTIVE_LABEL = "Mode extractif : passages les plus proches, sans modèle de langage."
PRIVACY_INFO = (
    "Si le mode génératif est activé sur l'API, la question est envoyée au service Claude "
    "d'Anthropic avec les seuls extraits retrouvés : n'y saisissez aucune donnée de commande "
    "ni de client."
)

#: Méthodes publiques de ``DelayWatchClient`` (toutes reproduites par le client factice).
API_METHODS = (
    "health",
    "predict",
    "predictions",
    "prediction",
    "decide",
    "stats",
    "model_info",
    "assistant",
)


class FakeClient:
    """Client factice : mêmes méthodes que ``DelayWatchClient``, réponses en mémoire.

    Chaque appel est enregistré dans ``calls``. ``fail`` fait échouer toutes les méthodes
    (API arrêtée) ; ``failures`` (modifiable en cours de test) fait échouer une méthode
    précise, pour que la barre latérale ne masque pas l'erreur d'une page. Comme l'API,
    ``decide`` met à jour le détail et la dernière décision de la file.
    """

    def __init__(
        self,
        *,
        items: list[dict[str, Any]] | None = None,
        stats: dict[str, Any] | None = None,
        health: dict[str, Any] | None = None,
        fail: APIError | None = None,
        failures: dict[str, BaseException] | None = None,
    ) -> None:
        self.base_url = "http://api-factice:8000"
        self.api_key = FAKE_API_KEY
        self.items = copy.deepcopy([ITEM_A, ITEM_B] if items is None else items)
        self.details = {
            item["prediction_id"]: {
                **copy.deepcopy(item),
                "input": copy.deepcopy(EXAMPLE_INPUT),
                "decisions": [copy.deepcopy(EXISTING_DECISION)]
                if item["prediction_id"] == "pred-a"
                else [],
            }
            for item in self.items
        }
        self.stats_payload = copy.deepcopy(STATS if stats is None else stats)
        self.health_payload = copy.deepcopy(HEALTH_OK if health is None else health)
        self.failures: dict[str, BaseException] = dict.fromkeys(API_METHODS, fail) if fail else {}
        self.failures.update(failures or {})
        self.predict_alert = True
        self.assistant_payload = copy.deepcopy(ASSISTANT_EXTRACTIVE)
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def _record(self, name: str, **kwargs: Any) -> None:
        self.calls.append((name, copy.deepcopy(kwargs)))
        error = self.failures.get(name)
        if error is not None:
            raise error

    def calls_to(self, name: str) -> list[dict[str, Any]]:
        """Arguments des appels à une méthode, dans l'ordre."""
        return [kwargs for called, kwargs in self.calls if called == name]

    def health(self) -> dict[str, Any]:
        self._record("health")
        return copy.deepcopy(self.health_payload)

    def predictions(
        self,
        only_alerts: bool = False,
        limit: int = 100,
        market: str | None = None,
        shipping_mode: str | None = None,
    ) -> list[dict[str, Any]]:
        self._record(
            "predictions",
            only_alerts=only_alerts,
            limit=limit,
            market=market,
            shipping_mode=shipping_mode,
        )
        return copy.deepcopy(self.items)

    def prediction(self, prediction_id: str) -> dict[str, Any]:
        self._record("prediction", prediction_id=prediction_id)
        if prediction_id not in self.details:
            raise APIError(404, "Prédiction introuvable.")
        return copy.deepcopy(self.details[prediction_id])

    def predict(self, payload: dict[str, Any]) -> dict[str, Any]:
        self._record("predict", payload=payload)
        variant = "B" if payload.get("shipping_date") else "A"
        n = len(self.calls_to("predict"))
        return {
            "prediction_id": f"pred-new-{n}",
            "variant": variant,
            "late_probability": 0.784 if variant == "A" else 0.953,
            "alert": self.predict_alert,
            "threshold": 0.42,
            "estimated_delay_days": 2.3,
            "priority_score": 126.99,
            "top_factors": copy.deepcopy(FACTORS),
            "known_features": KNOWN_FEATURES_A + (["prep_days"] if variant == "B" else []),
            "model_version": MODEL_VERSION,
            "computed_at": "2026-12-21T10:00:00+00:00",
            "computation_ms": 12.3,
            "warning": B_WARNING if variant == "B" else None,
        }

    def decide(
        self, prediction_id: str, action: str, decided_by: str, note: str | None = None
    ) -> dict[str, Any]:
        self._record(
            "decide", prediction_id=prediction_id, action=action, decided_by=decided_by, note=note
        )
        decision = {
            "id": 100 + len(self.calls_to("decide")),
            "prediction_id": prediction_id,
            "action": action,
            "decided_by": decided_by,
            "note": note,
            "created_at": "2026-12-21T11:00:00",
        }
        if prediction_id in self.details:
            self.details[prediction_id]["decisions"].append(copy.deepcopy(decision))
            self.details[prediction_id]["last_decision"] = action
        for item in self.items:
            if item["prediction_id"] == prediction_id:
                item["last_decision"] = action
        return decision

    def stats(self) -> dict[str, Any]:
        self._record("stats")
        return copy.deepcopy(self.stats_payload)

    def model_info(self) -> dict[str, Any]:
        self._record("model_info")
        return {
            "version": MODEL_VERSION,
            "trained_at": "2026-12-20T08:00:00",
            "data_md5": "0" * 32,
            "variants": {"A": {"threshold": 0.42}, "B": {"threshold": 0.5}},
            "regressor": None,
        }

    def assistant(self, question: str) -> dict[str, Any]:
        self._record("assistant", question=question)
        return copy.deepcopy(self.assistant_payload)


# ---------------------------------------------------------------------------
# Outils
# ---------------------------------------------------------------------------

#: Échappement Markdown (barre oblique inverse devant une ponctuation ASCII).
MD_ESCAPE = re.compile(r"\\([!-/:-@\[-`{-~])")
#: Gluon de mots invisible (U+2060) qui coupe les liens automatiques GFM (``md_escape``).
WORD_JOINER = "\u2060"
#: Débuts de liens automatiques GFM (« http:// », « https:// », « www. », adresse e-mail).
AUTOLINK = re.compile(r"(?i)https?://|www\.|\w@\w")


def normalize(text: str) -> str:
    """Espaces insécables (format français) → espaces simples."""
    return text.replace("\u00a0", " ").replace("\u202f", " ")


def unescaped(markdown: Any) -> str:
    """Texte Markdown aux échappements résolus, gluons de mots conservés : ce que voit la
    création automatique de liens GFM du rendu Markdown."""
    return MD_ESCAPE.sub(r"\1", str(markdown))


def shown(markdown: Any) -> str:
    """Texte Markdown tel que l'utilisateur le lit (échappements et gluons de mots
    invisibles retirés, espaces simples)."""
    return normalize(unescaped(markdown).replace(WORD_JOINER, ""))


def messages(elements: Iterable[Any]) -> str:
    """Textes affichés d'une liste d'éléments (``at.success``, ``at.info``…)."""
    return "\n".join(shown(element.value) for element in elements)


def dkey(scope: str, prediction_id: str, field: str) -> str:
    """Clé d'un widget du formulaire de décision (propre à chaque prédiction)."""
    return f"{scope}_{prediction_id}_decision_{field}"


def make_app(client: Any) -> AppTest:
    """Application de test avec le client injecté (avant le premier rendu)."""
    at = AppTest.from_file(str(APP_PATH), default_timeout=TIMEOUT)
    at.session_state["client"] = client
    return at


def go_to(at: AppTest, page: str) -> AppTest:
    """Change de page par la navigation de la barre latérale."""
    return at.radio(key="nav_page").set_value(page).run()


def page_text(at: AppTest) -> str:
    """Textes affichés (titres, markdown, légendes, messages, indicateurs)."""
    parts: list[str] = []
    for elements in (
        at.title,
        at.header,
        at.subheader,
        at.markdown,
        at.caption,
        at.info,
        at.success,
        at.warning,
        at.error,
    ):
        parts.extend(shown(element.value) for element in elements)
    parts.extend(f"{shown(metric.label)} : {normalize(metric.value)}" for metric in at.metric)
    return "\n".join(parts)


def everything_rendered(at: AppTest) -> str:
    """Tout l'arbre des éléments (page et barre latérale) : protos complets (libellés, aides,
    options, valeurs par défaut, textes, données des tableaux) et valeurs des widgets."""
    parts: list[str] = []
    for node in at._tree:
        parts.append(str(getattr(node, "proto", "")))
        try:
            value = node.value
        except Exception:  # bloc sans valeur
            continue
        parts.append(value.to_string() if isinstance(value, pd.DataFrame) else repr(value))
    return "\n".join(parts)


def frame_with(at: AppTest, column: str) -> pd.DataFrame:
    """Premier tableau affiché qui contient ``column`` (espaces normalisés)."""
    for element in at.dataframe:
        frame = element.value
        if column in frame.columns:
            return frame.map(lambda v: normalize(v) if isinstance(v, str) else v)
    raise AssertionError(f"Aucun tableau avec la colonne « {column} ».")


def errors(at: AppTest) -> str:
    return messages(at.error)


def assert_no_crash(at: AppTest) -> None:
    """Ni exception, ni filet de sécurité de ``main()`` déclenché (« Erreur inattendue »)."""
    assert not at.exception, [e.value for e in at.exception]
    assert "Erreur inattendue" not in errors(at), errors(at)


def assert_clean(at: AppTest) -> None:
    """Aucune exception et aucun message d'erreur à l'écran."""
    assert_no_crash(at)
    assert not at.error, [e.value for e in at.error]


def decision_inputs(at: AppTest) -> tuple[Any, Any, Any, Any]:
    """Widgets du formulaire de décision affiché (action, auteur, note, bouton)."""
    (action,) = [s for s in at.selectbox if s.label == "Action décidée"]
    (author,) = [t for t in at.text_input if t.label.startswith("Décidé par")]
    (note,) = [t for t in at.text_area if t.label.startswith("Note")]
    (submit,) = [b for b in at.button if b.label == "Enregistrer la décision"]
    return action, author, note, submit


def assert_matches(model: type[BaseModel], payload: dict[str, Any]) -> None:
    """``payload`` est une réponse valide de l'API : schéma respecté, aucun champ inconnu."""
    model.model_validate(payload)
    assert set(payload) <= set(model.model_fields), set(payload) - set(model.model_fields)


@pytest.fixture()
def fake() -> FakeClient:
    return FakeClient()


@pytest.fixture(scope="module")
def ui_module() -> ModuleType:
    """``ui/app.py`` importé comme module (fonctions seules : ``main`` n'est pas appelée)."""
    spec = importlib.util.spec_from_file_location("delaywatch_ui_app", APP_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# Mise en forme, structure et client factice
# ---------------------------------------------------------------------------


def test_french_number_formatting(ui_module: ModuleType) -> None:
    assert normalize(ui_module.fr_percent(0.784)) == "78,4 %"
    assert normalize(ui_module.fr_number(1234.5, 1)) == "1 234,5"
    assert normalize(ui_module.fr_number(0.31, 4, signed=True)) == "+0,3100"
    assert normalize(ui_module.fr_ms(12.34)) == "12,3 ms"
    assert ui_module.fr_datetime("2018-01-14T10:30:00") == "14/01/2018 10:30"
    assert ui_module.fr_datetime("2026-12-21T10:00:00+01:00", seconds=True) == (
        "21/12/2026 09:00:00 UTC"
    )
    assert ui_module.yes_no(True) == "Oui" and ui_module.yes_no(False) == "Non"


def test_api_timestamps_are_utc_even_without_time_zone(ui_module: ModuleType) -> None:
    """Horodatages de l'API (SQLite : sans fuseau) toujours marqués « UTC »."""
    assert ui_module.fr_datetime("2026-12-21T15:25:14.03", utc=True) == "21/12/2026 15:25 UTC"
    assert ui_module.fr_datetime("2026-12-21T15:25:14Z", seconds=True, utc=True) == (
        "21/12/2026 15:25:14 UTC"
    )


@pytest.mark.parametrize("value", [None, "abc", float("nan"), True, {}])
def test_formatting_tolerates_missing_values(ui_module: ModuleType, value: Any) -> None:
    for formatter in (ui_module.fr_percent, ui_module.fr_number, ui_module.fr_ms):
        assert formatter(value) == ui_module.MISSING
    if value is not True:
        assert ui_module.yes_no(value) == ui_module.MISSING


def test_markdown_escaping(ui_module: ModuleType) -> None:
    text = "[x](https://a.test) ![](https://b.test/p.png) `c` *d* _e_ :red[f] $g$ <h>\nI"
    escaped = ui_module.md_escape(text)
    assert "](" not in escaped and "![" not in escaped and "\n" not in escaped
    assert not re.search(r"(?<!\\)[`*_\[\]$<>:]", escaped), escaped
    assert shown(escaped) == text.replace("\n", " ")


def test_pages_are_functions_in_a_dict(ui_module: ModuleType) -> None:
    """Une page de plus (phase 7) = une entrée de ``PAGES``."""
    assert list(ui_module.PAGES) == [PAGE_QUEUE, PAGE_NEW_ORDER, PAGE_MONITORING]
    assert all(callable(render) for render in ui_module.PAGES.values())


def test_ui_uses_shared_labels(ui_module: ModuleType) -> None:
    """Libellés communs à l'interface et à la CLI (``delaywatch.labels``), sans copie."""
    assert set(labels.ACTION_LABELS) == set(get_args(Action))
    assert ui_module.field_label is labels.field_label
    assert ui_module.action_label is labels.action_label
    assert ui_module.LEAK_WARNING_FALLBACK is labels.LEAK_WARNING_FALLBACK
    for name in ("FIELD_LABELS", "ACTION_LABELS"):  # pas de copie locale des tables
        assert getattr(ui_module, name, getattr(labels, name)) is getattr(labels, name)


def test_fakes_match_api_schemas() -> None:
    """Les réponses factices suivent les schémas de l'API (un champ renommé côté API ferait
    échouer ce test au lieu de laisser les tests de l'interface verts à tort)."""
    fake = FakeClient()
    assert_matches(HealthResponse, fake.health())
    for item in fake.predictions():
        assert_matches(PredictionItem, item)
    for prediction_id in ("pred-a", "pred-b"):
        detail = fake.prediction(prediction_id)
        assert_matches(PredictionDetail, detail)
        assert set(detail["input"]) == set(PredictRequest.model_fields)
    for payload in (PREDICT_EXAMPLE, {**PREDICT_EXAMPLE, "shipping_date": "2018-01-16T10:30:00"}):
        assert_matches(PredictResponse, fake.predict(dict(payload)))
    assert_matches(DecisionResponse, fake.decide("pred-a", "no_action", "chef", None))
    assert_matches(DecisionResponse, EXISTING_DECISION)
    for stats in (STATS, {**STATS, "drift": DRIFT}, {**STATS, "drift": DRIFT_NOT_ENOUGH_DATA}):
        assert_matches(StatsResponse, stats)
    assert_matches(ModelInfoResponse, fake.model_info())


# ---------------------------------------------------------------------------
# Client et état de l'API
# ---------------------------------------------------------------------------


def test_injected_client_is_used_and_status_shown(fake: FakeClient) -> None:
    at = make_app(fake).run()
    assert_clean(at)
    assert at.session_state["client"] is fake
    assert at.title[0].value.startswith("DelayWatch")
    text = page_text(at)
    assert "API : OK" in text
    assert MODEL_VERSION in text
    assert fake.calls_to("health")


def test_client_created_once_from_settings(
    monkeypatch: pytest.MonkeyPatch, fake: FakeClient
) -> None:
    created: list[FakeClient] = []

    def from_settings(cls: type, *args: Any, **kwargs: Any) -> FakeClient:
        created.append(fake)
        return fake

    monkeypatch.setattr(DelayWatchClient, "from_settings", classmethod(from_settings))
    at = AppTest.from_file(str(APP_PATH), default_timeout=TIMEOUT).run()
    at.run()
    assert_clean(at)
    assert len(created) == 1
    assert at.session_state["client"] is fake


def test_client_creation_failure_shows_french_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def from_settings(cls: type, *args: Any, **kwargs: Any) -> Any:
        raise ValueError(f"réglage invalide {FAKE_API_KEY}")

    monkeypatch.setattr(DelayWatchClient, "from_settings", classmethod(from_settings))
    at = AppTest.from_file(str(APP_PATH), default_timeout=TIMEOUT).run()
    assert_no_crash(at)
    assert "Impossible de configurer l'accès à l'API" in errors(at)
    assert FAKE_API_KEY not in everything_rendered(at)


def test_degraded_api_is_reported(fake: FakeClient) -> None:
    fake.health_payload = {
        "status": "degraded",
        "model_loaded": False,
        "model_version": None,
        "db_reachable": True,
    }
    at = make_app(fake).run()
    assert_clean(at)
    warnings = messages(at.warning)
    assert "dégradé" in warnings
    assert "modèle non chargé" in warnings
    assert frame_with(at, "Référence")["Référence"].tolist() == ["CMD-A", "CMD-B"]


@pytest.mark.parametrize(
    "error",
    [UnicodeEncodeError("ascii", "clé", 2, 3, "ordinal not in range(128)"), RuntimeError("x")],
    ids=["unicode", "runtime"],
)
def test_unexpected_health_error_is_shown_in_french(error: Exception) -> None:
    """Une erreur autre qu'``APIError`` dans la barre latérale : message français, pas de
    trace, et la page s'affiche quand même."""
    at = make_app(FakeClient(failures={"health": error})).run()
    assert_no_crash(at)
    assert errors(at) == (
        "État de l'API indisponible : vérifier DELAYWATCH_API_URL et DELAYWATCH_API_KEY "
        f"(type d'erreur : {type(error).__name__})."
    )
    assert frame_with(at, "Référence")["Référence"].tolist() == ["CMD-A", "CMD-B"]


def test_non_ascii_api_key_shows_french_error_and_never_the_key() -> None:
    """Vrai client, clé accentuée (en-tête HTTP impossible) : erreurs françaises, ni trace ni
    clé à l'écran, aucune requête envoyée."""
    secret = "clé-secrète-démo-2026"
    sent: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, json=HEALTH_OK)

    with DelayWatchClient(
        "http://api.test", secret, transport=httpx.MockTransport(handler)
    ) as client:
        at = make_app(client).run()
    assert_no_crash(at)
    assert "ASCII" in errors(at)
    assert "Chargement de la file des commandes impossible : Clé d'API invalide" in errors(at)
    rendered = everything_rendered(at)
    assert secret not in rendered and "secrète" not in rendered
    assert not sent


@pytest.mark.parametrize(
    ("page", "context"),
    [
        (PAGE_QUEUE, "Chargement de la file des commandes impossible"),
        (PAGE_NEW_ORDER, None),
        (PAGE_MONITORING, "Chargement des statistiques impossible"),
    ],
)
def test_api_down_shows_french_error_without_traceback(page: str, context: str | None) -> None:
    at = go_to(make_app(FakeClient(fail=DOWN)).run(), page)
    assert_no_crash(at)
    assert f"API non vérifiée. {DOWN}" in errors(at)  # barre latérale
    if context is not None:
        assert f"{context} : {DOWN}" in errors(at)
    if page == PAGE_NEW_ORDER:
        at.button(key="new_order_submit").click().run()
        assert_no_crash(at)
        assert f"Prédiction impossible : {DOWN}" in errors(at)
        assert "last_prediction" not in at.session_state


@pytest.mark.parametrize(
    ("page", "method", "context"),
    [
        (PAGE_QUEUE, "predictions", "Chargement de la file des commandes impossible"),
        (PAGE_NEW_ORDER, "predict", "Prédiction impossible"),
        (PAGE_MONITORING, "stats", "Chargement des statistiques impossible"),
    ],
)
@pytest.mark.parametrize("error", [DOWN, APIError(503, "Modèle non chargé.")], ids=["down", "503"])
def test_page_api_error_is_reported_by_the_page(
    page: str, method: str, context: str, error: APIError
) -> None:
    """Seule la méthode de la page échoue (barre latérale « OK ») : le message vient de la
    page elle-même, pas du filet de sécurité ni de la barre latérale."""
    at = go_to(make_app(FakeClient(failures={method: error})).run(), page)
    if page == PAGE_NEW_ORDER:
        at.button(key="new_order_submit").click().run()
    assert_no_crash(at)
    assert errors(at) == f"{context} : {error}"
    assert "API : OK" in messages(at.success)


@pytest.mark.parametrize(
    "error", [DOWN, APIError(404, "Prédiction introuvable.")], ids=["down", "404"]
)
def test_detail_api_error_is_reported(fake: FakeClient, error: APIError) -> None:
    at = make_app(fake).run()
    fake.failures["prediction"] = error
    at.selectbox(key="queue_selected").set_value("pred-a").run()
    assert_no_crash(at)
    assert errors(at) == f"Chargement du détail de la commande impossible : {error}"


@pytest.mark.parametrize(
    "error", [DOWN, APIError(422, "action : valeur invalide")], ids=["down", "422"]
)
def test_decision_api_error_is_reported(fake: FakeClient, error: APIError) -> None:
    fake.failures["decide"] = error
    at = make_app(fake).run()
    at.selectbox(key="queue_selected").set_value("pred-a").run()
    _, author, _, submit = decision_inputs(at)
    author.set_value("resp.logistique")
    submit.click().run()
    assert_no_crash(at)
    assert errors(at) == f"Enregistrement de la décision impossible : {error}"
    assert "Décision enregistrée" not in messages(at.success)
    assert len(fake.calls_to("decide")) == 1


def test_api_error_with_status_is_displayed(fake: FakeClient) -> None:
    fake.failures["predict"] = APIError(401, "Clé d'API absente ou invalide.")
    at = go_to(make_app(fake).run(), PAGE_NEW_ORDER)
    at.button(key="new_order_submit").click().run()
    assert_no_crash(at)
    assert "Prédiction impossible : Erreur 401 : Clé d'API absente ou invalide." in errors(at)


# ---------------------------------------------------------------------------
# Page « File des commandes à risque »
# ---------------------------------------------------------------------------


def test_queue_page_renders_table_in_api_order(fake: FakeClient) -> None:
    at = make_app(fake).run()
    assert_clean(at)
    text = page_text(at)
    assert PAGE_QUEUE in text
    assert "2 commande(s)" in text
    frame = frame_with(at, "Probabilité de retard")
    for column in (
        "Référence",
        "Marché",
        "Mode d'expédition",
        "Variante",
        "Alerte",
        "Retard estimé (jours)",
        "Score de priorité",
        "Dernière décision",
    ):
        assert column in frame.columns
    assert frame["Référence"].tolist() == ["CMD-A", "CMD-B"]
    assert frame["Évaluée le"].tolist() == ["21/12/2026 09:00 UTC", "21/12/2026 09:05 UTC"]
    assert frame["Probabilité de retard"].tolist() == ["78,4 %", "95,0 %"]
    assert frame["Variante"].tolist() == ["A", "B (fuite)"]
    assert frame["Alerte"].tolist() == ["Oui", "Oui"]
    assert frame["Dernière décision"].tolist()[0] == "Prévenir le client"
    assert "variante B" in text
    assert fake.calls_to("predictions") == [
        {"only_alerts": False, "limit": 100, "market": None, "shipping_mode": None}
    ]


def test_queue_filters_are_sent_to_api(fake: FakeClient) -> None:
    at = make_app(fake).run()
    assert at.selectbox(key="queue_market").options == ["Tous", *get_args(Market)]
    assert at.selectbox(key="queue_shipping_mode").options == ["Tous", *get_args(ShippingMode)]
    at.selectbox(key="queue_market").set_value("Europe")
    at.selectbox(key="queue_shipping_mode").set_value("Same Day")
    at.checkbox(key="queue_only_alerts").check()
    at.number_input(key="queue_limit").set_value(10)
    at.run()
    assert_clean(at)
    assert fake.calls_to("predictions")[-1] == {
        "only_alerts": True,
        "limit": 10,
        "market": "Europe",
        "shipping_mode": "Same Day",
    }


def test_empty_queue_shows_info() -> None:
    at = make_app(FakeClient(items=[])).run()
    assert_clean(at)
    assert "Aucune commande dans la file" in messages(at.info)
    assert not at.dataframe


def test_queue_detail_and_decision(fake: FakeClient) -> None:
    at = make_app(fake).run()
    at.selectbox(key="queue_selected").set_value("pred-a").run()
    assert_clean(at)
    assert fake.calls_to("prediction") == [{"prediction_id": "pred-a"}]
    text = page_text(at)
    assert "Commande CMD-A" in text
    assert "évaluée le 21/12/2026 09:00 UTC" in text
    assert "Risque de retard : 78,4 %" in text
    inputs = frame_with(at, "Champ")
    assert "Marché" in inputs["Champ"].tolist()
    assert "14/01/2018 10:30" in inputs["Valeur"].tolist()  # date métier : pas de « UTC »
    decisions = frame_with(at, "Décidé par")
    assert decisions["Action"].tolist() == ["Prévenir le client"]
    assert decisions["Date"].tolist() == ["21/12/2026 09:30 UTC"]
    # Le système propose (alerte → surclassement), l'humain décide.
    assert at.selectbox(key=dkey("queue", "pred-a", "action")).value == "upgrade_shipping"

    at.selectbox(key=dkey("queue", "pred-a", "action")).set_value("prioritize_warehouse")
    at.text_input(key=dkey("queue", "pred-a", "by")).set_value("resp.logistique")
    at.text_area(key=dkey("queue", "pred-a", "note")).set_value("Préparer en premier")
    at.button(key=dkey("queue", "pred-a", "submit")).click().run()
    assert_clean(at)
    assert fake.calls_to("decide") == [
        {
            "prediction_id": "pred-a",
            "action": "prioritize_warehouse",
            "decided_by": "resp.logistique",
            "note": "Préparer en premier",
        }
    ]
    assert "Décision enregistrée : Prioriser en entrepôt (décidée par resp.logistique)." in (
        messages(at.success)
    )
    assert frame_with(at, "Décidé par")["Action"].tolist() == [
        "Prévenir le client",
        "Prioriser en entrepôt",
    ]
    at.run()  # le message de succès n'est affiché qu'une fois
    assert "Décision enregistrée" not in messages(at.success)


def test_decision_requires_author(fake: FakeClient) -> None:
    at = make_app(fake).run()
    at.selectbox(key="queue_selected").set_value("pred-a").run()
    at.button(key=dkey("queue", "pred-a", "submit")).click().run()
    assert_no_crash(at)
    assert "Décidé par" in errors(at)
    assert fake.calls_to("decide") == []


def test_queue_decision_form_is_specific_to_each_order() -> None:
    """Changer de commande repart de l'action proposée, sans reprendre la saisie."""
    fake = FakeClient(items=[ITEM_A, {**ITEM_B, "alert": False}])
    at = make_app(fake).run()
    at.selectbox(key="queue_selected").set_value("pred-a").run()
    action, author, note, submit = decision_inputs(at)
    assert action.value == "upgrade_shipping"
    action.set_value("notify_customer")
    author.set_value("chef")
    note.set_value("Note pour A uniquement")
    submit.click().run()

    at.selectbox(key="queue_selected").set_value("pred-b").run()
    assert_clean(at)
    action, author, note, submit = decision_inputs(at)
    assert action.value == "no_action"
    assert note.value == "" and author.value == ""
    author.set_value("chef")
    submit.click().run()
    assert fake.calls_to("decide")[-1] == {
        "prediction_id": "pred-b",
        "action": "no_action",
        "decided_by": "chef",
        "note": None,
    }


def test_decision_recorded_when_order_leaves_the_queue(fake: FakeClient) -> None:
    """La commande sort de la file rechargée au moment du clic : décision enregistrée,
    détail toujours affiché avec un message."""
    at = make_app(fake).run()
    at.selectbox(key="queue_selected").set_value("pred-b").run()
    _, author, _, submit = decision_inputs(at)
    author.set_value("resp.logistique")
    fake.items = [copy.deepcopy(ITEM_A)]
    submit.click().run()
    assert_clean(at)
    assert fake.calls_to("decide") == [
        {
            "prediction_id": "pred-b",
            "action": "upgrade_shipping",
            "decided_by": "resp.logistique",
            "note": None,
        }
    ]
    assert "Décision enregistrée : Surclasser l'expédition" in messages(at.success)
    assert "n'est plus dans la file affichée" in messages(at.info)
    assert "Commande CMD-B" in page_text(at)
    assert at.selectbox(key="queue_selected").value == "pred-b"
    assert frame_with(at, "Décidé par")["Action"].tolist() == ["Surclasser l'expédition"]


def test_decision_recorded_when_queue_reload_fails(fake: FakeClient) -> None:
    at = make_app(fake).run()
    at.selectbox(key="queue_selected").set_value("pred-a").run()
    _, author, _, submit = decision_inputs(at)
    author.set_value("resp.logistique")
    fake.failures["predictions"] = APIError(429, "Trop de requêtes.")
    submit.click().run()
    assert_no_crash(at)
    assert [call["prediction_id"] for call in fake.calls_to("decide")] == ["pred-a"]
    assert errors(at) == (
        "Chargement de la file des commandes impossible : Erreur 429 : Trop de requêtes."
    )
    assert "Décision enregistrée : Surclasser l'expédition" in messages(at.success)
    assert "Commande CMD-A" in page_text(at)

    del fake.failures["predictions"]
    at.run()
    assert_clean(at)
    assert at.selectbox(key="queue_selected").value == "pred-a"
    assert "Commande CMD-A" in page_text(at)


def test_queue_table_shows_new_decision_immediately(fake: FakeClient) -> None:
    at = make_app(fake).run()
    at.selectbox(key="queue_selected").set_value("pred-b").run()
    _, author, _, submit = decision_inputs(at)
    author.set_value("chef")
    submit.click().run()
    assert_clean(at)
    assert frame_with(at, "Dernière décision")["Dernière décision"].tolist() == [
        "Prévenir le client",
        "Surclasser l'expédition",
    ]


def test_queue_filters_and_selection_survive_page_change(fake: FakeClient) -> None:
    at = make_app(fake).run()
    at.selectbox(key="queue_market").set_value("Europe")
    at.checkbox(key="queue_only_alerts").check()
    at.number_input(key="queue_limit").set_value(10)
    at.run()
    at.selectbox(key="queue_selected").set_value("pred-a").run()
    go_to(at, PAGE_MONITORING)
    go_to(at, PAGE_QUEUE)
    assert_clean(at)
    assert at.selectbox(key="queue_market").value == "Europe"
    assert at.checkbox(key="queue_only_alerts").value is True
    assert at.number_input(key="queue_limit").value == 10
    assert at.selectbox(key="queue_selected").value == "pred-a"
    assert "Commande CMD-A" in page_text(at)
    assert fake.calls_to("predictions")[-1] == {
        "only_alerts": True,
        "limit": 10,
        "market": "Europe",
        "shipping_mode": None,
    }


def test_queue_detail_of_variant_b_shows_warning(fake: FakeClient) -> None:
    at = make_app(fake).run()
    at.selectbox(key="queue_selected").set_value("pred-b").run()
    assert_clean(at)
    assert "Variante B" in messages(at.warning)


def test_api_text_is_escaped_in_markdown(fake: FakeClient) -> None:
    """Texte libre (référence, auteur) : ni lien ni image injectés dans les éléments
    Markdown ; il reste lisible tel quel."""
    injected = "[Valider ici](https://exemple-malveillant.test) ![](https://traceur.test/p.png)"
    fake.items[0]["order_ref"] = injected
    fake.details["pred-a"]["order_ref"] = injected
    at = make_app(fake).run()
    at.selectbox(key="queue_selected").set_value("pred-a").run()
    _, author, _, submit = decision_inputs(at)
    author.set_value("[chef](https://exemple-malveillant.test)")
    submit.click().run()
    assert_clean(at)
    raw = [e.value for group in (at.subheader, at.success, at.caption) for e in group]
    assert not any("](" in value or "![" in value for value in raw), raw
    assert f"Commande {injected}" in page_text(at)
    assert "décidée par [chef](https://exemple-malveillant.test)" in messages(at.success)


# ---------------------------------------------------------------------------
# Page « Nouvelle commande »
# ---------------------------------------------------------------------------


def test_new_order_form_uses_example_defaults(fake: FakeClient) -> None:
    at = go_to(make_app(fake).run(), PAGE_NEW_ORDER)
    assert_clean(at)
    assert PAGE_NEW_ORDER in page_text(at)
    assert at.text_input(key="new_order_ref").value == PREDICT_EXAMPLE["order_ref"]
    assert at.selectbox(key="new_market").value == PREDICT_EXAMPLE["market"]
    assert at.selectbox(key="new_shipping_mode").options == list(get_args(ShippingMode))
    assert at.date_input(key="new_order_day").value == date(2018, 1, 14)
    assert at.checkbox(key="new_shipped").value is False
    assert fake.calls_to("predict") == []


def test_new_order_submission_shows_acceptance_fields(fake: FakeClient) -> None:
    at = go_to(make_app(fake).run(), PAGE_NEW_ORDER)
    at.button(key="new_order_submit").click().run()
    assert_clean(at)

    (call,) = fake.calls_to("predict")
    order = call["payload"]
    assert set(order) <= set(PredictRequest.model_fields)
    assert "shipping_date" not in order
    assert order["order_date"] == datetime(2018, 1, 14, 10, 30)
    PredictRequest.model_validate(to_jsonable(order))
    sent = to_jsonable(order)
    for name, value in PREDICT_EXAMPLE.items():
        if name != "order_date":
            assert sent[name] == value, name

    text = page_text(at)
    assert "Risque de retard : 78,4 %" in text
    assert "Alerte : Oui" in text
    assert "seuil de 42,0 %" in text
    assert "Retard estimé (jours) : 2,3" in text
    assert "Variante utilisée : A" in text
    assert "Variables connues par la variante A (4)" in text
    assert "Mode d'expédition" in text and "Délai de livraison promis (jours)" in text
    assert f"Version du modèle** : {MODEL_VERSION}" in text
    assert "Temps de calcul : 12,3 ms" in text
    assert "Calculée le : 21/12/2026 10:00:00 UTC" in text
    assert (
        "Commande évaluée : CMD-2018-0042 · passée le 14/01/2018 10:30 · LATAM, Brasil · "
        "Second Class · montant 161,97"
    ) in messages(at.caption)
    factors = frame_with(at, "Contribution")
    assert list(factors.columns) == ["Variable", "Valeur", "Contribution", "Effet"]
    assert factors["Variable"].tolist() == [
        "Mode d'expédition",
        "Délai de livraison promis (jours)",
        "Montant total de la commande",
    ]
    assert factors["Effet"].tolist()[:2] == ["augmente le risque", "diminue le risque"]
    assert not at.warning
    assert at.session_state["last_prediction"]["result"]["prediction_id"] == "pred-new-1"


def test_new_order_variant_b_shows_leak_warning(fake: FakeClient) -> None:
    at = go_to(make_app(fake).run(), PAGE_NEW_ORDER)
    at.checkbox(key="new_shipped").check()
    at.date_input(key="new_ship_day").set_value(date(2018, 1, 16))
    at.button(key="new_order_submit").click().run()
    assert_clean(at)
    (call,) = fake.calls_to("predict")
    assert call["payload"]["shipping_date"] == datetime(2018, 1, 16, 10, 30)
    assert set(call["payload"]) <= set(PredictRequest.model_fields)
    assert B_WARNING in messages(at.warning)
    text = page_text(at)
    assert "Variante utilisée : B" in text
    assert "Délai de préparation (jours)" in text
    assert "expédiée le 16/01/2018 10:30" in messages(at.caption)


def test_new_order_rejects_shipping_before_order(fake: FakeClient) -> None:
    at = go_to(make_app(fake).run(), PAGE_NEW_ORDER)
    at.checkbox(key="new_shipped").check()
    at.date_input(key="new_ship_day").set_value(date(2018, 1, 10))
    at.button(key="new_order_submit").click().run()
    assert_no_crash(at)
    assert "postérieure ou égale" in errors(at)
    assert fake.calls_to("predict") == []


def test_new_order_requires_text_fields(fake: FakeClient) -> None:
    at = go_to(make_app(fake).run(), PAGE_NEW_ORDER)
    at.text_input(key="new_order_country").set_value("   ")
    at.button(key="new_order_submit").click().run()
    assert_no_crash(at)
    assert "Pays de la commande" in errors(at)
    assert fake.calls_to("predict") == []


def test_rejected_submission_clears_previous_result(fake: FakeClient) -> None:
    at = go_to(make_app(fake).run(), PAGE_NEW_ORDER)
    at.button(key="new_order_submit").click().run()
    assert "Résultat de la prédiction" in page_text(at)
    at.text_input(key="new_order_country").set_value(" ")
    at.button(key="new_order_submit").click().run()
    assert_no_crash(at)
    assert "Pays de la commande" in errors(at)
    assert "Résultat de la prédiction" not in page_text(at)
    assert "last_prediction" not in at.session_state
    assert len(fake.calls_to("predict")) == 1


def test_new_order_form_and_result_survive_page_change(fake: FakeClient) -> None:
    at = go_to(make_app(fake).run(), PAGE_NEW_ORDER)
    at.text_input(key="new_order_country").set_value("Perú")
    at.date_input(key="new_order_day").set_value(date(2026, 12, 21))
    at.button(key="new_order_submit").click().run()
    assert fake.calls_to("predict")[-1]["payload"]["order_country"] == "Perú"
    go_to(at, PAGE_MONITORING)
    go_to(at, PAGE_NEW_ORDER)
    assert_clean(at)
    assert at.text_input(key="new_order_country").value == "Perú"
    assert at.date_input(key="new_order_day").value == date(2026, 12, 21)
    assert "Résultat de la prédiction" in page_text(at)
    assert "Commande évaluée : CMD-2018-0042 · passée le 21/12/2026 10:30 · LATAM, Perú" in (
        messages(at.caption)
    )
    assert len(fake.calls_to("predict")) == 1


def test_new_order_decision_after_rerun(fake: FakeClient) -> None:
    at = go_to(make_app(fake).run(), PAGE_NEW_ORDER)
    at.button(key="new_order_submit").click().run()
    at.run()  # nouveau rendu : la dernière prédiction est conservée en session
    assert "Risque de retard : 78,4 %" in page_text(at)
    assert len(fake.calls_to("predict")) == 1

    at.selectbox(key=dkey("new", "pred-new-1", "action")).set_value("notify_customer")
    at.text_input(key=dkey("new", "pred-new-1", "by")).set_value("resp.logistique")
    at.button(key=dkey("new", "pred-new-1", "submit")).click().run()
    assert_clean(at)
    assert fake.calls_to("decide") == [
        {
            "prediction_id": "pred-new-1",
            "action": "notify_customer",
            "decided_by": "resp.logistique",
            "note": None,
        }
    ]
    assert "Prévenir le client" in messages(at.success)
    assert len(fake.calls_to("predict")) == 1


def test_new_order_decision_form_restarts_from_proposal(fake: FakeClient) -> None:
    """Deuxième prédiction sans alerte : l'action proposée est « Aucune action », pas le
    surclassement (payant) proposé pour la première."""
    at = go_to(make_app(fake).run(), PAGE_NEW_ORDER)
    at.button(key="new_order_submit").click().run()
    assert decision_inputs(at)[0].value == "upgrade_shipping"
    fake.predict_alert = False
    at.button(key="new_order_submit").click().run()
    assert_clean(at)
    assert decision_inputs(at)[0].value == "no_action"


# ---------------------------------------------------------------------------
# Page « Pilotage »
# ---------------------------------------------------------------------------


def test_monitoring_without_drift(fake: FakeClient) -> None:
    at = go_to(make_app(fake).run(), PAGE_MONITORING)
    assert_clean(at)
    text = page_text(at)
    for expected in (
        "Prédictions enregistrées : 12",
        "Taux d'alerte : 50,0 %",
        "Probabilité moyenne : 61,0 %",
        "Latence p50 : 12,5 ms",
        "Latence p95 : 48,0 ms",
        "Variante A : 9",
        "Variante B : 3",
    ):
        assert expected in text, expected
    markets = frame_with(at, LATE_RATE_COLUMN)
    assert markets["Marché"].tolist() == ["Europe", "LATAM"]
    assert markets["Taux d'alerte"].tolist() == ["62,5 %", "25,0 %"]
    assert markets[LATE_RATE_COLUMN].tolist() == ["—", "—"]
    assert DRIFT_COMMAND in messages(at.info)


def test_monitoring_with_drift(fake: FakeClient) -> None:
    fake.stats_payload = {**STATS, "drift": DRIFT}
    at = go_to(make_app(fake).run(), PAGE_MONITORING)
    assert_no_crash(at)
    assert [shown(e.value) for e in at.error] == [DRIFT["message"]]
    assert "DÉRIVE" in errors(at)
    markets = frame_with(at, LATE_RATE_COLUMN)
    europe = markets.set_index("Marché").loc["Europe"]
    assert europe[LATE_RATE_COLUMN] == "57,0 %"
    assert europe["Taux d'alerte"] == "62,5 %"
    numeric = frame_with(at, "Moyenne de référence")
    assert numeric["Variable"].tolist() == ["Montant total de la commande"]
    assert numeric["Dérive"].tolist() == ["Non"]
    categorical = frame_with(at, "Part récente")
    assert categorical["Valeur"].tolist() == ["Same Day"]
    assert categorical["Part récente"].tolist() == ["30,0 %"]
    assert categorical["Dérive"].tolist() == ["Oui"]
    drifted = [shown(m.value) for m in at.markdown if "Variables en dérive" in m.value]
    assert drifted == ["**Variables en dérive** : Mode d'expédition = Same Day"]
    assert "Calcul du 21/12/2026 10:00 UTC" in messages(at.caption)
    assert "Nouvelles catégories" in page_text(at)


def test_monitoring_drift_values_are_escaped(fake: FakeClient) -> None:
    fake.stats_payload = {
        **STATS,
        "drift": {
            **DRIFT,
            "drifted": ["order_country=[lien](https://exemple-malveillant.test)"],
            "new_categories": {
                "share": 0.2,
                "values": ["x` ![](https://traceur.test/p.png) `"],
                "drift": True,
            },
        },
    }
    at = go_to(make_app(fake).run(), PAGE_MONITORING)
    assert_no_crash(at)
    raw = [m.value for m in at.markdown]
    assert not any("](" in value or "![" in value for value in raw), raw
    text = page_text(at)
    assert "Pays de la commande = [lien](https://exemple-malveillant.test)" in text
    assert "x` ![](https://traceur.test/p.png) `" in text


def test_monitoring_not_enough_data(fake: FakeClient) -> None:
    fake.stats_payload = {**STATS, "drift": DRIFT_NOT_ENOUGH_DATA}
    at = go_to(make_app(fake).run(), PAGE_MONITORING)
    assert_clean(at)
    assert DRIFT_NOT_ENOUGH_DATA["message"] in messages(at.info)
    assert frame_with(at, LATE_RATE_COLUMN)["Marché"].tolist() == ["Europe", "LATAM"]


@pytest.mark.parametrize(
    "stats",
    [
        {},
        {
            "n_predictions": 0,
            "n_requests_since_start": None,
            "alert_rate": None,
            "mean_probability": None,
            "by_market": {},
            "by_variant": {},
            "latency_ms_p50": None,
            "latency_ms_p95": None,
            "drift": None,
        },
        {
            **STATS,
            "by_market": {"Africa": {"n_predictions": 1}},
            "drift": {
                "status": "ok",
                "message": None,
                "numeric": [{"feature": "sales", "mean_ref": None, "drift": None}],
                "categorical": None,
                "new_categories": {"share": None, "values": None, "drift": None},
                "markets": [{"market": "Africa", "late_rate_train": None}, "invalide"],
                "drifted": None,
            },
        },
    ],
    ids=["vide", "valeurs-nulles", "derive-incomplete"],
)
def test_monitoring_tolerates_missing_keys(stats: dict[str, Any]) -> None:
    at = go_to(make_app(FakeClient(stats=stats)).run(), PAGE_MONITORING)
    assert_clean(at)
    assert PAGE_MONITORING in page_text(at)


def test_api_key_is_never_displayed(fake: FakeClient) -> None:
    """Toute l'arborescence (widgets compris) de chaque page, à chaque étape."""
    at = make_app(fake).run()
    rendered = [everything_rendered(at)]
    at.selectbox(key="queue_selected").set_value("pred-a").run()
    rendered.append(everything_rendered(at))
    go_to(at, PAGE_NEW_ORDER)
    at.button(key="new_order_submit").click().run()
    rendered.append(everything_rendered(at))
    go_to(at, PAGE_MONITORING)
    rendered.append(everything_rendered(at))
    assert dkey("queue", "pred-a", "action") in rendered[1] and "pred-new-1" in rendered[2]
    assert all(FAKE_API_KEY not in text for text in rendered)


# ---------------------------------------------------------------------------
# Bout en bout : vrai client relié à l'API en mémoire
# ---------------------------------------------------------------------------


def test_end_to_end_with_real_client(api_client: TestClient, ui_module: ModuleType) -> None:
    ui = ui_module
    client = DelayWatchClient("http://testserver", TEST_API_KEY, http_client=api_client)
    at = make_app(client).run()
    assert_clean(at)
    assert "API : OK" in page_text(at)
    assert "Aucune commande dans la file" in messages(at.info)

    # Nouvelle commande (variante A) : valeurs réelles de la réponse de l'API affichées
    go_to(at, PAGE_NEW_ORDER)
    at.button(key="new_order_submit").click().run()
    assert_clean(at)
    result = at.session_state["last_prediction"]["result"]
    prediction_id = result["prediction_id"]
    computed_at = ui.fr_datetime(result["computed_at"], seconds=True, utc=True)
    text = page_text(at)
    for expected in (
        f"Risque de retard : {normalize(ui.fr_percent(result['late_probability']))}",
        f"Alerte : {ui.yes_no(result['alert'])}",
        f"Retard estimé (jours) : {normalize(ui.fr_number(result['estimated_delay_days']))}",
        "Variante utilisée : A",
        f"Temps de calcul : {normalize(ui.fr_ms(result['computation_ms']))}",
        f"Calculée le : {computed_at}",
        f"Variables connues par la variante A ({len(result['known_features'])})",
        f"Version du modèle** : {result['model_version']}",
    ):
        assert expected in text, expected
    assert computed_at.endswith(" UTC") and result["known_features"]
    assert 1 <= len(frame_with(at, "Contribution")) <= 3
    assert TEST_API_KEY not in everything_rendered(at)

    # Décision sur la nouvelle commande, vérifiée par l'API
    at.selectbox(key=dkey("new", prediction_id, "action")).set_value("notify_customer")
    at.text_input(key=dkey("new", prediction_id, "by")).set_value("resp.logistique")
    at.button(key=dkey("new", prediction_id, "submit")).click().run()
    assert_clean(at)
    assert "Décision enregistrée : Prévenir le client" in messages(at.success)
    detail = client.prediction(prediction_id)
    assert [d["action"] for d in detail["decisions"]] == ["notify_customer"]

    # La commande apparaît dans la file (horodatage SQLite sans fuseau → UTC), avec sa
    # dernière décision, son détail et une nouvelle décision visible au même rendu
    go_to(at, PAGE_QUEUE)
    assert_clean(at)
    queue = frame_with(at, "Référence")
    assert queue["Référence"].tolist() == [PREDICT_EXAMPLE["order_ref"]]
    assert queue["Dernière décision"].tolist() == ["Prévenir le client"]
    assert queue["Évaluée le"].tolist() == [ui.fr_datetime(result["computed_at"], utc=True)]
    at.selectbox(key="queue_selected").set_value(prediction_id).run()
    assert_clean(at)
    assert frame_with(at, "Décidé par")["Action"].tolist() == ["Prévenir le client"]
    at.selectbox(key=dkey("queue", prediction_id, "action")).set_value("upgrade_shipping")
    at.text_input(key=dkey("queue", prediction_id, "by")).set_value("chef.quai")
    at.button(key=dkey("queue", prediction_id, "submit")).click().run()
    assert_clean(at)
    assert frame_with(at, "Référence")["Dernière décision"].tolist() == ["Surclasser l'expédition"]
    assert frame_with(at, "Décidé par")["Action"].tolist() == [
        "Prévenir le client",
        "Surclasser l'expédition",
    ]

    # Variante B : avertissement visible
    go_to(at, PAGE_NEW_ORDER)
    at.checkbox(key="new_shipped").check()
    at.date_input(key="new_ship_day").set_value(date(2018, 1, 14) + timedelta(days=2))
    at.button(key="new_order_submit").click().run()
    assert_clean(at)
    assert at.session_state["last_prediction"]["result"]["variant"] == "B"
    assert "Variante B" in messages(at.warning)

    # Pilotage : valeurs de /stats (deux prédictions, un marché), pas encore de dérive
    go_to(at, PAGE_MONITORING)
    assert_clean(at)
    stats = client.stats()
    text = page_text(at)
    assert "Prédictions enregistrées : 2" in text
    assert "Variante A : 1" in text and "Variante B : 1" in text
    assert f"Taux d'alerte : {normalize(ui.fr_percent(stats['alert_rate']))}" in text
    markets = frame_with(at, LATE_RATE_COLUMN).set_index("Marché")
    assert list(markets.index) == list(stats["by_market"]) == [PREDICT_EXAMPLE["market"]]
    for market, values in stats["by_market"].items():
        assert markets.loc[market, "Prédictions"] == normalize(ui.fr_int(values["n_predictions"]))
        assert markets.loc[market, "Taux d'alerte"] == normalize(
            ui.fr_percent(values["alert_rate"])
        )
    assert DRIFT_COMMAND in messages(at.info)
    assert TEST_API_KEY not in everything_rendered(at)


# ---------------------------------------------------------------------------
# Page « Assistant procédures » (phase 7)
# ---------------------------------------------------------------------------


def assistant_app(fake: FakeClient) -> AppTest:
    """Application avec l'assistant disponible, affichée sur la page « Assistant »."""
    fake.health_payload = copy.deepcopy(HEALTH_ASSISTANT)
    return go_to(make_app(fake).run(), PAGE_ASSISTANT)


def ask(at: AppTest, question: str = QUESTION) -> AppTest:
    """Saisit une question et clique sur « Demander »."""
    at.text_area(key="assistant_question").set_value(question)
    return at.button(key="assistant_submit").click().run()


def nav_options(at: AppTest) -> list[str]:
    return list(at.radio(key="nav_page").options)


def sidebar_nodes(block: Any) -> list[Any]:
    """Éléments de la barre latérale dans l'ordre d'affichage (blocs parcourus)."""
    nodes = [block]
    for _, child in sorted(getattr(block, "children", {}).items()):
        nodes.extend(sidebar_nodes(child))
    return nodes


def expander_labels(at: AppTest) -> list[str]:
    return [shown(expander.label) for expander in at.expander]


def test_optional_pages_follow_health(ui_module: ModuleType) -> None:
    """Pages toujours proposées, puis l'assistant si ``assistant_available`` vaut ``True``."""
    base = [PAGE_QUEUE, PAGE_NEW_ORDER, PAGE_MONITORING]
    assert ui_module.available_pages(None) == base
    for health in (HEALTH_OK, {"assistant_available": "true"}, {"assistant_available": 1}, {}):
        assert ui_module.available_pages(health) == base
    assert ui_module.available_pages(HEALTH_ASSISTANT) == [*base, PAGE_ASSISTANT]
    assert ui_module.page_renderer(PAGE_ASSISTANT) is ui_module.page_assistant
    assert ui_module.page_renderer(PAGE_MONITORING) is ui_module.page_monitoring
    assert ui_module.page_renderer("Page inconnue") is ui_module.page_queue


def test_assistant_fakes_match_api_schemas() -> None:
    assert_matches(HealthResponse, HEALTH_ASSISTANT)
    for payload in (ASSISTANT_EXTRACTIVE, ASSISTANT_GENERATIVE, ASSISTANT_NO_MATCH):
        assert_matches(AssistantResponse, payload)
    assert_matches(AssistantResponse, {**ASSISTANT_EXTRACTIVE, "notice": LLM_NOTICE})


def test_md_escape_lines_keeps_line_breaks(ui_module: ModuleType) -> None:
    text = "Ligne *1* [x](https://a.test)\r\n    # Titre\n\n- point"
    escaped = ui_module.md_escape_lines(text)
    assert escaped.split("  \n") == [
        ui_module.md_escape("Ligne *1* [x](https://a.test)"),
        ui_module.md_escape("# Titre"),
        "",
        ui_module.md_escape("- point"),
    ]
    assert "](" not in escaped and not escaped.startswith(" ")


@pytest.mark.parametrize(
    "text",
    [
        "Voir https://exemple-malveillant.test/p?x=1 ou http://exemple-malveillant.test",
        "HTTPS://EXEMPLE-MALVEILLANT.TEST et Http://exemple-malveillant.test",
        "www.exemple-malveillant.test, WWW.exemple-malveillant.test, wwww.exemple.test",
        "x@exemple-malveillant.test, mailto:y@exemple.test, xmpp:z@exemple.test/r",
    ],
)
def test_md_escape_breaks_autolinks(ui_module: ModuleType, text: str) -> None:
    """Liens automatiques GFM (créés même si la ponctuation est échappée) : coupés par un
    gluon de mots invisible ; le texte lu reste identique."""
    assert AUTOLINK.search(text)
    for escaped in (ui_module.md_escape(text), ui_module.md_escape_lines(text)):
        assert not AUTOLINK.search(unescaped(escaped)), escaped
        assert shown(escaped) == text
    assert ui_module.WORD_JOINER == WORD_JOINER


@pytest.mark.parametrize(
    "health",
    [HEALTH_OK, {key: value for key, value in HEALTH_OK.items() if key != "assistant_available"}],
    ids=["indisponible", "champ-absent"],
)
def test_assistant_page_hidden_without_assistant_available(health: dict[str, Any]) -> None:
    fake = FakeClient(health=health)
    at = make_app(fake).run()
    assert_clean(at)
    assert nav_options(at) == [PAGE_QUEUE, PAGE_NEW_ORDER, PAGE_MONITORING]
    assert fake.calls_to("assistant") == []


def test_assistant_page_hidden_when_health_fails() -> None:
    fake = FakeClient(failures={"health": DOWN})
    at = make_app(fake).run()
    assert_no_crash(at)
    assert nav_options(at) == [PAGE_QUEUE, PAGE_NEW_ORDER, PAGE_MONITORING]


def test_unavailable_assistant_is_explained_in_sidebar(fake: FakeClient) -> None:
    at = make_app(fake).run()
    assert "Assistant procédures indisponible" in messages(at.sidebar.caption)
    fake.health_payload = copy.deepcopy(HEALTH_ASSISTANT)
    at.run()
    assert "Assistant procédures indisponible" not in messages(at.sidebar.caption)
    assert "API : OK" in messages(at.sidebar.success)  # l'assistant ne change pas le statut


def test_assistant_page_shown_when_available(fake: FakeClient) -> None:
    fake.health_payload = copy.deepcopy(HEALTH_ASSISTANT)
    at = make_app(fake).run()
    assert_clean(at)
    assert nav_options(at) == [PAGE_QUEUE, PAGE_NEW_ORDER, PAGE_MONITORING, PAGE_ASSISTANT]
    assert at.radio(key="nav_page").value == PAGE_QUEUE  # première page par défaut
    go_to(at, PAGE_ASSISTANT)
    assert_clean(at)
    assert [shown(header.value) for header in at.main.header] == [PAGE_ASSISTANT]
    assert (
        "Réponses tirées de procédures logistiques **fictives** (projet pédagogique)."
        in messages(at.main.caption)
    )
    assert messages(at.info) == PRIVACY_INFO
    question = at.text_area(key="assistant_question")
    assert question.max_chars == QUESTION_MAX_CHARS == 500
    assert at.button(key="assistant_submit").label == "Demander"
    assert fake.calls_to("assistant") == []
    assert not at.expander


def test_navigation_is_above_api_status(fake: FakeClient) -> None:
    """La navigation reste en tête de la barre latérale, avant l'état de l'API, bien que la
    liste des pages soit calculée après la lecture de ``/health``."""
    fake.health_payload = copy.deepcopy(HEALTH_ASSISTANT)
    at = make_app(fake).run()
    nodes = sidebar_nodes(at.sidebar)
    radio = next(i for i, node in enumerate(nodes) if getattr(node, "type", "") == "radio")
    status = next(
        i
        for i, node in enumerate(nodes)
        if getattr(node, "type", "") == "subheader" and node.value == "État de l'API"
    )
    success = next(i for i, node in enumerate(nodes) if getattr(node, "type", "") == "success")
    assert radio < status < success


def test_assistant_question_shows_answer_mode_and_sources(fake: FakeClient) -> None:
    at = ask(assistant_app(fake), f"  {QUESTION}  ")
    assert_clean(at)
    assert fake.calls_to("assistant") == [{"question": QUESTION}]
    text = page_text(at)
    assert "Réponse" in [shown(subheader.value) for subheader in at.subheader]
    assert f"Question posée : {QUESTION}" in messages(at.caption)
    # Réponse affichée avec ses sauts de ligne (ligne échappée + saut de ligne Markdown)
    (answer,) = [m.value for m in at.markdown if "Surclassement" in m.value and "**" not in m.value]
    assert "  \n" in answer
    assert shown(answer).split("  \n") == ASSISTANT_EXTRACTIVE["answer"].split("\n")
    assert EXTRACTIVE_LABEL in messages(at.caption)
    assert not at.warning
    assert "**Sources (2)**" in text
    assert expander_labels(at) == [
        "[1] Surclassement d'expédition — Quand appliquer",
        "[2] Escalade",
    ]
    first, second = at.expander
    assert messages(first.caption) == (
        "Document : surclassement-expedition.md · score de similarité : 0,42"
    )
    assert messages(second.caption) == "Document : escalade.md · score de similarité : 0,18"
    (passage,) = [shown(m.value) for m in first.markdown]
    assert passage.split("  \n") == ASSISTANT_EXTRACTIVE["sources"][0]["passage"].split("\n")
    assert at.session_state["last_assistant_answer"]["result"] == ASSISTANT_EXTRACTIVE


def test_assistant_generative_answer_names_the_model(fake: FakeClient) -> None:
    fake.assistant_payload = copy.deepcopy(ASSISTANT_GENERATIVE)
    at = ask(assistant_app(fake))
    assert_clean(at)
    assert (
        "Mode génératif : réponse rédigée par claude-opus-5-6 à partir des seuls passages "
        "ci-dessous."
    ) in messages(at.caption)
    assert EXTRACTIVE_LABEL not in messages(at.caption)
    assert len(at.expander) == 2


def test_assistant_notice_is_shown_as_warning(fake: FakeClient) -> None:
    fake.assistant_payload = {**copy.deepcopy(ASSISTANT_EXTRACTIVE), "notice": LLM_NOTICE}
    at = ask(assistant_app(fake))
    assert_clean(at)
    assert messages(at.warning) == LLM_NOTICE
    assert EXTRACTIVE_LABEL in messages(at.caption)


def test_assistant_without_sources(fake: FakeClient) -> None:
    fake.assistant_payload = copy.deepcopy(ASSISTANT_NO_MATCH)
    at = ask(assistant_app(fake))
    assert_clean(at)
    assert ASSISTANT_NO_MATCH["answer"] in page_text(at)
    assert "**Sources (0)**" in page_text(at)
    assert "Aucun passage de procédure assez proche" in messages(at.caption)
    assert not at.expander


@pytest.mark.parametrize("question", ["", "   ", "ab"], ids=["vide", "espaces", "trop-courte"])
def test_assistant_short_question_not_sent(fake: FakeClient, question: str) -> None:
    at = ask(assistant_app(fake), question)
    assert_no_crash(at)
    assert errors(at) == "Question trop courte : saisir au moins 3 caractères."
    assert fake.calls_to("assistant") == []
    assert "last_assistant_answer" not in at.session_state


@pytest.mark.parametrize(
    "error",
    [
        DOWN,
        APIError(
            503,
            "Assistant procédures indisponible : index des procédures absent ou illisible "
            "(construire l'index : python -m delaywatch.rag.index).",
        ),
        APIError(429, "Trop de requêtes."),
        APIError(422, "question : String should have at most 500 characters"),
    ],
    ids=["injoignable", "503", "429", "422"],
)
def test_assistant_api_error_shown_without_trace(fake: FakeClient, error: APIError) -> None:
    at = assistant_app(fake)
    fake.failures["assistant"] = error
    ask(at)
    assert_no_crash(at)
    assert errors(at) == f"Réponse de l'assistant impossible : {error}"
    assert "API : OK" in messages(at.success)
    assert "last_assistant_answer" not in at.session_state
    assert not at.expander


def test_assistant_failure_clears_previous_answer(fake: FakeClient) -> None:
    at = ask(assistant_app(fake))
    assert len(at.expander) == 2
    fake.failures["assistant"] = DOWN
    ask(at, "Comment notifier le client ?")
    assert_no_crash(at)
    assert "Réponse de l'assistant impossible" in errors(at)
    assert "Réponse" not in [shown(subheader.value) for subheader in at.subheader]
    assert not at.expander


def test_assistant_unexpected_error_caught_by_safety_net(fake: FakeClient) -> None:
    at = assistant_app(fake)
    fake.failures["assistant"] = RuntimeError(f"détail interne {FAKE_API_KEY}")
    ask(at)
    assert not at.exception
    assert "Erreur inattendue lors de l'affichage de la page" in errors(at)
    assert FAKE_API_KEY not in everything_rendered(at)


def test_assistant_text_is_escaped_in_markdown(fake: FakeClient) -> None:
    """Réponse, avertissement, modèle et sources viennent de l'API (et du modèle de
    langage) : ni lien (Markdown ou automatique), ni image, ni mise en forme injectés ;
    texte lisible tel quel."""
    link = "[cliquer](https://exemple-malveillant.test)"
    image = "![](https://traceur.test/p.png)"
    bare = "www.exemple-malveillant.test ou contact@exemple-malveillant.test"
    fake.assistant_payload = {
        "answer": f"Réponse {link} {bare}\n# Titre {image} **gras** :red[rouge]",
        "mode": "generative",
        "llm_model": f"modele {link}",
        "notice": f"Avertissement {image} {bare}",
        "sources": [
            {
                "doc": f"doc-{link}.md",
                "title": f"Titre {link}",
                "section": f"Section {image}",
                "passage": f"Passage {link}\n- {image} {bare}",
                "score": 0.5,
            }
        ],
    }
    at = ask(assistant_app(fake))
    assert_clean(at)
    raw = [
        str(element.value)
        for group in (at.markdown, at.caption, at.warning, at.subheader)
        for element in group
    ] + [expander.label for expander in at.expander]
    assert not any("](" in value or "![" in value for value in raw), raw
    # Échappements résolus, aucun début de lien automatique GFM (https://, www., x@y)
    assert not any(AUTOLINK.search(unescaped(value)) for value in raw), raw
    text = page_text(at)
    assert "exemple-malveillant" in text
    assert f"Réponse {link} {bare}  \n# Titre {image} **gras** :red[rouge]" in text
    assert f"réponse rédigée par modele {link}" in text
    assert messages(at.warning) == f"Avertissement {image} {bare}"
    assert expander_labels(at) == [f"[1] Titre {link} — Section {image}"]
    assert f"Document : doc-{link}.md" in messages(at.expander[0].caption)
    assert f"Passage {link}  \n- {image} {bare}" in messages(at.expander[0].markdown)


def test_assistant_answer_survives_rerun_and_page_change(fake: FakeClient) -> None:
    at = ask(assistant_app(fake))
    at.run()
    assert len(at.expander) == 2
    go_to(at, PAGE_QUEUE)
    assert not at.expander
    go_to(at, PAGE_ASSISTANT)
    assert_clean(at)
    assert at.text_area(key="assistant_question").value == QUESTION
    assert expander_labels(at)[0] == "[1] Surclassement d'expédition — Quand appliquer"
    assert len(fake.calls_to("assistant")) == 1


@pytest.mark.parametrize(
    "health_change",
    [
        lambda fake: setattr(fake, "health_payload", copy.deepcopy(HEALTH_OK)),
        lambda fake: fake.failures.update(health=DOWN),
    ],
    ids=["index-retire", "api-non-verifiee"],
)
def test_stored_page_reset_when_assistant_disappears(
    fake: FakeClient, health_change: Callable[[FakeClient], Any]
) -> None:
    """L'assistant n'est plus annoncé (index retiré, API non vérifiée) alors qu'il est la
    page affichée : retour à la première page, sans erreur ni trace."""
    at = ask(assistant_app(fake))
    health_change(fake)
    at.run()
    assert_no_crash(at)
    assert nav_options(at) == [PAGE_QUEUE, PAGE_NEW_ORDER, PAGE_MONITORING]
    assert at.radio(key="nav_page").value == PAGE_QUEUE
    assert at.session_state["nav_page"] == PAGE_QUEUE
    assert [shown(header.value) for header in at.main.header] == [PAGE_QUEUE]
    assert frame_with(at, "Référence")["Référence"].tolist() == ["CMD-A", "CMD-B"]
    assert len(fake.calls_to("assistant")) == 1


def test_queue_state_kept_when_assistant_disappears(fake: FakeClient) -> None:
    """Retour forcé à la file : ses filtres saisis auparavant sont conservés."""
    fake.health_payload = copy.deepcopy(HEALTH_ASSISTANT)
    at = make_app(fake).run()
    at.selectbox(key="queue_market").set_value("Europe")
    at.number_input(key="queue_limit").set_value(10)
    at.run()
    go_to(at, PAGE_ASSISTANT)
    fake.health_payload = copy.deepcopy(HEALTH_OK)
    at.run()
    assert_clean(at)
    assert at.radio(key="nav_page").value == PAGE_QUEUE
    assert at.selectbox(key="queue_market").value == "Europe"
    assert at.number_input(key="queue_limit").value == 10
    assert fake.calls_to("predictions")[-1]["market"] == "Europe"


def test_api_key_never_displayed_on_assistant_page(fake: FakeClient) -> None:
    at = assistant_app(fake)
    rendered = [everything_rendered(at)]
    ask(at)
    rendered.append(everything_rendered(at))
    assert "Escalade" not in rendered[0] and "Escalade" in rendered[1]  # réponse affichée
    assert all(FAKE_API_KEY not in text for text in rendered)


@pytest.mark.filterwarnings("ignore:You should not use the 'timeout' argument with the TestClient")
def test_end_to_end_assistant_with_real_api(
    make_client: Callable[..., TestClient], tmp_path: Path
) -> None:
    """Vrai client relié à l'API en mémoire avec un index des procédures construit dans
    ``tmp_path`` (sans modèle de classification : l'assistant n'en a pas besoin)."""
    params = get_params()
    model_dir = tmp_path / "modeles"
    build_index(
        params.resolve(params.rag.docs_dir), model_dir / params.rag.index_subdir, params.rag
    )
    client = DelayWatchClient(
        "http://testserver", TEST_API_KEY, http_client=make_client(model_dir=model_dir)
    )
    at = make_app(client).run()
    assert_no_crash(at)
    assert PAGE_ASSISTANT in nav_options(at)
    go_to(at, PAGE_ASSISTANT)
    ask(at, "Comment rembourser les frais de port ?")
    assert_clean(at)
    result = at.session_state["last_assistant_answer"]["result"]
    assert_matches(AssistantResponse, result)
    assert result["mode"] == "extractive" and result["llm_model"] is None
    assert result["sources"][0]["doc"] == "remboursement-frais-de-port.md"
    assert EXTRACTIVE_LABEL in messages(at.caption)
    assert len(at.expander) == len(result["sources"]) >= 1
    assert expander_labels(at)[0].startswith(f"[1] {result['sources'][0]['title']}")
    assert TEST_API_KEY not in everything_rendered(at)
