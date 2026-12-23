"""Tests du client Python de l'API (``delaywatch/client.py``).

Deux niveaux, sans aucun accès réseau :

- transport simulé (``httpx.MockTransport``) : routes et préfixe de version, en-tête de clé
  (clé non ASCII refusée avant tout envoi), paramètres de requête, sérialisation des dates et
  des scalaires NumPy / pandas, refus de NaN et de l'infini, erreurs HTTP (401, 422, 500, JSON
  illisible), délai dépassé, API injoignable, cycle de vie, construction depuis les réglages,
  assistant procédures (phase 7 : corps, délai d'attente propre à la requête, erreurs) ;
- intégration avec la vraie application FastAPI en mémoire (fixture ``api_client`` de
  ``conftest.py``) : prédictions A et B, file triée et filtrée (commandes en alerte et hors
  alerte), décisions, statistiques, fiche du modèle, erreurs 401 / 404 / 422 / 429 / 503.
"""

from __future__ import annotations

import inspect
import json
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, NamedTuple

import httpx
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from delaywatch.api import security
from delaywatch.api.schemas import PREDICT_EXAMPLE, PredictResponse
from delaywatch.client import (
    API_KEY_HEADER,
    DEFAULT_TIMEOUT,
    APIError,
    DelayWatchClient,
    error_detail,
    to_jsonable,
)
from delaywatch.config import Settings, get_params
from tests.conftest import TEST_API_KEY

BASE_URL = "http://api.test:8000"
#: Clé factice des tests à transport simulé (jamais une vraie clé).
FAKE_KEY = "cle-factice-0123456789"
#: Adresse de base du ``TestClient`` de FastAPI.
TESTSERVER_URL = "http://testserver"
#: Question posée à l'assistant procédures (phase 7) : accents et ponctuation compris.
QUESTION = "Comment rembourser les frais de port d'une commande livrée en retard ?"

Handler = Callable[[httpx.Request], httpx.Response]

#: Résultat de dérive au format du contrat de la phase 5 (repris tel quel par ``/stats``).
DRIFT_EXAMPLE: dict[str, Any] = {
    "computed_at": "2026-12-21T10:00:00+00:00",
    "status": "drift",
    "message": "« DÉRIVE » détectée sur shipping_mode=Same Day (écart moyen 1,10 > 0,5).",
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
            "mean_shift": None,
            "drift": False,
        }
    ],
    "drifted": ["shipping_mode=Same Day"],
}


# ---------------------------------------------------------------------------
# Outils : fausse API à transport simulé
# ---------------------------------------------------------------------------


class FakeAPI:
    """Fausse API : mémorise chaque requête reçue et renvoie la réponse configurée."""

    def __init__(
        self,
        status_code: int = 200,
        json_body: Any = None,
        *,
        text: str | None = None,
        handler: Handler | None = None,
    ) -> None:
        self.status_code = status_code
        self.json_body = {"ok": True} if json_body is None else json_body
        self.text = text
        self.handler = handler
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.handler is not None:
            return self.handler(request)
        if self.text is not None:
            return httpx.Response(self.status_code, text=self.text)
        return httpx.Response(self.status_code, json=self.json_body)

    @property
    def last(self) -> httpx.Request:
        """Dernière requête reçue."""
        assert self.requests, "aucune requête reçue par la fausse API"
        return self.requests[-1]

    def last_json(self) -> Any:
        """Corps JSON de la dernière requête."""
        return json.loads(self.last.content.decode("utf-8"))

    def client(
        self, api_key: str | None = FAKE_KEY, base_url: str = BASE_URL, **kwargs: Any
    ) -> DelayWatchClient:
        """Client DelayWatch branché sur cette fausse API."""
        return DelayWatchClient(base_url, api_key, transport=httpx.MockTransport(self), **kwargs)


def raising(exc_type: type[httpx.RequestError]) -> Handler:
    """Gestionnaire qui simule une erreur de transport (délai dépassé, connexion refusée…)."""

    def handler(request: httpx.Request) -> httpx.Response:
        raise exc_type("erreur de transport simulée", request=request)

    return handler


def order(**changes: Any) -> dict[str, Any]:
    """Commande valide (exemple de l'API), éventuellement modifiée."""
    return {**PREDICT_EXAMPLE, **changes}


def default_prefix() -> str:
    """Préfixe attendu des routes versionnées, lu dans ``params.yaml``."""
    return "/" + get_params().api.version_prefix.strip("/")


@pytest.fixture()
def fake_api() -> FakeAPI:
    """Fausse API qui répond 200 avec ``{"ok": true}``."""
    return FakeAPI()


class Route(NamedTuple):
    """Méthode du client et requête HTTP attendue."""

    call: Callable[[DelayWatchClient], Any]
    method: str
    path: str
    versioned: bool


ROUTES: dict[str, Route] = {
    "health": Route(lambda c: c.health(), "GET", "/health", False),
    "stats": Route(lambda c: c.stats(), "GET", "/stats", False),
    "predict": Route(lambda c: c.predict(order()), "POST", "/predict", True),
    "predictions": Route(lambda c: c.predictions(), "GET", "/predictions", True),
    "prediction": Route(lambda c: c.prediction("abc-123"), "GET", "/predictions/abc-123", True),
    "decide": Route(lambda c: c.decide("abc-123", "no_action", "resp"), "POST", "/decisions", True),
    "model_info": Route(lambda c: c.model_info(), "GET", "/model-info", True),
    "assistant": Route(lambda c: c.assistant(QUESTION), "POST", "/assistant", True),
}
ROUTE_PARAMS = [pytest.param(route, id=name) for name, route in ROUTES.items()]


# ---------------------------------------------------------------------------
# Routes, préfixe de version et adresse de base
# ---------------------------------------------------------------------------


def test_params_define_a_version_prefix() -> None:
    assert get_params().api.version_prefix.strip("/"), "api.version_prefix vide dans params.yaml"


@pytest.mark.parametrize("route", ROUTE_PARAMS)
def test_routes_use_params_prefix(fake_api: FakeAPI, route: Route) -> None:
    route.call(fake_api.client())
    expected = (default_prefix() if route.versioned else "") + route.path
    assert fake_api.last.method == route.method
    assert fake_api.last.url.path == expected
    assert str(fake_api.last.url).startswith(f"{BASE_URL}{expected}")


@pytest.mark.parametrize("route", ROUTE_PARAMS)
def test_routes_use_explicit_version_prefix(fake_api: FakeAPI, route: Route) -> None:
    route.call(fake_api.client(version_prefix="/v2"))
    expected = ("/v2" if route.versioned else "") + route.path
    assert fake_api.last.url.path == expected


@pytest.mark.parametrize(
    ("prefix", "normalised"),
    [("v2", "/v2"), ("/v2/", "/v2"), ("/api/v3", "/api/v3"), ("", ""), ("/", "")],
)
def test_version_prefix_normalised(fake_api: FakeAPI, prefix: str, normalised: str) -> None:
    client = fake_api.client(version_prefix=prefix)
    assert client.version_prefix == normalised
    client.model_info()
    assert fake_api.last.url.path == f"{normalised}/model-info"
    client.health()
    assert fake_api.last.url.path == "/health"


def test_base_url_trailing_slash_removed(fake_api: FakeAPI) -> None:
    client = fake_api.client(base_url=f"{BASE_URL}/")
    assert client.base_url == BASE_URL
    client.health()
    assert str(fake_api.last.url) == f"{BASE_URL}/health"


def test_base_url_with_sub_path_kept(fake_api: FakeAPI) -> None:
    """Derrière un proxy (``http://hote/delaywatch``), le chemin de base est conservé."""
    client = fake_api.client(base_url="http://proxy.test/delaywatch")
    client.health()
    assert fake_api.last.url.path == "/delaywatch/health"
    client.model_info()
    assert fake_api.last.url.path == f"/delaywatch{default_prefix()}/model-info"


@pytest.mark.parametrize(
    ("call", "body"),
    [
        (lambda c: c.health(), {"status": "ok", "model_loaded": True}),
        (lambda c: c.stats(), {"n_predictions": 3, "by_variant": {"A": 2, "B": 1}}),
        (lambda c: c.predictions(), [{"prediction_id": "p1"}, {"prediction_id": "p2"}]),
        (lambda c: c.predict(order()), {"prediction_id": "p1", "variant": "A"}),
        (lambda c: c.prediction("p1"), {"prediction_id": "p1", "decisions": []}),
        (lambda c: c.model_info(), {"version": "20261221-abc", "variants": {}}),
    ],
    ids=["health", "stats", "predictions", "predict", "prediction", "model_info"],
)
def test_success_returns_json(call: Callable[[DelayWatchClient], Any], body: Any) -> None:
    api = FakeAPI(json_body=body)
    assert call(api.client()) == body


def test_decide_accepts_201_created() -> None:
    created = {"id": 7, "prediction_id": "p1", "action": "no_action", "decided_by": "resp"}
    api = FakeAPI(201, created)
    assert api.client().decide("p1", "no_action", "resp") == created


def test_timeout_passed_to_http_client(fake_api: FakeAPI) -> None:
    fake_api.client(timeout=2.5).health()
    assert fake_api.last.extensions["timeout"] == {
        "connect": 2.5,
        "read": 2.5,
        "write": 2.5,
        "pool": 2.5,
    }


def test_default_timeout(fake_api: FakeAPI) -> None:
    client = fake_api.client()
    assert client.timeout == DEFAULT_TIMEOUT
    client.health()
    assert fake_api.last.extensions["timeout"]["read"] == DEFAULT_TIMEOUT


# ---------------------------------------------------------------------------
# Clé d'API
# ---------------------------------------------------------------------------


def test_api_key_header_name_matches_server() -> None:
    assert API_KEY_HEADER == security.API_KEY_HEADER == "X-API-Key"


@pytest.mark.parametrize("route", ROUTE_PARAMS)
def test_api_key_header_sent(fake_api: FakeAPI, route: Route) -> None:
    route.call(fake_api.client(api_key=FAKE_KEY))
    assert fake_api.last.headers[API_KEY_HEADER] == FAKE_KEY
    # La clé ne voyage que dans l'en-tête : ni dans l'adresse, ni dans le corps
    assert FAKE_KEY not in str(fake_api.last.url)
    assert FAKE_KEY.encode() not in fake_api.last.content


@pytest.mark.parametrize("api_key", [None, ""], ids=["none", "vide"])
@pytest.mark.parametrize("route", ROUTE_PARAMS)
def test_api_key_header_absent_without_key(
    fake_api: FakeAPI, route: Route, api_key: str | None
) -> None:
    route.call(fake_api.client(api_key=api_key))
    assert API_KEY_HEADER not in fake_api.last.headers


def test_api_key_not_in_client_repr() -> None:
    assert FAKE_KEY not in repr(FakeAPI().client())


#: Clés non ASCII (accents d'une équipe française, caractères rares) : httpx ne peut pas les
#: mettre dans un en-tête. Les caractères de ``RARE_KEY`` n'apparaissent dans aucun message.
FRENCH_KEY = "clé-secrète-0123456789"
RARE_KEY = "cle-ñandú-øß-0123456789"


@pytest.mark.parametrize("route", ROUTE_PARAMS)
def test_non_ascii_api_key_raises_api_error_without_sending(route: Route) -> None:
    details: set[str] = set()
    for key in (FRENCH_KEY, RARE_KEY):
        api = FakeAPI()
        with pytest.raises(APIError) as info:
            route.call(api.client(api_key=key))
        err = info.value
        assert api.requests == [], "aucune requête ne doit partir avec une clé non ASCII"
        assert err.status_code is None
        assert str(err) == err.detail
        assert "Clé d'API invalide" in err.detail
        assert "DELAYWATCH_API_KEY" in err.detail
        # Rien de la clé : ni la clé, ni un caractère fautif, ni sa position
        assert key not in err.detail
        for fragment in ("\\x", "position", "codec", "ascii'"):
            assert fragment not in err.detail
        # Exception d'origine masquée : la trace affichée ne cite pas la clé non plus
        assert err.__cause__ is None and err.__suppress_context__
        details.add(err.detail)
    assert len(details) == 1, "le message ne doit pas dépendre de la clé"
    (detail,) = details
    assert [char for char in RARE_KEY if not char.isascii() and char in detail] == []


# ---------------------------------------------------------------------------
# Paramètres et corps des requêtes
# ---------------------------------------------------------------------------


def test_predictions_default_query_params(fake_api: FakeAPI) -> None:
    fake_api.client().predictions()
    assert dict(fake_api.last.url.params) == {"only_alerts": "false", "limit": "100"}


def test_predictions_all_query_params(fake_api: FakeAPI) -> None:
    fake_api.client().predictions(
        only_alerts=True, limit=5, market="Pacific Asia", shipping_mode="Same Day"
    )
    assert dict(fake_api.last.url.params) == {
        "only_alerts": "true",
        "limit": "5",
        "market": "Pacific Asia",
        "shipping_mode": "Same Day",
    }


def test_predictions_none_values_omitted(fake_api: FakeAPI) -> None:
    fake_api.client().predictions(market=None, shipping_mode="First Class")
    params = fake_api.last.url.params
    assert "market" not in params
    assert params["shipping_mode"] == "First Class"
    assert params["only_alerts"] == "false"


def test_predict_sends_order_as_json(fake_api: FakeAPI) -> None:
    payload = order()
    fake_api.client().predict(payload)
    assert fake_api.last.method == "POST"
    assert fake_api.last.headers["content-type"] == "application/json"
    # Le client n'ajoute ni ne retire aucun champ : seuls ceux de PredictRequest partent
    assert fake_api.last_json() == payload


def test_predict_accepts_payload_keyword(fake_api: FakeAPI) -> None:
    """Signature de la spécification (phase 4) : ``predict(payload: dict) -> dict``."""
    assert list(inspect.signature(DelayWatchClient.predict).parameters) == ["self", "payload"]
    assert fake_api.client().predict(payload=order()) == {"ok": True}
    assert fake_api.last_json() == order()


def test_predict_serialises_datetimes_to_iso(fake_api: FakeAPI) -> None:
    order_date = datetime(2018, 1, 14, 10, 30)
    shipping_date = datetime(2018, 1, 16, 9, 0, tzinfo=timezone(timedelta(hours=1)))
    payload = order(order_date=order_date, shipping_date=shipping_date)
    fake_api.client().predict(payload)
    body = fake_api.last_json()
    assert body["order_date"] == "2018-01-14T10:30:00"
    assert body["shipping_date"] == "2018-01-16T09:00:00+01:00"
    # Le dictionnaire de l'appelant n'est pas modifié
    assert payload["order_date"] is order_date
    assert payload["shipping_date"] is shipping_date


def test_predict_serialises_dates_to_iso(fake_api: FakeAPI) -> None:
    fake_api.client().predict(order(order_date=date(2018, 1, 14)))
    assert fake_api.last_json()["order_date"] == "2018-01-14"


def test_to_jsonable_nested_values() -> None:
    value = {
        "quand": datetime(2018, 1, 14, 10, 30),
        "jours": [date(2018, 1, 14), date(2018, 1, 15)],
        "nombre": 1.5,
        "texte": "Expédition",
        "rien": None,
    }
    assert to_jsonable(value) == {
        "quand": "2018-01-14T10:30:00",
        "jours": ["2018-01-14", "2018-01-15"],
        "nombre": 1.5,
        "texte": "Expédition",
        "rien": None,
    }
    assert isinstance(value["quand"], datetime)


#: Valeurs de type inconnu (``np.array`` à plusieurs éléments : ``.item()`` échoue).
UNKNOWN_VALUES = [
    pytest.param(object(), id="objet"),
    pytest.param({1, 2}, id="ensemble"),
    pytest.param(np.array([1, 2]), id="tableau-numpy"),
]
#: Nombres non représentables en JSON (Python et NumPy).
NON_FINITE_VALUES = [
    pytest.param(float("nan"), id="nan"),
    pytest.param(float("inf"), id="inf"),
    pytest.param(float("-inf"), id="moins-inf"),
    pytest.param(np.float64("nan"), id="numpy-nan"),
    pytest.param(np.float32("-inf"), id="numpy-moins-inf"),
]


@pytest.mark.parametrize("value", UNKNOWN_VALUES)
def test_to_jsonable_rejects_unknown_types(value: Any) -> None:
    with pytest.raises(TypeError, match="non sérialisable"):
        to_jsonable({"valeur": value})


@pytest.mark.parametrize("value", NON_FINITE_VALUES)
def test_to_jsonable_rejects_non_finite_numbers(value: float) -> None:
    with pytest.raises(ValueError):
        to_jsonable({"valeur": [value]})


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (np.int64(2), 2),
        (np.int32(3), 3),
        (np.float64(179.97), 179.97),
        (np.float32(1.5), 1.5),
        (np.bool_(True), True),
        (np.bool_(False), False),
        (np.datetime64("2018-01-14"), "2018-01-14"),
        (np.datetime64("2018-01-14T10:30"), "2018-01-14T10:30:00"),
        (np.datetime64("2018-01-14T10:30:00.250", "us"), "2018-01-14T10:30:00.250000"),
        (pd.Timestamp("2018-01-14 10:30"), "2018-01-14T10:30:00"),
        (pd.Timestamp("2018-01-14 10:30", tz=UTC), "2018-01-14T10:30:00+00:00"),
    ],
    ids=[
        "int64",
        "int32",
        "float64",
        "float32",
        "bool-vrai",
        "bool-faux",
        "datetime64-jour",
        "datetime64-minute",
        "datetime64-us",
        "timestamp",
        "timestamp-utc",
    ],
)
def test_to_jsonable_numpy_and_pandas_scalars(value: Any, expected: Any) -> None:
    """Simulation (phase 5) : commandes tirées d'un DataFrame, donc scalaires NumPy / pandas."""
    result = to_jsonable({"valeur": value})["valeur"]
    assert result == expected
    assert type(result) is type(expected)  # True reste un booléen, 2 un entier


def test_to_jsonable_datetime64_nanoseconds() -> None:
    """``datetime64[ns].item()`` renvoie un entier : le client repasse en microsecondes."""
    assert to_jsonable(np.datetime64("2018-01-14T10:30", "ns")) == "2018-01-14T10:30:00"


@pytest.mark.parametrize("missing", [pd.NaT, np.datetime64("NaT", "ns"), None])
def test_to_jsonable_missing_date_becomes_null(missing: Any) -> None:
    """Date absente (``NaT`` d'un DataFrame) envoyée comme ``null`` : variante A."""
    assert to_jsonable({"shipping_date": missing}) == {"shipping_date": None}


@pytest.mark.parametrize("container", [np.array([5]), pd.Series([2.5])], ids=["array", "series"])
def test_to_jsonable_rejects_one_element_containers(container: Any) -> None:
    """Un tableau ou une Series d'un élément n'est pas pris pour un scalaire."""
    with pytest.raises(TypeError):
        to_jsonable({"valeur": container})


def test_predict_with_nat_shipping_date_is_variant_a(api_client: TestClient) -> None:
    """Commande non expédiée tirée d'un DataFrame (``shipping_date`` = NaT) : variante A."""
    client = DelayWatchClient("http://testserver", TEST_API_KEY, http_client=api_client)
    result = client.predict({**PREDICT_EXAMPLE, "shipping_date": pd.NaT})
    assert result["variant"] == "A"


def test_predict_sends_numpy_and_pandas_values(fake_api: FakeAPI) -> None:
    payload = order(
        scheduled_days=np.int64(2),
        quantity_total=np.int32(3),
        n_items=np.int64(2),
        sales=np.float64(179.97),
        order_total=np.float32(161.5),
        order_date=pd.Timestamp("2018-01-14 10:30"),
        shipping_date=np.datetime64("2018-01-16T09:00"),
    )
    fake_api.client().predict(payload)
    assert fake_api.last_json() == {
        **PREDICT_EXAMPLE,
        "scheduled_days": 2,
        "quantity_total": 3,
        "n_items": 2,
        "sales": 179.97,
        "order_total": 161.5,
        "order_date": "2018-01-14T10:30:00",
        "shipping_date": "2018-01-16T09:00:00",
    }


@pytest.mark.parametrize("value", NON_FINITE_VALUES)
def test_predict_non_finite_number_not_sent(fake_api: FakeAPI, value: float) -> None:
    with pytest.raises(APIError) as info:
        fake_api.client().predict(order(sales=value))
    assert fake_api.requests == [], "la requête ne doit pas partir"
    assert info.value.status_code is None
    assert info.value.detail.startswith("Requête non envoyée")
    assert "NaN" in info.value.detail
    assert str(info.value) == info.value.detail


@pytest.mark.parametrize("value", UNKNOWN_VALUES)
def test_predict_unknown_type_not_sent(fake_api: FakeAPI, value: Any) -> None:
    with pytest.raises(APIError) as info:
        fake_api.client().predict(order(order_ref=value))
    assert fake_api.requests == []
    assert info.value.status_code is None
    assert info.value.detail.startswith("Requête non envoyée")
    assert "type inconnu" in info.value.detail


@pytest.mark.parametrize(
    ("prediction_id", "raw_suffix"),
    [
        ("abc-123", b"abc-123"),
        ("a/b", b"a%2Fb"),
        ("a b?c#d", b"a%20b%3Fc%23d"),
        ("é", b"%C3%A9"),
        ("../stats", b"..%2Fstats"),
    ],
)
def test_prediction_id_url_quoted(fake_api: FakeAPI, prediction_id: str, raw_suffix: bytes) -> None:
    fake_api.client().prediction(prediction_id)
    expected = f"{default_prefix()}/predictions/".encode() + raw_suffix
    assert fake_api.last.url.raw_path == expected
    assert fake_api.last.url.query == b""


def test_decide_body(fake_api: FakeAPI) -> None:
    client = fake_api.client()
    client.decide("pid-1", "upgrade_shipping", "resp.logistique", note="Surclassement en First")
    assert fake_api.last.method == "POST"
    assert fake_api.last_json() == {
        "prediction_id": "pid-1",
        "action": "upgrade_shipping",
        "decided_by": "resp.logistique",
        "note": "Surclassement en First",
    }


@pytest.mark.parametrize("note", [None, ""], ids=["none", "vide"])
def test_decide_empty_note_sent_as_null(fake_api: FakeAPI, note: str | None) -> None:
    fake_api.client().decide("pid-1", "no_action", "resp", note=note)
    assert fake_api.last_json() == {
        "prediction_id": "pid-1",
        "action": "no_action",
        "decided_by": "resp",
        "note": None,
    }


# ---------------------------------------------------------------------------
# Erreurs HTTP
# ---------------------------------------------------------------------------


def test_401_raises_api_error_with_french_detail() -> None:
    detail = "Clé d'API manquante ou invalide (en-tête X-API-Key)."
    api = FakeAPI(401, {"detail": detail})
    with pytest.raises(APIError) as info:
        api.client().predict(order())
    assert info.value.status_code == 401
    assert info.value.detail == detail
    assert str(info.value) == f"Erreur 401 : {detail}"
    assert FAKE_KEY not in str(info.value)


@pytest.mark.parametrize("route", ROUTE_PARAMS)
def test_every_route_raises_api_error_on_error_status(route: Route) -> None:
    api = FakeAPI(404, {"detail": "Prédiction introuvable."})
    with pytest.raises(APIError) as info:
        route.call(api.client())
    assert (info.value.status_code, info.value.detail) == (404, "Prédiction introuvable.")


def test_422_validation_errors_readable() -> None:
    errors = [
        {
            "type": "literal_error",
            "loc": ["body", "market"],
            "msg": "Input should be 'Africa' or 'Europe'",
            "input": "Mars",
        },
        {
            "type": "greater_than",
            "loc": ["body", "quantity_total"],
            "msg": "Input should be greater than 0",
            "input": 0,
        },
    ]
    api = FakeAPI(422, {"detail": errors})
    with pytest.raises(APIError) as info:
        api.client().predict(order())
    assert info.value.status_code == 422
    assert info.value.detail == (
        "market : Input should be 'Africa' or 'Europe' ; "
        "quantity_total : Input should be greater than 0"
    )


@pytest.mark.parametrize(
    ("errors", "expected"),
    [
        ([{"loc": ["query", "limit"], "msg": "trop grand"}], "limit : trop grand"),
        ([{"loc": ["path", "prediction_id"], "msg": "invalide"}], "prediction_id : invalide"),
        ([{"loc": ["body"], "msg": "Value error, dates"}], "requête : Value error, dates"),
        ([{"loc": [], "msg": "corps vide"}], "requête : corps vide"),
        ([{"loc": ["body", "items", 0, "name"], "msg": "requis"}], "items.0.name : requis"),
        ([{"loc": ["body", "sales"]}], "sales : valeur invalide"),
        (["texte libre"], "texte libre"),
        ([], "Requête invalide."),
    ],
    ids=["query", "path", "body-seul", "loc-vide", "imbrique", "sans-msg", "non-dict", "vide"],
)
def test_validation_error_formats(errors: list[Any], expected: str) -> None:
    assert error_detail(httpx.Response(422, json={"detail": errors})) == expected


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        (httpx.Response(404, json={"detail": "Introuvable."}), "Introuvable."),
        (httpx.Response(400, json={"detail": {"code": 3}}), "{'code': 3}"),
        (httpx.Response(500, text="Internal Server Error"), "Internal Server Error"),
        (httpx.Response(500, text="  Erreur interne  \n"), "Erreur interne"),
        (httpx.Response(502, text=""), "Bad Gateway"),
        (httpx.Response(503, text="   "), "Service Unavailable"),
        (httpx.Response(500, json=["pas", "un", "dict"]), '["pas","un","dict"]'),
    ],
    ids=["detail", "detail-dict", "texte", "texte-espaces", "vide", "blanc", "liste-json"],
)
def test_error_detail(response: httpx.Response, expected: str) -> None:
    assert error_detail(response) == expected


def test_error_detail_json_without_detail_falls_back_to_text() -> None:
    response = httpx.Response(500, json={"erreur": "panne"})
    assert error_detail(response) == response.text.strip()
    assert "panne" in error_detail(response)


def test_error_detail_long_text_truncated() -> None:
    assert error_detail(httpx.Response(500, text="x" * 1000)) == "x" * 200


def test_500_non_json_body() -> None:
    api = FakeAPI(500, text="<html><body>Erreur interne du proxy</body></html>")
    with pytest.raises(APIError) as info:
        api.client().stats()
    assert info.value.status_code == 500
    assert info.value.detail == "<html><body>Erreur interne du proxy</body></html>"
    assert str(info.value).startswith("Erreur 500 : ")


def test_500_empty_body_uses_reason_phrase() -> None:
    api = FakeAPI(500, text="")
    with pytest.raises(APIError) as info:
        api.client().health()
    assert info.value.status_code == 500
    assert info.value.detail == "Internal Server Error"


@pytest.mark.parametrize("status_code", [200, 201])
def test_2xx_with_invalid_json(status_code: int) -> None:
    api = FakeAPI(status_code, text="<html>pas du JSON</html>")
    with pytest.raises(APIError) as info:
        api.client().health()
    assert info.value.status_code == status_code
    assert info.value.detail == "Réponse de l'API illisible (JSON)."
    assert isinstance(info.value.__cause__, ValueError)


# ---------------------------------------------------------------------------
# Délai dépassé, API injoignable
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "exc_type", [httpx.ReadTimeout, httpx.ConnectTimeout, httpx.WriteTimeout, httpx.PoolTimeout]
)
def test_timeout_raises_api_error(exc_type: type[httpx.TimeoutException]) -> None:
    api = FakeAPI(handler=raising(exc_type))
    with pytest.raises(APIError) as info:
        api.client(timeout=2.5).predict(order())
    err = info.value
    assert err.status_code is None
    assert "Délai dépassé" in err.detail
    assert "2.5 s" in err.detail
    assert BASE_URL in err.detail
    assert str(err) == err.detail
    assert FAKE_KEY not in str(err)
    assert isinstance(err.__cause__, exc_type)


@pytest.mark.parametrize(
    "exc_type",
    [httpx.ConnectError, httpx.ReadError, httpx.RemoteProtocolError, httpx.UnsupportedProtocol],
)
def test_connection_error_raises_api_error(exc_type: type[httpx.RequestError]) -> None:
    api = FakeAPI(handler=raising(exc_type))
    with pytest.raises(APIError) as info:
        api.client().health()
    err = info.value
    assert err.status_code is None
    assert "injoignable" in err.detail
    assert BASE_URL in err.detail
    assert "DELAYWATCH_API_URL" in err.detail
    assert str(err) == err.detail
    assert FAKE_KEY not in str(err)
    assert isinstance(err.__cause__, exc_type)


# ---------------------------------------------------------------------------
# APIError
# ---------------------------------------------------------------------------


def test_api_error_str_with_status() -> None:
    err = APIError(404, "Prédiction introuvable.")
    assert isinstance(err, Exception)
    assert (err.status_code, err.detail) == (404, "Prédiction introuvable.")
    assert str(err) == "Erreur 404 : Prédiction introuvable."
    assert err.args == ("Prédiction introuvable.",)


def test_api_error_str_without_status() -> None:
    err = APIError(None, "API injoignable.")
    assert err.status_code is None
    assert str(err) == "API injoignable."


# ---------------------------------------------------------------------------
# Cycle de vie
# ---------------------------------------------------------------------------


def test_context_manager_closes_owned_client(fake_api: FakeAPI) -> None:
    client = fake_api.client()
    with client as entered:
        assert entered is client
        assert entered.health() == {"ok": True}
        http = client._http  # client httpx interne, créé (et donc possédé) par DelayWatchClient
        assert not http.is_closed
    assert http.is_closed


def test_close_closes_owned_client(fake_api: FakeAPI) -> None:
    client = fake_api.client()
    client.close()
    assert client._http.is_closed


def test_context_manager_closes_on_error() -> None:
    api = FakeAPI(500, {"detail": "Erreur interne du serveur."})
    client = api.client()
    with pytest.raises(APIError), client:
        client.health()
    assert client._http.is_closed


def test_injected_http_client_not_closed(fake_api: FakeAPI) -> None:
    http = httpx.Client(base_url=BASE_URL, transport=httpx.MockTransport(fake_api))
    try:
        with DelayWatchClient(BASE_URL, FAKE_KEY, http_client=http) as client:
            assert client.health() == {"ok": True}
        client.close()
        assert not http.is_closed
        # Toujours utilisable par son propriétaire
        assert http.get("/health").json() == {"ok": True}
    finally:
        http.close()


def test_injected_http_client_receives_requests(fake_api: FakeAPI) -> None:
    with httpx.Client(base_url=BASE_URL, transport=httpx.MockTransport(fake_api)) as http:
        DelayWatchClient(BASE_URL, FAKE_KEY, http_client=http).predictions(only_alerts=True)
    assert fake_api.last.url.path == f"{default_prefix()}/predictions"
    assert fake_api.last.headers[API_KEY_HEADER] == FAKE_KEY
    assert fake_api.last.url.params["only_alerts"] == "true"


# ---------------------------------------------------------------------------
# Construction depuis les réglages
# ---------------------------------------------------------------------------


def test_from_settings_uses_settings(fake_api: FakeAPI) -> None:
    settings = Settings(_env_file=None, api_url="http://api.settings:8000/", api_key="cle-settings")
    client = DelayWatchClient.from_settings(settings, transport=httpx.MockTransport(fake_api))
    assert client.base_url == "http://api.settings:8000"
    assert client.api_key == "cle-settings"
    assert client.timeout == DEFAULT_TIMEOUT
    client.health()
    assert str(fake_api.last.url) == "http://api.settings:8000/health"
    assert fake_api.last.headers[API_KEY_HEADER] == "cle-settings"


def test_from_settings_overrides(fake_api: FakeAPI) -> None:
    settings = Settings(_env_file=None, api_url="http://api.settings:8000", api_key="cle-settings")
    client = DelayWatchClient.from_settings(
        settings,
        base_url="http://autre.hote:9000",
        api_key="cle-ligne-de-commande",
        timeout=3.0,
        version_prefix="/v9",
        transport=httpx.MockTransport(fake_api),
    )
    assert (client.base_url, client.api_key, client.timeout) == (
        "http://autre.hote:9000",
        "cle-ligne-de-commande",
        3.0,
    )
    client.model_info()
    assert str(fake_api.last.url) == "http://autre.hote:9000/v9/model-info"
    assert fake_api.last.headers[API_KEY_HEADER] == "cle-ligne-de-commande"
    assert fake_api.last.extensions["timeout"]["read"] == 3.0


def test_from_settings_ignores_none_overrides(fake_api: FakeAPI) -> None:
    """Options de ligne de commande absentes (``None``) : les réglages sont conservés."""
    settings = Settings(_env_file=None, api_url="http://api.settings:8000", api_key="cle-settings")
    client = DelayWatchClient.from_settings(
        settings, base_url=None, api_key=None, transport=httpx.MockTransport(fake_api)
    )
    assert (client.base_url, client.api_key) == ("http://api.settings:8000", "cle-settings")


def test_from_settings_without_key(fake_api: FakeAPI) -> None:
    settings = Settings(_env_file=None, api_url="http://api.settings:8000", api_key=None)
    client = DelayWatchClient.from_settings(settings, transport=httpx.MockTransport(fake_api))
    client.health()
    assert API_KEY_HEADER not in fake_api.last.headers


def test_from_settings_reads_environment(
    fake_api: FakeAPI, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)  # aucun fichier .env lu par erreur
    monkeypatch.setenv("DELAYWATCH_API_URL", "http://api.env:8000")
    monkeypatch.setenv("DELAYWATCH_API_KEY", "cle-env")
    client = DelayWatchClient.from_settings(transport=httpx.MockTransport(fake_api))
    assert (client.base_url, client.api_key) == ("http://api.env:8000", "cle-env")
    client.stats()
    assert str(fake_api.last.url) == "http://api.env:8000/stats"
    assert fake_api.last.headers[API_KEY_HEADER] == "cle-env"


def test_from_settings_reads_dotenv_utf8(
    fake_api: FakeAPI, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("DELAYWATCH_API_URL", raising=False)
    monkeypatch.delenv("DELAYWATCH_API_KEY", raising=False)
    (tmp_path / ".env").write_text(
        "# Réglages de démonstration (clé d'API factice, accents en UTF-8)\n"
        "DELAYWATCH_API_URL=http://api.dotenv:8000\n"
        "DELAYWATCH_API_KEY=cle-dotenv\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    client = DelayWatchClient.from_settings(transport=httpx.MockTransport(fake_api))
    assert (client.base_url, client.api_key) == ("http://api.dotenv:8000", "cle-dotenv")


# ---------------------------------------------------------------------------
# Intégration avec la vraie application (en mémoire, sans réseau)
# ---------------------------------------------------------------------------


@pytest.fixture()
def app_client(api_client: TestClient) -> DelayWatchClient:
    """Client DelayWatch branché sur la vraie application FastAPI (``TestClient``)."""
    return DelayWatchClient(TESTSERVER_URL, TEST_API_KEY, http_client=api_client)


def test_integration_health_without_key(api_client: TestClient) -> None:
    body = DelayWatchClient(TESTSERVER_URL, None, http_client=api_client).health()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True and body["db_reachable"] is True


def test_integration_predict_variant_a(app_client: DelayWatchClient) -> None:
    body = app_client.predict(order())
    assert set(PredictResponse.model_fields) <= set(body)
    assert body["variant"] == "A"
    assert body["warning"] is None
    assert body["prediction_id"]
    assert 0.0 <= body["late_probability"] <= 1.0
    assert body["alert"] == (body["late_probability"] >= body["threshold"])
    assert body["computation_ms"] >= 0
    assert "prep_days" not in body["known_features"]


def test_integration_predict_variant_b_with_datetimes(app_client: DelayWatchClient) -> None:
    body = app_client.predict(
        order(order_date=datetime(2018, 1, 14, 10, 30), shipping_date=datetime(2018, 1, 16, 9))
    )
    assert body["variant"] == "B"
    assert body["warning"], "la variante B doit signaler la fuite documentée"
    assert "fuite" in body["warning"].lower()
    assert "prep_days" in body["known_features"]


def test_integration_predict_numpy_and_pandas_values(app_client: DelayWatchClient) -> None:
    """Commande tirée d'un DataFrame (simulation) : acceptée telle quelle par la vraie API."""
    body = app_client.predict(
        order(
            scheduled_days=np.int64(2),
            quantity_total=np.int64(3),
            n_items=np.int64(2),
            sales=np.float64(179.97),
            order_total=np.float64(161.97),
            order_date=pd.Timestamp("2018-01-14 10:30"),
            shipping_date=np.datetime64("2018-01-16T09:00"),
        )
    )
    assert body["variant"] == "B"
    assert app_client.prediction(body["prediction_id"])["input"]["scheduled_days"] == 2


def test_integration_predictions_sorted_and_filtered(
    app_client: DelayWatchClient, api_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Seuil de la variante A modifié dans l'application en mémoire : file mixte, avec des
    # commandes hors alerte (seuil inatteignable) et en alerte (seuil nul).
    variant_a = api_client.app.state.artefacts.info["variants"]["A"]
    monkeypatch.setitem(variant_a, "threshold", 1.01)
    quiet = [app_client.predict(order(order_total=t, sales=t)) for t in (10.0, 120.0)]
    monkeypatch.setitem(variant_a, "threshold", 0.0)
    loud = app_client.predict(order(order_total=500.0, sales=500.0))
    europe = app_client.predict(
        order(
            market="Europe",
            order_region="Western Europe",
            order_country="Francia",
            shipping_mode="First Class",
        )
    )
    assert [p["alert"] for p in (*quiet, loud, europe)] == [False, False, True, True]

    items = app_client.predictions()
    assert len(items) == 4
    scores = [i["priority_score"] for i in items]
    assert scores == sorted(scores, reverse=True)

    assert [i["prediction_id"] for i in app_client.predictions(market="Europe")] == [
        europe["prediction_id"]
    ]
    first_class = app_client.predictions(shipping_mode="First Class")
    assert [i["prediction_id"] for i in first_class] == [europe["prediction_id"]]
    assert app_client.predictions(market="Europe", shipping_mode="Second Class") == []

    limited = app_client.predictions(limit=2)
    assert [i["prediction_id"] for i in limited] == [i["prediction_id"] for i in items[:2]]

    # Le filtre retire vraiment les commandes hors alerte (file mixte, voir plus haut)
    alerts = app_client.predictions(only_alerts=True)
    assert {i["prediction_id"] for i in alerts} == {loud["prediction_id"], europe["prediction_id"]}
    assert alerts == [i for i in items if i["alert"]]  # même ordre de priorité
    assert len(alerts) < len(items)
    assert len(app_client.predictions(only_alerts=False)) == 4


@pytest.mark.parametrize(
    ("kwargs", "field"),
    [({"market": "Mars"}, "market"), ({"limit": 0}, "limit"), ({"limit": 5000}, "limit")],
    ids=["marche-inconnu", "limite-nulle", "limite-trop-grande"],
)
def test_integration_predictions_invalid_query_422(
    app_client: DelayWatchClient, kwargs: dict[str, Any], field: str
) -> None:
    with pytest.raises(APIError) as info:
        app_client.predictions(**kwargs)
    assert info.value.status_code == 422
    assert info.value.detail.startswith(f"{field} : ")


def test_integration_decide_then_detail(app_client: DelayWatchClient) -> None:
    pid = app_client.predict(order())["prediction_id"]
    decision = app_client.decide(
        pid, "upgrade_shipping", "resp.logistique", note="Surclassement en First Class"
    )
    assert decision["prediction_id"] == pid
    assert decision["action"] == "upgrade_shipping"
    assert isinstance(decision["id"], int)

    detail = app_client.prediction(pid)
    assert detail["prediction_id"] == pid
    assert detail["last_decision"] == "upgrade_shipping"
    assert [d["note"] for d in detail["decisions"]] == ["Surclassement en First Class"]
    assert detail["decisions"][0]["decided_by"] == "resp.logistique"
    assert detail["input"]["market"] == PREDICT_EXAMPLE["market"]

    queued = {i["prediction_id"]: i for i in app_client.predictions()}
    assert queued[pid]["last_decision"] == "upgrade_shipping"


def test_integration_decide_without_note(app_client: DelayWatchClient) -> None:
    pid = app_client.predict(order())["prediction_id"]
    assert app_client.decide(pid, "no_action", "resp.logistique", note="")["note"] is None


def test_integration_unknown_prediction_404(app_client: DelayWatchClient) -> None:
    with pytest.raises(APIError) as info:
        app_client.prediction("inconnue")
    assert info.value.status_code == 404
    assert info.value.detail == "Prédiction introuvable."
    assert str(info.value) == "Erreur 404 : Prédiction introuvable."


def test_integration_decide_unknown_prediction_404(app_client: DelayWatchClient) -> None:
    with pytest.raises(APIError) as info:
        app_client.decide("inconnue", "no_action", "resp.logistique")
    assert (info.value.status_code, info.value.detail) == (404, "Prédiction introuvable.")


def test_integration_decide_invalid_action_422(app_client: DelayWatchClient) -> None:
    pid = app_client.predict(order())["prediction_id"]
    with pytest.raises(APIError) as info:
        app_client.decide(pid, "cancel_order", "resp.logistique")
    assert info.value.status_code == 422
    assert info.value.detail.startswith("action : ")


def test_integration_stats(app_client: DelayWatchClient) -> None:
    empty = app_client.stats()
    assert empty["n_predictions"] == 0
    assert empty["alert_rate"] is None and empty["drift"] is None

    app_client.predict(order())
    app_client.predict(
        order(
            market="Europe",
            order_region="Western Europe",
            order_country="Francia",
            shipping_date=datetime(2018, 1, 16, 9),
        )
    )
    body = app_client.stats()
    assert {
        "n_predictions",
        "n_requests_since_start",
        "alert_rate",
        "mean_probability",
        "by_market",
        "by_variant",
        "latency_ms_p50",
        "latency_ms_p95",
        "drift",
    } <= set(body)
    assert body["n_predictions"] == 2
    assert body["by_variant"] == {"A": 1, "B": 1}
    assert set(body["by_market"]) == {"LATAM", "Europe"}
    assert body["by_market"]["Europe"]["n_predictions"] == 1
    assert body["latency_ms_p50"] is not None
    assert body["n_requests_since_start"] >= 3


def test_integration_stats_returns_drift_result(
    app_client: DelayWatchClient, tmp_path: Path
) -> None:
    """Le résultat de dérive (phase 5) arrive intact, accents compris, jusqu'à l'interface."""
    drift_file = tmp_path / "logs" / "drift_latest.json"
    drift_file.write_text(json.dumps(DRIFT_EXAMPLE, ensure_ascii=False), encoding="utf-8")
    drift = app_client.stats()["drift"]
    assert drift == DRIFT_EXAMPLE
    assert "« DÉRIVE »" in drift["message"]


def test_integration_stats_drift_not_enough_data(
    app_client: DelayWatchClient, tmp_path: Path
) -> None:
    result = {
        **DRIFT_EXAMPLE,
        "status": "not_enough_data",
        "message": "Pas assez de prédictions récentes pour évaluer la dérive.",
        "n_predictions": 3,
        "numeric": [],
        "categorical": [],
        "markets": [],
        "new_categories": None,
        "drifted": [],
    }
    (tmp_path / "logs" / "drift_latest.json").write_text(
        json.dumps(result, ensure_ascii=False), encoding="utf-8"
    )
    assert app_client.stats()["drift"] == result


def test_integration_model_info(app_client: DelayWatchClient) -> None:
    body = app_client.model_info()
    assert {"version", "trained_at", "data_md5", "variants", "regressor"} <= set(body)
    assert set(body["variants"]) == {"A", "B"}
    assert body["version"] == app_client.health()["model_version"]


@pytest.mark.parametrize("api_key", ["mauvaise-cle-0000", None], ids=["mauvaise", "absente"])
@pytest.mark.parametrize(
    "call",
    [
        lambda c: c.predict(order()),
        lambda c: c.predictions(),
        lambda c: c.stats(),
        lambda c: c.model_info(),
    ],
    ids=["predict", "predictions", "stats", "model_info"],
)
def test_integration_wrong_key_401(
    api_client: TestClient, api_key: str | None, call: Callable[[DelayWatchClient], Any]
) -> None:
    client = DelayWatchClient(TESTSERVER_URL, api_key, http_client=api_client)
    with pytest.raises(APIError) as info:
        call(client)
    assert info.value.status_code == 401
    assert "X-API-Key" in info.value.detail
    if api_key:
        assert api_key not in str(info.value)


@pytest.mark.parametrize(
    ("changes", "prefix", "fragment"),
    [
        ({"market": "Antarctica"}, "market : ", "'Europe'"),
        ({"quantity_total": 0}, "quantity_total : ", "greater than 0"),
        ({"scheduled_days": 11}, "scheduled_days : ", "10"),
        ({"days_real": 3}, "days_real : ", "not permitted"),
        ({"Late_delivery_risk": 1}, "Late_delivery_risk : ", "not permitted"),
        ({"order_date": "pas une date"}, "order_date : ", "datetime"),
        ({"shipping_date": "2018-01-13T10:30:00"}, "requête : ", "shipping_date doit être"),
    ],
    ids=[
        "marche",
        "quantite",
        "delai-promis",
        "fuite-delai-reel",
        "fuite-cible",
        "date",
        "expedition-avant-commande",
    ],
)
def test_integration_invalid_order_422(
    app_client: DelayWatchClient, changes: dict[str, Any], prefix: str, fragment: str
) -> None:
    with pytest.raises(APIError) as info:
        app_client.predict(order(**changes))
    err = info.value
    assert err.status_code == 422
    assert err.detail.startswith(prefix), err.detail
    assert fragment.lower() in err.detail.lower(), err.detail
    assert str(err) == f"Erreur 422 : {err.detail}"


def test_integration_missing_field_422(app_client: DelayWatchClient) -> None:
    payload = order()
    del payload["market"]
    with pytest.raises(APIError) as info:
        app_client.predict(payload)
    assert info.value.status_code == 422
    assert info.value.detail.startswith("market : ")


def test_integration_rate_limit_429(make_client: Callable[..., TestClient]) -> None:
    client = DelayWatchClient(
        TESTSERVER_URL, TEST_API_KEY, http_client=make_client(rate_limit="2/minute")
    )
    client.model_info()
    client.model_info()
    with pytest.raises(APIError) as info:
        client.model_info()
    assert info.value.status_code == 429
    assert "Trop de requêtes" in info.value.detail


def test_integration_model_not_loaded_503(
    make_client: Callable[..., TestClient], tmp_path: Path
) -> None:
    client = DelayWatchClient(
        TESTSERVER_URL, TEST_API_KEY, http_client=make_client(model_dir=tmp_path / "vide")
    )
    assert client.health()["status"] == "degraded"
    with pytest.raises(APIError) as info:
        client.predict(order())
    assert info.value.status_code == 503
    assert "Modèle non chargé" in info.value.detail


def test_integration_injected_test_client_left_open(api_client: TestClient) -> None:
    with DelayWatchClient(TESTSERVER_URL, TEST_API_KEY, http_client=api_client) as client:
        assert client.health()["status"] == "ok"
    assert api_client.get("/health").status_code == 200


@pytest.mark.parametrize(
    ("header", "expected"),
    [("30", 30.0), ("0", 0.0), ("2.5", 2.5), (None, None), ("demain", None), ("-1", None),
     ("inf", None), ("nan", None)],
)
def test_retry_after_is_exposed_on_429(header: str | None, expected: float | None) -> None:
    """Réponse 429 : l'attente demandée par l'API (``Retry-After``) est exposée."""
    headers = {"Retry-After": header} if header is not None else {}

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"detail": "Trop de requêtes"}, headers=headers)

    client = DelayWatchClient("http://api.test", "k", transport=httpx.MockTransport(handler))
    with pytest.raises(APIError) as caught:
        client.predict(dict(PREDICT_EXAMPLE))
    assert caught.value.status_code == 429
    assert caught.value.retry_after == expected


# ---------------------------------------------------------------------------
# Assistant procédures (phase 7) : POST /v1/assistant
# ---------------------------------------------------------------------------

#: Réponse de l'API au format du contrat de la phase 7 (``AssistantResponse``).
ASSISTANT_ANSWER: dict[str, Any] = {
    "answer": "D'après « Remboursement des frais de port » (Étapes) : vérifier le retard…",
    "mode": "extractive",
    "sources": [
        {
            "doc": "remboursement-frais-de-port.md",
            "title": "Remboursement des frais de port",
            "section": "Étapes",
            "passage": "Vérifier le retard constaté puis proposer le remboursement…",
            "score": 0.4213,
        }
    ],
    "llm_model": None,
    "notice": None,
}


def answer_timeout() -> float:
    """Attente maximale de ``POST /v1/assistant`` lue dans ``params.yaml``."""
    return float(get_params().rag.answer_timeout_seconds)


def test_params_define_an_answer_timeout_longer_than_default() -> None:
    """Le mode génératif interroge un modèle de langage : l'attente de l'assistant dépasse
    le délai par défaut des autres requêtes."""
    assert answer_timeout() > DEFAULT_TIMEOUT


def test_assistant_sends_question_only(fake_api: FakeAPI) -> None:
    fake_api.client().assistant(QUESTION)
    request = fake_api.last
    assert request.method == "POST"
    assert request.url.path == f"{default_prefix()}/assistant"
    assert request.headers["content-type"] == "application/json"
    assert request.headers[API_KEY_HEADER] == FAKE_KEY
    # Seule la question part, telle quelle (UTF-8, accents compris) ; la clé reste dans
    # l'en-tête.
    assert fake_api.last_json() == {"question": QUESTION}
    assert FAKE_KEY.encode() not in request.content


def test_assistant_signature() -> None:
    assert list(inspect.signature(DelayWatchClient.assistant).parameters) == [
        "self",
        "question",
    ]


def test_assistant_returns_response_json() -> None:
    api = FakeAPI(json_body=ASSISTANT_ANSWER)
    assert api.client().assistant(QUESTION) == ASSISTANT_ANSWER


def test_assistant_waits_for_answer_timeout(fake_api: FakeAPI) -> None:
    """Délai court du client : l'assistant attend ``rag.answer_timeout_seconds``, les autres
    requêtes gardent le délai du client."""
    client = fake_api.client(timeout=2.5)
    client.assistant(QUESTION)
    expected = answer_timeout()
    assert fake_api.last.extensions["timeout"] == {
        "connect": expected,
        "read": expected,
        "write": expected,
        "pool": expected,
    }
    client.health()
    assert fake_api.last.extensions["timeout"]["read"] == 2.5
    client.predict(order())
    assert fake_api.last.extensions["timeout"]["read"] == 2.5


def test_assistant_keeps_a_longer_client_timeout(fake_api: FakeAPI) -> None:
    longer = answer_timeout() + 50
    fake_api.client(timeout=longer).assistant(QUESTION)
    assert fake_api.last.extensions["timeout"]["read"] == longer


def test_assistant_timeout_comes_from_params(
    fake_api: FakeAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Aucune valeur en dur : l'attente suit ``rag.answer_timeout_seconds``."""
    params = get_params()
    custom = params.model_copy(
        update={"rag": params.rag.model_copy(update={"answer_timeout_seconds": 42.0})}
    )
    monkeypatch.setattr("delaywatch.client.get_params", lambda: custom)
    fake_api.client(timeout=2.0).assistant(QUESTION)
    assert fake_api.last.extensions["timeout"]["read"] == 42.0


def test_assistant_timeout_with_injected_http_client(fake_api: FakeAPI) -> None:
    """Client ``httpx`` fourni de l'extérieur : le délai propre à la requête s'applique, le
    délai du client ``httpx`` reste celui des autres requêtes."""
    with httpx.Client(
        base_url=BASE_URL, timeout=1.5, transport=httpx.MockTransport(fake_api)
    ) as http:
        client = DelayWatchClient(BASE_URL, FAKE_KEY, timeout=1.5, http_client=http)
        client.assistant(QUESTION)
        assert fake_api.last.extensions["timeout"]["read"] == answer_timeout()
        client.stats()
        assert fake_api.last.extensions["timeout"]["read"] == 1.5


@pytest.mark.parametrize("exc_type", [httpx.ReadTimeout, httpx.ConnectTimeout])
def test_assistant_timeout_message_uses_effective_timeout(
    exc_type: type[httpx.TimeoutException],
) -> None:
    api = FakeAPI(handler=raising(exc_type))
    with pytest.raises(APIError) as info:
        api.client(timeout=2.5).assistant(QUESTION)
    err = info.value
    assert err.status_code is None
    assert err.detail == (
        f"Délai dépassé ({answer_timeout():g} s) en attendant l'API {BASE_URL}."
    )
    assert "2.5 s" not in err.detail
    assert QUESTION not in err.detail and FAKE_KEY not in err.detail
    assert isinstance(err.__cause__, exc_type)


def test_request_timeout_override_and_default(fake_api: FakeAPI) -> None:
    """``_request(timeout=…)`` : délai de cette seule requête ; ``None`` → délai du client."""
    client = fake_api.client(timeout=3.0)
    client._request("GET", "/model-info", timeout=12.5)
    assert fake_api.last.extensions["timeout"]["read"] == 12.5
    client._request("GET", "/model-info", timeout=None)
    assert fake_api.last.extensions["timeout"]["read"] == 3.0


@pytest.mark.parametrize(
    ("status_code", "detail"),
    [
        (
            503,
            "Assistant procédures indisponible : index des procédures absent ou illisible "
            "(construire l'index : python -m delaywatch.rag.index).",
        ),
        (401, "Clé d'API manquante ou invalide (en-tête X-API-Key)."),
        (500, "Erreur interne du serveur."),
    ],
    ids=["503-sans-index", "401", "500"],
)
def test_assistant_error_status_raises_api_error(status_code: int, detail: str) -> None:
    api = FakeAPI(status_code, {"detail": detail})
    with pytest.raises(APIError) as info:
        api.client().assistant(QUESTION)
    assert (info.value.status_code, info.value.detail) == (status_code, detail)
    assert str(info.value) == f"Erreur {status_code} : {detail}"
    assert FAKE_KEY not in str(info.value)


def test_assistant_422_is_readable() -> None:
    errors = [
        {
            "type": "string_too_short",
            "loc": ["body", "question"],
            "msg": "String should have at least 3 characters",
            "input": "ab",
        }
    ]
    api = FakeAPI(422, {"detail": errors})
    with pytest.raises(APIError) as info:
        api.client().assistant("ab")
    assert info.value.status_code == 422
    assert info.value.detail == "question : String should have at least 3 characters"


def test_assistant_429_exposes_retry_after() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429, json={"detail": "Trop de requêtes."}, headers={"Retry-After": "12"}
        )

    with pytest.raises(APIError) as info:
        DelayWatchClient(BASE_URL, FAKE_KEY, transport=httpx.MockTransport(handler)).assistant(
            QUESTION
        )
    assert (info.value.status_code, info.value.retry_after) == (429, 12.0)


def test_assistant_unreachable_api() -> None:
    api = FakeAPI(handler=raising(httpx.ConnectError))
    with pytest.raises(APIError) as info:
        api.client().assistant(QUESTION)
    assert info.value.status_code is None
    assert "injoignable" in info.value.detail
    assert QUESTION not in info.value.detail


# Starlette signale qu'un délai est sans effet avec son TestClient (pas de réseau) : seul
# compte ici que l'argument soit accepté.
@pytest.mark.filterwarnings("ignore:You should not use the 'timeout' argument with the TestClient")
def test_integration_request_timeout_accepted_by_test_client(
    app_client: DelayWatchClient,
) -> None:
    """Le ``TestClient`` de FastAPI (client fourni de l'extérieur) accepte le délai propre à
    une requête : même chemin que ``assistant()``, sur une route existante."""
    body = app_client._request("GET", "/model-info", timeout=answer_timeout())
    assert body["version"]
