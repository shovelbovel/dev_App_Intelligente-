"""Tests de la commande ``delaywatch-predict`` (``delaywatch/cli.py``).

Les appels passent par l'API réelle en mémoire (``api_client`` : ``TestClient`` avec de petits
modèles synthétiques) via un :class:`DelayWatchClient` injecté, ou par un
``httpx.MockTransport`` : aucun accès réseau.
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from typing import Any, get_args

import httpx
import pytest
from fastapi.testclient import TestClient

from delaywatch import __version__, cli, console
from delaywatch.api.schemas import (
    PREDICT_EXAMPLE,
    CustomerSegment,
    Market,
    PaymentType,
    PredictRequest,
    PredictResponse,
    ShippingMode,
)
from delaywatch.client import API_KEY_HEADER, DelayWatchClient
from delaywatch.config import get_params
from delaywatch.labels import LEAK_WARNING_FALLBACK
from tests.conftest import TEST_API_KEY

SHIPPING_DATE = "2018-01-16T09:00:00"

#: Réponse factice complète de ``POST /v1/predict`` (tests sans API réelle).
FAKE_RESPONSE: dict[str, Any] = {
    "prediction_id": "0b6f2c1e-1d2a-4c1b-9a51-2f7d3c9e8a10",
    "variant": "A",
    "late_probability": 0.632,
    "alert": True,
    "threshold": 0.45,
    "estimated_delay_days": 1.35,
    "priority_score": 102.37,
    "top_factors": [
        {"feature": "shipping_mode", "value": "Second Class", "contribution": 0.412},
        {"feature": "order_total", "value": 161.97, "contribution": -0.05},
    ],
    "known_features": ["shipping_mode", "market"],
    "model_version": "test-1",
    "computed_at": "2026-12-21T10:00:00+00:00",
    "computation_ms": 12.3,
    "warning": None,
}


def order_flags(**changes: Any) -> list[str]:
    """Options de la ligne de commande décrivant ``PREDICT_EXAMPLE`` (modifiée)."""
    order = {**PREDICT_EXAMPLE, **changes}
    argv: list[str] = []
    for field, value in order.items():
        if value is not None:
            argv += ["--" + field.replace("_", "-"), str(value)]
    return argv


def write_json(path: Path, data: Any, encoding: str = "utf-8") -> Path:
    path.write_text(json.dumps(data, ensure_ascii=False), encoding=encoding)
    return path


@pytest.fixture()
def dw_client(api_client: TestClient) -> DelayWatchClient:
    """Client DelayWatch lié à l'API en mémoire (clé valide)."""
    return DelayWatchClient("http://testserver", TEST_API_KEY, http_client=api_client)


@pytest.fixture()
def recorded() -> list[httpx.Request]:
    return []


@pytest.fixture()
def mock_client(recorded: list[httpx.Request]) -> DelayWatchClient:
    """Client sur ``MockTransport`` : enregistre les requêtes, répond ``FAKE_RESPONSE``."""

    def handler(request: httpx.Request) -> httpx.Response:
        recorded.append(request)
        return httpx.Response(200, json=FAKE_RESPONSE)

    return DelayWatchClient(
        "http://api.test", "cle-factice", transport=httpx.MockTransport(handler)
    )


# ---------------------------------------------------------------------------
# Sortie texte et JSON (API réelle en mémoire)
# ---------------------------------------------------------------------------


def test_text_output_variant_a(dw_client: DelayWatchClient, capsys: pytest.CaptureFixture) -> None:
    assert cli.main(order_flags(), client=dw_client) == cli.EXIT_OK
    captured = capsys.readouterr()
    out = captured.out
    assert "erreur" not in captured.err
    assert "CMD-2018-0042" in out
    assert "Variante" in out and "A (validation de la commande)" in out
    assert "Risque de retard" in out and "%" in out and "seuil" in out
    assert "ALERTE" in out or "pas d'alerte" in out
    for label in ("Retard estimé", "Score de priorité", "Principaux facteurs",
                  "Version du modèle", "Calculée le", "Durée du calcul", " ms"):
        assert label in out
    assert "AVERTISSEMENT" not in out
    assert TEST_API_KEY not in out


def test_text_output_variant_b_shows_warning(
    dw_client: DelayWatchClient, capsys: pytest.CaptureFixture
) -> None:
    assert cli.main(order_flags(shipping_date=SHIPPING_DATE), client=dw_client) == 0
    out = capsys.readouterr().out
    assert "B (expédition)" in out
    reference = dw_client.predict({**PREDICT_EXAMPLE, "shipping_date": SHIPPING_DATE})
    assert reference["warning"], "la variante B doit porter l'avertissement de fuite"
    assert "AVERTISSEMENT (variante B)" in out
    assert reference["warning"] in out


def test_text_output_accents_and_factors(
    mock_client: DelayWatchClient, capsys: pytest.CaptureFixture
) -> None:
    assert cli.main(order_flags(), client=mock_client) == 0
    out = capsys.readouterr().out
    assert "é" in out and "Retard estimé" in out and "Score de priorité" in out
    assert "63,2 %" in out and "45,0 %" in out and "ALERTE" in out
    assert "1,35 jour(s)" in out and "102,37" in out
    # Libellés français partagés (delaywatch.labels), nom technique entre crochets.
    assert "1. Mode d'expédition [shipping_mode] = Second Class (contribution : +0,412)" in out
    assert "2. Montant total de la commande [order_total] = 161,97 (contribution : -0,050)" in out
    assert "21/12/2026 10:00:00 UTC" in out and "12,3 ms" in out
    assert "test-1" in out and FAKE_RESPONSE["prediction_id"] in out
    assert "cle-factice" not in out


def test_json_output_matches_api(
    dw_client: DelayWatchClient, capsys: pytest.CaptureFixture
) -> None:
    assert cli.main([*order_flags(), "--format", "json"], client=dw_client) == 0
    out = capsys.readouterr().out
    body = json.loads(out)
    assert set(body) == set(PredictResponse.model_fields)
    PredictResponse.model_validate(body)
    reference = dw_client.predict(dict(PREDICT_EXAMPLE))
    for key in ("variant", "late_probability", "alert", "threshold", "estimated_delay_days",
                "priority_score", "top_factors", "known_features", "model_version", "warning"):
        assert body[key] == reference[key], key
    stored = dw_client.prediction(body["prediction_id"])
    assert stored["late_probability"] == body["late_probability"]
    assert stored["order_ref"] == PREDICT_EXAMPLE["order_ref"]


def test_json_output_keeps_accents(
    mock_client: DelayWatchClient, capsys: pytest.CaptureFixture
) -> None:
    accented = {**FAKE_RESPONSE, "variant": "B", "warning": "Scores surestimés (fuite)."}
    client = DelayWatchClient(
        "http://api.test",
        "cle-factice",
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=accented)),
    )
    assert cli.main([*order_flags(), "--format", "json"], client=client) == 0
    out = capsys.readouterr().out
    assert "surestimés" in out  # ensure_ascii=False : pas de séquence \u00e9
    assert json.loads(out) == accented


# ---------------------------------------------------------------------------
# Fichier JSON et options
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig"])
def test_json_file_input(
    dw_client: DelayWatchClient, capsys: pytest.CaptureFixture, tmp_path: Path, encoding: str
) -> None:
    order = {**PREDICT_EXAMPLE, "order_country": "Perú", "order_ref": "CMD-fichier-é"}
    path = write_json(tmp_path / "commande.json", order, encoding=encoding)
    assert cli.main(["--json", str(path), "--format", "json"], client=dw_client) == 0
    body = json.loads(capsys.readouterr().out)
    stored = dw_client.prediction(body["prediction_id"])
    assert stored["input"]["order_country"] == "Perú"
    assert stored["order_ref"] == "CMD-fichier-é"


def test_flags_override_file(
    dw_client: DelayWatchClient, capsys: pytest.CaptureFixture, tmp_path: Path
) -> None:
    path = write_json(tmp_path / "commande.json", PREDICT_EXAMPLE)
    argv = ["--json", str(path), "--shipping-mode", "First Class", "--order-ref", "CMD-FLAG",
            "--quantity-total", "7", "--format", "json"]
    assert cli.main(argv, client=dw_client) == 0
    body = json.loads(capsys.readouterr().out)
    stored = dw_client.prediction(body["prediction_id"])
    assert stored["input"]["shipping_mode"] == "First Class"
    assert stored["input"]["quantity_total"] == 7
    assert stored["order_ref"] == "CMD-FLAG"
    assert stored["input"]["market"] == PREDICT_EXAMPLE["market"]  # valeur du fichier gardée


def test_merged_dict_sent_as_is(
    mock_client: DelayWatchClient, recorded: list[httpx.Request], tmp_path: Path
) -> None:
    path = write_json(tmp_path / "commande.json", {**PREDICT_EXAMPLE, "sales": 200.5})
    assert cli.main(["--json", str(path), "--n-items", "4"], client=mock_client) == 0
    assert len(recorded) == 1
    request = recorded[0]
    assert request.method == "POST" and request.url.path.endswith("/predict")
    sent = json.loads(request.content)
    assert sent == {**PREDICT_EXAMPLE, "sales": 200.5, "n_items": 4}
    assert set(sent) <= set(PredictRequest.model_fields)


# ---------------------------------------------------------------------------
# Entrées invalides : code 2, message en français, aucun appel à l'API
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("{pas du json", "JSON invalide"),
        ("[1, 2, 3]", "doit contenir un objet"),
        ('{"sales": NaN}', "NaN non autorisée"),
        ("", "JSON invalide"),
    ],
)
def test_invalid_json_file_exit_2(
    mock_client: DelayWatchClient,
    recorded: list[httpx.Request],
    capsys: pytest.CaptureFixture,
    tmp_path: Path,
    content: str,
    expected: str,
) -> None:
    path = tmp_path / "commande.json"
    path.write_text(content, encoding="utf-8")
    assert cli.main(["--json", str(path)], client=mock_client) == cli.EXIT_INVALID_INPUT
    err = capsys.readouterr().err
    assert expected in err
    assert "Traceback" not in err
    assert recorded == []


def test_missing_or_non_utf8_json_file_exit_2(
    mock_client: DelayWatchClient, capsys: pytest.CaptureFixture, tmp_path: Path
) -> None:
    assert cli.main(["--json", str(tmp_path / "absent.json")], client=mock_client) == 2
    assert "fichier JSON introuvable" in capsys.readouterr().err
    latin1 = tmp_path / "latin1.json"
    latin1.write_bytes('{"order_country": "Perú"}'.encode("latin-1"))
    assert cli.main(["--json", str(latin1)], client=mock_client) == 2
    assert "n'est pas encodé en UTF-8" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({"quantity_total": -3}, ["quantity_total : doit être strictement supérieur à 0"]),
        ({"market": "Mars"}, ["market : valeur « Mars » inconnue", "Pacific Asia"]),
        ({"order_date": "pas une date"}, ["order_date : date invalide", "ISO 8601"]),
        ({"late_delivery_risk": 1}, ["late_delivery_risk : champ non autorisé"]),
        ({"shipping_date": "2018-01-10T00:00:00"}, ["postérieure ou égale"]),
        ({"scheduled_days": 2.5}, ["scheduled_days : nombre entier attendu"]),
        ({"order_region": ""}, ["order_region : doit contenir au moins 1 caractère"]),
    ],
)
def test_local_validation_error_from_file_exit_2(
    mock_client: DelayWatchClient,
    recorded: list[httpx.Request],
    capsys: pytest.CaptureFixture,
    tmp_path: Path,
    changes: dict[str, Any],
    expected: list[str],
) -> None:
    path = write_json(tmp_path / "commande.json", {**PREDICT_EXAMPLE, **changes})
    assert cli.main(["--json", str(path)], client=mock_client) == 2
    err = capsys.readouterr().err
    assert "commande invalide" in err
    for text in expected:
        assert text in err
    assert "Traceback" not in err
    assert recorded == []


@pytest.mark.parametrize("raw_value", ["1e999", '"inf"'])
def test_non_finite_amount_in_file_exit_2(
    mock_client: DelayWatchClient,
    recorded: list[httpx.Request],
    capsys: pytest.CaptureFixture,
    tmp_path: Path,
    raw_value: str,
) -> None:
    body = json.dumps({**PREDICT_EXAMPLE, "sales": 0})
    path = tmp_path / "commande.json"
    path.write_text(body.replace('"sales": 0', f'"sales": {raw_value}'), encoding="utf-8")
    assert cli.main(["--json", str(path)], client=mock_client) == 2
    assert "sales : nombre fini attendu" in capsys.readouterr().err
    assert recorded == []


def test_invalid_api_url_exit_2(clean_env: Path, capsys: pytest.CaptureFixture) -> None:
    assert cli.main([*order_flags(), "--api-url", "http://[::1", "--api-key", "k"]) == 2
    err = capsys.readouterr().err
    assert "adresse de l'API invalide" in err and "Traceback" not in err


def test_local_validation_error_from_flags_exit_2(
    mock_client: DelayWatchClient, recorded: list[httpx.Request], capsys: pytest.CaptureFixture
) -> None:
    assert cli.main(order_flags(quantity_total=-3), client=mock_client) == 2
    err = capsys.readouterr().err
    assert "quantity_total : doit être strictement supérieur à 0" in err
    assert recorded == []


def test_missing_fields_listed(
    mock_client: DelayWatchClient, recorded: list[httpx.Request], capsys: pytest.CaptureFixture
) -> None:
    assert cli.main(["--order-ref", "CMD-1"], client=mock_client) == 2
    err = capsys.readouterr().err
    assert "market : champ obligatoire manquant" in err
    assert "order_date : champ obligatoire manquant" in err
    assert recorded == []


def test_no_order_given_exit_2(
    mock_client: DelayWatchClient, recorded: list[httpx.Request], capsys: pytest.CaptureFixture
) -> None:
    assert cli.main([], client=mock_client) == 2
    assert "aucune commande fournie" in capsys.readouterr().err
    assert recorded == []


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["--market", "Mars"], "option --market : valeur « Mars » inconnue"),
        (["--quantity-total", "abc"], "option --quantity-total : nombre entier attendu"),
        (["--sales", "beaucoup"], "option --sales : nombre attendu"),
        (["--sales", "inf"], "nombre fini attendu"),
        (["--timeout", "0"], "nombre strictement positif attendu"),
        (["--format", "xml"], "option --format : valeur « xml » inconnue"),
        (["--market"], "option --market : une valeur est attendue"),
        (["--inconnue", "1"], "arguments non reconnus : --inconnue … (valeurs non affichées)"),
    ],
)
def test_invalid_arguments_exit_2_in_french(
    mock_client: DelayWatchClient,
    recorded: list[httpx.Request],
    capsys: pytest.CaptureFixture,
    argv: list[str],
    expected: str,
) -> None:
    assert cli.main(argv, client=mock_client) == 2
    err = capsys.readouterr().err
    assert "Utilisation : delaywatch-predict" in err
    assert "delaywatch-predict : erreur : " in err
    assert expected in err
    assert recorded == []


MISTYPED_SECRET = "S3CRET-cle-0123456789"


@pytest.mark.parametrize(
    "argv",
    [
        ["--api_key", MISTYPED_SECRET],  # option mal écrite : valeur non reconnue
        ["--apikey=" + MISTYPED_SECRET],
        ["--api=" + MISTYPED_SECRET],  # ambigu (--api-url / --api-key) si abréviations
        ["--key", "-" + MISTYPED_SECRET],  # valeur commençant par « - »
        ["--version=" + MISTYPED_SECRET],  # valeur donnée à une option sans valeur
    ],
)
def test_mistyped_key_option_never_echoed(
    mock_client: DelayWatchClient,
    recorded: list[httpx.Request],
    capsys: pytest.CaptureFixture,
    argv: list[str],
) -> None:
    assert cli.main([*order_flags(), *argv], client=mock_client) == cli.EXIT_INVALID_INPUT
    captured = capsys.readouterr()
    assert "delaywatch-predict : erreur : " in captured.err
    assert MISTYPED_SECRET not in captured.out + captured.err
    assert recorded == []


def test_decimal_comma_accepted(
    mock_client: DelayWatchClient, recorded: list[httpx.Request]
) -> None:
    assert cli.main(order_flags(sales="179,97"), client=mock_client) == 0
    assert json.loads(recorded[0].content)["sales"] == pytest.approx(179.97)


# ---------------------------------------------------------------------------
# Erreurs de l'API : code 1, message en français, sans trace ni clé
# ---------------------------------------------------------------------------


def test_wrong_api_key_exit_1(api_client: TestClient, capsys: pytest.CaptureFixture) -> None:
    wrong_key = "mauvaise-cle-0000000000"
    client = DelayWatchClient("http://testserver", wrong_key, http_client=api_client)
    assert cli.main(order_flags(), client=client) == cli.EXIT_API_ERROR
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "échec de l'appel à l'API" in captured.err
    assert "401" in captured.err and "Clé d'API" in captured.err
    assert "Traceback" not in captured.err
    assert wrong_key not in captured.err


def test_unreachable_api_exit_1(capsys: pytest.CaptureFixture) -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connexion refusée", request=request)

    client = DelayWatchClient("http://api.test", "k", transport=httpx.MockTransport(refuse))
    assert cli.main(order_flags(), client=client) == 1
    err = capsys.readouterr().err
    assert "API injoignable" in err and "Traceback" not in err


@pytest.mark.parametrize("output_format", ["text", "json"])
@pytest.mark.parametrize("payload", [["inattendu"], "texte"])
def test_unexpected_api_payload_exit_1(
    capsys: pytest.CaptureFixture, payload: Any, output_format: str
) -> None:
    """Réponse 200 qui n'est pas un objet (autre service à cette adresse) : code 1."""
    client = DelayWatchClient(
        "http://api.test",
        "k",
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=payload)),
    )
    argv = [*order_flags(), "--format", output_format]
    assert cli.main(argv, client=client) == cli.EXIT_API_ERROR
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "échec de l'appel à l'API : réponse inattendue de l'API" in captured.err


# ---------------------------------------------------------------------------
# Configuration du client : options, variables d'environnement, fichier .env
# ---------------------------------------------------------------------------


@pytest.fixture()
def spy_client(
    monkeypatch: pytest.MonkeyPatch,
) -> list[dict[str, Any]]:
    """Remplace ``DelayWatchClient`` dans la CLI : transport factice, appels enregistrés."""
    calls: list[dict[str, Any]] = []

    class SpyClient(DelayWatchClient):
        def __init__(
            self, base_url: str, api_key: str | None, timeout: float, **kw: Any
        ) -> None:
            record: dict[str, Any] = {"timeout": timeout, "closed": False}
            calls.append(record)
            self.record = record

            def handler(request: httpx.Request) -> httpx.Response:
                record["url"] = str(request.url)
                record["key"] = request.headers.get(API_KEY_HEADER)
                return httpx.Response(200, json=FAKE_RESPONSE)

            super().__init__(base_url, api_key, timeout, transport=httpx.MockTransport(handler))

        def close(self) -> None:
            self.record["closed"] = True
            super().close()

    monkeypatch.setattr(cli, "DelayWatchClient", SpyClient)
    return calls


@pytest.fixture()
def clean_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Répertoire courant vide (pas de ``.env``) et variables ``DELAYWATCH_*`` retirées."""
    for name in ("DELAYWATCH_API_URL", "DELAYWATCH_API_KEY", "DELAYWATCH_ENV"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_client_from_environment_and_closed(
    spy_client: list[dict[str, Any]],
    clean_env: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
) -> None:
    monkeypatch.setenv("DELAYWATCH_API_URL", "http://env-api:8000")
    monkeypatch.setenv("DELAYWATCH_API_KEY", "cle-env-secrete")
    assert cli.main([*order_flags(), "--timeout", "3"]) == 0
    (call,) = spy_client
    assert call["url"].startswith("http://env-api:8000/") and call["url"].endswith("/predict")
    assert call["key"] == "cle-env-secrete"
    assert call["timeout"] == 3.0
    assert call["closed"] is True
    captured = capsys.readouterr()
    assert "cle-env-secrete" not in captured.out + captured.err


def test_client_from_dotenv_file(
    spy_client: list[dict[str, Any]], clean_env: Path, capsys: pytest.CaptureFixture
) -> None:
    (clean_env / ".env").write_text(
        "DELAYWATCH_API_URL=http://dotenv-api:8000\nDELAYWATCH_API_KEY=cle-dotenv-secrete\n",
        encoding="utf-8",
    )
    assert cli.main(order_flags()) == 0
    (call,) = spy_client
    assert call["url"].startswith("http://dotenv-api:8000/")
    assert call["key"] == "cle-dotenv-secrete"
    assert "cle-dotenv-secrete" not in capsys.readouterr().out


def test_flags_override_environment(
    spy_client: list[dict[str, Any]], clean_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DELAYWATCH_API_URL", "http://env-api:8000")
    monkeypatch.setenv("DELAYWATCH_API_KEY", "cle-env")
    argv = [*order_flags(), "--api-url", "http://flag-api:9000", "--api-key", "cle-option"]
    assert cli.main(argv) == 0
    (call,) = spy_client
    assert call["url"].startswith("http://flag-api:9000/")
    assert call["key"] == "cle-option"
    assert call["timeout"] == cli.DEFAULT_TIMEOUT


def test_invalid_configuration_exit_2_without_values(
    clean_env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.setenv("DELAYWATCH_ENV", "production-inconnue")
    assert cli.main([*order_flags(), "--api-key", "cle-option-secrete"]) == 2
    err = capsys.readouterr().err
    assert "configuration invalide" in err and "réglage(s) : env" in err
    assert "production-inconnue" not in err and "cle-option-secrete" not in err


@pytest.mark.parametrize(
    "content",
    [
        # PowerShell 5.1 : « "…" > .env » écrit en UTF-16 (avec BOM).
        "DELAYWATCH_API_URL=http://dotenv-api:8000\n".encode("utf-16"),
        # Éditeur ANSI ou « Set-Content » sans -Encoding : cp1252.
        "# Base de données\nDELAYWATCH_API_URL=http://dotenv-api:8000\n".encode("cp1252"),
    ],
    ids=["utf-16", "cp1252"],
)
def test_dotenv_not_utf8_exit_2(
    spy_client: list[dict[str, Any]],
    clean_env: Path,
    capsys: pytest.CaptureFixture,
    content: bytes,
) -> None:
    (clean_env / ".env").write_bytes(content)
    assert cli.main(order_flags()) == cli.EXIT_INVALID_INPUT
    err = capsys.readouterr().err
    assert "fichier .env ou params.yaml illisible : encodage UTF-8 attendu" in err
    assert "dotenv-api" not in err and "Traceback" not in err
    assert spy_client == []  # aucun client créé, aucune requête


def test_malformed_params_yaml_exit_2(
    spy_client: list[dict[str, Any]],
    clean_env: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
) -> None:
    broken = clean_env / "params-casse.yaml"
    broken.write_text("api: [\n", encoding="utf-8")
    monkeypatch.setenv("DELAYWATCH_PARAMS", str(broken))
    get_params.cache_clear()  # relu au prochain appel (aucun cache si la lecture échoue)
    try:
        code = cli.main([*order_flags(), "--api-key", "k"])
    finally:
        get_params.cache_clear()
    assert code == cli.EXIT_INVALID_INPUT
    err = capsys.readouterr().err
    assert "params.yaml illisible : YAML invalide" in err
    assert "params-casse" not in err  # ni chemin ni extrait du fichier
    assert all("url" not in call for call in spy_client)  # aucune requête envoyée


def test_unexpected_configuration_error_exit_2_without_details(
    clean_env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    class BrokenClient:
        @classmethod
        def from_settings(cls, **overrides: Any) -> DelayWatchClient:
            raise RuntimeError("valeur-de-reglage-secrete")

    monkeypatch.setattr(cli, "DelayWatchClient", BrokenClient)
    assert cli.main(order_flags()) == cli.EXIT_INVALID_INPUT
    err = capsys.readouterr().err
    assert "configuration illisible (RuntimeError)" in err
    assert "valeur-de-reglage-secrete" not in err


ACCENTED_KEY = "clé-secrète-1234"


@pytest.mark.parametrize("source", ["option", "variable", "fichier .env"])
def test_non_ascii_api_key_exit_2_without_echo(
    spy_client: list[dict[str, Any]],
    clean_env: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
    source: str,
) -> None:
    argv = order_flags()
    if source == "option":
        argv += ["--api-key", ACCENTED_KEY]
    elif source == "variable":
        monkeypatch.setenv("DELAYWATCH_API_KEY", ACCENTED_KEY)
    else:
        (clean_env / ".env").write_text(f"DELAYWATCH_API_KEY={ACCENTED_KEY}\n", encoding="utf-8")
    assert cli.main(argv) == cli.EXIT_INVALID_INPUT
    captured = capsys.readouterr()
    assert "clé d'API invalide : caractères ASCII uniquement" in captured.err
    assert "secrète" not in captured.out + captured.err
    (call,) = spy_client
    assert "url" not in call  # aucune requête envoyée
    assert call["closed"] is True


def test_injected_client_not_closed(
    mock_client: DelayWatchClient, recorded: list[httpx.Request]
) -> None:
    assert cli.main(order_flags(), client=mock_client) == 0
    assert cli.main(order_flags(), client=mock_client) == 0  # toujours utilisable
    assert len(recorded) == 2


# ---------------------------------------------------------------------------
# Analyseur, aide, version, UTF-8
# ---------------------------------------------------------------------------


def _actions_by_dest() -> dict[str, Any]:
    return {action.dest: action for action in cli.build_parser()._actions}


def test_order_options_cover_request_schema() -> None:
    fields = {option.field for option in cli.ORDER_OPTIONS}
    assert fields == set(PredictRequest.model_fields)
    actions = _actions_by_dest()
    for option in cli.ORDER_OPTIONS:
        assert option.flag in actions[option.field].option_strings


@pytest.mark.parametrize(
    ("field", "literal"),
    [
        ("shipping_mode", ShippingMode),
        ("market", Market),
        ("payment_type", PaymentType),
        ("customer_segment", CustomerSegment),
    ],
)
def test_enumerated_choices_come_from_schema(field: str, literal: Any) -> None:
    assert tuple(_actions_by_dest()[field].choices) == get_args(literal)


def test_existing_flags_kept() -> None:
    actions = _actions_by_dest()
    assert actions["json_file"].option_strings == ["--json"]
    assert actions["api_url"].default is None and actions["api_key"].default is None
    assert actions["format"].default == "text"
    assert tuple(actions["format"].choices) == cli.OUTPUT_FORMATS
    assert actions["timeout"].default == cli.DEFAULT_TIMEOUT
    assert "--version" in actions["version"].option_strings


def test_help_in_french(capsys: pytest.CaptureFixture) -> None:
    assert cli.main(["--help"]) == 0
    out = capsys.readouterr().out
    assert "Utilisation : delaywatch-predict" in out
    assert "Prédit le risque de retard" in out
    assert "Affiche cette aide et quitte." in out
    assert "usage:" not in out and "show this help" not in out


def test_version_flag(capsys: pytest.CaptureFixture) -> None:
    assert cli.main(["--version"]) == 0
    assert capsys.readouterr().out.strip() == f"delaywatch-predict {__version__}"


def _ascii_stream() -> tuple[io.BytesIO, io.TextIOWrapper]:
    raw = io.BytesIO()
    return raw, io.TextIOWrapper(raw, encoding="ascii", errors="strict")


@pytest.mark.parametrize(
    ("argv", "stream_name", "expected"),
    [
        (["--help"], "stdout", "Prédit le risque de retard"),
        (["--quantity-total", "abc"], "stderr", "nombre entier attendu, reçu « abc »"),
    ],
)
def test_utf8_forced_on_ascii_streams(
    monkeypatch: pytest.MonkeyPatch, argv: list[str], stream_name: str, expected: str
) -> None:
    raw, stream = _ascii_stream()
    _, other = _ascii_stream()
    monkeypatch.setattr(sys, stream_name, stream)
    monkeypatch.setattr(sys, "stderr" if stream_name == "stdout" else "stdout", other)
    assert cli.main(argv) == (0 if argv == ["--help"] else 2)
    stream.flush()
    assert expected in raw.getvalue().decode("utf-8")


def test_translate_argparse_message_fallback() -> None:
    assert console.translate_argparse_message("message inconnu") == "message inconnu"
    assert console.translate_argparse_message(
        "argument --market: invalid choice: 'Mars' (choose from 'Africa', 'USCA')"
    ) == "option --market : valeur 'Mars' inconnue ; valeurs possibles : 'Africa', 'USCA'"


def test_format_result_variant_b_without_api_warning() -> None:
    text = cli.format_result({**FAKE_RESPONSE, "variant": "B", "warning": None})
    assert f"AVERTISSEMENT : {LEAK_WARNING_FALLBACK}" in text  # texte partagé avec l'interface
    assert "surestimés" in text


def test_format_result_tolerates_incomplete_payload() -> None:
    factors = [
        None,
        "illisible",
        {"feature": "prep_days", "value": 2.0, "contribution": 0.1},
        {"feature": "nouvelle_variable", "value": "x", "contribution": -0.2},
    ]
    text = cli.format_result({"variant": "A", "top_factors": factors})
    assert "  1. Délai de préparation (jours) [prep_days] = 2 (contribution : +0,100)" in text
    assert "  2. nouvelle_variable = x (contribution : -0,200)" in text  # sans libellé : brut
    assert "  3. " not in text
    assert "alerte inconnue" in text and "pas d'alerte" not in text
    assert "non disponible jour(s)" not in text and "non disponible ms" not in text
    lines = {line.split(" : ")[0].strip(): line for line in text.splitlines() if " : " in line}
    for label in ("Retard estimé", "Durée du calcul", "Version du modèle", "Calculée le"):
        assert lines[label].endswith(" : non disponible"), lines[label]
    assert "None" not in text
    assert cli.format_result({"top_factors": "pas une liste"}).count("aucun facteur") == 1


def test_format_result_negative_delay_and_no_alert() -> None:
    result = {**FAKE_RESPONSE, "alert": False, "estimated_delay_days": -0.5, "top_factors": []}
    text = cli.format_result(result, order_ref=None)
    assert "pas d'alerte" in text and "ALERTE" not in text
    assert "-0,50 jour(s) (livraison en avance" in text
    assert "(aucun facteur disponible)" in text
    assert "Commande " not in text


def test_parser_refuses_abbreviated_options() -> None:
    """Pas d'abréviation d'option (``--api=…`` ambigu entre l'adresse et la clé)."""
    assert cli.build_parser().allow_abbrev is False


@pytest.mark.parametrize("payload", [["x"], "texte", None])
def test_format_result_non_mapping_payload(payload: Any) -> None:
    """Appel direct (hors ``main``) avec une réponse qui n'est pas un objet : pas de trace."""
    assert "Réponse inattendue" in cli.format_result(payload)  # type: ignore[arg-type]
