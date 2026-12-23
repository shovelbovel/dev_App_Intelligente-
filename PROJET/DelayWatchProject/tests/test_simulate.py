"""Tests de la simulation de trafic (``delaywatch/simulate.py``, phase 5).

Aucun accès réseau : ``httpx.MockTransport`` ou l'API réelle en mémoire (``api_client``).
Données synthétiques seulement (``orders_df``, ``prepared_project``) ; aucune vraie attente
sur HTTP 429 (fonction ``sleep`` injectée) ; le fichier ``.env`` du développeur n'est jamais
lu (client injecté, ou répertoire courant temporaire et variables retirées).
"""

from __future__ import annotations

import io
import json
import sys
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from delaywatch import cli, drift, simulate
from delaywatch.api.schemas import PredictRequest
from delaywatch.client import API_KEY_HEADER, DelayWatchClient
from delaywatch.config import FORBIDDEN_INPUT_COLUMNS, Settings, get_params
from delaywatch.labels import field_label
from tests.conftest import TEST_API_KEY, TmpProject

SYNTHETIC = ["--source", "synthetic"]
#: Champs modifiés par le décalage ; tous les autres doivent rester identiques.
SHIFTED_FIELDS = {"order_total", "sales", "shipping_mode", "scheduled_days"}


def no_sleep(seconds: float) -> None:
    """Fonction d'attente des tests où aucune limite de débit ne doit être atteinte."""
    raise AssertionError(f"attente inattendue de {seconds} s")


def fake_client(
    statuses: list[int] | None = None, retry_after: str | None = None
) -> tuple[DelayWatchClient, list[dict[str, Any]]]:
    """Client sur ``MockTransport`` : enregistre les corps reçus et répond avec les codes de
    ``statuses`` dans l'ordre, puis 200 (variante déduite de ``shipping_date``, alerte sur
    les réponses de rang pair). Les réponses 429 portent l'en-tête ``Retry-After`` si
    ``retry_after`` est donné."""
    pending = list(statuses or [])
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        status = pending.pop(0) if pending else 200
        if status != 200:
            headers = {"Retry-After": retry_after} if status == 429 and retry_after else {}
            detail = {"detail": f"erreur simulée {status}"}
            return httpx.Response(status, json=detail, headers=headers)
        variant = "B" if "shipping_date" in bodies[-1] else "A"
        return httpx.Response(200, json={"variant": variant, "alert": len(bodies) % 2 == 0})

    client = DelayWatchClient(
        "http://api.test", "cle-factice", version_prefix="/v1",
        transport=httpx.MockTransport(handler),
    )
    return client, bodies


def same_day_share(payloads: list[dict[str, Any]]) -> float:
    return sum(p["shipping_mode"] == simulate.SAME_DAY for p in payloads) / len(payloads)


# ---------------------------------------------------------------------------
# Corps des requêtes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("shift", [False, True])
def test_payloads_valid_and_without_forbidden_fields(orders_df: pd.DataFrame, shift: bool) -> None:
    # La source contient des cibles et des fuites : aucune ne doit partir vers l'API.
    assert {"late", "delay_days", "days_real", "delivery_status"} <= set(orders_df.columns)
    payloads = simulate.build_payloads(orders_df, 60, seed=1, b_share=0.5, shift=shift)
    assert len(payloads) == 60
    assert len({p["order_ref"] for p in payloads}) == 60
    for payload in payloads:
        PredictRequest.model_validate(payload)
        assert set(payload) <= set(PredictRequest.model_fields)
        assert not set(payload) & FORBIDDEN_INPUT_COLUMNS
        assert payload["order_ref"].startswith("SIM-")
        assert json.loads(json.dumps(payload)) == payload  # types Python natifs
        datetime.fromisoformat(payload["order_date"])
        assert type(payload["scheduled_days"]) is int and type(payload["sales"]) is float


def test_seeded_reproducibility(orders_df: pd.DataFrame) -> None:
    first = simulate.build_payloads(orders_df, 30, seed=7, b_share=0.3, shift=True)
    assert simulate.build_payloads(orders_df, 30, seed=7, b_share=0.3, shift=True) == first
    assert simulate.build_payloads(orders_df, 30, seed=8, b_share=0.3, shift=True) != first


def test_seeded_run_sends_same_orders() -> None:
    runs = []
    for _ in range(2):
        client, bodies = fake_client()
        assert simulate.main(["--n", "5", "--seed", "11", *SYNTHETIC], client=client) == 0
        runs.append(bodies)
    assert runs[0] == runs[1]


def test_shift_moves_amounts_and_same_day_share(orders_df: pd.DataFrame) -> None:
    # Délai promis du mode Same Day porté à 1 jour (0 dans le générateur, comme la valeur de
    # repli) : le décalage doit reprendre la valeur observée dans les données.
    same_day_rows = orders_df["shipping_mode"].eq("Same Day")
    assert same_day_rows.any()
    orders = orders_df.assign(scheduled_days=orders_df["scheduled_days"].mask(same_day_rows, 1))
    normal = simulate.build_payloads(orders, 200, seed=3)
    shifted = simulate.build_payloads(orders, 200, seed=3, shift=True)
    # Mêmes commandes tirées : seuls les champs décalés changent.
    for before, after in zip(normal, shifted, strict=True):
        assert {k: v for k, v in before.items() if k not in SHIFTED_FIELDS} == {
            k: v for k, v in after.items() if k not in SHIFTED_FIELDS
        }
    for column in ("order_total", "sales"):
        ratio = sum(p[column] for p in shifted) / sum(p[column] for p in normal)
        assert ratio == pytest.approx(simulate.SHIFT_AMOUNT_FACTOR, rel=1e-3)
    assert same_day_share(shifted) >= simulate.SHIFT_SAME_DAY_SHARE
    assert same_day_share(shifted) - same_day_share(normal) > 0.3
    assert {p["scheduled_days"] for p in shifted if p["shipping_mode"] == "Same Day"} == {1}


def test_shift_options_override_constants(capsys: pytest.CaptureFixture) -> None:
    normal_client, normal = fake_client()
    shifted_client, shifted = fake_client()
    assert simulate.main(["--n", "20", *SYNTHETIC], client=normal_client) == 0
    argv = ["--n", "20", *SYNTHETIC, "--shift", "--shift-factor", "2", "--same-day-share", "1"]
    assert simulate.main(argv, client=shifted_client) == 0
    assert sum(p["order_total"] for p in shifted) / sum(p["order_total"] for p in normal) == (
        pytest.approx(2.0, rel=1e-3)
    )
    assert same_day_share(shifted) == 1.0
    out = capsys.readouterr().out
    assert "Décalage : non." in out
    # Libellés français des montants, jamais leurs noms techniques.
    amounts = f"« {field_label('order_total')} » et « {field_label('sales')} »"
    assert f"Décalage : oui ({amounts} multipliés par 2, 100,0 % des commandes" in out
    assert "order_total" not in out


def test_same_day_days_default_to_zero_when_absent(orders_df: pd.DataFrame) -> None:
    without_same_day = orders_df[orders_df["shipping_mode"] != "Same Day"]
    assert simulate.same_day_scheduled_days(without_same_day) == 0


@pytest.mark.parametrize(("b_share", "expected_b"), [(0.0, 0), (0.25, 10), (1.0, 40)])
def test_b_share(orders_df: pd.DataFrame, b_share: float, expected_b: int) -> None:
    payloads = simulate.build_payloads(orders_df, 40, seed=2, b_share=b_share)
    with_date = [p for p in payloads if "shipping_date" in p]
    assert len(with_date) == expected_b
    for payload in payloads:
        request = PredictRequest.model_validate(payload)
        assert request.variant == ("B" if "shipping_date" in payload else "A")
        if request.shipping_date is not None:
            assert request.shipping_date >= request.order_date


# ---------------------------------------------------------------------------
# Source des commandes
# ---------------------------------------------------------------------------


def test_default_source_is_test_split(
    prepared_project: TmpProject, capsys: pytest.CaptureFixture
) -> None:
    client, bodies = fake_client()
    assert simulate.main(["--n", "10"], client=client, sleep=no_sleep) == 0
    test_start = pd.Timestamp(get_params().split.test_start)
    assert len(bodies) == 10
    assert all(pd.Timestamp(body["order_date"]) >= test_start for body in bodies)
    assert "Source : partie « test » des données préparées" in capsys.readouterr().out


@pytest.mark.parametrize("problem", ["introuvable", "vide"])
def test_missing_or_empty_split_falls_back_to_synthetic(
    prepared_project: TmpProject, problem: str, capsys: pytest.CaptureFixture
) -> None:
    split_file = prepared_project.processed_dir / "test.parquet"
    if problem == "introuvable":
        split_file.unlink()
    else:
        pd.read_parquet(split_file).head(0).to_parquet(split_file, index=False)
    client, bodies = fake_client()
    assert simulate.main(["--n", "5", "--source", "test"], client=client, sleep=no_sleep) == 0
    out = capsys.readouterr().out
    assert f"partie « test » {problem}" in out and "générateur synthétique" in out
    assert len(bodies) == 5
    for body in bodies:
        PredictRequest.model_validate(body)


def test_unreadable_split_exit_2(
    prepared_project: TmpProject, capsys: pytest.CaptureFixture
) -> None:
    (prepared_project.processed_dir / "val.parquet").write_bytes(b"pas un fichier parquet")
    client, bodies = fake_client()
    assert simulate.main(["--n", "5", "--source", "val"], client=client) == 2
    captured = capsys.readouterr()
    assert "partie « val » illisible" in captured.err and "Traceback" not in captured.err
    assert bodies == []


# ---------------------------------------------------------------------------
# Envoi : limite de débit, erreurs, codes de sortie
# ---------------------------------------------------------------------------


def test_rate_limit_waits_then_succeeds(capsys: pytest.CaptureFixture) -> None:
    client, bodies = fake_client([429, 429])
    waits: list[float] = []
    assert simulate.main(["--n", "2", *SYNTHETIC], client=client, sleep=waits.append) == 0
    assert waits == [simulate.RATE_LIMIT_WAIT_SECONDS] * 2  # pas d'en-tête Retry-After
    assert len(bodies) == 4  # deux refus, puis deux commandes acceptées
    out = capsys.readouterr().out
    wait = f"{simulate.RATE_LIMIT_WAIT_SECONDS:g} s (1/{simulate.RATE_LIMIT_MAX_RETRIES})"
    assert f"Limite de débit de l'API atteinte (HTTP 429) : nouvel essai dans {wait}." in out
    assert "acceptées : 2" in out and "erreurs : 0" in out
    # Commandes acceptées aux réponses 3 et 4 : une alerte (réponse de rang pair).
    assert "alertes : 1 (50,0 % des commandes acceptées)" in out
    assert "attentes dues à la limite de débit : 2" in out


def test_rate_limit_waits_the_delay_asked_by_the_api() -> None:
    longest = simulate.RATE_LIMIT_MAX_WAIT_SECONDS  # attente la plus longue acceptée
    client, bodies = fake_client([429], retry_after=f"{longest:g}")
    waits: list[float] = []
    assert simulate.main(["--n", "1", *SYNTHETIC], client=client, sleep=waits.append) == 0
    assert waits == [longest] and len(bodies) == 2


def test_rate_limit_longer_than_allowed_stops_at_once(capsys: pytest.CaptureFixture) -> None:
    too_long = simulate.RATE_LIMIT_MAX_WAIT_SECONDS + 1
    client, bodies = fake_client([200, 429], retry_after=f"{too_long:g}")
    waits: list[float] = []
    assert simulate.main(["--n", "3", *SYNTHETIC], client=client, sleep=waits.append) == 0
    assert waits == [] and len(bodies) == 2  # aucune attente, troisième commande non envoyée
    out = capsys.readouterr().out
    assert "Commandes envoyées : 2 sur 3." in out
    assert (
        "Simulation arrêtée : limite de débit de l'API atteinte, nouvel essai possible dans "
        f"{too_long:g} s" in out
    )
    assert "acceptées : 1" in out and f"    - {simulate.RATE_LIMIT_ERROR} (1 fois)" in out


@pytest.mark.parametrize("accepted_before", [1, 0])
def test_persistent_rate_limit_stops_the_run(
    accepted_before: int, capsys: pytest.CaptureFixture
) -> None:
    retries = simulate.RATE_LIMIT_MAX_RETRIES
    statuses = [200] * accepted_before + [429] * (retries + 1)
    client, bodies = fake_client(statuses)
    waits: list[float] = []
    code = simulate.main(["--n", "3", *SYNTHETIC], client=client, sleep=waits.append)
    assert code == (0 if accepted_before else 1)
    assert len(waits) == retries
    assert len(bodies) == len(statuses)  # arrêt : la commande suivante n'est pas envoyée
    out = capsys.readouterr().out
    assert f"Commandes envoyées : {accepted_before + 1} sur 3." in out
    assert (
        f"Simulation arrêtée : limite de débit de l'API toujours atteinte après {retries} "
        "nouveaux essais." in out
    )
    assert "erreurs : 1" in out and f"    - {simulate.RATE_LIMIT_ERROR} (1 fois)" in out
    assert "erreur simulée 429" not in out  # message de la simulation, pas celui de l'API


@pytest.mark.parametrize(
    ("rate_limit", "expected_waits"),
    [
        # Retry-After de l'API = durée de la fenêtre : 60 s sont attendues, 3600 s arrêtent
        # la simulation aussitôt.
        ("2/minute", [60.0] * simulate.RATE_LIMIT_MAX_RETRIES),
        ("2/hour", []),
    ],
)
def test_rate_limit_of_real_api(
    make_client: Callable[..., TestClient],
    tmp_path: Path,
    capsys: pytest.CaptureFixture,
    rate_limit: str,
    expected_waits: list[float],
) -> None:
    api = make_client(rate_limit=rate_limit)
    client = DelayWatchClient("http://testserver", TEST_API_KEY, http_client=api)
    waits: list[float] = []
    assert simulate.main(["--n", "4", *SYNTHETIC], client=client, sleep=waits.append) == 0
    assert waits == expected_waits
    log = tmp_path / "logs" / "predictions.jsonl"
    assert len(log.read_text(encoding="utf-8").splitlines()) == 2
    out = capsys.readouterr().out
    assert "Commandes envoyées : 3 sur 4." in out and "Simulation arrêtée : limite" in out
    assert "per 1" not in out  # détail de l'API (« limite 2 per 1 hour ») non repris


def test_other_api_errors_counted_and_run_continues(capsys: pytest.CaptureFixture) -> None:
    client, bodies = fake_client([422, 200, 500, 401])
    assert simulate.main(["--n", "6", *SYNTHETIC], client=client, sleep=no_sleep) == 0
    assert len(bodies) == 6
    out = capsys.readouterr().out
    assert "acceptées : 3" in out and "erreurs : 3" in out
    for status in (422, 500, 401):
        assert f"Erreur {status} : erreur simulée {status} (1 fois)" in out
    assert simulate.drift_commands() in out


def test_all_orders_refused_exit_1(capsys: pytest.CaptureFixture) -> None:
    client, _ = fake_client([503] * 4)
    assert simulate.main(["--n", "4", *SYNTHETIC], client=client, sleep=no_sleep) == 1
    captured = capsys.readouterr()
    assert "acceptées : 0" in captured.out and "erreurs : 4" in captured.out
    assert "aucune commande acceptée" in captured.err and "Traceback" not in captured.err
    assert "Calcul de la dérive" not in captured.out


def test_unreachable_api_stops_and_exit_1(capsys: pytest.CaptureFixture) -> None:
    calls: list[httpx.Request] = []

    def refuse(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        raise httpx.ConnectError("connexion refusée", request=request)

    client = DelayWatchClient(
        "http://api.test", "k", version_prefix="/v1", transport=httpx.MockTransport(refuse)
    )
    assert simulate.main(["--n", "5", *SYNTHETIC], client=client, sleep=no_sleep) == 1
    assert len(calls) == 1
    captured = capsys.readouterr()
    assert "Commandes envoyées : 1 sur 5." in captured.out
    assert "Simulation arrêtée" in captured.out and "API injoignable" in captured.out
    assert "Traceback" not in captured.err


# ---------------------------------------------------------------------------
# Options, configuration, clé et encodage
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["--n", "0"], "option --n : nombre entier ≥ 1 attendu, reçu « 0 »"),
        (["--n", "abc"], "nombre entier attendu, reçu « abc »"),
        (["--seed", "-1"], "nombre entier ≥ 0 attendu"),
        (["--b-share", "1,5"], "part entre 0 et 1 attendue"),
        (["--source", "prod"], "valeur « prod » inconnue ; valeurs possibles : test, val"),
        (["--shift", "--shift-factor", "0"], "nombre strictement positif attendu"),
        (["--shift-factor", "2"], "ne s'utilisent qu'avec --shift"),
        (["--inconnue"], "arguments non reconnus : --inconnue"),
    ],
)
def test_invalid_options_exit_2_in_french(
    argv: list[str], expected: str, capsys: pytest.CaptureFixture
) -> None:
    client, bodies = fake_client()
    assert simulate.main(argv, client=client) == 2
    captured = capsys.readouterr()
    assert f"{simulate.PROG} : erreur : " in captured.err and expected in captured.err
    assert "Traceback" not in captured.err and bodies == []


def test_help_in_french(capsys: pytest.CaptureFixture) -> None:
    assert simulate.main(["--help"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("Utilisation : ") and "Décalage (dérive provoquée)" in out
    text = " ".join(out.split())  # lignes de l'aide recollées
    assert f"« {field_label('order_total')} » et « {field_label('sales')} »" in text
    assert "order_total" not in text


def test_drift_commands_for_local_and_docker_api(
    clean_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # .env de Docker Compose dans le dossier courant : ses chemins (conteneur) ne valent pas
    # sur la machine hôte et ne doivent pas apparaître dans la commande affichée.
    (clean_env / ".env").write_text(
        "DELAYWATCH_LOG_DIR=/app/logs\nDELAYWATCH_MODEL_DIR=/app/models\n", encoding="utf-8"
    )
    log_dir = Settings.model_fields["log_dir"].default
    model_dir = Settings.model_fields["model_dir"].default
    local, docker = simulate.drift_commands().splitlines()
    assert "/app/" not in local
    assert f"--log {(log_dir / drift.PREDICTIONS_LOG).as_posix()}" in local.replace('"', "")
    reference = (model_dir / drift.REFERENCE_FILE).as_posix()
    assert f"--reference {reference}" in local.replace('"', "")
    assert docker.endswith(": docker compose exec api python -m delaywatch.drift")
    # Depuis la racine du projet : chemins relatifs, ceux que l'API utilise par défaut.
    monkeypatch.chdir(log_dir.parent)
    local, _ = simulate.drift_commands().splitlines()
    assert local.endswith(
        ": python -m delaywatch.drift --log logs/predictions.jsonl "
        "--reference models/reference_stats.json"
    )


def test_unreadable_params_exit_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    client, bodies = fake_client()
    broken = tmp_path / "params.yaml"
    broken.write_text("seed: [", encoding="utf-8")
    monkeypatch.setenv("DELAYWATCH_PARAMS", str(broken))
    get_params.cache_clear()
    try:
        code = simulate.main(["--n", "2", *SYNTHETIC], client=client)
    finally:
        get_params.cache_clear()
    assert code == 2 and bodies == []
    err = capsys.readouterr().err
    assert "paramètres du projet illisibles" in err and "Traceback" not in err


@pytest.fixture()
def clean_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Répertoire courant vide (pas de ``.env``) et variables ``DELAYWATCH_*`` retirées."""
    for name in ("DELAYWATCH_API_URL", "DELAYWATCH_API_KEY", "DELAYWATCH_ENV"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.mark.parametrize("status", [200, 401])
def test_api_key_sent_but_never_printed(
    clean_env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture, status: int
) -> None:
    secret = "cle-secrete-de-simulation"
    seen: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers.get(API_KEY_HEADER))
        if status != 200:
            return httpx.Response(status, json={"detail": "Clé d'API manquante ou invalide."})
        return httpx.Response(200, json={"variant": "A", "alert": False})

    class SpyClient(DelayWatchClient):
        """Client construit par la simulation, branché sur ``MockTransport``."""

        def __init__(self, base_url: str, api_key: str | None, timeout: float = 10.0) -> None:
            super().__init__(base_url, api_key, timeout, transport=httpx.MockTransport(handler))

    monkeypatch.setattr(cli, "DelayWatchClient", SpyClient)
    argv = ["--n", "3", *SYNTHETIC, "--api-url", "http://api.test", "--api-key", secret]
    assert simulate.main(argv, sleep=no_sleep) == (0 if status == 200 else 1)
    assert seen == [secret] * 3
    captured = capsys.readouterr()
    assert secret not in captured.out + captured.err


def test_mistyped_key_option_never_echoed(clean_env: Path, capsys: pytest.CaptureFixture) -> None:
    secret = "cle-secrete-mal-placee"
    assert simulate.main(["--n", "2", "--apikey", secret]) == 2
    captured = capsys.readouterr()
    assert "arguments non reconnus" in captured.err
    assert secret not in captured.out + captured.err


def _ascii_stream() -> tuple[io.BytesIO, io.TextIOWrapper]:
    raw = io.BytesIO()
    return raw, io.TextIOWrapper(raw, encoding="ascii", errors="strict")


@pytest.mark.parametrize(
    ("argv", "stream_name", "expected"),
    [
        (["--n", "2", *SYNTHETIC], "stdout", "acceptées : 2"),
        (["--n", "zéro"], "stderr", "nombre entier attendu, reçu « zéro »"),
    ],
)
def test_utf8_forced_on_ascii_streams(
    monkeypatch: pytest.MonkeyPatch, argv: list[str], stream_name: str, expected: str
) -> None:
    raw, stream = _ascii_stream()
    _, other = _ascii_stream()
    monkeypatch.setattr(sys, stream_name, stream)
    monkeypatch.setattr(sys, "stderr" if stream_name == "stdout" else "stdout", other)
    client, _ = fake_client()
    assert simulate.main(argv, client=client) == (0 if stream_name == "stdout" else 2)
    stream.flush()
    assert expected in raw.getvalue().decode("utf-8")


# ---------------------------------------------------------------------------
# De bout en bout : API réelle en mémoire
# ---------------------------------------------------------------------------


def test_end_to_end_with_in_memory_api(
    api_client: TestClient, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    client = DelayWatchClient("http://testserver", TEST_API_KEY, http_client=api_client)
    argv = ["--n", "40", *SYNTHETIC, "--b-share", "0.25", "--shift"]
    assert simulate.main(argv, client=client, sleep=no_sleep) == 0
    log = tmp_path / "logs" / "predictions.jsonl"
    records = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 40
    assert sum(record["variant"] == "B" for record in records) == 10
    for record in records:
        assert record["input"]["order_ref"].startswith("SIM-")
        assert not set(record["input"]) & FORBIDDEN_INPUT_COLUMNS
    assert same_day_share([record["input"] for record in records]) >= 0.5
    out = capsys.readouterr().out
    assert "acceptées : 40 (variante A = 30, B = 10)" in out and "erreurs : 0" in out
    assert simulate.DOCKER_DRIFT_COMMAND in out
    assert TEST_API_KEY not in out


@pytest.mark.parametrize(
    ("relative", "expected"),
    [("logs/predictions.jsonl", "logs/predictions.jsonl"),
     ("dossier avec espace/predictions.jsonl", '"dossier avec espace/predictions.jsonl"')],
)
def test_command_path_quotes_paths_with_spaces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, relative: str, expected: str
) -> None:
    """Chemin de la commande affichée : relatif au dossier courant, entre guillemets s'il
    contient une espace (le dossier du projet en contient), pour un copier-coller sûr."""
    monkeypatch.chdir(tmp_path)
    assert simulate._command_path(tmp_path / relative) == expected
    outside = Path("C:/un dossier/predictions.jsonl" if sys.platform == "win32"
                   else "/un dossier/predictions.jsonl")
    assert simulate._command_path(outside) == f'"{outside.as_posix()}"'

