"""Tests de la route ``POST /v1/assistant`` (phase 7, assistant procédures).

L'index est construit dans un dossier temporaire à partir des vraies procédures fictives de
``data/rag_docs/`` et des vrais paramètres de ``params.yaml`` ; ce dossier ne contient pas le
classifieur : l'assistant fonctionne sans lui (``/health`` est alors « degraded » mais
``assistant_available`` vaut ``true``).

Aucun test n'appelle un modèle de langage : le mode génératif passe par un client Claude
**factice** injecté dans ``ClaudeBackend`` (aucun accès réseau, aucune vraie clé).
"""

from __future__ import annotations

import json
import logging
import shutil
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import anthropic
import httpx2
import pytest
from anthropic.types.beta import BetaMessage
from fastapi.testclient import TestClient

from delaywatch.api.main import ASSISTANT_UNAVAILABLE, REQUESTS_LOG
from delaywatch.api.schemas import QUESTION_MAX_CHARS, AssistantRequest, AssistantResponse
from delaywatch.config import PROJECT_ROOT, load_params
from delaywatch.rag.assistant import (
    MODE_EXTRACTIVE,
    MODE_GENERATIVE,
    PERSONAL_DATA_NOTICE,
    REASON_TIMEOUT,
    SDK_LOGGER,
    Assistant,
    ClaudeBackend,
    llm_unavailable_notice,
)
from delaywatch.rag.index import CHUNKS_FILE, RagIndexError, build_index, load_index
from tests.conftest import TEST_API_KEY

PARAMS = load_params(PROJECT_ROOT / "params.yaml")
RAG = PARAMS.rag
DOCS_DIR = PARAMS.resolve(RAG.docs_dir)

URL = "/v1/assistant"
HEADERS = {"X-API-Key": TEST_API_KEY}
#: Fausse clé (jamais une vraie) : elle ne doit apparaître ni dans les réponses ni au journal.
FAKE_KEY = "sk-ant-cle-factice-api-0123456789"
SDK_URL = "https://api.anthropic.com/v1/messages"

#: Détail exact attendu quand l'index n'est pas chargé (contrat de la phase 7).
EXPECTED_503 = (
    "Assistant procédures indisponible : index des procédures absent ou illisible "
    "(construire l'index : python -m delaywatch.rag.index)."
)
KNOWN_QUESTIONS: list[tuple[str, str]] = [
    ("Comment rembourser les frais de port ?", "remboursement-frais-de-port.md"),
    ("Quand faut-il surclasser une commande en First Class ?", "surclassement-expedition.md"),
    ("Quand declencher une escalade de niveau 3 ?", "escalade.md"),
]
QUESTION = "Comment rembourser les frais de port ?"
OUT_OF_SCOPE = "Quel temps fera-t-il demain à Lyon ?"
#: Mot distinctif glissé dans une question : il ne doit apparaître dans aucun journal.
MARKER = "zorglubnaute"
RESPONSE_KEYS = {"answer", "mode", "sources", "llm_model", "notice"}
SOURCE_KEYS = {"doc", "title", "section", "passage", "score"}
REQUEST_LOG_KEYS = {"timestamp", "method", "path", "status", "latency_ms", "key_id"}


# ---------------------------------------------------------------------------
# Fixtures et client Claude factice
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def rag_models_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Dossier des modèles contenant seulement l'index des procédures (pas de classifieur)."""
    root = tmp_path_factory.mktemp("api_assistant") / "models"
    build_index(DOCS_DIR, root / RAG.index_subdir, RAG)
    return root


@pytest.fixture()
def assistant_client(
    make_client: Callable[..., TestClient], rag_models_dir: Path
) -> TestClient:
    """API avec l'index des procédures chargé au démarrage (mode extractif)."""
    return make_client(model_dir=rag_models_dir)


@pytest.fixture(autouse=True)
def _restore_sdk_log_level() -> Iterator[None]:
    """Le mode génératif fixe le niveau du journal ``anthropic`` : rétabli après chaque test."""
    sdk_logger = logging.getLogger(SDK_LOGGER)
    level = sdk_logger.level
    yield
    sdk_logger.setLevel(level)


def message(text: str, model: str = "claude-opus-5-6") -> BetaMessage:
    """Vraie réponse ``BetaMessage`` du SDK (bloc de réflexion puis bloc de texte)."""
    return BetaMessage.model_validate(
        {
            "id": "msg_test",
            "type": "message",
            "role": "assistant",
            "model": model,
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 10, "output_tokens": 5},
            "content": [
                {"type": "thinking", "thinking": "", "signature": "sig"},
                {"type": "text", "text": text},
            ],
        }
    )


class FakeMessages:
    """``client.beta.messages`` factice : enregistre les arguments, retourne ou lève."""

    def __init__(self, outcome: Any) -> None:
        self.outcome = outcome
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        return self.outcome


class FakeClient:
    """Client Anthropic factice (aucun accès réseau)."""

    def __init__(self, outcome: Any) -> None:
        self.messages = FakeMessages(outcome)
        self.beta = type("Beta", (), {"messages": self.messages})()

    @property
    def calls(self) -> list[dict[str, Any]]:
        return self.messages.calls


def use_fake_llm(client: TestClient, rag_models_dir: Path, outcome: Any) -> FakeClient:
    """Remplace l'assistant de l'API par un assistant génératif branché sur un faux client."""
    fake = FakeClient(outcome)
    index = load_index(rag_models_dir / RAG.index_subdir)
    backend = ClaudeBackend(FAKE_KEY, RAG.llm, client=fake)
    client.app.state.assistant = Assistant(index, RAG, llm=backend)
    return fake


def ask(client: TestClient, question: str) -> dict[str, Any]:
    response = client.post(URL, json={"question": question}, headers=HEADERS)
    assert response.status_code == 200, response.text
    body = response.json()
    AssistantResponse.model_validate(body)
    assert set(body) == RESPONSE_KEYS
    for source in body["sources"]:
        assert set(source) == SOURCE_KEYS
    return body


# ---------------------------------------------------------------------------
# Santé, authentification, index absent
# ---------------------------------------------------------------------------


def test_health_assistant_available_without_classifier(assistant_client: TestClient) -> None:
    body = assistant_client.get("/health").json()
    assert body["assistant_available"] is True
    # Le classifieur est absent : le service est dégradé, l'assistant reste disponible.
    assert body["status"] == "degraded" and body["model_loaded"] is False


def test_health_assistant_unavailable_does_not_degrade_status(api_client: TestClient) -> None:
    body = api_client.get("/health").json()
    assert body["assistant_available"] is False
    assert body["status"] == "ok" and body["model_loaded"] is True


@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "mauvaise-cle"}])
def test_assistant_requires_api_key(assistant_client: TestClient, headers: dict) -> None:
    response = assistant_client.post(URL, json={"question": QUESTION}, headers=headers)
    assert response.status_code == 401
    assert "Clé d'API manquante ou invalide" in response.json()["detail"]


def test_assistant_requires_api_key_even_without_index(api_client: TestClient) -> None:
    assert api_client.post(URL, json={"question": QUESTION}).status_code == 401


def test_assistant_503_without_index(api_client: TestClient) -> None:
    assert api_client.app.state.assistant is None
    response = api_client.post(URL, json={"question": QUESTION}, headers=HEADERS)
    assert response.status_code == 503
    assert response.json()["detail"] == EXPECTED_503 == ASSISTANT_UNAVAILABLE


def test_corrupt_index_gives_503_and_french_warning(
    make_client: Callable[..., TestClient],
    rag_models_dir: Path,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    models_dir = tmp_path / "modeles_corrompus"
    shutil.copytree(rag_models_dir, models_dir)
    (models_dir / RAG.index_subdir / CHUNKS_FILE).write_text("{pas du json", encoding="utf-8")
    caplog.set_level(logging.INFO, logger="delaywatch.api")
    client = make_client(model_dir=models_dir)
    assert client.app.state.assistant is None
    assert client.get("/health").json()["assistant_available"] is False
    response = client.post(URL, json={"question": QUESTION}, headers=HEADERS)
    assert response.status_code == 503 and response.json()["detail"] == EXPECTED_503
    assert "Assistant procédures indisponible" in caplog.text
    assert "Traceback" not in caplog.text


@pytest.mark.parametrize("error", [TypeError, RecursionError])
def test_unexpected_loader_error_does_not_block_startup(
    make_client: Callable[..., TestClient],
    rag_models_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    error: type[Exception],
) -> None:
    """Une erreur inattendue au chargement de l'assistant (index corrompu) n'empêche pas
    l'API de démarrer : ``/health`` répond, l'assistant est indisponible (503)."""
    secret = f"détail interne {MARKER}"

    def broken_loader(*args: Any, **kwargs: Any) -> Assistant:
        raise error(secret)

    monkeypatch.setattr(Assistant, "from_settings", broken_loader)
    caplog.set_level(logging.INFO, logger="delaywatch.api")
    client = make_client(model_dir=rag_models_dir)
    assert client.app.state.assistant is None
    health = client.get("/health")
    assert health.status_code == 200 and health.json()["assistant_available"] is False
    response = client.post(URL, json={"question": QUESTION}, headers=HEADERS)
    assert response.status_code == 503 and response.json()["detail"] == EXPECTED_503
    warnings = [r for r in caplog.records if r.name == "delaywatch.api" and "Assistant" in
                r.getMessage()]
    assert [r.levelno for r in warnings] == [logging.WARNING]
    assert error.__name__ in warnings[0].getMessage()
    assert MARKER not in caplog.text and "Traceback" not in caplog.text


def test_index_error_during_search_gives_503(assistant_client: TestClient) -> None:
    class BrokenAssistant:
        def answer(self, question: str) -> dict[str, Any]:
            raise RagIndexError("index incohérent")

    assistant_client.app.state.assistant = BrokenAssistant()
    response = assistant_client.post(URL, json={"question": QUESTION}, headers=HEADERS)
    assert response.status_code == 503 and response.json()["detail"] == EXPECTED_503


# ---------------------------------------------------------------------------
# Réponses (mode extractif)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("question", "expected_doc"), KNOWN_QUESTIONS)
def test_known_questions_answered_with_sources(
    assistant_client: TestClient, question: str, expected_doc: str
) -> None:
    body = ask(assistant_client, question)
    assert body["mode"] == MODE_EXTRACTIVE
    assert body["llm_model"] is None and body["notice"] is None
    assert 1 <= len(body["sources"]) <= RAG.top_k
    assert body["sources"][0]["doc"] == expected_doc
    scores = [source["score"] for source in body["sources"]]
    assert scores == sorted(scores, reverse=True)
    assert all(RAG.min_score <= score <= 1 for score in scores)
    assert body["answer"].startswith(f"D'après « {body['sources'][0]['title']} »")


def test_out_of_scope_question_has_no_source(assistant_client: TestClient) -> None:
    body = ask(assistant_client, OUT_OF_SCOPE)
    assert body["sources"] == [] and body["mode"] == MODE_EXTRACTIVE
    assert body["answer"].startswith("Aucune procédure ne correspond à cette question.")


def test_question_of_max_length_accepted(assistant_client: TestClient) -> None:
    question = (f"{QUESTION} " * 20)[: QUESTION_MAX_CHARS - 1] + "x"
    assert len(question) == QUESTION_MAX_CHARS
    assert ask(assistant_client, question)["sources"]


# ---------------------------------------------------------------------------
# Validation (règle anti-fuite : seul le champ « question » est accepté)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "body",
    [
        {"question": QUESTION, "order_ref": "CMD-2018-0042"},
        {"question": QUESTION, "customer_email": "x"},
        {"question": QUESTION, "order_total": 161.97},
        {"question": "ab"},
        {"question": "   ab   "},
        {"question": "x" * (QUESTION_MAX_CHARS + 1)},
        {"question": None},
        {},
    ],
    ids=["order_ref", "customer_email", "order_total", "trop_courte", "courte_apres_espaces",
         "trop_longue", "nulle", "absente"],
)
def test_invalid_requests_rejected(assistant_client: TestClient, body: dict) -> None:
    assert assistant_client.post(URL, json=body, headers=HEADERS).status_code == 422


def test_request_schema_accepts_only_the_question() -> None:
    assert AssistantRequest.model_config.get("extra") == "forbid"
    assert set(AssistantRequest.model_json_schema()["properties"]) == {"question"}
    assert AssistantRequest(question=f"  {QUESTION}  ").question == QUESTION


def test_openapi_documents_assistant(assistant_client: TestClient) -> None:
    spec = assistant_client.get("/openapi.json").json()
    assert spec["paths"][URL]["post"]["tags"] == ["Assistant"]
    assert "Assistant" in {tag["name"] for tag in spec["tags"]}
    request_schema = spec["components"]["schemas"]["AssistantRequest"]
    assert request_schema["additionalProperties"] is False
    assert request_schema["properties"]["question"]["maxLength"] == QUESTION_MAX_CHARS
    assert "assistant_available" in spec["components"]["schemas"]["HealthResponse"]["required"]
    assert "/v1/assistant" in spec["info"]["description"]


# ---------------------------------------------------------------------------
# Limite de débit et journaux
# ---------------------------------------------------------------------------


def test_rate_limit_shared_with_other_routes(
    make_client: Callable[..., TestClient], rag_models_dir: Path
) -> None:
    client = make_client(model_dir=rag_models_dir, rate_limit="2/minute")
    assert client.post(URL, json={"question": QUESTION}, headers=HEADERS).status_code == 200
    assert client.get("/v1/predictions", headers=HEADERS).status_code == 200
    response = client.post(URL, json={"question": QUESTION}, headers=HEADERS)
    assert response.status_code == 429
    assert "Trop de requêtes" in response.json()["detail"]


def test_question_never_logged(
    assistant_client: TestClient, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    question = f"Comment rembourser les frais de port de {MARKER} ?"
    ask(assistant_client, question)
    too_long = {"question": f"{MARKER} " * 100}
    assert assistant_client.post(URL, json=too_long, headers=HEADERS).status_code == 422
    log_text = (tmp_path / "logs" / REQUESTS_LOG).read_text("utf-8")
    assert MARKER not in log_text and TEST_API_KEY not in log_text
    records = [json.loads(line) for line in log_text.splitlines()]
    assistant_records = [r for r in records if r["path"] == URL]
    assert [r["status"] for r in assistant_records] == [200, 422]
    assert all(set(r) == REQUEST_LOG_KEYS for r in records)
    assert MARKER not in caplog.text
    assert not (tmp_path / "logs" / "predictions.jsonl").exists()


# ---------------------------------------------------------------------------
# Mode génératif (client Claude factice)
# ---------------------------------------------------------------------------


def test_generative_answer_through_fake_backend(
    assistant_client: TestClient,
    rag_models_dir: Path,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    fake = use_fake_llm(
        assistant_client, rag_models_dir, message("Réponse rédigée [1].", "claude-opus-5-6")
    )
    question = f"{QUESTION} ({MARKER})"
    response = assistant_client.post(URL, json={"question": question}, headers=HEADERS)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["mode"] == MODE_GENERATIVE
    assert body["answer"] == "Réponse rédigée [1]."
    assert body["llm_model"] == "claude-opus-5-6" and body["notice"] is None
    assert body["sources"][0]["doc"] == "remboursement-frais-de-port.md"
    assert FAKE_KEY not in response.text

    assert len(fake.calls) == 1
    kwargs = fake.calls[0]
    assert kwargs["model"] == RAG.llm.model
    [user_message] = kwargs["messages"]
    content = user_message["content"]
    assert user_message["role"] == "user" and question in content
    for source in body["sources"]:
        assert source["doc"] in content
    assert FAKE_KEY not in json.dumps(kwargs, ensure_ascii=False, default=str)

    log_text = (tmp_path / "logs" / REQUESTS_LOG).read_text("utf-8")
    assert MARKER not in log_text and FAKE_KEY not in log_text
    assert MARKER not in caplog.text and FAKE_KEY not in caplog.text


def test_personal_data_question_not_sent_to_llm(
    assistant_client: TestClient, rag_models_dir: Path
) -> None:
    fake = use_fake_llm(assistant_client, rag_models_dir, message("Ne doit pas servir."))
    body = ask(assistant_client, "Comment rembourser les frais de port de CMD-2018-0042 ?")
    assert fake.calls == []
    assert body["mode"] == MODE_EXTRACTIVE and body["llm_model"] is None
    assert body["notice"] == PERSONAL_DATA_NOTICE
    assert body["sources"]


def test_llm_failure_falls_back_to_extractive(
    assistant_client: TestClient, rag_models_dir: Path
) -> None:
    timeout = anthropic.APITimeoutError(
        httpx2.Request("POST", SDK_URL, headers={"x-api-key": FAKE_KEY})
    )
    fake = use_fake_llm(assistant_client, rag_models_dir, timeout)
    response = assistant_client.post(URL, json={"question": QUESTION}, headers=HEADERS)
    assert response.status_code == 200
    body = response.json()
    assert len(fake.calls) == 1
    assert body["mode"] == MODE_EXTRACTIVE and body["llm_model"] is None
    assert body["notice"] == llm_unavailable_notice(REASON_TIMEOUT)
    assert body["sources"] and FAKE_KEY not in response.text


def test_llm_key_enables_generative_mode_at_startup(
    make_client: Callable[..., TestClient],
    rag_models_dir: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Clé définie (factice) : le démarrage active le mode génératif sans aucun appel au
    modèle (le client du SDK n'est créé qu'à la première question, jamais posée ici)."""
    caplog.set_level(logging.DEBUG)
    client = make_client(model_dir=rag_models_dir, rag_llm_api_key=FAKE_KEY)
    assistant = client.app.state.assistant
    assert assistant is not None and assistant.mode == MODE_GENERATIVE
    assert assistant.llm._client is None
    assert client.get("/health").json()["assistant_available"] is True
    assert FAKE_KEY not in repr(assistant) and FAKE_KEY not in caplog.text


def test_blank_llm_key_keeps_extractive_mode(
    make_client: Callable[..., TestClient], rag_models_dir: Path
) -> None:
    client = make_client(model_dir=rag_models_dir, rag_llm_api_key="   ")
    assert client.app.state.assistant.mode == MODE_EXTRACTIVE
    assert ask(client, QUESTION)["mode"] == MODE_EXTRACTIVE
