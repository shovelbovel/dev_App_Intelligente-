"""Test de bout en bout de l'assistant procédures (phase 7).

Chaîne complète, sans réseau : vraies procédures fictives de ``data/rag_docs/`` → index
construit dans ``tmp_path`` (``build_index``, vrais paramètres de ``params.yaml``) → API en
mémoire (``make_client(model_dir=…)``, modèles entraînés de la session copiés à côté de
l'index) → vrai ``DelayWatchClient`` branché sur le ``TestClient`` → ``assistant()`` → page
« Assistant procédures » de l'interface Streamlit (``AppTest``, client injecté dans
``st.session_state["client"]``).

Mode génératif : la clé est une **fausse** clé passée à ``Settings`` et le constructeur
``anthropic.Anthropic`` est remplacé par un client factice ; le reste du chemin est réel
(démarrage de l'API, ``Assistant.from_settings``, ``ClaudeBackend``, création paresseuse du
client avec la clé, le délai et les nouvelles tentatives de ``params.yaml``). Aucun appel à
un vrai modèle de langage.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import anthropic
import pytest
from anthropic.types.beta import BetaMessage
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from delaywatch.api.main import REQUESTS_LOG
from delaywatch.api.schemas import AssistantResponse
from delaywatch.client import DelayWatchClient
from delaywatch.config import PROJECT_ROOT, load_params
from delaywatch.rag.assistant import (
    FALLBACK_BETA,
    FALLBACKS,
    MODE_EXTRACTIVE,
    MODE_GENERATIVE,
    PERSONAL_DATA_NOTICE,
    SDK_LOGGER,
    SYSTEM_PROMPT,
    build_user_message,
)
from delaywatch.rag.index import MANIFEST_FILE, Chunk, build_index, load_index
from tests.conftest import TEST_API_KEY

# Le client passe un délai propre à POST /v1/assistant ; le TestClient de Starlette le signale.
pytestmark = pytest.mark.filterwarnings(
    "ignore:You should not use the 'timeout' argument with the TestClient"
)

PARAMS = load_params(PROJECT_ROOT / "params.yaml")
RAG = PARAMS.rag
DOCS_DIR = PARAMS.resolve(RAG.docs_dir)
APP_PATH = PROJECT_ROOT / "ui" / "app.py"
UI_TIMEOUT = 60
BASE_URL = "http://testserver"

PAGE_QUEUE = "File des commandes à risque"
PAGE_NEW_ORDER = "Nouvelle commande"
PAGE_MONITORING = "Pilotage"
PAGE_ASSISTANT = "Assistant procédures"

#: Question connue : la procédure de surclassement doit arriver en tête des sources.
QUESTION = "Quand faut-il surclasser une expédition ?"
EXPECTED_DOC = "surclassement-expedition.md"
#: Même sujet, avec une référence de commande : jamais envoyée au modèle de langage.
PERSONAL_QUESTION = "Faut-il surclasser l'expédition de la commande CMD-2018-0042 ?"
#: Fausse clé Anthropic (jamais une vraie) : elle ne doit apparaître nulle part à l'écran,
#: dans les réponses de l'API ni dans les journaux.
FAKE_LLM_KEY = "sk-ant-cle-factice-e2e-0123456789"
GENERATED_ANSWER = (
    "Surclasser seulement une commande en alerte, avant la remise au transporteur [1]."
)
EXTRACTIVE_LABEL = "Mode extractif : passages les plus proches, sans modèle de langage."
GENERATIVE_LABEL = (
    "Mode génératif : réponse rédigée par {model} à partir des seuls passages ci-dessous."
)

#: Échappement Markdown de l'interface (barre oblique inverse devant une ponctuation ASCII).
MD_ESCAPE = re.compile(r"\\([!-/:-@\[-`{-~])")


# ---------------------------------------------------------------------------
# Outils
# ---------------------------------------------------------------------------


def shown(markdown: Any) -> str:
    """Texte Markdown tel que l'utilisateur le lit (échappements retirés, espaces simples)."""
    text = MD_ESCAPE.sub(r"\1", str(markdown))
    return text.replace("\u00a0", " ").replace("\u202f", " ")


def messages(elements: Iterable[Any]) -> str:
    return "\n".join(shown(element.value) for element in elements)


def as_lines(text: str) -> list[str]:
    """Lignes d'un texte telles que l'interface les affiche (une ligne Markdown chacune)."""
    return [line.strip() for line in text.replace("\r\n", "\n").split("\n")]


def displayed_lines(markdown: Any) -> list[str]:
    """Lignes lues dans un élément Markdown de l'interface : sauts de ligne Markdown (deux
    espaces en fin de ligne) retirés ; Streamlit réduit déjà une ligne d'espaces à une ligne
    vide (``textwrap.dedent``), qui sépare deux paragraphes."""
    return [line.removesuffix("  ") for line in shown(markdown).split("\n")]


def everything_rendered(at: AppTest) -> str:
    """Tout l'arbre des éléments (page et barre latérale) : protos et valeurs des widgets."""
    parts: list[str] = []
    for node in at._tree:
        parts.append(str(getattr(node, "proto", "")))
        try:
            parts.append(repr(node.value))
        except Exception:  # bloc sans valeur
            continue
    return "\n".join(parts)


def assert_no_error(at: AppTest) -> None:
    """Ni exception, ni message d'erreur (filet de sécurité de ``main()`` compris)."""
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]


def ask_in_ui(at: AppTest, question: str) -> AppTest:
    """Saisit une question sur la page « Assistant procédures » et clique sur « Demander »."""
    at.text_area(key="assistant_question").set_value(question)
    return at.button(key="assistant_submit").click().run()


def open_assistant_page(client: DelayWatchClient) -> AppTest:
    """Interface avec le vrai client injecté, affichée sur la page « Assistant procédures »."""
    at = AppTest.from_file(str(APP_PATH), default_timeout=UI_TIMEOUT)
    at.session_state["client"] = client
    at.run()
    assert_no_error(at)
    assert "API : OK" in messages(at.sidebar.success)
    navigation = at.radio(key="nav_page")
    assert list(navigation.options) == [PAGE_QUEUE, PAGE_NEW_ORDER, PAGE_MONITORING, PAGE_ASSISTANT]
    navigation.set_value(PAGE_ASSISTANT).run()
    assert_no_error(at)
    assert [shown(header.value) for header in at.main.header] == [PAGE_ASSISTANT]
    return at


def assert_sources_rendered(at: AppTest, sources: list[dict[str, Any]]) -> None:
    """Une source dépliable par passage : « [i] Titre — Section », document, score et
    passage (sauts de ligne conservés)."""
    assert f"**Sources ({len(sources)})**" in [m.value for m in at.main.markdown]
    assert len(at.expander) == len(sources)
    for rank, (expander, source) in enumerate(zip(at.expander, sources, strict=True), start=1):
        heading = f"[{rank}] {source['title']}"
        if source["section"]:
            heading += f" — {source['section']}"
        assert shown(expander.label) == heading
        score = f"{source['score']:.2f}".replace(".", ",")
        assert messages(expander.caption) == (
            f"Document : {source['doc']} · score de similarité : {score}"
        )
        (passage,) = [displayed_lines(m.value) for m in expander.markdown]
        assert passage == as_lines(source["passage"])


def answer_markdown(at: AppTest, answer: str) -> str:
    """Élément Markdown de la page qui affiche ``answer`` (ligne par ligne)."""
    expected = as_lines(answer)
    matches = [m.value for m in at.main.markdown if displayed_lines(m.value) == expected]
    assert len(matches) == 1, [displayed_lines(m.value) for m in at.main.markdown]
    return matches[0]


def request_log(log_dir: Path) -> str:
    return (log_dir / REQUESTS_LOG).read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def models_dir(trained_models_dir: Path, tmp_path: Path) -> Path:
    """Dossier des modèles « de production » : modèles entraînés de la session et index des
    procédures construit à partir des vrais documents (comme ``dvc repro rag_index``)."""
    models = tmp_path / "models"
    shutil.copytree(trained_models_dir, models)
    manifest = build_index(DOCS_DIR, models / RAG.index_subdir, RAG)
    assert manifest["n_documents"] == len(list(DOCS_DIR.glob("*.md")))
    assert (models / RAG.index_subdir / MANIFEST_FILE).is_file()
    return models


@pytest.fixture(autouse=True)
def _restore_sdk_log_level() -> Iterator[None]:
    """Le mode génératif fixe le niveau du journal ``anthropic`` : rétabli après chaque test."""
    sdk_logger = logging.getLogger(SDK_LOGGER)
    level = sdk_logger.level
    yield
    sdk_logger.setLevel(level)


class FakeAnthropic:
    """Remplaçant de ``anthropic.Anthropic`` : enregistre les arguments du constructeur et de
    ``beta.messages.create`` et répond par un vrai ``BetaMessage`` du SDK (aucun réseau)."""

    def __init__(self, response: BetaMessage) -> None:
        self.response = response
        self.constructions: list[dict[str, Any]] = []
        self.calls: list[dict[str, Any]] = []

    def __call__(self, **kwargs: Any) -> Any:
        self.constructions.append(kwargs)
        return SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(create=self.create)))

    def create(self, **kwargs: Any) -> BetaMessage:
        self.calls.append(kwargs)
        return self.response


@pytest.fixture()
def fake_anthropic(monkeypatch: pytest.MonkeyPatch) -> FakeAnthropic:
    """Constructeur du SDK remplacé : le client créé par ``ClaudeBackend`` est factice."""
    response = BetaMessage.model_validate(
        {
            "id": "msg_e2e",
            "type": "message",
            "role": "assistant",
            "model": RAG.llm.model,
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 120, "output_tokens": 30},
            "content": [
                {"type": "thinking", "thinking": "", "signature": "sig"},
                {"type": "text", "text": GENERATED_ANSWER},
            ],
        }
    )
    fake = FakeAnthropic(response)
    monkeypatch.setattr(anthropic, "Anthropic", fake)
    return fake


# ---------------------------------------------------------------------------
# Mode extractif (défaut, hors ligne)
# ---------------------------------------------------------------------------


def test_documents_to_ui_extractive(
    make_client: Callable[..., TestClient], models_dir: Path, tmp_path: Path
) -> None:
    api = make_client(model_dir=models_dir)
    health = api.get("/health").json()
    assert health["status"] == "ok" and health["assistant_available"] is True
    client = DelayWatchClient(BASE_URL, TEST_API_KEY, http_client=api)

    # Client Python → API : réponse extractive, sources tirées de l'index construit
    result = client.assistant(QUESTION)
    AssistantResponse.model_validate(result)
    assert result["mode"] == MODE_EXTRACTIVE
    assert result["llm_model"] is None and result["notice"] is None
    sources = result["sources"]
    assert 1 <= len(sources) <= RAG.top_k
    assert sources[0]["doc"] == EXPECTED_DOC
    scores = [source["score"] for source in sources]
    assert scores == sorted(scores, reverse=True)
    assert all(RAG.min_score <= score <= 1 for score in scores)
    chunks = {
        (chunk.doc, chunk.section, chunk.text)
        for chunk in load_index(models_dir / RAG.index_subdir).chunks
    }
    for source in sources:
        assert (source["doc"], source["section"], source["passage"]) in chunks
    best = sources[0]
    assert result["answer"].startswith(f"D'après « {best['title']} » ({best['section']}) : ")
    assert best["passage"] in result["answer"]

    # Interface : même question, même réponse (index déterministe), affichée avec ses sources
    at = ask_in_ui(open_assistant_page(client), f"  {QUESTION}  ")
    assert_no_error(at)
    stored = at.session_state["last_assistant_answer"]
    assert stored == {"question": QUESTION, "result": result}
    assert f"Question posée : {QUESTION}" in messages(at.main.caption)
    assert "  \n" in answer_markdown(at, result["answer"])  # sauts de ligne conservés
    assert EXTRACTIVE_LABEL in messages(at.main.caption)
    assert not at.main.warning
    assert_sources_rendered(at, sources)

    # Ni clé à l'écran, ni question dans le journal des requêtes de l'API
    assert TEST_API_KEY not in everything_rendered(at)
    log_text = request_log(tmp_path / "logs")
    assert "surclasser" not in log_text and TEST_API_KEY not in log_text
    assistant_calls = [
        json.loads(line) for line in log_text.splitlines() if "/v1/assistant" in line
    ]
    assert [record["status"] for record in assistant_calls] == [200, 200]


# ---------------------------------------------------------------------------
# Mode génératif (client Claude factice)
# ---------------------------------------------------------------------------


def test_documents_to_ui_generative_with_fake_claude(
    make_client: Callable[..., TestClient],
    models_dir: Path,
    fake_anthropic: FakeAnthropic,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    api = make_client(model_dir=models_dir, rag_llm_api_key=FAKE_LLM_KEY)
    assistant = api.app.state.assistant
    assert assistant is not None and assistant.mode == MODE_GENERATIVE
    assert fake_anthropic.constructions == []  # client du SDK créé à la première question
    client = DelayWatchClient(BASE_URL, TEST_API_KEY, http_client=api)

    at = ask_in_ui(open_assistant_page(client), QUESTION)
    assert_no_error(at)

    # Client du SDK créé une fois, avec la clé, le délai et les tentatives de params.yaml
    assert fake_anthropic.constructions == [
        {
            "api_key": FAKE_LLM_KEY,
            "timeout": RAG.llm.timeout_seconds,
            "max_retries": RAG.llm.max_retries,
        }
    ]
    # Un seul appel : seulement la question et les passages retrouvés (sources affichées)
    result = at.session_state["last_assistant_answer"]["result"]
    AssistantResponse.model_validate(result)
    sources = result["sources"]
    assert sources and sources[0]["doc"] == EXPECTED_DOC
    passages = [
        Chunk(doc=s["doc"], title=s["title"], section=s["section"], text=s["passage"])
        for s in sources
    ]
    assert fake_anthropic.calls == [
        {
            "model": RAG.llm.model,
            "max_tokens": RAG.llm.max_tokens,
            "betas": [FALLBACK_BETA],
            "fallbacks": FALLBACKS,
            "output_config": {"effort": RAG.llm.effort},
            "system": SYSTEM_PROMPT,
            "messages": [{"role": "user", "content": build_user_message(QUESTION, passages)}],
        }
    ]

    # Interface : réponse rédigée, modèle nommé, aucun avertissement, sources dépliables
    assert result["mode"] == MODE_GENERATIVE and result["notice"] is None
    assert result["answer"] == GENERATED_ANSWER and result["llm_model"] == RAG.llm.model
    answer_markdown(at, GENERATED_ANSWER)
    assert GENERATIVE_LABEL.format(model=RAG.llm.model) in messages(at.main.caption)
    assert EXTRACTIVE_LABEL not in messages(at.main.caption)
    assert not at.main.warning
    assert_sources_rendered(at, sources)

    # Question avec une référence de commande : non envoyée, réponse extractive, avertissement
    ask_in_ui(at, PERSONAL_QUESTION)
    assert_no_error(at)
    assert len(fake_anthropic.calls) == 1
    result = at.session_state["last_assistant_answer"]["result"]
    assert result["mode"] == MODE_EXTRACTIVE and result["llm_model"] is None
    assert result["notice"] == PERSONAL_DATA_NOTICE
    assert result["sources"] and result["sources"][0]["doc"] == EXPECTED_DOC
    assert messages(at.main.warning) == PERSONAL_DATA_NOTICE
    assert EXTRACTIVE_LABEL in messages(at.main.caption)
    assert_sources_rendered(at, result["sources"])

    # La fausse clé n'apparaît nulle part ; la question n'est jamais journalisée
    rendered = everything_rendered(at)
    assert FAKE_LLM_KEY not in rendered and TEST_API_KEY not in rendered
    log_text = request_log(tmp_path / "logs")
    for secret in (FAKE_LLM_KEY, TEST_API_KEY, "surclasser", "CMD-2018-0042"):
        assert secret not in log_text
    assert FAKE_LLM_KEY not in caplog.text
    assert QUESTION not in caplog.text and PERSONAL_QUESTION not in caplog.text
    assert FAKE_LLM_KEY not in repr(api.app.state.assistant)
