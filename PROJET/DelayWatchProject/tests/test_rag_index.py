"""Tests de l'index de l'assistant procédures (phase 7).

Documents fictifs de ``data/rag_docs/``, découpage en passages, construction et relecture de
l'index (``tmp_path``), recherche (bon document en tête, accents, morphologie), calibration de
``rag.min_score``, index corrompu ou absent, ligne de commande, et backend « embeddings » avec
des modules ``sentence_transformers`` et ``faiss`` **factices** (les vrais paquets de l'extra
``rag`` ne sont pas installés dans l'environnement de test). Aucun accès réseau.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
import types
import zlib
from collections.abc import Callable, Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pytest
import yaml
from pydantic import ValidationError

from delaywatch.config import (
    PROJECT_ROOT,
    RagParams,
    Settings,
    get_params,
    get_settings,
    load_params,
)
from delaywatch.rag import index as rag_index
from delaywatch.rag.index import (
    CHUNKS_FILE,
    EMBEDDINGS_MISSING,
    FAISS_FILE,
    MANIFEST_FILE,
    TFIDF_FILE,
    Chunk,
    Document,
    RagIndex,
    RagIndexError,
    build_index,
    chunk_document,
    load_documents,
    load_index,
    main,
    searchable_text,
)
from tests.conftest import write_tmp_params

PARAMS = load_params(PROJECT_ROOT / "params.yaml")
RAG = PARAMS.rag
DOCS_DIR = PARAMS.resolve(RAG.docs_dir)
SUBPROCESS_TIMEOUT = 120

#: Questions sur les procédures et document attendu en tête (jeu de calibration de
#: ``rag.min_score`` : sans accents, variantes morphologiques, questions courtes).
IN_SCOPE_QUESTIONS: list[tuple[str, str]] = [
    ("Comment rembourser les frais de port ?", "remboursement-frais-de-port.md"),
    (
        "Le client a droit au remboursement si sa commande est livree avec deux jours de retard "
        "en Standard Class ?",
        "remboursement-frais-de-port.md",
    ),
    ("Combien de temps pour être remboursé ?", "remboursement-frais-de-port.md"),
    ("Que faire si le client conteste le refus ?", "remboursement-frais-de-port.md"),
    ("Quand faut-il surclasser une commande en First Class ?", "surclassement-expedition.md"),
    (
        "Quel est le plafond du surcout pour un surclassement sans accord ?",
        "surclassement-expedition.md",
    ),
    ("Quel budget pour les surclassements ?", "surclassement-expedition.md"),
    (
        "Comment prioriser une commande dans la file de préparation de l'entrepôt ?",
        "priorisation-entrepot.md",
    ),
    ("A quelle heure part la vague de préparation du matin ?", "priorisation-entrepot.md"),
    ("Le préparateur constate une rupture de stock", "priorisation-entrepot.md"),
    ("Comment prévenir un client d'un retard de livraison ?", "notification-client.md"),
    (
        "Peut-on indiquer la probabilité de retard dans le message envoyé au client ?",
        "notification-client.md",
    ),
    ("Peut-on envoyer un SMS la nuit ?", "notification-client.md"),
    (
        "Que présente le responsable transport lors de la revue hebdomadaire ?",
        "retards-par-marche.md",
    ),
    ("Que faire pendant le Nouvel An lunaire en Pacific Asia ?", "retards-par-marche.md"),
    ("Mon colis est bloqué en douane en Afrique", "retards-par-marche.md"),
    ("Qui préside le comité logistique ?", "retards-par-marche.md"),
    ("Quand déclencher une escalade de niveau 3 ?", "escalade.md"),
    ("Qui réunit la cellule de crise ?", "escalade.md"),
    ("Que contient le journal d'escalade ?", "escalade.md"),
    ("Comment lire une alerte DelayWatch ?", "utilisation-des-alertes.md"),
    ("Peut-on faire confiance aux scores de la variante B ?", "utilisation-des-alertes.md"),
    ("Pourquoi la variante B est-elle surestimée ?", "utilisation-des-alertes.md"),
    ("Qui décide de l'action à mener ?", "utilisation-des-alertes.md"),
    (
        "Puis-je mettre l'adresse e-mail du client dans un ticket ?",
        "confidentialite-donnees-client.md",
    ),
    ("Que faire en cas d'incident de confidentialité ?", "confidentialite-donnees-client.md"),
]

#: Questions hors sujet : leur meilleur passage doit rester sous ``rag.min_score``.
OUT_OF_SCOPE_QUESTIONS: list[str] = [
    "Quel temps fera-t-il demain à Lyon ?",
    "Qui a gagné le match de football hier soir ?",
    "Donne-moi une recette de tarte aux pommes.",
    "Quelle est la capitale de l'Australie ?",
    "Comment installer Python sur mon ordinateur ?",
    "Combien de calories contient une banane ?",
    "Raconte-moi une blague drôle.",
    "Quels films sortent au cinéma cette semaine ?",
    "Quel est le prix d'un billet de train pour Marseille ?",
    "Comment cuisiner des pâtes à la carbonara ?",
    "Quand a lieu la prochaine coupe du monde de rugby ?",
    "Peux-tu traduire cette phrase en anglais ?",
    "Quelle est la meilleure série à regarder ce soir ?",
    "Comment soigner un rhume rapidement ?",
]

SYNTHETIC_DOC = (
    "# Procédure de test\n"
    "\n"
    "> **Document fictif** — rédigé pour les tests.\n"
    "\n"
    "Introduction avant la première section.\n"
    "\n"
    "## Courte\n"
    "\n"
    "Un **deux** trois.\n"
    "\n"
    "## Vide\n"
    "\n"
    "## Longue\n"
    "\n" + " ".join(f"mot{i}" for i in range(1, 26)) + "\n"
)


def write_doc(folder: Path, name: str, text: str) -> Path:
    """Écrit un document Markdown de test (UTF-8)."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Any], RagIndex]:
    """Index TF-IDF des vraies procédures, construit une fois pour le module."""
    out_dir = tmp_path_factory.mktemp("rag") / "rag_index"
    manifest = build_index(DOCS_DIR, out_dir, RAG)
    return out_dir, manifest, load_index(out_dir)


@pytest.fixture()
def index_copy(built: tuple[Path, dict[str, Any], RagIndex], tmp_path: Path) -> Path:
    """Copie modifiable de l'index construit."""
    return Path(shutil.copytree(built[0], tmp_path / "copie"))


# ---------------------------------------------------------------------------
# Documents fictifs
# ---------------------------------------------------------------------------


def doc_paths() -> list[Path]:
    return sorted(DOCS_DIR.glob("*.md"))


def sections_of(text: str) -> list[tuple[str, str]]:
    """Sections ``## `` (titre, corps) d'un document."""
    parts = re.split(r"(?m)^## ", text)[1:]
    return [(part.partition("\n")[0].strip(), part.partition("\n")[2]) for part in parts]


def test_docs_folder_has_fictional_markdown_documents() -> None:
    paths = doc_paths()
    assert 6 <= len(paths) <= 10
    assert (DOCS_DIR / ".gitkeep").exists()
    for path in paths:
        assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*\.md", path.name), path.name
    names = " ".join(path.name for path in paths)
    for topic in ("surclassement", "priorisation", "notification", "retards", "remboursement",
                  "escalade"):
        assert topic in names


@pytest.mark.parametrize("path", doc_paths(), ids=lambda path: path.name)
def test_document_is_marked_fictional_and_structured(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    assert lines[0].startswith("# ") and len(lines[0]) > 3
    notice = next(line for line in lines[1:] if line.strip())
    assert notice.startswith(">") and "Document fictif" in notice
    sections = sections_of(text)
    assert len(sections) >= 4
    for title, body in sections:
        assert 40 <= len(body.split()) <= 150, (title, len(body.split()))


@pytest.mark.parametrize("path", doc_paths(), ids=lambda path: path.name)
def test_document_contains_no_contact_data_url_or_metric(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    assert not re.search(r"[\w.+-]+@[\w-]+\.\w+", text)  # adresse e-mail
    assert not re.search(r"https?://|www\.", text, flags=re.IGNORECASE)  # URL
    assert not re.search(r"(?:\+?\d[\s.-]?){8,}", text)  # numéro de téléphone
    assert not re.search(r"\b(?:F1|AUC|ROC|MAE|RMSE)\b", text)  # aucune métrique de modèle


def test_documents_respect_the_project_rules() -> None:
    texts = {path.name: path.read_text(encoding="utf-8") for path in doc_paths()}
    alerts = texts["utilisation-des-alertes.md"]
    assert "seuil opérationnel affiché par DelayWatch" in alerts
    assert "variante B" in alerts and "surestimés" in alerts
    assert "ne décide jamais" in alerts
    markets = texts["retards-par-marche.md"]
    for market in ("Africa", "Europe", "LATAM", "Pacific Asia", "USCA"):
        assert market in markets
    upgrade = texts["surclassement-expedition.md"]
    for mode in ("Standard Class", "Second Class", "First Class", "Same Day"):
        assert mode in upgrade


# ---------------------------------------------------------------------------
# Lecture des documents
# ---------------------------------------------------------------------------


def test_load_documents_sorted_with_titles() -> None:
    documents = load_documents(DOCS_DIR)
    assert [d.name for d in documents] == [p.name for p in doc_paths()]
    by_name = {d.name: d for d in documents}
    assert by_name["escalade.md"].title == "Escalade des retards critiques"
    assert by_name["escalade.md"].text == (DOCS_DIR / "escalade.md").read_bytes().decode("utf-8")


def test_crlf_documents_give_the_same_chunks(tmp_path: Path) -> None:
    """Fins de ligne Windows (extraction Git avec ``core.autocrlf``) : mêmes passages."""
    (tmp_path / "crlf.md").write_bytes(SYNTHETIC_DOC.replace("\n", "\r\n").encode("utf-8"))
    (document,) = load_documents(tmp_path)
    lf = Document(name="crlf.md", title="Procédure de test", text=SYNTHETIC_DOC)
    assert document.title == "Procédure de test"
    assert chunk_document(document, 10, 3) == chunk_document(lf, 10, 3)


def test_load_documents_accepts_bom_and_ignores_other_files(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("pas un document", encoding="utf-8")
    (tmp_path / "a.md").write_bytes("\ufeff# Titre BOM\n\n> Document fictif\n".encode())
    documents = load_documents(tmp_path)
    assert [(d.name, d.title) for d in documents] == [("a.md", "Titre BOM")]


def test_load_documents_errors(tmp_path: Path) -> None:
    with pytest.raises(RagIndexError, match="dossier des procédures introuvable"):
        load_documents(tmp_path / "absent")
    empty = tmp_path / "vide"
    empty.mkdir()
    (empty / ".gitkeep").write_text("", encoding="utf-8")
    with pytest.raises(RagIndexError, match=r"aucun document Markdown \(\*\.md\)"):
        load_documents(empty)
    unmarked = write_doc(tmp_path / "reel", "vrai.md", "# Procédure réelle\n\n## Objet\n\nTexte.\n")
    with pytest.raises(RagIndexError, match="Document fictif"):
        load_documents(unmarked.parent)
    latin1 = tmp_path / "latin1"
    latin1.mkdir()
    (latin1 / "doc.md").write_bytes("# Délai\n\n> Document fictif\n".encode("latin-1"))
    with pytest.raises(RagIndexError, match="encodage UTF-8 attendu"):
        load_documents(latin1)


# ---------------------------------------------------------------------------
# Découpage en passages
# ---------------------------------------------------------------------------


def synthetic_document() -> Document:
    return Document(name="test.md", title="Procédure de test", text=SYNTHETIC_DOC)


def test_chunking_sections_preamble_and_empty_sections() -> None:
    chunks = chunk_document(synthetic_document(), max_words=10, overlap_words=3)
    assert chunks[0] == Chunk("test.md", "Procédure de test", None, "Introduction avant la "
                              "première section.")
    assert chunks[1] == Chunk("test.md", "Procédure de test", "Courte", "Un deux trois.")
    assert [c.section for c in chunks].count("Vide") == 0
    assert all(c.text.strip() for c in chunks)
    assert not any("fictif" in c.text.lower() or c.text.startswith("#") for c in chunks)


def test_chunking_windows_respect_max_words_and_overlap() -> None:
    long_chunks = [
        c for c in chunk_document(synthetic_document(), max_words=10, overlap_words=3)
        if c.section == "Longue"
    ]
    windows = [c.text.split() for c in long_chunks]
    assert windows[0] == [f"mot{i}" for i in range(1, 11)]
    assert windows[-1][-1] == "mot25"
    assert all(len(words) <= 10 for words in windows)
    for previous, current in zip(windows, windows[1:], strict=False):
        assert previous[-3:] == current[:3]
    covered = {word for words in windows for word in words}
    assert covered == {f"mot{i}" for i in range(1, 26)}


def test_chunking_without_overlap_covers_each_word_once() -> None:
    chunks = chunk_document(synthetic_document(), max_words=10, overlap_words=0)
    words = [w for c in chunks if c.section == "Longue" for w in c.text.split()]
    assert words == [f"mot{i}" for i in range(1, 26)]


@pytest.mark.parametrize(("max_words", "overlap"), [(0, 0), (10, 10), (10, 12), (10, -1)])
def test_chunking_rejects_invalid_sizes(max_words: int, overlap: int) -> None:
    with pytest.raises(ValueError, match="Découpage invalide"):
        chunk_document(synthetic_document(), max_words, overlap)


def test_chunking_recognises_indented_headings(tmp_path: Path) -> None:
    """Titres Markdown indentés (1 à 3 espaces, CommonMark) : reconnus pour le titre du
    document comme pour les sections, jamais recopiés dans un passage."""
    write_doc(
        tmp_path,
        "indente.md",
        "  # Titre indenté\n\n> Document fictif\n\nIntroduction.\n\n"
        "   ## Objet\n\nTexte de l'objet.\n",
    )
    (document,) = load_documents(tmp_path)
    assert document.title == "Titre indenté"
    assert chunk_document(document, 10, 3) == [
        Chunk("indente.md", "Titre indenté", None, "Introduction."),
        Chunk("indente.md", "Titre indenté", "Objet", "Texte de l'objet."),
    ]


def test_chunking_ignores_leading_front_matter(tmp_path: Path) -> None:
    """En-tête YAML (« front matter ») en tête de document, après un BOM et des lignes
    vides : ignoré pour le titre (un commentaire YAML « # … » n'est pas un titre) et absent
    des passages."""
    text = (
        "\ufeff\n---\n# commentaire YAML, pas un titre\nauteur: équipe logistique\n---\n"
        "# Titre réel\n\n> Document fictif\n\n## Objet\n\nTexte de l'objet.\n"
    )
    (tmp_path / "entete.md").write_bytes(text.encode("utf-8"))
    (document,) = load_documents(tmp_path)
    assert document.title == "Titre réel"
    assert chunk_document(document, 10, 3) == [
        Chunk("entete.md", "Titre réel", "Objet", "Texte de l'objet."),
    ]


def test_chunking_keeps_rules_that_are_not_a_leading_front_matter(tmp_path: Path) -> None:
    """Seul un bloc ``---`` fermé qui ouvre le document est un en-tête YAML : un bloc plus
    loin, ou un ``---`` jamais refermé, reste dans le texte."""
    write_doc(
        tmp_path,
        "a-milieu.md",
        "# Titre\n\n> Document fictif\n\n---\nclé: valeur\n---\n\n## Objet\n\nTexte.\n",
    )
    write_doc(tmp_path, "b-ouvert.md", "---\n# Titre\n\n> Document fictif\n\n## Objet\n\nTexte.\n")
    middle, unclosed = load_documents(tmp_path)
    assert middle.title == unclosed.title == "Titre"
    assert [(c.section, c.text) for c in chunk_document(middle, 10, 3)] == [
        (None, "---\nclé: valeur\n---"),
        ("Objet", "Texte."),
    ]
    assert [(c.section, c.text) for c in chunk_document(unclosed, 10, 3)] == [
        (None, "---"),
        ("Objet", "Texte."),
    ]


def test_real_documents_chunks() -> None:
    for document in load_documents(DOCS_DIR):
        chunks = chunk_document(document, RAG.chunk_max_words, RAG.chunk_overlap_words)
        assert chunks
        for chunk in chunks:
            assert chunk.doc == document.name and chunk.title == document.title
            assert chunk.section  # pas de texte avant la première section
            assert 0 < len(chunk.text.split()) <= RAG.chunk_max_words
            assert "**" not in chunk.text and "document fictif" not in chunk.text.lower()
    # les retours à la ligne des listes sont conservés dans les passages
    escalade = next(d for d in load_documents(DOCS_DIR) if d.name == "escalade.md")
    levels = next(
        c for c in chunk_document(escalade, 120, 20) if c.section == "Niveaux d'escalade"
    )
    assert levels.text.count("\n") == 2 and levels.text.startswith("- Niveau 1 :")


def test_searchable_text_combines_title_section_and_text() -> None:
    chunk = Chunk("a.md", "Titre", "Section", "Texte")
    assert searchable_text(chunk) == "Titre\nSection\nTexte"
    assert searchable_text(Chunk("a.md", "Titre", None, "Texte")) == "Titre\nTexte"
    assert chunk.to_dict() == {"doc": "a.md", "title": "Titre", "section": "Section",
                               "text": "Texte"}


# ---------------------------------------------------------------------------
# Construction et relecture
# ---------------------------------------------------------------------------


def test_build_writes_files_and_manifest(built: tuple[Path, dict[str, Any], RagIndex]) -> None:
    out_dir, manifest, _ = built
    assert {p.name for p in out_dir.iterdir()} == {CHUNKS_FILE, MANIFEST_FILE, TFIDF_FILE}
    on_disk = json.loads((out_dir / MANIFEST_FILE).read_text(encoding="utf-8"))
    assert on_disk == manifest
    assert datetime.fromisoformat(manifest["created_at"]).utcoffset() is not None
    assert manifest["backend"] == "tfidf"
    assert manifest["n_documents"] == len(doc_paths())
    assert manifest["documents"] == {
        p.name: hashlib.md5(p.read_bytes(), usedforsecurity=False).hexdigest()
        for p in doc_paths()
    }
    assert manifest["chunk_max_words"] == RAG.chunk_max_words
    assert manifest["chunk_overlap_words"] == RAG.chunk_overlap_words
    assert "embedding_model" not in manifest
    chunks = json.loads((out_dir / CHUNKS_FILE).read_text(encoding="utf-8"))
    assert len(chunks) == manifest["n_chunks"] > manifest["n_documents"]


def test_load_index_round_trip(built: tuple[Path, dict[str, Any], RagIndex]) -> None:
    _, manifest, index = built
    expected = [
        chunk
        for document in load_documents(DOCS_DIR)
        for chunk in chunk_document(document, RAG.chunk_max_words, RAG.chunk_overlap_words)
    ]
    assert index.chunks == expected
    assert index.manifest == manifest
    assert index.backend == "tfidf"
    assert repr(index) == f"RagIndex(backend='tfidf', n_chunks={len(expected)})"


def test_build_creates_nested_out_dir_and_rejects_a_file(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    write_doc(docs, "a.md", SYNTHETIC_DOC)
    nested = tmp_path / "x" / "y" / "index"
    assert build_index(docs, nested, RAG)["n_chunks"] == 3  # préambule, Courte, Longue
    blocker = tmp_path / "fichier"
    blocker.write_text("", encoding="utf-8")
    with pytest.raises(RagIndexError, match="écriture de l'index impossible"):
        build_index(docs, blocker, RAG)


def test_build_rejects_document_without_passage(tmp_path: Path) -> None:
    write_doc(tmp_path, "vide.md", "# Vide\n\n> **Document fictif**\n\n## Objet\n\n")
    with pytest.raises(RagIndexError, match="vide.md ne contient aucun passage"):
        build_index(tmp_path, tmp_path / "index", RAG)


def test_tfidf_file_references_the_importable_module(built: tuple[Path, Any, Any]) -> None:
    """Les fonctions d'analyse sérialisées pointent vers ``delaywatch.rag.index`` (jamais
    ``__main__``) : l'API peut relire un index construit en ligne de commande."""
    payload = joblib.load(built[0] / TFIDF_FILE)
    words = dict(payload["vectorizer"].transformer_list)[rag_index.WORDS]
    assert words.analyzer.__module__ == "delaywatch.rag.index"
    assert payload["matrix"].shape[0] == built[1]["n_chunks"]


# ---------------------------------------------------------------------------
# Recherche et calibration
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("question", "expected_doc"), IN_SCOPE_QUESTIONS)
def test_known_question_ranks_expected_document_first(
    built: tuple[Path, Any, RagIndex], question: str, expected_doc: str
) -> None:
    hits = built[2].search(question, RAG.top_k)
    assert hits and hits[0][0].doc == expected_doc
    assert hits[0][1] >= RAG.min_score


@pytest.mark.parametrize("question", OUT_OF_SCOPE_QUESTIONS)
def test_out_of_scope_question_scores_below_min_score(
    built: tuple[Path, Any, RagIndex], question: str
) -> None:
    hits = built[2].search(question, RAG.top_k)
    assert not hits or hits[0][1] < RAG.min_score


def test_calibration_sets_are_large_enough() -> None:
    assert len(IN_SCOPE_QUESTIONS) >= 10 and len(OUT_OF_SCOPE_QUESTIONS) >= 5
    assert len({doc for _, doc in IN_SCOPE_QUESTIONS}) == len(doc_paths())


def test_search_ignores_accents_and_case(built: tuple[Path, Any, RagIndex]) -> None:
    index = built[2]
    accented = index.search("Comment prévenir un client d'un retard de livraison ?", 3)
    plain = index.search("COMMENT PREVENIR UN CLIENT D'UN RETARD DE LIVRAISON", 3)
    assert [c for c, _ in accented] == [c for c, _ in plain]
    for (_, first), (_, second) in zip(accented, plain, strict=True):
        assert first == pytest.approx(second)


def test_search_matches_morphological_variants(built: tuple[Path, Any, RagIndex]) -> None:
    index = built[2]
    for question in (
        "rembourser les frais de port",
        "remboursement des frais de port",
        "frais de port remboursés",
    ):
        assert index.search(question, 1)[0][0].doc == "remboursement-frais-de-port.md"


def test_search_results_sorted_bounded_and_limited(built: tuple[Path, Any, RagIndex]) -> None:
    index = built[2]
    hits = index.search("surclassement First Class budget du marché", 5)
    scores = [score for _, score in hits]
    assert len(hits) == 5
    assert scores == sorted(scores, reverse=True)
    assert all(0.0 < score <= 1.0 for score in scores)
    assert len(index.search("surclassement", 1)) == 1
    assert index.search("surclassement", 0) == []
    assert index.search("   ", 3) == []
    assert index.search("le la les de des et", 3) == []  # mots vides seulement : aucun score


def test_search_exact_passage_scores_one(built: tuple[Path, Any, RagIndex]) -> None:
    index = built[2]
    chunk = index.chunks[5]
    hit, score = index.search(searchable_text(chunk), 1)[0]
    assert hit == chunk
    assert score == pytest.approx(1.0)


def test_search_ties_broken_by_chunk_order(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    for name in ("b.md", "a.md"):
        write_doc(docs, name, SYNTHETIC_DOC)
    build_index(docs, tmp_path / "index", RAG)
    hits = load_index(tmp_path / "index").search("Un deux trois", 2)
    assert [(c.doc, c.section) for c, _ in hits] == [("a.md", "Courte"), ("b.md", "Courte")]
    assert hits[0][1] == pytest.approx(hits[1][1])


def test_search_clips_scores_and_drops_null_scores() -> None:
    chunks = [Chunk("d.md", "T", None, f"texte {i}") for i in range(4)]
    scores = np.array([-0.5, 1.2, 0.3, np.nan])
    index = RagIndex(chunks, {"backend": "tfidf"}, lambda question: scores)
    assert index.search("question", 4) == [(chunks[1], 1.0), (chunks[2], 0.3)]
    broken = RagIndex(chunks, {"backend": "tfidf"}, lambda question: np.zeros(2))
    with pytest.raises(RagIndexError, match="index incohérent"):
        broken.search("question", 1)


# ---------------------------------------------------------------------------
# Index absent ou corrompu
# ---------------------------------------------------------------------------


def edit_json(path: Path, change: Callable[[Any], Any]) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps(change(data)), encoding="utf-8")


def test_load_index_missing(tmp_path: Path) -> None:
    with pytest.raises(RagIndexError, match="index des procédures introuvable"):
        load_index(tmp_path / "absent")
    with pytest.raises(RagIndexError, match="python -m delaywatch.rag.index"):
        load_index(tmp_path)


def test_load_index_missing_files(index_copy: Path) -> None:
    (index_copy / TFIDF_FILE).unlink()
    with pytest.raises(RagIndexError, match=f"fichier {TFIDF_FILE} absent"):
        load_index(index_copy)
    (index_copy / CHUNKS_FILE).unlink()
    with pytest.raises(RagIndexError, match=f"fichier {CHUNKS_FILE} absent"):
        load_index(index_copy)


@pytest.mark.parametrize(
    ("target", "content", "message"),
    [
        (MANIFEST_FILE, b"{pas du json", "illisible ou corrompu"),
        (MANIFEST_FILE, b"\xff\xfe\x00", "illisible ou corrompu"),
        (MANIFEST_FILE, b"[]", "manifeste manifest.json invalide"),
        (CHUNKS_FILE, b"{}", "fichier chunks.json invalide"),
        (CHUNKS_FILE, b'[{"doc": "a.md"}]', "fichier chunks.json invalide"),
        (TFIDF_FILE, b"pas un pickle", "tfidf.joblib illisible ou corrompu"),
    ],
)
def test_load_index_corrupt_files(
    index_copy: Path, target: str, content: bytes, message: str
) -> None:
    (index_copy / target).write_bytes(content)
    with pytest.raises(RagIndexError, match=message):
        load_index(index_copy)


@pytest.mark.parametrize("target", [MANIFEST_FILE, CHUNKS_FILE])
@pytest.mark.parametrize("nesting", ["[", "{\"a\": "], ids=["liste", "objet"])
def test_load_index_deeply_nested_json(index_copy: Path, target: str, nesting: str) -> None:
    """JSON imbriqué trop profondément (``RecursionError`` du décodeur) : même erreur qu'un
    fichier corrompu."""
    (index_copy / target).write_text(nesting * 100_000, encoding="utf-8")
    with pytest.raises(RagIndexError, match=f"{target} illisible ou corrompu"):
        load_index(index_copy)


@pytest.mark.parametrize(
    "change",
    [
        lambda m: {**m, "backend": "bm25"},
        lambda m: {**m, "backend": ["tfidf"]},  # valeur non hachable
        lambda m: {**m, "backend": {"tfidf": 1}},
        lambda m: {k: v for k, v in m.items() if k != "backend"},
        lambda m: {**m, "n_chunks": 0},
        lambda m: {**m, "n_chunks": True},
        lambda m: {**m, "n_chunks": str(m["n_chunks"])},
        lambda m: {**m, "n_chunks": float(m["n_chunks"])},
        lambda m: {**m, "n_chunks": [m["n_chunks"]]},
        lambda m: {k: v for k, v in m.items() if k != "n_chunks"},
        lambda m: {**m, "backend": "embeddings"},  # sans embedding_model
        lambda m: {**m, "backend": "embeddings", "embedding_model": ["modele"]},
        lambda m: m["backend"],  # chaîne au lieu d'un objet
    ],
)
def test_load_index_invalid_manifest(index_copy: Path, change: Callable[[Any], Any]) -> None:
    edit_json(index_copy / MANIFEST_FILE, change)
    with pytest.raises(RagIndexError, match="manifeste manifest.json invalide"):
        load_index(index_copy)


@pytest.mark.parametrize(
    "change",
    [
        lambda chunks: [1] * len(chunks),  # entrées qui ne sont pas des objets
        lambda chunks: [[chunk] for chunk in chunks],
        lambda chunks: [None] * len(chunks),
        lambda chunks: [{k: v for k, v in chunks[0].items() if k != "title"}, *chunks[1:]],
        lambda chunks: [{**chunks[0], "doc": ["a.md"]}, *chunks[1:]],
        lambda chunks: [{**chunks[0], "section": ["Objet"]}, *chunks[1:]],
        lambda chunks: [{**chunks[0], "text": {"a": 1}}, *chunks[1:]],
        lambda chunks: [{**chunks[0], "text": "   "}, *chunks[1:]],
    ],
)
def test_load_index_invalid_chunks(index_copy: Path, change: Callable[[Any], Any]) -> None:
    edit_json(index_copy / CHUNKS_FILE, change)
    with pytest.raises(RagIndexError, match="fichier chunks.json invalide"):
        load_index(index_copy)


def test_load_index_count_mismatch(index_copy: Path) -> None:
    edit_json(index_copy / MANIFEST_FILE, lambda m: {**m, "n_chunks": m["n_chunks"] + 1})
    with pytest.raises(RagIndexError, match="index incohérent"):
        load_index(index_copy)


def test_load_index_matrix_mismatch(index_copy: Path) -> None:
    edit_json(index_copy / CHUNKS_FILE, lambda chunks: chunks[:-1])
    edit_json(index_copy / MANIFEST_FILE, lambda m: {**m, "n_chunks": m["n_chunks"] - 1})
    with pytest.raises(RagIndexError, match=f"{TFIDF_FILE} ne correspond pas"):
        load_index(index_copy)


def test_load_index_rejects_unexpected_pickle_content(index_copy: Path) -> None:
    joblib.dump({"vectorizer": "texte", "matrix": [[1.0]]}, index_copy / TFIDF_FILE)
    with pytest.raises(RagIndexError, match="illisible ou corrompu"):
        load_index(index_copy)


# ---------------------------------------------------------------------------
# Ligne de commande
# ---------------------------------------------------------------------------


def test_cli_builds_index(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out_dir = tmp_path / "index"
    assert main(["--docs", str(DOCS_DIR), "--out", str(out_dir)]) == 0
    stdout = capsys.readouterr().out
    assert "Index des procédures construit (backend : tfidf)." in stdout
    assert f"Documents indexés : {len(doc_paths())}" in stdout
    assert "Passages : " in stdout and f"Dossier de l'index : {out_dir}" in stdout
    assert load_index(out_dir).search("frais de port", 1)


@pytest.fixture()
def tmp_params(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """``params.yaml`` temporaire (modèles dans ``tmp_path``, vraies procédures) activé via
    ``DELAYWATCH_PARAMS`` ; cache des paramètres vidé avant et après."""
    params_file = write_tmp_params(tmp_path)
    raw = yaml.safe_load(params_file.read_text(encoding="utf-8"))
    raw["rag"]["docs_dir"] = str(DOCS_DIR)
    params_file.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
    monkeypatch.setenv("DELAYWATCH_PARAMS", str(params_file))
    get_params.cache_clear()
    yield params_file
    get_params.cache_clear()


def test_cli_uses_params_defaults(tmp_params: Path, tmp_path: Path,
                                  capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == 0
    out_dir = tmp_path / "models" / RAG.index_subdir
    assert (out_dir / MANIFEST_FILE).is_file()
    assert str(out_dir) in capsys.readouterr().out


def test_cli_missing_docs_exit_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--docs", str(tmp_path / "absent"), "--out", str(tmp_path / "i")]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith(
        "python -m delaywatch.rag.index : erreur : dossier des procédures introuvable"
    )
    assert "Traceback" not in captured.err


def test_cli_invalid_params_exit_2(tmp_params: Path, capsys: pytest.CaptureFixture[str]) -> None:
    raw = yaml.safe_load(tmp_params.read_text(encoding="utf-8"))
    raw["rag"]["chunk_overlap_words"] = raw["rag"]["chunk_max_words"]
    tmp_params.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
    get_params.cache_clear()
    assert main([]) == 2
    assert "paramètres du projet illisibles ou invalides" in capsys.readouterr().err


def test_cli_help_and_unknown_option(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0
    stdout = capsys.readouterr().out
    assert "Utilisation : python -m delaywatch.rag.index" in stdout
    assert "--docs" in stdout and "--out" in stdout
    with pytest.raises(SystemExit) as exc:
        main(["--inconnue"])
    assert exc.value.code == 2
    assert "arguments non reconnus" in capsys.readouterr().err


def test_python_m_builds_an_index_readable_in_process(tmp_path: Path) -> None:
    """``python -m delaywatch.rag.index`` (module ``__main__``) écrit un index relisible
    ailleurs : les fonctions d'analyse sont sérialisées sous leur nom importable."""
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("DELAYWATCH_")}
    env["DELAYWATCH_PROJECT_ROOT"] = str(PROJECT_ROOT)
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in (str(PROJECT_ROOT), os.environ.get("PYTHONPATH", "")) if p
    )
    out_dir = tmp_path / "index"
    result = subprocess.run(
        [sys.executable, "-m", "delaywatch.rag.index", "--docs", str(DOCS_DIR),
         "--out", str(out_dir)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
        cwd=tmp_path,
        env=env,
        timeout=SUBPROCESS_TIMEOUT,
    )
    assert result.returncode == 0, result.stderr
    assert "Index des procédures construit" in result.stdout
    hits = load_index(out_dir).search("Comment rembourser les frais de port ?", 1)
    assert hits[0][0].doc == "remboursement-frais-de-port.md"


# ---------------------------------------------------------------------------
# Backend « embeddings » (modules factices)
# ---------------------------------------------------------------------------

FAKE_DIM = 64


@pytest.fixture()
def fake_embeddings(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[Any]]:
    """Modules ``sentence_transformers`` et ``faiss`` factices injectés dans ``sys.modules`` ;
    retourne le journal des appels (modèles chargés, textes encodés)."""
    calls: dict[str, list[Any]] = {"models": [], "encoded": []}

    class FakeSentenceTransformer:
        def __init__(self, model_name: str) -> None:
            calls["models"].append(model_name)

        def encode(
            self, texts: list[str], normalize_embeddings: bool = False,
            convert_to_numpy: bool = False,
        ) -> np.ndarray:
            assert normalize_embeddings is True and convert_to_numpy is True
            calls["encoded"].append(list(texts))
            vectors = np.zeros((len(texts), FAKE_DIM))
            for row, text in enumerate(texts):
                for token in rag_index.normalize_text(text).split():
                    vectors[row, zlib.crc32(token.encode("utf-8")) % FAKE_DIM] += 1.0
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            return vectors / np.where(norms == 0, 1.0, norms)  # float64 : converti en float32

    class FakeIndexFlatIP:
        def __init__(self, dim: int) -> None:
            self.vectors = np.zeros((0, dim), dtype=np.float32)

        @property
        def ntotal(self) -> int:
            return int(self.vectors.shape[0])

        def add(self, vectors: np.ndarray) -> None:
            assert vectors.dtype == np.float32 and vectors.flags["C_CONTIGUOUS"]
            self.vectors = np.vstack([self.vectors, vectors])

        def search(self, query: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
            assert query.dtype == np.float32
            scores = query @ self.vectors.T
            order = np.argsort(-scores, axis=1, kind="stable")[:, :k]
            return np.take_along_axis(scores, order, axis=1), order

    def write_index(index: FakeIndexFlatIP, path: str) -> None:
        assert isinstance(path, str)
        with open(path, "wb") as fh:
            np.save(fh, index.vectors)

    def read_index(path: str) -> FakeIndexFlatIP:
        with open(path, "rb") as fh:
            vectors = np.load(fh)
        index = FakeIndexFlatIP(vectors.shape[1])
        index.add(vectors)
        return index

    sentence_transformers = types.ModuleType("sentence_transformers")
    sentence_transformers.SentenceTransformer = FakeSentenceTransformer  # type: ignore[attr-defined]
    faiss = types.ModuleType("faiss")
    faiss.IndexFlatIP = FakeIndexFlatIP  # type: ignore[attr-defined]
    faiss.write_index = write_index  # type: ignore[attr-defined]
    faiss.read_index = read_index  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", sentence_transformers)
    monkeypatch.setitem(sys.modules, "faiss", faiss)
    return calls


def embeddings_params(model: str = "modele-factice") -> RagParams:
    return RAG.model_copy(update={"backend": "embeddings", "embedding_model": model})


def test_embeddings_build_and_load(
    fake_embeddings: dict[str, list[Any]], index_copy: Path
) -> None:
    manifest = build_index(DOCS_DIR, index_copy, embeddings_params())
    assert manifest["backend"] == "embeddings"
    assert manifest["embedding_model"] == "modele-factice"
    # le fichier de l'ancien index TF-IDF est supprimé
    assert {p.name for p in index_copy.iterdir()} == {CHUNKS_FILE, MANIFEST_FILE, FAISS_FILE}
    assert fake_embeddings["models"] == ["modele-factice"]
    assert len(fake_embeddings["encoded"][0]) == manifest["n_chunks"]

    index = load_index(index_copy)
    assert index.backend == "embeddings"
    assert fake_embeddings["models"] == ["modele-factice", "modele-factice"]  # nom du manifeste
    chunk = index.chunks[3]
    hits = index.search(searchable_text(chunk), 3)
    assert hits[0][0] == chunk and hits[0][1] == pytest.approx(1.0, abs=1e-5)
    scores = [score for _, score in hits]
    assert scores == sorted(scores, reverse=True) and all(0 < s <= 1 for s in scores)


def test_embeddings_corrupt_or_mismatched_index(
    fake_embeddings: dict[str, list[Any]], tmp_path: Path
) -> None:
    out_dir = tmp_path / "index"
    build_index(DOCS_DIR, out_dir, embeddings_params())
    edit_json(out_dir / CHUNKS_FILE, lambda chunks: chunks[:-1])
    edit_json(out_dir / MANIFEST_FILE, lambda m: {**m, "n_chunks": m["n_chunks"] - 1})
    with pytest.raises(RagIndexError, match="vecteurs pour"):
        load_index(out_dir)
    (out_dir / FAISS_FILE).write_bytes(b"pas un index")
    with pytest.raises(RagIndexError, match="index.faiss illisible ou corrompu"):
        load_index(out_dir)
    (out_dir / FAISS_FILE).unlink()
    with pytest.raises(RagIndexError, match="index.faiss absent"):
        load_index(out_dir)


def test_embeddings_model_load_failure(
    fake_embeddings: dict[str, list[Any]], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def broken(model_name: str) -> None:
        raise OSError("téléchargement impossible")

    monkeypatch.setattr(sys.modules["sentence_transformers"], "SentenceTransformer", broken)
    with pytest.raises(RagIndexError, match="« modele-factice » impossible à charger"):
        build_index(DOCS_DIR, tmp_path / "index", embeddings_params())


@pytest.mark.parametrize("missing", ["sentence_transformers", "faiss"])
def test_embeddings_without_extra(
    fake_embeddings: dict[str, list[Any]], monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
    missing: str,
) -> None:
    out_dir = tmp_path / "index"
    build_index(DOCS_DIR, out_dir, embeddings_params())
    monkeypatch.setitem(sys.modules, missing, None)  # import impossible
    with pytest.raises(RagIndexError) as exc:
        build_index(DOCS_DIR, tmp_path / "autre", embeddings_params())
    assert str(exc.value) == EMBEDDINGS_MISSING
    assert 'pip install -e ".[rag]"' in str(exc.value)
    assert not (tmp_path / "autre").exists()  # rien d'écrit
    with pytest.raises(RagIndexError, match="installer l'extra rag"):
        load_index(out_dir)


def test_tfidf_never_imports_the_embedding_packages(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    monkeypatch.setitem(sys.modules, "faiss", None)
    build_index(DOCS_DIR, tmp_path / "index", RAG)
    assert load_index(tmp_path / "index").search("escalade de niveau 3", 1)


# ---------------------------------------------------------------------------
# Configuration, dépendances et pipeline
# ---------------------------------------------------------------------------


def test_real_rag_params() -> None:
    assert RAG.backend == "tfidf"
    assert 0.0 < RAG.min_score < 1.0
    assert RAG.chunk_overlap_words < RAG.chunk_max_words
    assert RAG.llm.model.startswith("claude-")
    assert RAG.llm.effort in {"low", "medium", "high", "xhigh", "max"}


@pytest.mark.parametrize(
    "change",
    [
        {"chunk_overlap_words": 120},
        {"chunk_max_words": 0},
        {"min_score": 1.5},
        {"min_score": -0.1},
        {"top_k": 0},
        {"backend": "bm25"},
        {"index_subdir": "../ailleurs"},
        {"index_subdir": "/absolu"},
        {"answer_timeout_seconds": 0},
        {"inconnu": 1},
        {"llm": {"model": "claude-opus-5-6", "effort": "extreme", "max_tokens": 10,
                 "timeout_seconds": 1, "max_retries": 0}},
        {"llm": {"model": "claude-opus-5-6", "effort": "low", "max_tokens": 0,
                 "timeout_seconds": 1, "max_retries": 0}},
    ],
)
def test_rag_params_validation(change: dict[str, Any]) -> None:
    raw = RAG.model_dump(mode="json")
    raw.update(change)
    with pytest.raises(ValidationError):
        RagParams.model_validate(raw)


def test_params_without_rag_section_rejected(tmp_path: Path) -> None:
    raw = yaml.safe_load((PROJECT_ROOT / "params.yaml").read_text(encoding="utf-8"))
    del raw["rag"]
    bad = tmp_path / "params.yaml"
    bad.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
    with pytest.raises(ValidationError):
        load_params(bad)


def test_conftest_blanks_the_llm_key(tmp_path: Path) -> None:
    """Fixture automatique : ``RAG_LLM_API_KEY`` vide l'emporte sur un fichier ``.env`` ; une
    valeur explicite reste prioritaire (aucune vraie clé n'est jamais lue)."""
    assert os.environ["RAG_LLM_API_KEY"] == ""
    env_file = tmp_path / ".env"
    env_file.write_text("RAG_LLM_API_KEY=cle-factice-du-fichier\n", encoding="utf-8")
    assert Settings(_env_file=env_file).rag_llm_api_key == ""
    assert Settings(_env_file=None, rag_llm_api_key="explicite").rag_llm_api_key == "explicite"


def test_conftest_clears_the_cached_settings() -> None:
    """Fixture automatique : le cache de :func:`get_settings` est vidé autour de chaque test ;
    les réglages relus voient ``RAG_LLM_API_KEY`` vide, jamais une clé mise en cache plus tôt
    (import, test précédent, fichier ``.env``)."""
    assert get_settings.cache_info().currsize == 0
    assert get_settings().rag_llm_api_key == ""


def test_dependencies_declare_anthropic_extras() -> None:
    pyproject = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    extras = pyproject["project"]["optional-dependencies"]
    assert "anthropic>=2.24" in extras["llm"]
    assert "anthropic>=2.24" in extras["dev"]
    assert {"sentence-transformers>=3.0", "faiss-cpu>=1.8"} <= set(extras["rag"])
    requirements = (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    assert "anthropic>=2.24" in requirements
    example = (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8")
    assert "clé d'API Anthropic (Claude)" in example and "\nRAG_LLM_API_KEY=\n" in example


def test_dvc_stage_rag_index() -> None:
    dvc = yaml.safe_load((PROJECT_ROOT / "dvc.yaml").read_text(encoding="utf-8"))
    stage = dvc["stages"]["rag_index"]
    assert stage["cmd"] == "python -m delaywatch.rag.index"
    assert stage["deps"] == ["${rag.docs_dir}", "delaywatch/rag/index.py"]
    assert set(stage["params"]) == {
        "rag.docs_dir", "rag.index_subdir", "rag.backend", "rag.embedding_model",
        "rag.chunk_max_words", "rag.chunk_overlap_words",
    }
    assert stage["outs"] == [{"${paths.models_dir}/${rag.index_subdir}": {"cache": False}}]
