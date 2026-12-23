"""Index de recherche des procédures logistiques fictives (phase 7, assistant procédures).

Étapes :

1. :func:`load_documents` lit les fichiers Markdown (``*.md``, UTF-8) du dossier
   ``rag.docs_dir`` ; chacun doit porter la mention « Document fictif » (seules des
   procédures fictives sont indexées, aucune donnée de commande ni de client) ;
2. :func:`chunk_document` découpe chaque document en passages : une section ``## `` donne un
   passage, ou plusieurs fenêtres de ``rag.chunk_max_words`` mots (recouvrement de
   ``rag.chunk_overlap_words`` mots) si elle est plus longue ;
3. :func:`build_index` vectorise les passages et écrit l'index dans ``models/rag_index/`` :
   ``chunks.json`` (passages), ``manifest.json`` (date, backend, empreintes MD5 des
   documents, paramètres de découpage) et le fichier propre au backend ;
4. :func:`load_index` relit l'index ; :meth:`RagIndex.search` retourne les passages les plus
   proches d'une question avec leur score cosinus, entre 0 et 1.

Backends (``rag.backend`` dans ``params.yaml``) :

- ``tfidf`` (défaut, entièrement hors ligne) : union de deux vectoriseurs TF-IDF. Les
  **mots** sont mis en minuscules, privés de leurs accents et des mots vides du français,
  puis réduits à une racine approximative (« rembourser », « remboursement », « remboursés »
  → « rembours ») ; unigrammes et bigrammes. Les **n-grammes de caractères** (3 à 5, à
  l'intérieur des mots) rattrapent les autres variations morphologiques et les fautes de
  frappe. Les passages sont normalisés en L2 ; le score est le cosinus entre la question et
  le passage, où les termes de la question **inconnus de l'index** comptent dans la norme de
  la question comme des termes jamais vus (idf maximal) : une question hors sujet, faite
  surtout de mots absents des procédures (« football », « recette »), obtient un score
  faible au lieu d'être jugée sur ses seuls mots connus. Ces choix d'analyse sont des
  constantes de ce module ; seuls les paramètres de découpage viennent de ``params.yaml``.
  Le texte indexé d'un passage est « titre + section + texte ».
- ``embeddings`` (extra ``rag`` : ``pip install -e ".[rag]"``) : vecteurs normalisés
  ``sentence-transformers`` (modèle ``rag.embedding_model``, mémorisé dans le manifeste) dans
  un index FAISS à produit scalaire. Les deux paquets ne sont importés qu'à l'usage.

Usage : ``python -m delaywatch.rag.index [--docs DOSSIER] [--out DOSSIER]`` (défauts :
``rag.docs_dir`` et ``paths.models_dir``/``rag.index_subdir`` de ``params.yaml``). Codes de
sortie : 0 index écrit ; 2 documents, paramètres ou dossier de l'index invalides (message
en français, sans trace).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import itertools
import json
import math
import os
import re
import sys
import unicodedata
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import yaml
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import normalize

from delaywatch.config import Params, RagParams, get_params
from delaywatch.console import (
    EXIT_INVALID_INPUT,
    EXIT_OK,
    FrenchArgumentParser,
    FrenchHelpFormatter,
    force_utf8_output,
)

PROG = "python -m delaywatch.rag.index"

#: Mention obligatoire de chaque document indexé (comparaison insensible à la casse).
FICTIONAL_MARK = "document fictif"
CHUNKS_FILE = "chunks.json"
MANIFEST_FILE = "manifest.json"
#: Backend ``tfidf`` : ``{"vectorizer": FeatureUnion scikit-learn, "matrix": passages
#: vectorisés et normalisés en L2 (matrice creuse)}``.
TFIDF_FILE = "tfidf.joblib"
#: Backend ``embeddings`` : index FAISS (produit scalaire sur vecteurs normalisés).
FAISS_FILE = "index.faiss"
#: Fichier écrit par chaque backend (celui de l'autre backend est supprimé à la construction).
BACKEND_FILES: dict[str, str] = {"tfidf": TFIDF_FILE, "embeddings": FAISS_FILE}

EMBEDDINGS_MISSING = 'Backend « embeddings » : installer l\'extra rag (pip install -e ".[rag]").'
REBUILD_HINT = f"reconstruire l'index : {PROG}"

# ---------------------------------------------------------------------------
# Analyse du texte (constantes linguistiques, pas des hyper-paramètres)
# ---------------------------------------------------------------------------

#: Noms et poids des deux familles de traits de l'union TF-IDF (mots racinisés, n-grammes de
#: caractères), appliqués avant la normalisation L2 des passages.
WORDS = "mots"
CHARS = "caracteres"
WORD_WEIGHT = 1.0
CHAR_WEIGHT = 1.0
#: Longueurs des n-grammes de caractères (à l'intérieur des mots, ``char_wb``).
CHAR_NGRAM_RANGE = (3, 5)
#: Longueur minimale d'une racine : un suffixe n'est retiré que s'il en reste au moins autant.
MIN_STEM_LENGTH = 4


def normalize_text(text: str) -> str:
    """Minuscules sans accents ni ligatures (« Délai », « œuvre » → « delai », « oeuvre »)."""
    lowered = text.lower().replace("œ", "oe").replace("æ", "ae")
    decomposed = unicodedata.normalize("NFKD", lowered)
    return "".join(char for char in decomposed if not unicodedata.combining(char))


#: Mots vides du français (écrits avec accents, comparés après :func:`normalize_text`) :
#: articles, pronoms, prépositions, auxiliaires et mots interrogatifs, fréquents dans les
#: questions mais sans valeur pour distinguer deux procédures.
FRENCH_STOP_WORDS: frozenset[str] = frozenset(
    normalize_text(word)
    for word in """
    a à afin ai aie aient aies ait alors as au aucun aucune auprès auquel aussi autre autres
    aux avec avez aviez avions avoir avons ayant c ça car ce ceci cela celle celles celui
    certains ces cet cette ceux chaque chez ci combien comme comment d dans de des desquels
    dois doit doivent donc dont du duquel elle elles en encore entre es est et étaient étais
    était étant été êtes être eu eux faire fais fait faut il ils j je jusqu l la laquelle le
    lequel les lesquelles lesquels leur leurs lors lorsque lui m ma mais me même mêmes mes
    moi mon n ne ni nos notre nous on ont ou où par parce pas peu peut peuvent peux plus pour
    pourquoi puis puisque qu quand que quel quelle quelles quels qui quoi s sa sans se sera
    seront ses si soit sommes son sont sous suis sur t ta te tes toi ton tous tout toute
    toutes tu un une unes uns vers via voici voilà vos votre vous y
    """.split()
)

#: Suffixes flexionnels et dérivationnels retirés par la racinisation légère (sans accents),
#: du plus long au plus court ; un seul suffixe est retiré par mot.
_SUFFIXES: tuple[str, ...] = tuple(
    sorted(
        set(
            """
            issements issement ements ement ations ation atrices atrice ateurs ateur ances ance
            ences ence ables able iques ique euses euse eux ites ite ees ee es er ez e s x
            """.split()
        ),
        key=lambda suffix: (-len(suffix), suffix),
    )
)

_TOKEN = re.compile(r"[^\W_]+")


def _tokens(text: str) -> list[str]:
    """Mots normalisés (sans accents, minuscules) d'au moins deux caractères."""
    return [token for token in _TOKEN.findall(normalize_text(text)) if len(token) >= 2]


def stem(token: str) -> str:
    """Racine approximative d'un mot normalisé (racinisation légère du français)."""
    if any(char.isdigit() for char in token):
        return token
    for suffix in _SUFFIXES:
        if token.endswith(suffix) and len(token) - len(suffix) >= MIN_STEM_LENGTH:
            return token[: -len(suffix)]
    return token


def analyze_words(text: str) -> list[str]:
    """Traits « mots » d'un texte : racines des mots pleins, puis bigrammes de racines
    (deux racines séparées par une espace)."""
    stems = [stem(token) for token in _tokens(text) if token not in FRENCH_STOP_WORDS]
    return stems + [f"{first} {second}" for first, second in itertools.pairwise(stems)]


def char_view(text: str) -> str:
    """Texte vu par les n-grammes de caractères : normalisé, sans mots vides ni ponctuation."""
    return " ".join(token for token in _tokens(text) if token not in FRENCH_STOP_WORDS)


def _make_tfidf() -> FeatureUnion:
    """Vectoriseur du backend ``tfidf`` : union pondérée mots + caractères, sans
    normalisation (les passages sont normalisés après coup, la question au moment du score)."""
    return FeatureUnion(
        [
            (WORDS, TfidfVectorizer(analyzer=analyze_words, sublinear_tf=True, norm=None)),
            (
                CHARS,
                TfidfVectorizer(
                    analyzer="char_wb",
                    preprocessor=char_view,
                    ngram_range=CHAR_NGRAM_RANGE,
                    sublinear_tf=True,
                    norm=None,
                ),
            ),
        ],
        transformer_weights={WORDS: WORD_WEIGHT, CHARS: CHAR_WEIGHT},
    )


# ---------------------------------------------------------------------------
# Documents et passages
# ---------------------------------------------------------------------------


class RagIndexError(Exception):
    """Documents, index ou paramètres invalides (message en français, sans trace)."""


@dataclass(frozen=True)
class Document:
    """Procédure lue sur le disque : nom du fichier, titre (H1) et texte complet."""

    name: str
    title: str
    text: str


@dataclass(frozen=True)
class Chunk:
    """Passage indexé : document d'origine, titre, section (``None`` avant la première
    section ``## ``) et texte."""

    doc: str
    title: str
    section: str | None
    text: str

    def to_dict(self) -> dict[str, Any]:
        """Représentation JSON (``chunks.json``, sources de l'assistant)."""
        return asdict(self)


#: Ligne qui ouvre et ferme un en-tête YAML (« front matter ») en tête de document.
_FRONT_MATTER_FENCE = "---"
_H1 = re.compile(r"^#\s+(?P<title>\S.*)$")
_H2 = re.compile(r"^##\s+(?P<title>\S.*)$")
_SUBHEADING = re.compile(r"^#{3,6}\s+")
_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_EMPHASIS = re.compile(r"\*\*|__|`")
_WORD = re.compile(r"\S+")


def _clean_inline(text: str) -> str:
    """Retire la mise en forme Markdown en ligne (gras, code, liens → leur texte)."""
    return _EMPHASIS.sub("", _LINK.sub(r"\1", text)).strip()


def _content_lines(text: str) -> list[str]:
    """Lignes d'un document, sans BOM ni en-tête YAML (« front matter ») initial.

    L'en-tête n'est retiré que s'il ouvre le document (première ligne non vide ``---``) et
    qu'il est fermé par une autre ligne ``---`` ; sinon toutes les lignes sont gardées.
    """
    lines = text.lstrip("\ufeff").splitlines()
    first = next((i for i, line in enumerate(lines) if line.strip()), None)
    if first is None or lines[first].strip() != _FRONT_MATTER_FENCE:
        return lines
    for end in range(first + 1, len(lines)):
        if lines[end].strip() == _FRONT_MATTER_FENCE:
            return lines[end + 1 :]
    return lines


def _title_of(text: str, fallback: str) -> str:
    """Titre d'un document : premier titre de niveau 1, sinon ``fallback``."""
    for line in _content_lines(text):
        match = _H1.match(line.strip())
        if match:
            return _clean_inline(match["title"])
    return fallback


def _drop_fictional_notice(lines: list[str]) -> list[str]:
    """Retire les citations (lignes « > ») qui portent la mention « Document fictif »."""
    kept: list[str] = []
    start = 0
    while start < len(lines):
        if not lines[start].lstrip().startswith(">"):
            kept.append(lines[start])
            start += 1
            continue
        end = start
        while end < len(lines) and lines[end].lstrip().startswith(">"):
            end += 1
        block = lines[start:end]
        if FICTIONAL_MARK not in "\n".join(block).lower():
            kept.extend(block)
        start = end
    return kept


def _clean_block(lines: list[str]) -> str:
    """Texte d'une section : Markdown allégé, lignes vides consécutives fusionnées."""
    cleaned: list[str] = []
    for line in lines:
        text = line.strip()
        if text.startswith(">"):
            text = text.lstrip(">").strip()
        text = _clean_inline(_SUBHEADING.sub("", text))
        if text:
            cleaned.append(text)
        elif cleaned and cleaned[-1]:
            cleaned.append("")
    return "\n".join(cleaned).strip()


def _split_sections(text: str) -> list[tuple[str | None, str]]:
    """Sections ``## `` d'un document ; le texte qui précède la première (sans en-tête YAML,
    ni titre H1, ni mention « Document fictif ») forme la section ``None``.

    Les titres sont reconnus sur la ligne sans espaces de début et de fin, comme dans
    :func:`_title_of` (titres Markdown indentés compris) ; les autres lignes sont gardées
    telles quelles.
    """
    sections: list[tuple[str | None, list[str]]] = [(None, [])]
    title_skipped = False
    for line in _content_lines(text):
        stripped = line.strip()
        heading = _H2.match(stripped)
        if heading:
            sections.append((_clean_inline(heading["title"]), []))
        elif not title_skipped and len(sections) == 1 and _H1.match(stripped):
            title_skipped = True
        else:
            sections[-1][1].append(line)
    sections[0] = (None, _drop_fictional_notice(sections[0][1]))
    return [(name, _clean_block(lines)) for name, lines in sections]


def _word_windows(text: str, max_words: int, overlap_words: int) -> list[str]:
    """Fenêtres d'au plus ``max_words`` mots, décalées de ``max_words - overlap_words`` ;
    chaque fenêtre garde les retours à la ligne du texte d'origine."""
    spans = [match.span() for match in _WORD.finditer(text)]
    if not spans:
        return []
    if len(spans) <= max_words:
        return [text[spans[0][0] : spans[-1][1]]]
    step = max_words - overlap_words
    windows: list[str] = []
    start = 0
    while True:
        end = min(start + max_words, len(spans))
        windows.append(text[spans[start][0] : spans[end - 1][1]])
        if end == len(spans):
            return windows
        start += step


def chunk_document(document: Document, max_words: int, overlap_words: int) -> list[Chunk]:
    """Découpe un document en passages (une section ``## `` par passage, fenêtres de mots
    pour une section plus longue que ``max_words``) ; les sections vides sont ignorées."""
    if max_words < 1 or not 0 <= overlap_words < max_words:
        raise ValueError(
            "Découpage invalide : max_words ≥ 1 et 0 ≤ overlap_words < max_words attendus."
        )
    return [
        Chunk(doc=document.name, title=document.title, section=section, text=window)
        for section, body in _split_sections(document.text)
        for window in _word_windows(body, max_words, overlap_words)
    ]


def searchable_text(chunk: Chunk) -> str:
    """Texte indexé d'un passage : titre du document, section et texte."""
    return "\n".join(part for part in (chunk.title, chunk.section, chunk.text) if part)


def load_documents(docs_dir: Path) -> list[Document]:
    """Procédures ``*.md`` de ``docs_dir``, triées par nom de fichier.

    :class:`RagIndexError` si le dossier est absent ou sans document Markdown, si un fichier
    est illisible (UTF-8 attendu) ou s'il ne porte pas la mention « Document fictif ».
    """
    if not docs_dir.is_dir():
        raise RagIndexError(f"dossier des procédures introuvable : {docs_dir}.")
    paths = sorted((path for path in docs_dir.glob("*.md") if path.is_file()), key=_by_name)
    if not paths:
        raise RagIndexError(f"aucun document Markdown (*.md) dans {docs_dir}.")
    documents: list[Document] = []
    for path in paths:
        try:
            text = path.read_bytes().decode("utf-8")
        except UnicodeDecodeError:
            raise RagIndexError(
                f"document illisible : {path.name} (encodage UTF-8 attendu)."
            ) from None
        except OSError:
            raise RagIndexError(f"document illisible : {path.name}.") from None
        if FICTIONAL_MARK not in text.lower():
            raise RagIndexError(
                f"le document {path.name} ne porte pas la mention « Document fictif » : seules "
                "des procédures fictives peuvent être indexées."
            )
        documents.append(Document(name=path.name, title=_title_of(text, path.stem), text=text))
    return documents


def _by_name(path: Path) -> str:
    return path.name


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------

Scorer = Callable[[str], np.ndarray]


class _TfidfScorer:
    """Scores cosinus d'une question contre tous les passages (backend ``tfidf``).

    La question est vectorisée sur le vocabulaire de l'index ; ses termes inconnus (racines
    et n-grammes de caractères absents de toutes les procédures) s'ajoutent à sa norme avec
    le poids d'un terme jamais vu (idf maximal ``ln(1 + n) + 1`` pour ``n`` passages). C'est
    toujours un cosinus, dans un espace où les passages valent 0 sur ces termes : il reste
    entre 0 et 1. Les bigrammes inconnus ne comptent pas : deux mots des procédures peuvent
    se suivre dans une question sans se suivre dans le texte (un mot inconnu, lui, compte).
    """

    def __init__(self, vectorizer: FeatureUnion, matrix: sparse.csr_matrix) -> None:
        self._vectorizer = vectorizer
        self._matrix = matrix
        unseen_idf = math.log(1 + matrix.shape[0]) + 1.0
        weights = vectorizer.transformer_weights or {}
        self._parts = [
            (name, part.build_analyzer(), part.vocabulary_, weights.get(name, 1.0) * unseen_idf)
            for name, part in vectorizer.transformer_list
        ]

    def _unknown_mass(self, question: str) -> float:
        """Somme des carrés des poids TF-IDF des termes de la question absents de l'index."""
        mass = 0.0
        for name, analyzer, vocabulary, weight in self._parts:
            for term, count in Counter(analyzer(question)).items():
                if term in vocabulary or (name == WORDS and " " in term):
                    continue
                mass += (weight * (1.0 + math.log(count))) ** 2  # tf sous-linéaire
        return mass

    def __call__(self, question: str) -> np.ndarray:
        query = sparse.csr_matrix(self._vectorizer.transform([question]))
        squared_norm = float(query.multiply(query).sum()) + self._unknown_mass(question)
        if squared_norm <= 0.0:
            return np.zeros(self._matrix.shape[0])
        dots = np.asarray((self._matrix @ query.T).toarray()).ravel()
        return dots / math.sqrt(squared_norm)


class _EmbeddingScorer:
    """Scores cosinus d'une question contre tous les passages (backend ``embeddings``)."""

    def __init__(self, encoder: Any, index: Any, n_chunks: int) -> None:
        self._encoder = encoder
        self._index = index
        self._n_chunks = n_chunks

    def __call__(self, question: str) -> np.ndarray:
        query = _encode(self._encoder, [question])
        scores, ids = self._index.search(query, self._n_chunks)
        result = np.zeros(self._n_chunks)
        for score, position in zip(scores[0], ids[0], strict=True):
            if 0 <= position < self._n_chunks:
                result[int(position)] = float(score)
        return result


def _import_embedding_modules() -> tuple[Any, Any]:
    """Modules ``sentence_transformers`` et ``faiss`` (extra ``rag``), importés à l'usage."""
    try:
        sentence_transformers = importlib.import_module("sentence_transformers")
        faiss = importlib.import_module("faiss")
    except ImportError:
        raise RagIndexError(EMBEDDINGS_MISSING) from None
    return sentence_transformers, faiss


def _load_encoder(sentence_transformers: Any, model_name: str) -> Any:
    """Modèle ``SentenceTransformer`` ; :class:`RagIndexError` s'il ne peut être chargé."""
    try:
        return sentence_transformers.SentenceTransformer(model_name)
    except Exception:  # téléchargement, fichiers du modèle, version de torch…
        raise RagIndexError(
            f"modèle d'embeddings « {model_name} » impossible à charger (backend « embeddings »)."
        ) from None


def _encode(encoder: Any, texts: Sequence[str]) -> np.ndarray:
    """Vecteurs normalisés (float32, contigus) des textes, prêts pour FAISS."""
    try:
        vectors = encoder.encode(list(texts), normalize_embeddings=True, convert_to_numpy=True)
        array = np.ascontiguousarray(np.asarray(vectors, dtype=np.float32))
    except Exception:  # erreur interne du modèle d'embeddings
        raise RagIndexError("calcul des embeddings impossible (backend « embeddings »).") from None
    if array.ndim != 2 or array.shape[0] != len(texts):
        raise RagIndexError("embeddings de forme inattendue (backend « embeddings »).")
    return array


Writer = Callable[[Path], None]


def _prepare_tfidf(texts: list[str]) -> Writer:
    """Ajuste le vectoriseur TF-IDF et normalise les passages en L2 ; retourne la fonction
    qui écrit ``tfidf.joblib``."""
    vectorizer = _make_tfidf()
    matrix = sparse.csr_matrix(normalize(vectorizer.fit_transform(texts), norm="l2"))

    def write(path: Path) -> None:
        joblib.dump({"vectorizer": vectorizer, "matrix": matrix}, str(path))

    return write


def _prepare_embeddings(texts: list[str], model_name: str) -> Writer:
    """Calcule les embeddings et l'index FAISS ; retourne la fonction qui écrit
    ``index.faiss``."""
    sentence_transformers, faiss = _import_embedding_modules()
    vectors = _encode(_load_encoder(sentence_transformers, model_name), texts)
    try:
        index = faiss.IndexFlatIP(int(vectors.shape[1]))
        index.add(vectors)
    except Exception:  # erreur interne de FAISS
        raise RagIndexError("construction de l'index FAISS impossible.") from None

    def write(path: Path) -> None:
        faiss.write_index(index, str(path))

    return write


# ---------------------------------------------------------------------------
# Construction et lecture de l'index
# ---------------------------------------------------------------------------


def _md5(text: str) -> str:
    """Empreinte MD5 du contenu d'un document (octets UTF-8 du fichier)."""
    return hashlib.md5(text.encode("utf-8"), usedforsecurity=False).hexdigest()


def _write_atomic(path: Path, write: Writer) -> None:
    """Écrit dans un fichier temporaire du même dossier puis le renomme : un lecteur ne
    voit jamais un fichier à moitié écrit."""
    temporary = path.with_name(f"{path.name}.tmp")
    try:
        write(temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _json_writer(data: Any) -> Writer:
    def write(path: Path) -> None:
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return write


def build_index(docs_dir: Path, out_dir: Path, rag: RagParams) -> dict[str, Any]:
    """Construit l'index des procédures de ``docs_dir`` dans ``out_dir`` (créé si besoin).

    Écrit le fichier du backend, ``chunks.json`` puis ``manifest.json`` (chacun par
    renommage d'un fichier temporaire) et retourne le manifeste. :class:`RagIndexError` si
    les documents sont invalides, si le backend est indisponible ou si l'écriture échoue.
    """
    documents = load_documents(docs_dir)
    chunks: list[Chunk] = []
    for document in documents:
        document_chunks = chunk_document(document, rag.chunk_max_words, rag.chunk_overlap_words)
        if not document_chunks:
            raise RagIndexError(f"le document {document.name} ne contient aucun passage.")
        chunks.extend(document_chunks)
    texts = [searchable_text(chunk) for chunk in chunks]
    manifest: dict[str, Any] = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "backend": rag.backend,
        "n_documents": len(documents),
        "n_chunks": len(chunks),
        "documents": {document.name: _md5(document.text) for document in documents},
        "chunk_max_words": rag.chunk_max_words,
        "chunk_overlap_words": rag.chunk_overlap_words,
    }
    if rag.backend == "embeddings":
        manifest["embedding_model"] = rag.embedding_model
        write_backend = _prepare_embeddings(texts, rag.embedding_model)
    else:
        write_backend = _prepare_tfidf(texts)
    backend_file = BACKEND_FILES[rag.backend]
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        _write_atomic(out_dir / backend_file, write_backend)
        _write_atomic(out_dir / CHUNKS_FILE, _json_writer([chunk.to_dict() for chunk in chunks]))
        _write_atomic(out_dir / MANIFEST_FILE, _json_writer(manifest))
        for name in BACKEND_FILES.values():
            if name != backend_file:  # fichier d'un ancien index construit avec l'autre backend
                (out_dir / name).unlink(missing_ok=True)
    except (OSError, RuntimeError):  # RuntimeError : écriture refusée par FAISS
        raise RagIndexError(
            f"écriture de l'index impossible dans {out_dir} (droits ou espace disque)."
        ) from None
    return manifest


class RagIndex:
    """Index chargé en mémoire : passages, manifeste et recherche par similarité cosinus."""

    def __init__(self, chunks: list[Chunk], manifest: dict[str, Any], scorer: Scorer) -> None:
        self.chunks = chunks
        self.manifest = manifest
        self._scorer = scorer

    @property
    def backend(self) -> str:
        """Backend de l'index (``tfidf`` ou ``embeddings``)."""
        return str(self.manifest["backend"])

    def __repr__(self) -> str:
        return f"RagIndex(backend={self.backend!r}, n_chunks={len(self.chunks)})"

    def search(self, question: str, top_k: int) -> list[tuple[Chunk, float]]:
        """Au plus ``top_k`` passages les plus proches de ``question``, avec leur score.

        Scores cosinus ramenés dans [0, 1], triés par score décroissant ; à score égal, ordre
        des passages dans l'index (documents triés par nom, puis ordre des sections). Les
        passages sans aucun point commun avec la question (score nul) ne sont jamais
        retournés ; une question vide ne retourne rien.
        """
        if top_k < 1 or not question.strip():
            return []
        scores = np.asarray(self._scorer(question), dtype=np.float64)
        if scores.shape != (len(self.chunks),):
            raise RagIndexError(f"index incohérent : scores de forme inattendue ({REBUILD_HINT}).")
        scores = np.clip(np.nan_to_num(scores, nan=0.0), 0.0, 1.0)
        order = np.lexsort((np.arange(len(scores)), -scores))[:top_k]
        return [(self.chunks[i], float(scores[i])) for i in order if scores[i] > 0.0]


def _corrupt_message(file_name: str) -> str:
    return f"fichier {file_name} illisible ou corrompu ({REBUILD_HINT})."


def _read_json(path: Path) -> Any:
    """Contenu JSON d'un fichier de l'index ; :class:`RagIndexError` s'il manque ou est
    illisible."""
    try:
        return json.loads(path.read_bytes().decode("utf-8"))
    except FileNotFoundError:
        raise RagIndexError(
            f"fichier {path.name} absent de l'index {path.parent} ({REBUILD_HINT})."
        ) from None
    # ValueError : UTF-8 ou JSON invalide ; RecursionError : imbrication JSON trop profonde
    except (OSError, ValueError, RecursionError):
        raise RagIndexError(_corrupt_message(path.name)) from None


def _check_manifest(manifest: Any) -> int:
    """Vérifie le manifeste ; retourne le nombre de passages annoncé."""
    valid = isinstance(manifest, dict)
    backend = manifest.get("backend") if valid else None
    n_chunks = manifest.get("n_chunks") if valid else None
    valid = (
        valid
        and isinstance(backend, str)  # une liste ou un objet JSON n'est pas hachable
        and backend in BACKEND_FILES
        and isinstance(n_chunks, int)
        and not isinstance(n_chunks, bool)
        and n_chunks >= 1
        and (backend != "embeddings" or isinstance(manifest.get("embedding_model"), str))
    )
    if not valid:
        raise RagIndexError(f"manifeste {MANIFEST_FILE} invalide ({REBUILD_HINT}).")
    return int(n_chunks)


def _chunk_from_dict(item: Any) -> Chunk:
    """Passage relu dans ``chunks.json`` ; ``ValueError`` si l'entrée est mal formée."""
    if not isinstance(item, dict):
        raise ValueError
    doc, title, section, text = (item.get(key) for key in ("doc", "title", "section", "text"))
    if not (
        isinstance(doc, str)
        and isinstance(title, str)
        and isinstance(text, str)
        and text.strip()
        and (section is None or isinstance(section, str))
    ):
        raise ValueError
    return Chunk(doc=doc, title=title, section=section, text=text)


def _load_chunks(path: Path) -> list[Chunk]:
    data = _read_json(path)
    try:
        if not isinstance(data, list):
            raise ValueError
        return [_chunk_from_dict(item) for item in data]
    except ValueError:
        raise RagIndexError(f"fichier {CHUNKS_FILE} invalide ({REBUILD_HINT}).") from None


def _load_tfidf(index_dir: Path, n_chunks: int) -> Scorer:
    path = index_dir / TFIDF_FILE
    if not path.is_file():
        raise RagIndexError(f"fichier {TFIDF_FILE} absent de l'index {index_dir} ({REBUILD_HINT}).")
    try:
        payload = joblib.load(path)
        vectorizer = payload["vectorizer"]
        matrix = sparse.csr_matrix(payload["matrix"])
        n_features = vectorizer.transform([""]).shape[1]
        scorer = _TfidfScorer(vectorizer, matrix)
    except Exception:  # pickle tronqué ou modifié, contenu inattendu…
        raise RagIndexError(_corrupt_message(TFIDF_FILE)) from None
    if matrix.shape != (n_chunks, n_features):
        raise RagIndexError(
            f"index incohérent : {TFIDF_FILE} ne correspond pas aux {n_chunks} passages "
            f"({REBUILD_HINT})."
        )
    return scorer


def _load_embeddings(index_dir: Path, model_name: str, n_chunks: int) -> Scorer:
    path = index_dir / FAISS_FILE
    if not path.is_file():
        raise RagIndexError(f"fichier {FAISS_FILE} absent de l'index {index_dir} ({REBUILD_HINT}).")
    sentence_transformers, faiss = _import_embedding_modules()
    try:
        index = faiss.read_index(str(path))
        n_vectors = int(index.ntotal)
    except Exception:  # fichier tronqué ou modifié
        raise RagIndexError(_corrupt_message(FAISS_FILE)) from None
    if n_vectors != n_chunks:
        raise RagIndexError(
            f"index incohérent : {n_vectors} vecteurs pour {n_chunks} passages ({REBUILD_HINT})."
        )
    return _EmbeddingScorer(_load_encoder(sentence_transformers, model_name), index, n_chunks)


def load_index(index_dir: Path) -> RagIndex:
    """Relit un index écrit par :func:`build_index`.

    :class:`RagIndexError` si un fichier manque, est illisible ou corrompu, si le nombre de
    passages ne correspond pas au manifeste, ou si le backend ``embeddings`` est indisponible.
    """
    if not (index_dir / MANIFEST_FILE).is_file():
        raise RagIndexError(f"index des procédures introuvable dans {index_dir} ({REBUILD_HINT}).")
    manifest = _read_json(index_dir / MANIFEST_FILE)
    n_chunks = _check_manifest(manifest)
    chunks = _load_chunks(index_dir / CHUNKS_FILE)
    if len(chunks) != n_chunks:
        raise RagIndexError(
            f"index incohérent : {len(chunks)} passages dans {CHUNKS_FILE} pour {n_chunks} "
            f"annoncés par {MANIFEST_FILE} ({REBUILD_HINT})."
        )
    if manifest["backend"] == "embeddings":
        scorer = _load_embeddings(index_dir, manifest["embedding_model"], n_chunks)
    else:
        scorer = _load_tfidf(index_dir, n_chunks)
    return RagIndex(chunks, manifest, scorer)


# ---------------------------------------------------------------------------
# Ligne de commande
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """Analyseur d'arguments (aide et erreurs en français)."""
    parser = FrenchArgumentParser(
        prog=PROG,
        description="Construit l'index de recherche de l'assistant procédures à partir des "
        "procédures logistiques fictives (documents Markdown).",
        formatter_class=FrenchHelpFormatter,
        add_help=False,
        allow_abbrev=False,
    )
    parser.add_argument(
        "--docs",
        type=Path,
        metavar="DOSSIER",
        help="Dossier des procédures (défaut : rag.docs_dir de params.yaml).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        metavar="DOSSIER",
        help="Dossier de l'index (défaut : rag.index_subdir dans paths.models_dir de "
        "params.yaml).",
    )
    parser.add_argument("-h", "--help", action="help", help="Affiche cette aide et quitte.")
    return parser


def load_project_params() -> Params:
    """Paramètres du projet ; :class:`RagIndexError` si ``params.yaml`` est absent,
    illisible ou invalide (section ``rag`` comprise)."""
    try:
        return get_params()
    except (OSError, ValueError, yaml.YAMLError):  # ValueError : UTF-8 ou validation
        raise RagIndexError(
            "paramètres du projet illisibles ou invalides (params.yaml, variable "
            "DELAYWATCH_PARAMS, section rag)."
        ) from None


def format_summary(manifest: dict[str, Any], out_dir: Path) -> str:
    """Résumé en français de la construction (affiché sur la sortie standard)."""
    lines = [f"Index des procédures construit (backend : {manifest['backend']})."]
    if "embedding_model" in manifest:
        lines.append(f"Modèle d'embeddings : {manifest['embedding_model']}")
    lines += [
        f"Documents indexés : {manifest['n_documents']}",
        f"Passages : {manifest['n_chunks']}",
        f"Dossier de l'index : {out_dir}",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Point d'entrée en ligne de commande ; retourne le code de sortie."""
    force_utf8_output()
    args = build_parser().parse_args(argv)  # option invalide : message français, code 2
    try:
        params = load_project_params()
        docs_dir = args.docs or params.resolve(params.rag.docs_dir)
        out_dir = args.out or params.resolve(params.paths.models_dir) / params.rag.index_subdir
        manifest = build_index(docs_dir, out_dir, params.rag)
    except RagIndexError as exc:
        print(f"{PROG} : erreur : {exc}", file=sys.stderr)
        return EXIT_INVALID_INPUT
    print(format_summary(manifest, out_dir))
    return EXIT_OK


if __name__ == "__main__":
    # Lancé par « python -m », ce fichier est le module « __main__ » : on passe par le module
    # importé pour que les fonctions d'analyse sérialisées dans tfidf.joblib soient référencées
    # sous leur nom stable (« delaywatch.rag.index »), relisible par l'API.
    raise SystemExit(importlib.import_module("delaywatch.rag.index").main())
