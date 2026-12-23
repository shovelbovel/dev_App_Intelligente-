"""Interface Streamlit de DelayWatch : tableau de bord du responsable logistique.

Lancement depuis la racine du projet : ``streamlit run ui/app.py``. Dans Docker, les variables
``DELAYWATCH_API_URL`` (``http://api:8000``) et ``DELAYWATCH_API_KEY`` suffisent.

L'interface parle à l'API **uniquement** via :class:`delaywatch.client.DelayWatchClient` :
ni base de données, ni fichier de modèle. Pages :

- « File des commandes à risque » : file triée par priorité, filtres, détail et décision ;
- « Nouvelle commande » : formulaire → prédiction (risque, alerte, retard estimé, variante,
  variables connues, version du modèle, temps de calcul, principaux facteurs) et décision ;
- « Pilotage » : volume, taux d'alerte par marché, latence et dérive (phase 5) ;
- « Assistant procédures » (phase 7) : question libre sur les procédures logistiques
  fictives, réponse et sources (``POST /v1/assistant``). Page proposée seulement si le
  dernier ``/health`` annonce ``assistant_available`` (index des procédures chargé par l'API).

Le système propose, le responsable logistique décide : une action n'est enregistrée
(``POST /v1/decisions``) qu'après validation du formulaire de décision.

Tests : un client (réel ou factice) peut être placé dans ``st.session_state["client"]`` avant
le premier rendu ; sinon le client est construit une fois par session depuis les réglages.
La clé d'API n'est jamais affichée. Tout texte venu de l'API ou de l'utilisateur est échappé
avant d'être placé dans un élément Markdown (titre, légende, message).
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Callable, Iterable, Mapping
from datetime import UTC, date, datetime, time
from typing import Any, TypeVar, get_args

import pandas as pd
import streamlit as st
from pydantic import BaseModel
from streamlit.delta_generator import DeltaGenerator

from delaywatch.api.schemas import (
    PREDICT_EXAMPLE,
    Action,
    AssistantRequest,
    CustomerSegment,
    DecisionRequest,
    Market,
    PaymentType,
    PredictRequest,
    ShippingMode,
    VariantName,
)
from delaywatch.client import APIError, DelayWatchClient
from delaywatch.labels import LEAK_WARNING_FALLBACK, action_label, field_label

logger = logging.getLogger("delaywatch.ui")

T = TypeVar("T")

# ---------------------------------------------------------------------------
# Constantes de l'interface
# ---------------------------------------------------------------------------

#: Clé de session du client de l'API (les tests y injectent leur client).
CLIENT_KEY = "client"
#: Clé de session de la dernière prédiction (page « Nouvelle commande »).
LAST_PREDICTION_KEY = "last_prediction"
#: Clé du choix de page dans la barre latérale.
NAV_KEY = "nav_page"
#: Commande examinée dans la file : clé de session simple (conservée même si la commande sort
#: de la file rechargée ou si l'on change de page) et clé de la liste déroulante.
QUEUE_SELECTION_KEY = "queue_selection"
QUEUE_SELECT_WIDGET = "queue_selected"
#: Résultat du dernier enregistrement de décision (affiché au rendu suivant, une seule fois).
DECISION_OUTCOME_KEY = "decision_outcome"
#: Dernière réponse de l'assistant procédures (question posée et réponse de l'API).
LAST_ANSWER_KEY = "last_assistant_answer"
#: Zone de saisie de la question (page « Assistant procédures »).
ASSISTANT_QUESTION_KEY = "assistant_question"

PAGE_QUEUE = "File des commandes à risque"
PAGE_NEW_ORDER = "Nouvelle commande"
PAGE_MONITORING = "Pilotage"
PAGE_ASSISTANT = "Assistant procédures"

#: Choix « sans filtre » des listes déroulantes.
ALL = "Tous"
#: Valeur affichée quand une donnée est absente.
MISSING = "—"
NBSP = "\u00a0"
NARROW_NBSP = "\u202f"

#: Taille de la file affichée par défaut, et borne de l'API (``GET /v1/predictions``).
QUEUE_LIMIT_DEFAULT = 100
QUEUE_LIMIT_MAX = 1000
#: Nombre de facteurs explicatifs affichés (étude : les 3 principaux).
TOP_FACTORS = 3

#: Commande de calcul de la dérive (phase 5).
DRIFT_COMMAND = "python -m delaywatch.drift --log logs/predictions.jsonl"

#: Action proposée par défaut pour une commande en alerte, et sinon.
PROPOSED_ACTION_ALERT = "upgrade_shipping"
PROPOSED_ACTION_NO_ALERT = "no_action"

VARIANT_LABELS: dict[str, str] = {
    "A": "A : validation de la commande",
    "B": "B : commande expédiée",
}
#: Fond des lignes à signaler (variante B, dérive) ; lisible en thème clair et sombre.
HIGHLIGHT_CSS = "background-color: rgba(255, 165, 0, 0.22)"

#: Champs texte obligatoires du formulaire de commande.
REQUIRED_TEXT_FIELDS = ("order_region", "order_country", "category_name", "department_name")

#: Widgets dont la saisie est conservée quand on change de page (Streamlit efface l'état des
#: widgets non affichés) : filtres de la file et formulaire « Nouvelle commande ».
PERSISTENT_WIDGETS: dict[str, tuple[str, ...]] = {
    PAGE_QUEUE: ("queue_market", "queue_shipping_mode", "queue_only_alerts", "queue_limit"),
    PAGE_NEW_ORDER: tuple(
        f"new_{name}"
        for name in (
            *(field for field in PredictRequest.model_fields if not field.endswith("_date")),
            *("order_day", "order_time", "shipped", "ship_day", "ship_time"),
        )
    ),
    PAGE_ASSISTANT: (ASSISTANT_QUESTION_KEY,),
}

#: Caractères de ponctuation ASCII : tous peuvent être échappés en Markdown (CommonMark).
MARKDOWN_PUNCTUATION = re.compile(r"([!-/:-@\[-`{-~])")

#: Gluon de mots (U+2060, invisible) : placé après « http », « https », « www » et devant
#: « @ », il empêche les liens automatiques de l'extension GFM (« https:// », « www. »,
#: adresse e-mail), créés même quand la ponctuation est échappée.
WORD_JOINER = "\u2060"
AUTOLINK_TRIGGER = re.compile(r"(?i)https?(?=:)|www(?=\.)|(?=@)")

DRIFT_DEFAULT_MESSAGES: dict[str, str] = {
    "drift": "DÉRIVE détectée sur au moins une variable surveillée.",
    "ok": "Aucune dérive détectée sur les prédictions récentes.",
    "not_enough_data": "Pas assez de prédictions récentes pour conclure sur la dérive.",
}

# ---------------------------------------------------------------------------
# Mise en forme (nombres à la française, valeurs absentes tolérées)
# ---------------------------------------------------------------------------


def as_float(value: Any) -> float | None:
    """Nombre fini, ou ``None`` (valeur absente, booléen, texte non numérique, NaN)."""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def as_dict(value: Any) -> dict[str, Any]:
    """Copie d'un dictionnaire, ou dictionnaire vide si la valeur n'en est pas un."""
    return dict(value) if isinstance(value, Mapping) else {}


def as_list(value: Any) -> list[Any]:
    """Liste, ou liste vide si la valeur n'en est pas une."""
    return list(value) if isinstance(value, list | tuple) else []


def fr_number(value: Any, decimals: int = 1, *, signed: bool = False) -> str:
    """Nombre au format français (« 1 234,5 ») ; « — » si absent."""
    number = as_float(value)
    if number is None:
        return MISSING
    if round(number, decimals) == 0:
        number = 0.0  # pas de « -0,0 »
    sign = "+" if signed else ""
    text = f"{number:{sign},.{decimals}f}"
    return text.replace(",", NARROW_NBSP).replace(".", ",")


def fr_int(value: Any) -> str:
    """Entier au format français ; « — » si absent."""
    return fr_number(value, 0)


def fr_percent(value: Any, decimals: int = 1) -> str:
    """Proportion (0–1) en pourcentage français (« 78,4 % ») ; « — » si absente."""
    number = as_float(value)
    if number is None:
        return MISSING
    return f"{fr_number(number * 100, decimals)}{NBSP}%"


def fr_ms(value: Any) -> str:
    """Durée en millisecondes (« 12,3 ms ») ; « — » si absente."""
    number = as_float(value)
    return MISSING if number is None else f"{fr_number(number, 1)}{NBSP}ms"


def parse_datetime(value: Any) -> datetime | None:
    """Date ISO 8601 (chaîne ou ``datetime``) ; ``None`` si illisible."""
    if isinstance(value, datetime):
        return value
    if isinstance(value, str) and value:
        try:
            return datetime.fromisoformat(value)
        except ValueError:
            return None
    return None


def fr_datetime(value: Any, *, seconds: bool = False, utc: bool = False) -> str:
    """Date au format français (« 21/12/2026 10:00 ») ; heure UTC si un fuseau est fourni.

    ``utc=True`` : horodatage produit par l'API (création, calcul), toujours en UTC même sans
    fuseau (SQLite) ; il est donc suivi de « UTC ». Les dates métier de la commande
    (``order_date``, ``shipping_date``) gardent ``utc=False`` : elles sont affichées telles
    quelles.
    """
    moment = parse_datetime(value)
    if moment is None:
        return str(value) if isinstance(value, str) and value else MISSING
    if utc and moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    suffix = ""
    if moment.tzinfo is not None:
        moment, suffix = moment.astimezone(UTC), " UTC"
    pattern = "%d/%m/%Y %H:%M:%S" if seconds else "%d/%m/%Y %H:%M"
    return moment.strftime(pattern) + suffix


def yes_no(value: Any) -> str:
    """« Oui » / « Non » pour un booléen ; « — » sinon."""
    if value is True:
        return "Oui"
    if value is False:
        return "Non"
    return MISSING


def fr_value(name: str, value: Any) -> str:
    """Valeur d'un champ de commande mise en forme pour l'affichage."""
    if value is None or value == "":
        return MISSING
    if name.endswith("_date"):
        return fr_datetime(value)
    if isinstance(value, bool):
        return yes_no(value)
    if isinstance(value, int):
        return fr_int(value)
    if isinstance(value, float):
        return fr_number(value, 2)
    return str(value)


def md_escape(value: Any) -> str:
    """Texte venu de l'API ou de l'utilisateur, à placer dans un élément Markdown (titre,
    légende, message). Toute ponctuation ASCII est échappée : ni lien ``[x](y)`` ou
    ``<https://…>``, ni image, ni mise en forme, ni directive de couleur injectés. Les liens
    automatiques GFM (« http:// », « https:// », « www. », adresse e-mail, y compris
    « mailto: ») sont coupés par un gluon de mots invisible (:data:`WORD_JOINER`) : le texte
    reste lisible à l'identique, mais une adresse copiée depuis l'écran contient ce
    caractère. Les sauts de ligne deviennent des espaces."""
    text = str(value).replace("\r", " ").replace("\n", " ")
    text = AUTOLINK_TRIGGER.sub(lambda match: match.group(0) + WORD_JOINER, text)
    return MARKDOWN_PUNCTUATION.sub(r"\\\1", text)


def md_escape_lines(value: Any) -> str:
    """Comme :func:`md_escape`, mais les sauts de ligne sont conservés (texte de plusieurs
    lignes : réponse de l'assistant, passage d'une procédure) : chaque ligne est échappée
    puis suivie d'un saut de ligne Markdown ; une ligne vide sépare deux paragraphes. Les
    espaces de début de ligne sont retirés (pas de bloc de code involontaire)."""
    lines = str(value).replace("\r\n", "\n").replace("\r", "\n").split("\n")
    return "  \n".join(md_escape(line.strip()) for line in lines)


def drifted_label(entry: Any) -> str:
    """Entrée « variable=valeur » de la liste ``drifted`` avec le libellé français."""
    name, separator, value = str(entry).partition("=")
    if not separator:
        return field_label(name.strip())
    return f"{field_label(name.strip())} = {value.strip()}"


def variant_tag(variant: Any) -> str:
    """Variante affichée dans la file : la variante B est signalée."""
    if variant == "B":
        return "B (fuite)"
    return str(variant) if variant else MISSING


def none_if_all(choice: Any) -> str | None:
    """Filtre de l'API : ``None`` pour le choix « Tous »."""
    return None if choice in (None, ALL) else str(choice)


def highlight_rows(frame: pd.DataFrame, column: str, flagged: Callable[[Any], bool]) -> Any:
    """Tableau stylé : fond coloré sur les lignes signalées (``flagged(valeur de column)``)."""

    def style_row(row: pd.Series) -> list[str]:
        css = HIGHLIGHT_CSS if flagged(row[column]) else ""
        return [css] * len(row)

    return frame.style.apply(style_row, axis=1)


# ---------------------------------------------------------------------------
# Contraintes du schéma (bornes et longueurs reprises de l'API, sans duplication)
# ---------------------------------------------------------------------------


def field_constraint(model: type[BaseModel], name: str, attribute: str) -> Any:
    """Valeur d'une contrainte Pydantic d'un champ (``ge``, ``le``, ``max_length``…)."""
    for constraint in model.model_fields[name].metadata:
        value = getattr(constraint, attribute, None)
        if value is not None:
            return value
    return None


def int_bounds(name: str) -> tuple[int | None, int | None]:
    """Bornes entières d'un champ de ``PredictRequest`` (``gt`` / ``lt`` rendues inclusives)."""
    lower = field_constraint(PredictRequest, name, "ge")
    if lower is None and (gt := field_constraint(PredictRequest, name, "gt")) is not None:
        lower = int(gt) + 1
    upper = field_constraint(PredictRequest, name, "le")
    if upper is None and (lt := field_constraint(PredictRequest, name, "lt")) is not None:
        upper = int(lt) - 1
    return (
        int(lower) if lower is not None else None,
        int(upper) if upper is not None else None,
    )


# ---------------------------------------------------------------------------
# Accès à l'API
# ---------------------------------------------------------------------------


def call_api(request: Callable[[], T], failure: str) -> T | None:
    """Appelle l'API ; si :class:`APIError`, affiche ``failure`` et le message français du
    client (jamais de trace technique) et retourne ``None``."""
    try:
        return request()
    except APIError as exc:
        st.error(f"{failure} : {md_escape(exc)}")
        return None


def get_client() -> DelayWatchClient | None:
    """Client de la session : celui de ``st.session_state["client"]`` s'il existe, sinon un
    client construit une fois depuis les réglages (``DELAYWATCH_API_URL``,
    ``DELAYWATCH_API_KEY``, ``.env``)."""
    client = st.session_state.get(CLIENT_KEY)
    if client is not None:
        return client
    try:
        client = DelayWatchClient.from_settings()
    except Exception as exc:  # réglages invalides, params.yaml absent… : pas de trace
        logger.error("Client de l'API non créé : %s", type(exc).__name__)
        st.error(
            "Impossible de configurer l'accès à l'API. Vérifier les variables "
            "DELAYWATCH_API_URL et DELAYWATCH_API_KEY (ou le fichier .env) et la présence de "
            f"params.yaml. Type d'erreur : {type(exc).__name__}."
        )
        return None
    st.session_state[CLIENT_KEY] = client
    return client


def render_api_status(client: DelayWatchClient) -> dict[str, Any] | None:
    """État de l'API dans la barre latérale : OK, dégradé ou injoignable, et version du modèle.

    Retourne la réponse de ``/health`` (elle décide des pages proposées), ou ``None`` si
    l'état n'a pas pu être lu. Seule l'adresse de l'API est affichée, jamais la clé ; aucune
    erreur, même inattendue, n'affiche de trace technique."""
    base_url = getattr(client, "base_url", None)
    if base_url:
        st.sidebar.caption(f"Adresse : {md_escape(base_url)}")
    if hasattr(client, "api_key") and not client.api_key:
        st.sidebar.warning(
            "Aucune clé d'API configurée (DELAYWATCH_API_KEY) : les requêtes protégées seront "
            "refusées."
        )
    try:
        health = as_dict(client.health())
    except APIError as exc:
        # Sans code HTTP, le message du client dit déjà la cause (injoignable, délai, clé).
        prefix = "API non vérifiée" if exc.status_code is None else "API en erreur"
        st.sidebar.error(f"{prefix}. {md_escape(exc)}")
        return None
    except Exception as exc:  # ex. clé ou adresse invalide : type seul, jamais le message
        logger.error("État de l'API non vérifié : %s", type(exc).__name__)
        st.sidebar.error(
            "État de l'API indisponible : vérifier DELAYWATCH_API_URL et DELAYWATCH_API_KEY "
            f"(type d'erreur : {type(exc).__name__})."
        )
        return None
    version = md_escape(health.get("model_version") or "aucun modèle chargé")
    if health.get("status") == "ok":
        st.sidebar.success(f"API : OK\n\nModèle : {version}")
    else:
        problems = []
        if not health.get("model_loaded"):
            problems.append("modèle non chargé")
        if not health.get("db_reachable"):
            problems.append("base de données injoignable")
        detail = f" ({', '.join(problems)})" if problems else ""
        st.sidebar.warning(f"API : dégradé{detail}\n\nModèle : {version}")
    if health.get("assistant_available") is False:
        # L'assistant est facultatif : il ne change jamais le statut de l'API.
        st.sidebar.caption(
            "Assistant procédures indisponible : index des procédures absent sur l'API "
            "(python -m delaywatch.rag.index)."
        )
    return health


# ---------------------------------------------------------------------------
# Éléments communs aux pages
# ---------------------------------------------------------------------------


def render_risk_summary(result: Mapping[str, Any]) -> None:
    """Risque en %, alerte (avec le seuil), retard estimé en jours et variante utilisée."""
    alert = result.get("alert")
    threshold = fr_percent(result.get("threshold"))
    variant = result.get("variant")
    risk_col, alert_col, delay_col, variant_col = st.columns(4)
    risk_col.metric("Risque de retard", fr_percent(result.get("late_probability")))
    alert_col.metric(
        "Alerte",
        yes_no(alert),
        help=f"Alerte si la probabilité de retard atteint le seuil ({threshold}).",
    )
    delay_col.metric(
        "Retard estimé (jours)",
        fr_number(result.get("estimated_delay_days"), 1),
        help="Délai réel prédit moins délai promis ; négatif : livraison en avance.",
    )
    variant_col.metric("Variante utilisée", str(variant) if variant else MISSING)
    if alert is True:
        st.markdown(
            f":red[**Commande en alerte** : risque égal ou supérieur au seuil de {threshold}.]"
        )
    elif alert is False:
        st.markdown(f":green[Pas d'alerte : risque inférieur au seuil de {threshold}.]")
    if variant in VARIANT_LABELS:
        st.caption(f"Variante {VARIANT_LABELS[variant]}.")


def factors_frame(factors: Any) -> pd.DataFrame:
    """Tableau des principaux facteurs de la prédiction (3 premiers)."""
    rows = []
    for factor in as_list(factors):
        if not isinstance(factor, Mapping):
            continue
        name = str(factor.get("feature") or "")
        contribution = as_float(factor.get("contribution"))
        if contribution is None or contribution == 0:
            effect = MISSING if contribution is None else "neutre"
        else:
            effect = "augmente le risque" if contribution > 0 else "diminue le risque"
        rows.append(
            {
                "Variable": field_label(name),
                "Valeur": fr_value(name, factor.get("value")),
                "Contribution": fr_number(contribution, 4, signed=True),
                "Effet": effect,
            }
        )
        if len(rows) == TOP_FACTORS:
            break
    return pd.DataFrame(rows, columns=["Variable", "Valeur", "Contribution", "Effet"])


def inputs_frame(inputs: Any) -> pd.DataFrame:
    """Champs de la commande (ordre du schéma de l'API) avec libellés français."""
    data = as_dict(inputs)
    schema_fields = list(PredictRequest.model_fields)
    names = [*schema_fields, *(name for name in data if name not in schema_fields)]
    rows = [
        {"Champ": field_label(name), "Valeur": fr_value(name, data.get(name))}
        for name in names
        if name in data
    ]
    return pd.DataFrame(rows, columns=["Champ", "Valeur"])


def decisions_frame(decisions: Iterable[Any]) -> pd.DataFrame:
    """Décisions déjà enregistrées sur une prédiction."""
    rows = [
        {
            "Date": fr_datetime(d.get("created_at"), utc=True),
            "Action": action_label(d.get("action")),
            "Décidé par": str(d.get("decided_by") or MISSING),
            "Note": str(d.get("note") or MISSING),
        }
        for d in decisions
        if isinstance(d, Mapping)
    ]
    return pd.DataFrame(rows, columns=["Date", "Action", "Décidé par", "Note"])


def decision_key(scope: str, prediction_id: str, field: str) -> str:
    """Clé d'un widget du formulaire de décision, propre à une prédiction : chaque commande
    repart de l'action proposée, sans reprendre la saisie faite sur une autre."""
    return f"{scope}_{prediction_id}_decision_{field}"


def record_decision(client: DelayWatchClient, prediction_id: str, scope: str) -> None:
    """Rappel du bouton « Enregistrer la décision » (``POST /v1/decisions``).

    Streamlit l'exécute au début du rendu suivant, avant le rechargement de la file : la
    décision est enregistrée même si la commande sort de la file ou si la file ne se charge
    plus. Le résultat (succès ou erreur en français) est gardé en session pour
    :func:`show_decision_outcome`.
    """
    state = st.session_state
    action = state.get(decision_key(scope, prediction_id, "action"))
    author = str(state.get(decision_key(scope, prediction_id, "by")) or "").strip()
    note = str(state.get(decision_key(scope, prediction_id, "note")) or "").strip() or None
    outcome: dict[str, Any] = {"scope": scope, "prediction_id": prediction_id, "ok": False}
    if not author:
        outcome["message"] = "Indiquer qui prend la décision (champ « Décidé par »)."
    else:
        try:
            client.decide(prediction_id, str(action), author, note)
        except APIError as exc:
            outcome["message"] = f"Enregistrement de la décision impossible : {md_escape(exc)}"
        except Exception as exc:  # filet de sécurité : jamais de trace technique
            logger.error("Décision non enregistrée : %s", type(exc).__name__)
            outcome["message"] = (
                "Enregistrement de la décision impossible (réponse inattendue du client de "
                f"l'API : {type(exc).__name__})."
            )
        else:
            outcome["ok"] = True
            outcome["message"] = (
                f"Décision enregistrée : {md_escape(action_label(action))} (décidée par "
                f"{md_escape(author)})."
            )
    state[DECISION_OUTCOME_KEY] = outcome


def show_decision_outcome(scope: str, prediction_id: str) -> None:
    """Affiche une fois le résultat de l'enregistrement de la décision sur cette prédiction."""
    outcome = st.session_state.get(DECISION_OUTCOME_KEY)
    if not isinstance(outcome, Mapping) or outcome.get("scope") != scope:
        return
    if outcome.get("prediction_id") != prediction_id:
        return
    del st.session_state[DECISION_OUTCOME_KEY]
    (st.success if outcome.get("ok") else st.error)(str(outcome.get("message")))


def render_decision_form(
    client: DelayWatchClient, prediction_id: str, scope: str, alert: Any
) -> None:
    """Formulaire de décision humaine, puis résultat du dernier enregistrement.

    ``scope`` (une page = un scope) et l'identifiant de la prédiction forment les clés des
    widgets ; la décision est enregistrée par le rappel :func:`record_decision`."""
    actions = list(get_args(Action))
    proposed = PROPOSED_ACTION_ALERT if alert is True else PROPOSED_ACTION_NO_ALERT
    st.markdown("#### Décision du responsable logistique")
    st.caption(
        f"Le système propose « {action_label(proposed)} » ; vous décidez. L'action n'est "
        "enregistrée qu'après validation de ce formulaire."
    )
    with st.form(decision_key(scope, prediction_id, "form")):
        st.selectbox(
            "Action décidée",
            actions,
            index=actions.index(proposed),
            format_func=action_label,
            key=decision_key(scope, prediction_id, "action"),
        )
        st.text_input(
            "Décidé par (obligatoire)",
            max_chars=field_constraint(DecisionRequest, "decided_by", "max_length"),
            placeholder="ex. resp.logistique",
            key=decision_key(scope, prediction_id, "by"),
        )
        st.text_area(
            "Note (facultatif)",
            max_chars=field_constraint(DecisionRequest, "note", "max_length"),
            key=decision_key(scope, prediction_id, "note"),
        )
        st.form_submit_button(
            "Enregistrer la décision",
            type="primary",
            key=decision_key(scope, prediction_id, "submit"),
            on_click=record_decision,
            args=(client, prediction_id, scope),
        )
    show_decision_outcome(scope, prediction_id)


# ---------------------------------------------------------------------------
# Page « File des commandes à risque »
# ---------------------------------------------------------------------------

QUEUE_COLUMNS = [
    "Rang",
    "Référence",
    "Évaluée le",
    "Marché",
    "Mode d'expédition",
    "Variante",
    "Probabilité de retard",
    "Alerte",
    "Seuil",
    "Retard estimé (jours)",
    "Score de priorité",
    "Dernière décision",
]


def queue_frame(items: list[Mapping[str, Any]]) -> pd.DataFrame:
    """File des commandes (ordre de l'API = priorité décroissante) en colonnes françaises."""
    rows = [
        {
            "Rang": rank,
            "Référence": str(item.get("order_ref") or MISSING),
            "Évaluée le": fr_datetime(item.get("created_at"), utc=True),
            "Marché": str(item.get("market") or MISSING),
            "Mode d'expédition": str(item.get("shipping_mode") or MISSING),
            "Variante": variant_tag(item.get("variant")),
            "Probabilité de retard": fr_percent(item.get("late_probability")),
            "Alerte": yes_no(item.get("alert")),
            "Seuil": fr_percent(item.get("threshold")),
            "Retard estimé (jours)": fr_number(item.get("estimated_delay_days"), 1),
            "Score de priorité": fr_number(item.get("priority_score"), 1),
            "Dernière décision": action_label(item.get("last_decision")),
        }
        for rank, item in enumerate(items, start=1)
    ]
    return pd.DataFrame(rows, columns=QUEUE_COLUMNS)


def order_choice_labels(items: list[Mapping[str, Any]]) -> dict[str, str]:
    """Libellés uniques (rang inclus) des commandes de la file, par identifiant."""
    labels: dict[str, str] = {}
    for rank, item in enumerate(items, start=1):
        prediction_id = item.get("prediction_id")
        if not prediction_id:
            continue
        parts = [
            f"{rank}. {item.get('order_ref') or 'sans référence'}",
            str(item.get("market") or MISSING),
            fr_percent(item.get("late_probability")),
            "alerte" if item.get("alert") is True else "pas d'alerte",
        ]
        if item.get("variant") == "B":
            parts.append("variante B")
        labels[str(prediction_id)] = " · ".join(parts)
    return labels


def render_order_detail(client: DelayWatchClient, prediction_id: str) -> None:
    """Détail d'une commande de la file : risque, entrées, décisions et formulaire."""
    detail = call_api(
        lambda: client.prediction(prediction_id), "Chargement du détail de la commande impossible"
    )
    if detail is None:
        show_decision_outcome("queue", prediction_id)  # décision déjà traitée par le rappel
        return
    detail = as_dict(detail)
    st.subheader(f"Commande {md_escape(detail.get('order_ref') or 'sans référence')}")
    st.caption(
        f"Prédiction {md_escape(prediction_id)} · évaluée le "
        f"{fr_datetime(detail.get('created_at'), utc=True)} · modèle "
        f"{md_escape(detail.get('model_version') or MISSING)} · score de priorité "
        f"{fr_number(detail.get('priority_score'), 1)}"
    )
    if detail.get("variant") == "B":
        st.warning(LEAK_WARNING_FALLBACK)
    render_risk_summary(detail)
    inputs_col, decisions_col = st.columns(2)
    with inputs_col:
        st.markdown("**Informations de la commande**")
        inputs = inputs_frame(detail.get("input"))
        if inputs.empty:
            st.caption("Entrées de la commande indisponibles.")
        else:
            st.dataframe(inputs, hide_index=True)
    with decisions_col:
        st.markdown("**Décisions enregistrées**")
        table = decisions_frame(as_list(detail.get("decisions")))
        if table.empty:
            st.caption("Aucune décision enregistrée pour cette commande.")
        else:
            st.dataframe(table, hide_index=True)
    render_decision_form(client, prediction_id, "queue", detail.get("alert"))


def remember_selection() -> None:
    """Rappel de la liste « Commande à examiner » : le choix est gardé hors du widget, que
    Streamlit vide quand la commande sort de la file ou quand on change de page."""
    st.session_state[QUEUE_SELECTION_KEY] = st.session_state.get(QUEUE_SELECT_WIDGET)


def page_queue(client: DelayWatchClient) -> None:
    """Page « File des commandes à risque » : filtres, file, puis détail de la commande
    choisie. Le choix est mémorisé en session : son détail (chargé par son identifiant)
    reste affiché même si la commande sort de la file rechargée ou si la file ne se charge
    plus."""
    st.header(PAGE_QUEUE)
    st.caption(
        "Commandes triées par score de priorité décroissant (probabilité de retard × montant "
        "de la commande) : les premières lignes sont à traiter en premier."
    )
    market_col, mode_col, alerts_col, limit_col = st.columns(
        [2, 2, 1, 1], vertical_alignment="bottom"
    )
    market = market_col.selectbox("Marché", [ALL, *get_args(Market)], key="queue_market")
    shipping_mode = mode_col.selectbox(
        "Mode d'expédition", [ALL, *get_args(ShippingMode)], key="queue_shipping_mode"
    )
    only_alerts = alerts_col.checkbox("Alertes seulement", key="queue_only_alerts")
    limit = limit_col.number_input(
        "Nombre maximal de commandes",
        min_value=1,
        max_value=QUEUE_LIMIT_MAX,
        value=QUEUE_LIMIT_DEFAULT,
        step=10,
        key="queue_limit",
    )
    items = call_api(
        lambda: client.predictions(
            only_alerts=bool(only_alerts),
            limit=int(limit),
            market=none_if_all(market),
            shipping_mode=none_if_all(shipping_mode),
        ),
        "Chargement de la file des commandes impossible",
    )
    if items is not None:
        items = [item for item in as_list(items) if isinstance(item, Mapping)]
        render_queue_table(items)
    labels = order_choice_labels(items or [])
    selection = st.session_state.get(QUEUE_SELECTION_KEY)
    if selection and selection not in labels:
        labels[selection] = f"Commande hors de la file affichée (prédiction {selection})"
    if not labels:
        return
    st.divider()
    # La liste déroulante reprend toujours le choix mémorisé (pas de remise à zéro).
    st.session_state[QUEUE_SELECT_WIDGET] = selection or None
    st.selectbox(
        "Commande à examiner",
        list(labels),
        index=None,
        format_func=lambda prediction_id: labels.get(prediction_id, prediction_id),
        placeholder="Choisir une commande de la file…",
        key=QUEUE_SELECT_WIDGET,
        on_change=remember_selection,
    )
    if not selection:
        return
    if items is not None and all(item.get("prediction_id") != selection for item in items):
        st.info(
            "La commande sélectionnée n'est plus dans la file affichée (filtres modifiés ou "
            "commandes plus prioritaires) : son détail reste affiché ci-dessous."
        )
    render_order_detail(client, str(selection))


def render_queue_table(items: list[Mapping[str, Any]]) -> None:
    """Tableau de la file (ordre de l'API) ; message si la file est vide."""
    if not items:
        st.info(
            "Aucune commande dans la file pour ces filtres. Les commandes apparaissent ici après "
            "une évaluation (page « Nouvelle commande », commande delaywatch-predict ou "
            "simulation)."
        )
        return
    n_alerts = sum(1 for item in items if item.get("alert") is True)
    st.markdown(f"**{len(items)} commande(s)** affichée(s), dont **{n_alerts} en alerte**.")
    st.dataframe(
        highlight_rows(queue_frame(items), "Variante", lambda v: str(v).startswith("B")),
        hide_index=True,
    )
    n_variant_b = sum(1 for item in items if item.get("variant") == "B")
    if n_variant_b:
        st.caption(
            f"Lignes surlignées « B (fuite) » : {n_variant_b} commande(s) évaluée(s) avec la "
            "variante B, dont les scores sont surestimés (fuite de la cible documentée, ADR 001)."
        )


# ---------------------------------------------------------------------------
# Page « Nouvelle commande »
# ---------------------------------------------------------------------------


def choice_input(container: DeltaGenerator, name: str, choices: Any) -> str:
    """Liste déroulante d'un champ ``Literal`` (valeur par défaut : ``PREDICT_EXAMPLE``)."""
    options = list(get_args(choices))
    default = PREDICT_EXAMPLE.get(name)
    index = options.index(default) if default in options else 0
    return container.selectbox(field_label(name), options, index=index, key=f"new_{name}")


def text_field(container: DeltaGenerator, name: str) -> str:
    """Champ texte (longueur maximale reprise du schéma de l'API)."""
    return container.text_input(
        field_label(name),
        value=str(PREDICT_EXAMPLE.get(name) or ""),
        max_chars=field_constraint(PredictRequest, name, "max_length"),
        key=f"new_{name}",
    )


def int_field(container: DeltaGenerator, name: str) -> int:
    """Champ entier (bornes reprises du schéma de l'API)."""
    lower, upper = int_bounds(name)
    value = int(PREDICT_EXAMPLE.get(name) or lower or 0)
    number = container.number_input(
        field_label(name), min_value=lower, max_value=upper, value=value, step=1, key=f"new_{name}"
    )
    return int(number)


def amount_field(container: DeltaGenerator, name: str) -> float:
    """Montant (borne basse reprise du schéma de l'API)."""
    lower = field_constraint(PredictRequest, name, "ge")
    number = container.number_input(
        field_label(name),
        min_value=float(lower) if lower is not None else None,
        value=float(PREDICT_EXAMPLE.get(name) or 0.0),
        step=1.0,
        format="%.2f",
        key=f"new_{name}",
    )
    return float(number)


def order_form() -> tuple[bool, dict[str, Any] | None]:
    """Formulaire de commande ; retourne (formulaire soumis, requête ``PredictRequest`` à
    envoyer). La requête vaut ``None`` sans soumission ou si la saisie est refusée (erreur
    affichée à l'utilisateur)."""
    example_date = parse_datetime(PREDICT_EXAMPLE.get("order_date")) or datetime.now()
    with st.form("new_order_form"):
        st.markdown("**Commande**")
        ref_col, day_col, time_col = st.columns(3)
        order_ref = ref_col.text_input(
            f"{field_label('order_ref')} (facultatif)",
            value=str(PREDICT_EXAMPLE.get("order_ref") or ""),
            max_chars=field_constraint(PredictRequest, "order_ref", "max_length"),
            key="new_order_ref",
        )
        order_day = day_col.date_input(
            "Date de commande", value=example_date.date(), format="DD/MM/YYYY", key="new_order_day"
        )
        order_time = time_col.time_input(
            "Heure de commande", value=example_date.time(), step=60, key="new_order_time"
        )
        days_col, mode_col, payment_col = st.columns(3)
        scheduled_days = int_field(days_col, "scheduled_days")
        shipping_mode = choice_input(mode_col, "shipping_mode", ShippingMode)
        payment_type = choice_input(payment_col, "payment_type", PaymentType)

        st.markdown("**Destination, produit et client**")
        market_col, region_col, country_col = st.columns(3)
        market = choice_input(market_col, "market", Market)
        order_region = text_field(region_col, "order_region")
        order_country = text_field(country_col, "order_country")
        category_col, department_col, segment_col = st.columns(3)
        category_name = text_field(category_col, "category_name")
        department_name = text_field(department_col, "department_name")
        customer_segment = choice_input(segment_col, "customer_segment", CustomerSegment)

        st.markdown("**Montants et quantités**")
        quantity_col, items_col, sales_col, total_col = st.columns(4)
        quantity_total = int_field(quantity_col, "quantity_total")
        n_items = int_field(items_col, "n_items")
        sales = amount_field(sales_col, "sales")
        order_total = amount_field(total_col, "order_total")

        st.markdown("**Commande expédiée (facultatif)**")
        shipped = st.checkbox(
            "Commande déjà expédiée : utiliser la date d'expédition (variante B)", key="new_shipped"
        )
        ship_day_col, ship_time_col = st.columns(2)
        ship_day = ship_day_col.date_input(
            "Date d'expédition", value=example_date.date(), format="DD/MM/YYYY", key="new_ship_day"
        )
        ship_time = ship_time_col.time_input(
            "Heure d'expédition", value=example_date.time(), step=60, key="new_ship_time"
        )
        st.caption(
            "Variante B : ses scores sont surestimés (fuite de la cible documentée, ADR 001). "
            "Sans case cochée, la variante A (validation de la commande) est utilisée."
        )
        submitted = st.form_submit_button(
            "Évaluer le risque de retard", type="primary", key="new_order_submit"
        )
    if not submitted:
        return False, None

    texts = {
        "order_region": order_region,
        "order_country": order_country,
        "category_name": category_name,
        "department_name": department_name,
    }
    texts = {name: (value or "").strip() for name, value in texts.items()}
    missing = [field_label(name) for name in REQUIRED_TEXT_FIELDS if not texts[name]]
    if missing:
        st.error(f"Champs obligatoires à remplir : {', '.join(missing)}.")
        return True, None
    if not isinstance(order_day, date) or not isinstance(order_time, time):
        st.error("Indiquer la date et l'heure de la commande.")
        return True, None
    order_date = datetime.combine(order_day, order_time)
    payload: dict[str, Any] = {
        "order_date": order_date,
        "scheduled_days": scheduled_days,
        "shipping_mode": shipping_mode,
        "market": market,
        **texts,
        "quantity_total": quantity_total,
        "sales": sales,
        "order_total": order_total,
        "n_items": n_items,
        "payment_type": payment_type,
        "customer_segment": customer_segment,
    }
    if (order_ref or "").strip():
        payload["order_ref"] = order_ref.strip()
    if shipped:
        if not isinstance(ship_day, date) or not isinstance(ship_time, time):
            st.error("Indiquer la date et l'heure d'expédition, ou décocher la case.")
            return True, None
        shipping_date = datetime.combine(ship_day, ship_time)
        if shipping_date < order_date:
            st.error("La date d'expédition doit être postérieure ou égale à la date de commande.")
            return True, None
        payload["shipping_date"] = shipping_date
    return True, payload


def order_summary(order: Mapping[str, Any]) -> str:
    """Rappel (Markdown échappé) de la commande évaluée : le formulaire a pu changer depuis."""
    parts = [
        f"Commande évaluée : {order.get('order_ref') or 'sans référence'}",
        f"passée le {fr_datetime(order.get('order_date'))}",
        f"{order.get('market') or MISSING}, {order.get('order_country') or MISSING}",
        str(order.get("shipping_mode") or MISSING),
        f"montant {fr_number(order.get('order_total'), 2)}",
    ]
    if order.get("shipping_date"):
        parts.append(f"expédiée le {fr_datetime(order.get('shipping_date'))}")
    return md_escape(" · ".join(parts))


def render_prediction_result(
    result: Mapping[str, Any], order: Mapping[str, Any] | None = None
) -> None:
    """Résultat d'une prédiction (critère d'acceptation de l'étude de conception), précédé
    du rappel de la commande évaluée."""
    st.subheader("Résultat de la prédiction")
    if order:
        st.caption(order_summary(order))
    variant = result.get("variant")
    if variant == "B":
        warning = result.get("warning")
        # Le texte de repli commence déjà par « Variante B : ».
        st.warning(f"Variante B : {md_escape(warning)}" if warning else LEAK_WARNING_FALLBACK)
    render_risk_summary(result)
    priority_col, time_col, computed_col = st.columns(3)
    priority_col.metric(
        "Score de priorité",
        fr_number(result.get("priority_score"), 1),
        help="Probabilité de retard × montant de la commande (ordre de la file).",
    )
    time_col.metric("Temps de calcul", fr_ms(result.get("computation_ms")))
    computed_col.metric(
        "Calculée le", fr_datetime(result.get("computed_at"), seconds=True, utc=True)
    )
    st.markdown(
        f"**Version du modèle** : {md_escape(result.get('model_version') or MISSING)} · "
        f"identifiant de prédiction : {md_escape(result.get('prediction_id') or MISSING)}"
    )
    known = [field_label(name) for name in as_list(result.get("known_features"))]
    known_text = md_escape(", ".join(known)) if known else MISSING
    st.markdown(
        f"**Variables connues par la variante {md_escape(variant or MISSING)} ({len(known)})** "
        f": {known_text}"
    )
    st.markdown(f"**Principaux facteurs de la prédiction ({TOP_FACTORS} premiers)**")
    factors = factors_frame(result.get("top_factors"))
    if factors.empty:
        st.caption("Aucun facteur explicatif fourni pour cette prédiction.")
    else:
        st.dataframe(factors, hide_index=True)


def page_new_order(client: DelayWatchClient) -> None:
    """Page « Nouvelle commande » : formulaire, résultat et décision."""
    st.header(PAGE_NEW_ORDER)
    st.caption(
        "Saisir une commande pour estimer son risque de retard. Seules des informations "
        "connues avant la livraison sont demandées (aucune donnée personnelle)."
    )
    submitted, payload = order_form()
    if submitted:
        # Nouvelle saisie : l'ancien résultat ne correspond plus au formulaire (même refusée).
        st.session_state.pop(LAST_PREDICTION_KEY, None)
    if payload is not None:
        result = call_api(lambda: client.predict(payload), "Prédiction impossible")
        if result is not None:
            st.session_state[LAST_PREDICTION_KEY] = {"result": as_dict(result), "payload": payload}
    last = as_dict(st.session_state.get(LAST_PREDICTION_KEY))
    result = as_dict(last.get("result"))
    if not result:
        return
    st.divider()
    render_prediction_result(result, as_dict(last.get("payload")))
    prediction_id = result.get("prediction_id")
    if prediction_id:
        render_decision_form(client, str(prediction_id), "new", result.get("alert"))


# ---------------------------------------------------------------------------
# Page « Pilotage »
# ---------------------------------------------------------------------------

LATE_RATE_COLUMN = "Taux de retard réel (entraînement)"
MARKET_COLUMNS = [
    "Marché",
    "Prédictions",
    "Taux d'alerte",
    LATE_RATE_COLUMN,
    "Probabilité moyenne",
    "Taux d'alerte récent",
    "Taux d'alerte de référence",
    "Dérive",
]


def merge_markets(by_market: Mapping[str, Any], drift_markets: list[Any]) -> list[dict[str, Any]]:
    """Statistiques par marché (``/stats``) complétées par la dérive par marché (phase 5)."""
    drift_rows = {
        str(row["market"]): row
        for row in drift_markets
        if isinstance(row, Mapping) and row.get("market")
    }
    names = list(dict.fromkeys([*(str(name) for name in by_market), *drift_rows]))
    merged = []
    for name in names:
        stats, drift = as_dict(by_market.get(name)), as_dict(drift_rows.get(name))
        merged.append(
            {
                "market": name,
                "n_predictions": stats.get("n_predictions"),
                "alert_rate": stats.get("alert_rate"),
                "late_rate_train": drift.get("late_rate_train"),
                "mean_probability": stats.get("mean_probability"),
                "alert_rate_recent": drift.get("alert_rate_recent"),
                "alert_rate_ref": drift.get("alert_rate_ref"),
                "drift": drift.get("drift"),
            }
        )
    return merged


def market_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Tableau français des statistiques par marché."""
    formatted = [
        {
            "Marché": row["market"],
            "Prédictions": fr_int(row["n_predictions"]),
            "Taux d'alerte": fr_percent(row["alert_rate"]),
            LATE_RATE_COLUMN: fr_percent(row["late_rate_train"]),
            "Probabilité moyenne": fr_percent(row["mean_probability"]),
            "Taux d'alerte récent": fr_percent(row["alert_rate_recent"]),
            "Taux d'alerte de référence": fr_percent(row["alert_rate_ref"]),
            "Dérive": yes_no(row["drift"]),
        }
        for row in rows
    ]
    return pd.DataFrame(formatted, columns=MARKET_COLUMNS)


def market_chart_data(rows: list[dict[str, Any]]) -> pd.DataFrame | None:
    """Taux d'alerte et taux de retard réel (en %) par marché ; ``None`` sans taux réel."""
    if not any(as_float(row["late_rate_train"]) is not None for row in rows):
        return None

    def percent(value: Any) -> float:
        number = as_float(value)
        return number * 100 if number is not None else math.nan

    return pd.DataFrame(
        {
            "Taux d'alerte (%)": [percent(row["alert_rate"]) for row in rows],
            "Taux de retard réel, entraînement (%)": [
                percent(row["late_rate_train"]) for row in rows
            ],
        },
        index=pd.Index([row["market"] for row in rows], name="Marché"),
    )


def drift_numeric_frame(items: list[Any]) -> pd.DataFrame:
    """Dérive des variables numériques."""
    columns = [
        "Variable",
        "Moyenne de référence",
        "Écart-type de référence",
        "Moyenne récente",
        "Écart normalisé",
        "Dérive",
    ]
    rows = [
        {
            "Variable": field_label(item.get("feature")),
            "Moyenne de référence": fr_number(item.get("mean_ref"), 2),
            "Écart-type de référence": fr_number(item.get("std_ref"), 2),
            "Moyenne récente": fr_number(item.get("mean_recent"), 2),
            "Écart normalisé": fr_number(item.get("mean_shift"), 2),
            "Dérive": yes_no(item.get("drift")),
        }
        for item in items
        if isinstance(item, Mapping)
    ]
    return pd.DataFrame(rows, columns=columns)


def drift_categorical_frame(items: list[Any]) -> pd.DataFrame:
    """Dérive des parts de catégories (mode d'expédition, marché…)."""
    columns = [
        "Variable",
        "Valeur",
        "Part de référence",
        "Part récente",
        "Écart normalisé",
        "Dérive",
    ]
    rows = [
        {
            "Variable": field_label(item.get("feature")),
            "Valeur": str(item.get("value") if item.get("value") is not None else MISSING),
            "Part de référence": fr_percent(item.get("share_ref")),
            "Part récente": fr_percent(item.get("share_recent")),
            "Écart normalisé": fr_number(item.get("mean_shift"), 2),
            "Dérive": yes_no(item.get("drift")),
        }
        for item in items
        if isinstance(item, Mapping)
    ]
    return pd.DataFrame(rows, columns=columns)


def render_drift(drift: Any) -> None:
    """Section « Dérive des données » (résultat de la phase 5 repris par ``/stats``)."""
    if not isinstance(drift, Mapping):
        st.info(
            "Aucun calcul de dérive disponible pour l'instant. Pour le lancer depuis la racine "
            f"du projet : `{DRIFT_COMMAND}` ; le résultat apparaît ensuite sur cette page."
        )
        return
    status = drift.get("status")
    message = str(drift.get("message") or DRIFT_DEFAULT_MESSAGES.get(str(status), ""))
    message = message or f"Statut de dérive inconnu : {status or MISSING}."
    show = {"drift": st.error, "ok": st.success, "not_enough_data": st.info}.get(
        str(status), st.warning
    )
    show(md_escape(message))
    st.caption(
        f"Calcul du {fr_datetime(drift.get('computed_at'), utc=True)} sur "
        f"{fr_int(drift.get('n_predictions'))} prédiction(s) récente(s) (minimum "
        f"{fr_int(drift.get('min_requests'))}) · seuil d'écart normalisé : "
        f"{fr_number(drift.get('mean_shift_threshold'), 2)} · part maximale de nouvelles "
        f"catégories : {fr_percent(drift.get('new_category_share_max'))}."
    )
    drifted = [md_escape(drifted_label(entry)) for entry in as_list(drift.get("drifted"))]
    if drifted:
        st.markdown("**Variables en dérive** : " + ", ".join(drifted))

    def is_drift(value: Any) -> bool:
        return value == "Oui"

    numeric = drift_numeric_frame(as_list(drift.get("numeric")))
    if not numeric.empty:
        st.markdown("**Variables numériques**")
        st.dataframe(highlight_rows(numeric, "Dérive", is_drift), hide_index=True)
    categorical = drift_categorical_frame(as_list(drift.get("categorical")))
    if not categorical.empty:
        st.markdown("**Parts des catégories**")
        st.dataframe(highlight_rows(categorical, "Dérive", is_drift), hide_index=True)

    new_categories = drift.get("new_categories")
    if isinstance(new_categories, Mapping):
        values = [md_escape(value) for value in as_list(new_categories.get("values"))]
        listed = ", ".join(values) if values else "aucune"
        text = (
            f"**Nouvelles catégories** (absentes de l'entraînement) : {listed} · part des "
            f"prédictions récentes : {fr_percent(new_categories.get('share'))}"
        )
        if new_categories.get("drift") is True:
            text = f":red[{text} · seuil dépassé]"
        st.markdown(text)


def page_monitoring(client: DelayWatchClient) -> None:
    """Page « Pilotage » : activité, taux d'alerte par marché, latence et dérive."""
    st.header(PAGE_MONITORING)
    stats = call_api(client.stats, "Chargement des statistiques impossible")
    if stats is None:
        return
    stats = as_dict(stats)

    st.subheader("Activité du service")
    columns = st.columns(6)
    columns[0].metric("Prédictions enregistrées", fr_int(stats.get("n_predictions")))
    columns[1].metric("Requêtes depuis le démarrage", fr_int(stats.get("n_requests_since_start")))
    columns[2].metric("Taux d'alerte", fr_percent(stats.get("alert_rate")))
    columns[3].metric("Probabilité moyenne", fr_percent(stats.get("mean_probability")))
    columns[4].metric("Latence p50", fr_ms(stats.get("latency_ms_p50")))
    columns[5].metric("Latence p95", fr_ms(stats.get("latency_ms_p95")))

    by_variant = stats.get("by_variant")
    variants = list(dict.fromkeys([*get_args(VariantName), *as_dict(by_variant)]))
    st.markdown("**Prédictions par variante**")
    for column, variant in zip(st.columns(len(variants)), variants, strict=True):
        count = as_dict(by_variant).get(variant, 0) if isinstance(by_variant, Mapping) else None
        column.metric(f"Variante {md_escape(variant)}", fr_int(count))

    drift = stats.get("drift") if isinstance(stats.get("drift"), Mapping) else None
    st.subheader("Taux d'alerte par marché")
    rows = merge_markets(
        as_dict(stats.get("by_market")), as_list(drift.get("markets")) if drift else []
    )
    if not rows:
        st.info("Aucune prédiction enregistrée : pas encore de statistiques par marché.")
    else:
        st.dataframe(
            highlight_rows(market_frame(rows), "Dérive", lambda value: value == "Oui"),
            hide_index=True,
        )
        chart = market_chart_data(rows)
        if chart is None:
            st.caption(
                f"La colonne « {LATE_RATE_COLUMN} » est remplie après un calcul de dérive "
                "(voir ci-dessous)."
            )
        else:
            st.bar_chart(chart, stack=False, y_label="%")
            st.caption(
                "Taux d'alerte du modèle comparé au taux de retard réellement observé sur "
                "l'entraînement, par marché."
            )

    st.subheader("Dérive des données")
    render_drift(stats.get("drift"))


# ---------------------------------------------------------------------------
# Page « Assistant procédures » (phase 7)
# ---------------------------------------------------------------------------

ASSISTANT_PRIVACY_INFO = (
    "Si le mode génératif est activé sur l'API, la question est envoyée au service Claude "
    "d'Anthropic avec les seuls extraits retrouvés : n'y saisissez aucune donnée de commande "
    "ni de client."
)
#: Mode de réponse de ``POST /v1/assistant`` → explication affichée sous la réponse.
ASSISTANT_EXTRACTIVE_LABEL = "Mode extractif : passages les plus proches, sans modèle de langage."
ASSISTANT_GENERATIVE_LABEL = (
    "Mode génératif : réponse rédigée par {llm_model} à partir des seuls passages ci-dessous."
)


def assistant_mode_label(result: Mapping[str, Any]) -> str:
    """Explication du mode de réponse (extractif ou génératif, modèle échappé)."""
    mode = result.get("mode")
    if mode == "extractive":
        return ASSISTANT_EXTRACTIVE_LABEL
    if mode == "generative":
        model = md_escape(result.get("llm_model") or "un modèle de langage")
        return ASSISTANT_GENERATIVE_LABEL.format(llm_model=model)
    return f"Mode de réponse : {md_escape(mode or MISSING)}."


def source_label(rank: int, source: Mapping[str, Any]) -> str:
    """Titre (échappé) d'une source : « [1] Titre — Section », ou « [1] Titre » sans
    section."""
    title = str(source.get("title") or source.get("doc") or MISSING)
    section = source.get("section")
    return md_escape(f"[{rank}] {title} — {section}" if section else f"[{rank}] {title}")


def render_assistant_result(question: str, result: Mapping[str, Any]) -> None:
    """Réponse de l'assistant : question posée, avertissement éventuel, réponse, mode, puis
    sources dépliables (document, score, passage). Tout texte de l'API est échappé."""
    st.subheader("Réponse")
    if question:
        st.caption(f"Question posée : {md_escape(question)}")
    notice = result.get("notice")
    if notice:
        st.warning(md_escape(notice))
    answer = result.get("answer")
    st.markdown(md_escape_lines(answer) if answer else "Aucune réponse fournie par l'API.")
    st.caption(assistant_mode_label(result))
    sources = [source for source in as_list(result.get("sources")) if isinstance(source, Mapping)]
    st.markdown(f"**Sources ({len(sources)})**")
    if not sources:
        st.caption("Aucun passage de procédure assez proche de la question.")
    for rank, source in enumerate(sources, start=1):
        with st.expander(source_label(rank, source)):
            st.caption(
                f"Document : {md_escape(source.get('doc') or MISSING)} · score de "
                f"similarité : {fr_number(source.get('score'), 2)}"
            )
            passage = source.get("passage")
            st.markdown(md_escape_lines(passage) if passage else MISSING)


def page_assistant(client: DelayWatchClient) -> None:
    """Page « Assistant procédures » : question sur les procédures logistiques fictives et
    réponse de ``POST /v1/assistant`` avec ses sources ; la dernière réponse est gardée en
    session. Les erreurs de l'API sont affichées en français (jamais de trace)."""
    st.header(PAGE_ASSISTANT)
    st.caption("Réponses tirées de procédures logistiques **fictives** (projet pédagogique).")
    st.info(ASSISTANT_PRIVACY_INFO)
    min_chars = int(field_constraint(AssistantRequest, "question", "min_length") or 1)
    with st.form("assistant_form"):
        question = st.text_area(
            "Question sur les procédures",
            max_chars=field_constraint(AssistantRequest, "question", "max_length"),
            placeholder="ex. Quand faut-il surclasser une expédition en alerte ?",
            key=ASSISTANT_QUESTION_KEY,
        )
        submitted = st.form_submit_button("Demander", type="primary", key="assistant_submit")
    if submitted:
        # Nouvelle question : l'ancienne réponse ne lui correspond plus (même refusée).
        st.session_state.pop(LAST_ANSWER_KEY, None)
        question = (question or "").strip()
        if len(question) < min_chars:
            st.error(f"Question trop courte : saisir au moins {min_chars} caractères.")
        else:
            with st.spinner("Recherche dans les procédures…"):
                result = call_api(
                    lambda: client.assistant(question), "Réponse de l'assistant impossible"
                )
            if result is not None:
                st.session_state[LAST_ANSWER_KEY] = {
                    "question": question,
                    "result": as_dict(result),
                }
    last = as_dict(st.session_state.get(LAST_ANSWER_KEY))
    result = as_dict(last.get("result"))
    if not result:
        return
    st.divider()
    render_assistant_result(str(last.get("question") or ""), result)


# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------

#: Pages toujours proposées (une page de plus = une ligne).
PAGES: dict[str, Callable[[DelayWatchClient], None]] = {
    PAGE_QUEUE: page_queue,
    PAGE_NEW_ORDER: page_new_order,
    PAGE_MONITORING: page_monitoring,
}
#: Pages proposées seulement si le champ indiqué du dernier ``/health`` vaut ``True``
#: (après les pages toujours proposées).
OPTIONAL_PAGES: dict[str, tuple[str, Callable[[DelayWatchClient], None]]] = {
    PAGE_ASSISTANT: ("assistant_available", page_assistant),
}


def available_pages(health: Mapping[str, Any] | None) -> list[str]:
    """Pages proposées dans la navigation selon la réponse de ``/health`` (``None`` : état
    inconnu, seules les pages toujours proposées)."""
    status = as_dict(health)
    optional = [page for page, (field, _) in OPTIONAL_PAGES.items() if status.get(field) is True]
    return [*PAGES, *optional]


def page_renderer(page: Any) -> Callable[[DelayWatchClient], None]:
    """Fonction d'affichage d'une page (page inconnue : la file des commandes)."""
    if page in OPTIONAL_PAGES:
        return OPTIONAL_PAGES[page][1]
    return PAGES.get(page, page_queue)


def render_sidebar(client: DelayWatchClient | None) -> str:
    """Barre latérale : navigation, puis état de l'API ; retourne la page choisie.

    La navigation est placée dans un conteneur créé avant l'état de l'API mais rempli après
    lui : la liste des pages dépend du ``/health`` qui vient d'être lu. Une page mémorisée
    qui n'est plus proposée (ex. index des procédures retiré de l'API) est remplacée par la
    première page."""
    st.sidebar.header("DelayWatch")
    navigation = st.sidebar.container()
    st.sidebar.divider()
    st.sidebar.subheader("État de l'API")
    health = None
    if client is None:
        st.sidebar.error("API injoignable : accès à l'API non configuré.")
    else:
        health = render_api_status(client)
    pages = available_pages(health)
    if NAV_KEY in st.session_state and st.session_state[NAV_KEY] not in pages:
        st.session_state[NAV_KEY] = pages[0]
    page = navigation.radio("Navigation", pages, key=NAV_KEY)
    return str(page)


def keep_widget_state(current_page: Any) -> None:
    """Conserve la saisie des widgets des autres pages (astuce documentée de Streamlit) :
    réaffecter leur valeur en session empêche Streamlit de l'effacer en fin de rendu. Les
    widgets de la page affichée ne sont pas réaffectés (valeur par défaut et valeur de
    session en conflit)."""
    for page, keys in PERSISTENT_WIDGETS.items():
        if page == current_page:
            continue
        for key in keys:
            if key in st.session_state:
                st.session_state[key] = st.session_state[key]


def main() -> None:
    """Point d'entrée de l'interface (``streamlit run ui/app.py``)."""
    st.set_page_config(page_title="DelayWatch", layout="wide")
    st.title("DelayWatch : risque de retard des livraisons")
    client = get_client()
    page = None
    try:  # filet de sécurité (barre latérale comprise) : jamais de trace technique à l'écran
        page = render_sidebar(client)
        if client is not None:
            page_renderer(page)(client)
    except Exception:
        logger.exception("Erreur inattendue sur la page « %s »", page)
        st.error(
            "Erreur inattendue lors de l'affichage de la page. Réessayer ; si le problème "
            "persiste, consulter les journaux de l'interface."
        )
    finally:
        # Saisie des autres pages conservée ; appelé une fois la page affichée connue (la
        # navigation peut revenir à la première page si l'assistant n'est plus proposé).
        keep_widget_state(page)
        # Le résultat d'une décision n'est affiché qu'au rendu qui suit l'enregistrement.
        st.session_state.pop(DECISION_OUTCOME_KEY, None)


if __name__ == "__main__":
    main()
