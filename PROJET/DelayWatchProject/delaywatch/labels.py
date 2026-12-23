"""Libellés français partagés par l'interface Streamlit et la commande ``delaywatch-predict``.

Une seule table de libellés : les noms techniques (anglais) des champs de ``PredictRequest``,
des variables des modèles et des actions de l'API ne sont jamais montrés tels quels à
l'utilisateur.
"""

from __future__ import annotations

from typing import Any

#: Libellés des champs de ``PredictRequest`` et des variables des modèles (variantes A et B).
FIELD_LABELS: dict[str, str] = {
    "order_ref": "Référence de la commande",
    "order_date": "Date de commande",
    "scheduled_days": "Délai de livraison promis (jours)",
    "shipping_mode": "Mode d'expédition",
    "market": "Marché",
    "order_region": "Région de la commande",
    "order_country": "Pays de la commande",
    "category_name": "Catégorie principale",
    "department_name": "Rayon principal",
    "quantity_total": "Quantité totale d'articles",
    "sales": "Ventes avant remise",
    "order_total": "Montant total de la commande",
    "n_items": "Nombre de lignes de commande",
    "payment_type": "Type de paiement",
    "customer_segment": "Segment client",
    "shipping_date": "Date d'expédition",
    "order_weekday": "Jour de la semaine de la commande",
    "order_month": "Mois de la commande",
    "prep_days": "Délai de préparation (jours)",
}

#: Libellés des actions de l'API (``Action`` dans ``delaywatch/api/schemas.py``).
ACTION_LABELS: dict[str, str] = {
    "upgrade_shipping": "Surclasser l'expédition",
    "prioritize_warehouse": "Prioriser en entrepôt",
    "notify_customer": "Prévenir le client",
    "no_action": "Aucune action",
}

#: Avertissement de repli pour la variante B si l'API n'en fournit pas (fuite, ADR 001).
LEAK_WARNING_FALLBACK = (
    "Variante B : la date d'expédition contient en pratique le délai réel (fuite de la cible "
    "documentée, ADR 001). Les scores de cette variante sont surestimés : à interpréter avec "
    "prudence."
)


def field_label(name: Any, missing: str = "—") -> str:
    """Libellé français d'un champ ou d'une variable (nom brut s'il est inconnu)."""
    if not name:
        return missing
    return FIELD_LABELS.get(str(name), str(name))


def action_label(action: Any, missing: str = "—") -> str:
    """Libellé français d'une action de l'API (code brut s'il est inconnu)."""
    if not action:
        return missing
    return ACTION_LABELS.get(str(action), str(action))
