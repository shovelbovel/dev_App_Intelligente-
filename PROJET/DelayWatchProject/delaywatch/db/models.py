"""Tables de la base (SQLAlchemy 2.0, ORM typé) : prédictions et décisions humaines.

La DDL PostgreSQL équivalente est dans ``delaywatch/db/init.sql`` (montée dans le conteneur
``db``) ; un test vérifie que les deux restent alignées. ``input_json`` ne contient que les
champs autorisés du schéma de requête (aucune donnée personnelle ni post-livraison).
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utc_now() -> datetime:
    """Date et heure courantes en UTC (avec fuseau)."""
    return datetime.now(UTC)


class Base(DeclarativeBase):
    """Base déclarative commune."""


class Prediction(Base):
    """Une prédiction rendue par l'API (une commande, une variante)."""

    __tablename__ = "predictions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    order_ref: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, index=True
    )
    variant: Mapped[str] = mapped_column(String(1))
    probability: Mapped[float] = mapped_column(Float)
    alert: Mapped[bool] = mapped_column(Boolean, index=True)
    threshold: Mapped[float] = mapped_column(Float)
    estimated_delay_days: Mapped[float] = mapped_column(Float)
    priority_score: Mapped[float] = mapped_column(Float, index=True)
    model_version: Mapped[str] = mapped_column(String(64))
    market: Mapped[str] = mapped_column(String(32), index=True)
    shipping_mode: Mapped[str] = mapped_column(String(32))
    input_json: Mapped[dict[str, Any]] = mapped_column(JSON().with_variant(JSONB(), "postgresql"))

    decisions: Mapped[list[Decision]] = relationship(
        back_populates="prediction", order_by="Decision.created_at"
    )


class Decision(Base):
    """Décision prise par un humain sur une prédiction (étude §8 Q6)."""

    __tablename__ = "decisions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    prediction_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("predictions.id", ondelete="CASCADE"), index=True
    )
    action: Mapped[str] = mapped_column(String(32))
    decided_by: Mapped[str] = mapped_column(String(64))
    note: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)

    prediction: Mapped[Prediction] = relationship(back_populates="decisions")
