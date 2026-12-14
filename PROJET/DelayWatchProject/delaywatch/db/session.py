"""Connexion à la base : moteur depuis ``DATABASE_URL`` et dépendance ``get_session``.

PostgreSQL en production (``postgresql+psycopg://…``) ; SQLite accepté pour les tests et le
développement local (``sqlite:///./delaywatch.db``).
"""

from __future__ import annotations

from collections.abc import Iterator

from fastapi import Request
from sqlalchemy import Engine, create_engine, text
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from delaywatch.db.models import Base


def make_engine(database_url: str) -> Engine:
    """Crée le moteur SQLAlchemy (options adaptées à SQLite si besoin)."""
    if database_url.startswith("sqlite"):
        kwargs: dict = {"connect_args": {"check_same_thread": False}}
        if ":memory:" in database_url or database_url in {"sqlite://", "sqlite:///"}:
            kwargs["poolclass"] = StaticPool  # une seule connexion partagée en mémoire
        return create_engine(database_url, **kwargs)
    return create_engine(database_url, pool_pre_ping=True)


def make_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Fabrique de sessions liée au moteur."""
    return sessionmaker(bind=engine, expire_on_commit=False)


def create_tables(engine: Engine) -> None:
    """Crée les tables absentes (sans effet si ``init.sql`` les a déjà créées)."""
    Base.metadata.create_all(engine)


def database_reachable(engine: Engine) -> bool:
    """Vrai si la base répond à ``SELECT 1``."""
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception:  # noqa: BLE001 - toute erreur de connexion = base injoignable
        return False


def get_session(request: Request) -> Iterator[Session]:
    """Dépendance FastAPI : une session par requête, fermée à la fin."""
    session = request.app.state.session_factory()
    try:
        yield session
    finally:
        session.close()
