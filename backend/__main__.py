"""Run the backend: ``python -m backend --db-config path/to/credentials.env``.

Then open http://127.0.0.1:8000 to type reviews; every analysed review is
saved in MySQL.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .config import DEFAULT_CONFIG_FILE, ENV_VAR, ConfigError, DatabaseConfig, load_config, resolve_config_path

DEFAULT_MODEL = "models/review_analyzer.joblib"


def connection_hint(exc: BaseException, config: DatabaseConfig, config_path: Path) -> str | None:
    """A next step for the common MySQL connection errors, or None."""
    orig = getattr(exc, "orig", exc)
    code = (getattr(orig, "args", None) or [None])[0]
    if code == 1045:  # Access denied for user (wrong user name or password)
        return (
            f"MySQL refused the user name or password. Check MYSQL_USER and MYSQL_PASSWORD in {config_path}, "
            "or create that MySQL user first (README, step 3)."
        )
    if code == 1044:  # Access denied for user to database
        return (
            f"The MySQL user may not use the database {config.database!r}. As a MySQL admin, run:\n"
            f"    GRANT ALL PRIVILEGES ON `{config.database}`.* TO '{config.user}'@'localhost';"
        )
    if code == 2003:  # Can't connect to MySQL server
        return (
            f"No MySQL server answered at {config.host}:{config.port}. Is it running? On Ubuntu:\n"
            "    sudo systemctl start mysql"
        )
    return None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m backend", description=__doc__.splitlines()[0])
    parser.add_argument(
        "--db-config",
        default=None,
        help=f"credentials file for MySQL (default: ${ENV_VAR} or {DEFAULT_CONFIG_FILE})",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"trained model (default: {DEFAULT_MODEL})")
    parser.add_argument("--host", default="127.0.0.1", help="interface to listen on (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="port (default: 8000)")
    parser.add_argument(
        "--no-create-database",
        action="store_true",
        help="do not try to CREATE DATABASE when it does not exist yet",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    try:
        config = load_config(args.db_config)
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"Database credentials: {resolve_config_path(args.db_config)} -> {config.describe()}")

    model_path = Path(args.model)
    if not model_path.is_file():
        print(
            f"error: no trained model at {model_path}. Train it first with\n"
            "    python -m review_nlp train",
            file=sys.stderr,
        )
        return 2

    from sqlalchemy.exc import SQLAlchemyError

    from review_nlp.models import ReviewAnalyzer

    from .app import create_app
    from .db import ReviewStore

    try:
        store = ReviewStore.from_config(config, create_database=not args.no_create_database)
    except SQLAlchemyError as exc:
        print(f"error: cannot connect to {config.describe()}: {exc.__class__.__name__}: {getattr(exc, 'orig', exc)}", file=sys.stderr)
        hint = connection_hint(exc, config, resolve_config_path(args.db_config))
        if hint:
            print(hint, file=sys.stderr)
        return 1
    print(f"Loading model from {model_path} ...")
    model = ReviewAnalyzer.load(model_path)

    import uvicorn

    print(f"Open http://{args.host}:{args.port} in your browser")
    uvicorn.run(create_app(model, store), host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
