"""Database settings, read from a credentials file that is never committed.

The file is chosen, in this order, by:

1. the ``--db-config`` command-line option of ``python -m backend``;
2. the ``REVIEW_DB_CONFIG`` environment variable;
3. ``db_credentials.env`` in the working directory.

Three formats are understood, picked by the file extension:

* ``.env`` (or no extension): ``KEY=VALUE`` lines, ``#`` comments allowed;
* ``.json``: one object;
* ``.ini`` / ``.cfg``: the first section (for example ``[mysql]``).

Common spellings of the keys are accepted, for example ``MYSQL_HOST``,
``DB_HOST`` or ``host``; see :data:`KEY_ALIASES`. A complete SQLAlchemy URL
can be given instead as ``DATABASE_URL``.
"""

from __future__ import annotations

import configparser
import json
import os
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy.engine import URL, make_url

DEFAULT_CONFIG_FILE = "db_credentials.env"
ENV_VAR = "REVIEW_DB_CONFIG"

#: Accepted key spellings (case-insensitive) for each setting.
KEY_ALIASES: dict[str, tuple[str, ...]] = {
    "host": ("mysql_host", "db_host", "database_host", "host", "hostname", "server"),
    "port": ("mysql_port", "db_port", "database_port", "port"),
    "user": ("mysql_user", "db_user", "database_user", "user", "username", "db_username", "mysql_username"),
    "password": ("mysql_password", "db_password", "database_password", "password", "db_pass", "pass", "mysql_pwd", "passwd"),
    "database": ("mysql_database", "mysql_db", "db_name", "database_name", "database", "db", "dbname", "schema"),
    "url": ("database_url", "db_url", "sqlalchemy_database_uri", "sqlalchemy_url", "url"),
}


#: Values in db_credentials.example.env that must be replaced before the file is used.
PLACEHOLDERS: dict[str, str] = {"user": "your_mysql_user", "password": "your_mysql_password"}


class ConfigError(RuntimeError):
    """The credentials file is missing or incomplete."""


@dataclass(frozen=True)
class DatabaseConfig:
    host: str = "localhost"
    port: int = 3306
    user: str = ""
    password: str = ""
    database: str = "review_nlp"
    url: str | None = None

    def sqlalchemy_url(self) -> URL:
        """Connection URL; MySQL through the PyMySQL driver unless a full URL was given."""
        if self.url:
            return make_url(self.url)
        return URL.create(
            "mysql+pymysql",
            username=self.user,
            password=self.password,
            host=self.host,
            port=self.port,
            database=self.database,
            query={"charset": "utf8mb4"},
        )

    def describe(self) -> str:
        """Human-readable target without the password."""
        return self.sqlalchemy_url().render_as_string(hide_password=True)


def _read_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.lower().startswith("export "):
            line = line[7:].lstrip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        values[key.strip()] = value
    return values


def _read_file(path: Path) -> dict[str, str]:
    suffix = path.suffix.lower()
    if suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ConfigError(f"{path} must contain a JSON object")
        if len(data) == 1 and isinstance(next(iter(data.values())), dict):  # {"mysql": {...}}
            data = next(iter(data.values()))
        return {str(k): "" if v is None else str(v) for k, v in data.items()}
    if suffix in {".ini", ".cfg", ".conf", ".cnf"}:
        parser = configparser.ConfigParser()
        parser.read(path, encoding="utf-8")
        if not parser.sections():
            raise ConfigError(f"{path} has no [section]")
        return dict(parser[parser.sections()[0]])
    return _read_env_file(path)


def config_from_mapping(values: dict[str, str]) -> DatabaseConfig:
    """Build a :class:`DatabaseConfig` from loosely named keys."""
    lower = {k.strip().lower(): v for k, v in values.items()}

    def pick(name: str) -> str | None:
        for alias in KEY_ALIASES[name]:
            if alias in lower and str(lower[alias]).strip() != "":
                return str(lower[alias]).strip()
        return None

    url = pick("url")
    if url:
        return DatabaseConfig(url=url)
    missing = [name for name in ("user", "database") if pick(name) is None]
    if missing:
        raise ConfigError(
            "The database credentials file does not say "
            + " or ".join(missing)
            + f". Expected keys such as MYSQL_HOST, MYSQL_PORT, MYSQL_USER, MYSQL_PASSWORD, MYSQL_DATABASE (got: {sorted(values)})"
        )
    port = pick("port")
    try:
        port_number = int(port) if port else 3306
    except ValueError as exc:
        raise ConfigError(f"port must be a number, got {port!r}") from exc
    return DatabaseConfig(
        host=pick("host") or "localhost",
        port=port_number,
        user=pick("user") or "",
        password=lower.get(next((a for a in KEY_ALIASES["password"] if a in lower), ""), "") or "",
        database=pick("database") or "review_nlp",
    )


def resolve_config_path(path: str | os.PathLike | None = None) -> Path:
    """The credentials file to use (see the module docstring for the order)."""
    return Path(path or os.environ.get(ENV_VAR) or DEFAULT_CONFIG_FILE).expanduser()


def load_config(path: str | os.PathLike | None = None) -> DatabaseConfig:
    """Read database settings from the credentials file."""
    resolved = resolve_config_path(path)
    if not resolved.is_file():
        raise ConfigError(
            f"Database credentials file not found: {resolved}. Copy db_credentials.example.env to "
            f"{DEFAULT_CONFIG_FILE} and fill it in, or point --db-config / {ENV_VAR} at your own file."
        )
    config = config_from_mapping(_read_file(resolved))
    unfilled = [f"MYSQL_{name.upper()}" for name, value in PLACEHOLDERS.items() if getattr(config, name) == value]
    if unfilled:
        raise ConfigError(
            f"{resolved} still has the example value for {' and '.join(unfilled)}. Open the file in a text "
            f"editor (for example: nano {resolved}) and put in the MySQL user and password you use. "
            "If you have no MySQL user yet, README step 3 shows how to create one."
        )
    return config
