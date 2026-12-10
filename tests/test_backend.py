"""Backend tests: credentials parsing, storage (SQLite stands in for MySQL) and the HTTP API."""

import json
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("sqlalchemy")

from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy import create_engine  # noqa: E402
from sqlalchemy.pool import StaticPool  # noqa: E402

from backend.__main__ import connection_hint  # noqa: E402
from backend.app import create_app  # noqa: E402
from backend.config import ConfigError, DatabaseConfig, config_from_mapping, load_config  # noqa: E402
from backend.db import ReviewStore  # noqa: E402

from .conftest import SPEC_EXAMPLE  # noqa: E402


# ----------------------------------------------------------------- config
def test_env_file_with_mysql_keys(tmp_path):
    path = tmp_path / "creds.env"
    path.write_text(
        "# local MySQL\nMYSQL_HOST=db.example\nMYSQL_PORT=3307\nMYSQL_USER=reviewer\n"
        "MYSQL_PASSWORD='p@ss=word'\nMYSQL_DATABASE=reviews\n"
    )
    cfg = load_config(path)
    assert (cfg.host, cfg.port, cfg.user, cfg.password, cfg.database) == ("db.example", 3307, "reviewer", "p@ss=word", "reviews")
    url = cfg.sqlalchemy_url()
    assert url.drivername == "mysql+pymysql" and url.password == "p@ss=word"
    assert "p@ss" not in cfg.describe()  # the password is never printed


def test_aliases_json_and_ini(tmp_path):
    js = tmp_path / "db.json"
    js.write_text(json.dumps({"mysql": {"host": "h", "user": "u", "password": "", "database": "d"}}))
    cfg = load_config(js)
    assert (cfg.host, cfg.user, cfg.password, cfg.database, cfg.port) == ("h", "u", "", "d", 3306)
    ini = tmp_path / "db.ini"
    ini.write_text("[client]\nDB_HOST = h2\nDB_USER = u2\nDB_PASSWORD = secret\nDB_NAME = d2\n")
    cfg = load_config(ini)
    assert (cfg.host, cfg.user, cfg.password, cfg.database) == ("h2", "u2", "secret", "d2")


def test_database_url_and_errors(tmp_path):
    assert config_from_mapping({"DATABASE_URL": "sqlite://"}).sqlalchemy_url().drivername == "sqlite"
    with pytest.raises(ConfigError, match="user"):
        config_from_mapping({"MYSQL_HOST": "h", "MYSQL_DATABASE": "d"})
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "missing.env")


def test_example_values_are_rejected(tmp_path):
    path = tmp_path / "db_credentials.env"
    path.write_text((Path(__file__).parents[1] / "db_credentials.example.env").read_text())
    with pytest.raises(ConfigError, match="MYSQL_USER and MYSQL_PASSWORD"):
        load_config(path)
    path.write_text("MYSQL_USER=reviewer\nMYSQL_PASSWORD=your_mysql_password\nMYSQL_DATABASE=d\n")
    with pytest.raises(ConfigError, match="example value for MYSQL_PASSWORD"):
        load_config(path)


def test_connection_hints(tmp_path):
    class FakeDriverError(Exception):
        pass

    class FakeSQLAlchemyError(Exception):
        def __init__(self, code):
            self.orig = FakeDriverError(code, "message")

    cfg = DatabaseConfig(user="reviewer", database="reviews")
    path = tmp_path / "creds.env"
    assert "MYSQL_PASSWORD" in connection_hint(FakeSQLAlchemyError(1045), cfg, path)
    assert "GRANT ALL PRIVILEGES ON `reviews`.* TO 'reviewer'@'localhost'" in connection_hint(FakeSQLAlchemyError(1044), cfg, path)
    assert "systemctl start mysql" in connection_hint(FakeSQLAlchemyError(2003), cfg, path)
    assert connection_hint(FakeSQLAlchemyError(9999), cfg, path) is None


def test_config_path_from_environment(tmp_path, monkeypatch):
    path = tmp_path / "x.env"
    path.write_text("DB_USER=a\nDB_NAME=b\n")
    monkeypatch.setenv("REVIEW_DB_CONFIG", str(path))
    assert load_config().user == "a"


# ------------------------------------------------------------------ store
@pytest.fixture()
def store():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    return ReviewStore(engine)


def test_store_saves_review_and_children(store, trained_model):
    analysis = trained_model.analyze(SPEC_EXAMPLE, 3)
    saved = store.save(analysis, model_version="test")
    assert saved["id"] == 1
    assert saved["review_text"] == SPEC_EXAMPLE
    assert saved["stars_given"] == 3
    assert saved["feedback_type"] == analysis["feedback_type"]["label"]
    assert {i["issue"] for i in saved["issues"]} == {i["issue"] for i in analysis["issues"]}
    full = store.get(1)
    assert full["model_version"] == "test"
    assert full["analysis"]["primary_department"] == analysis["primary_department"]
    assert store.get(99) is None


def test_store_recent_and_stats(store, trained_model):
    texts = [SPEC_EXAMPLE, "Love it, works perfectly and arrived early.", "Charged twice and still no refund."]
    for t in texts:
        store.save(trained_model.analyze(t))
    recent = store.recent(limit=2)
    assert [r["review_text"] for r in recent] == texts[:0:-1]  # newest first
    stats = store.stats()
    assert stats["total_reviews"] == 3
    assert sum(stats["by_feedback_type"].values()) == 3
    assert stats["top_issues"] and stats["top_issues"][0]["count"] >= 1


# -------------------------------------------------------------------- API
@pytest.fixture()
def client(store, trained_model):
    with TestClient(create_app(trained_model, store)) as c:
        yield c


def test_post_review_is_analysed_and_stored(client):
    r = client.post("/api/reviews", json={"text": SPEC_EXAMPLE, "stars": 3})
    assert r.status_code == 201, r.text
    body = r.json()
    a = body["analysis"]
    assert a["rating"]["predicted"] in range(1, 6)
    assert a["feedback_type"]["label"] in {"positive", "negative", "mixed"}
    assert a["primary_department"]
    assert {"late_delivery", "slow_response"} <= {i["issue"] for i in a["issues"]}
    listed = client.get("/api/reviews").json()["items"]
    assert listed[0]["id"] == body["id"] and listed[0]["stars_given"] == 3
    one = client.get(f"/api/reviews/{body['id']}").json()
    assert one["analysis"]["text"] == SPEC_EXAMPLE
    assert client.get("/api/stats").json()["total_reviews"] == 1
    health = client.get("/api/health").json()
    assert health["status"] == "ok" and health["stored_reviews"] == 1


@pytest.mark.parametrize(
    "payload",
    [{"text": ""}, {"text": "   "}, {"text": "ok", "stars": 6}, {"text": "x" * 5001}, {"stars": 3}],
)
def test_post_review_validation(client, payload):
    assert client.post("/api/reviews", json=payload).status_code == 422


def test_missing_review_404_and_frontend(client):
    assert client.get("/api/reviews/12345").status_code == 404
    page = client.get("/")
    assert page.status_code == 200 and "Customer Review Analyzer" in page.text
    assert client.get("/static/app.js").status_code == 200
