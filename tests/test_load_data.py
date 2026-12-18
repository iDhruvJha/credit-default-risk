import duckdb
import pytest

from src import load_data
from src.config import TABLES


@pytest.fixture
def con():
    with duckdb.connect() as connection:
        yield connection


def write_applications(path, body):
    path.write_text("SK_ID_CURR,TARGET,AMT_CREDIT\n" + body)
    return path


def test_missing_files_are_reported(tmp_path):
    (tmp_path / "bureau.csv").touch()
    missing = load_data.find_missing_files(tmp_path)
    assert "bureau.csv" not in missing
    assert len(missing) == len(TABLES) - 1


def test_load_and_check(con, tmp_path):
    csv = write_applications(tmp_path / "it's.csv", "1,0,100\n2,1,\n3,0,5.5\n4,0,9\n")
    assert load_data.load_table(con, "application_train", csv) == 4
    assert load_data.check_applications(con) == 0.25
    nulls = con.execute(
        "SELECT count(*) FROM application_train WHERE AMT_CREDIT IS NULL"
    ).fetchone()[0]
    assert nulls == 1


@pytest.mark.parametrize(
    "body, message",
    [("1,0,1\n1,1,1\n", "not unique"), ("1,0,1\n2,5,1\n", "other than 0 and 1")],
)
def test_bad_data_is_rejected(con, tmp_path, body, message):
    csv = write_applications(tmp_path / "bad.csv", body)
    load_data.load_table(con, "application_train", csv)
    with pytest.raises(ValueError, match=message):
        load_data.check_applications(con)


def test_main_builds_database(tmp_path, monkeypatch, capsys):
    for table in TABLES:
        write_applications(tmp_path / f"{table}.csv", "1,0,1\n2,1,1\n")
    db = tmp_path / "out" / "test.duckdb"
    monkeypatch.setattr(load_data, "RAW_DIR", tmp_path)
    monkeypatch.setattr(load_data, "DB_PATH", db)
    assert load_data.main() == 0
    assert db.exists()
    out = capsys.readouterr().out
    assert "Default rate: 50.00%" in out
    assert "WARNING" in out  # tiny files do not match the full row counts
