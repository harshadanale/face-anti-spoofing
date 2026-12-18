import pytest

from database.database import DatabaseError, DetectionDatabase


@pytest.fixture
def db(tmp_path):
    return DetectionDatabase(tmp_path / "unit.db")


def test_add_and_count(db):
    db.add_detection("REAL", 0.9, 0.9, session_id="a")
    db.add_detection("REAL", 0.8, 0.8, session_id="a")
    db.add_detection("SPOOF", 0.1, 0.9, session_id="b")
    assert db.get_counts() == {"SPOOF": 1, "REAL": 2, "TOTAL": 3}
    assert db.get_counts("a") == {"SPOOF": 0, "REAL": 2, "TOTAL": 2}


def test_recent_is_newest_first_and_filterable(db):
    for index in range(5):
        db.add_detection("REAL" if index % 2 == 0 else "SPOOF", 0.6, 0.6)
    rows = db.get_recent(3)
    assert [row["id"] for row in rows] == [5, 4, 3]
    assert all(row["label"] == "SPOOF" for row in db.get_recent(10, "SPOOF"))


def test_invalid_values_are_rejected(db):
    with pytest.raises(ValueError):
        db.add_detection("MAYBE", 0.5, 0.5)
    with pytest.raises(ValueError):
        db.add_detection("REAL", 1.5, 0.5)
    with pytest.raises(ValueError):
        db.get_recent(5, "MAYBE")
    assert db.get_counts()["TOTAL"] == 0


def test_activity_and_confidence_stats(db):
    db.add_detection("REAL", 0.9, 0.9, timestamp="2026-12-07T10:15:00+00:00")
    db.add_detection("SPOOF", 0.2, 0.8, timestamp="2026-12-07T10:45:00+00:00")
    activity = db.get_activity("day", 5)
    assert {item["label"] for item in activity} == {"REAL", "SPOOF"}
    assert sum(item["count"] for item in activity) == 2
    stats = db.get_confidence_stats()
    assert stats["REAL"]["average"] == pytest.approx(0.9)
    with pytest.raises(ValueError):
        db.get_activity("week")


def test_clear_history(db):
    db.add_detection("REAL", 0.9, 0.9)
    assert db.clear_history() == 1
    assert db.get_counts()["TOTAL"] == 0


def test_unusable_path_raises_database_error(tmp_path):
    blocker = tmp_path / "file.txt"
    blocker.write_text("x")
    with pytest.raises(DatabaseError):
        DetectionDatabase(blocker / "sub" / "x.db")
