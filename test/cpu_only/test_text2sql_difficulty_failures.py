import sqlite3

import pandas as pd
import pytest

from dataflow.operators.text2sql import SQLExecutionClassifier
from dataflow.utils.text2sql.database_manager import DatabaseManager

pytestmark = pytest.mark.cpu

GOLD = "SELECT SUM(amount) AS revenue FROM deals WHERE stage = 'won'"
BROKEN_GOLD = "SELECT SUM(price) AS revenue FROM deals WHERE stage = 'won'"
RIGHT = "```sql\nSELECT SUM(amount) FROM deals WHERE stage = 'won'\n```"
WRONG = "```sql\nSELECT SUM(amount) FROM deals\n```"
BROKEN = "```sql\nSELECT SUM(price) FROM deals\n```"
NO_SQL = "I can't answer that."
FAILED = None  # What the API servings return for a failed request


class MemoryStorage:
    def __init__(self, dataframe):
        self.dataframe = dataframe

    def read(self, output_type):
        return self.dataframe

    def write(self, dataframe):
        self.dataframe = dataframe
        return "memory://text2sql"


class FixedServing:
    def __init__(self, replies):
        self.replies = replies

    def generate_from_input(self, user_inputs, system_prompt):
        assert len(user_inputs) == len(self.replies)
        return self.replies


@pytest.fixture
def database_manager(tmp_path):
    db_dir = tmp_path / "crm"
    db_dir.mkdir()
    conn = sqlite3.connect(db_dir / "crm.sqlite")
    conn.execute("CREATE TABLE deals (stage TEXT, amount INTEGER)")
    conn.execute("INSERT INTO deals VALUES ('won', 100), ('won', 250), ('lost', 400)")
    conn.commit()
    conn.close()
    return DatabaseManager(db_type="sqlite", config={"root_path": str(tmp_path)})


def difficulties(database_manager, questions):
    """Label questions given as (gold SQL, ten replies)."""
    storage = MemoryStorage(pd.DataFrame(
        [{"db_id": "crm", "SQL": gold, "prompt": "Won revenue?"} for gold, _ in questions]
    ))
    serving = FixedServing([reply for _, replies in questions for reply in replies])

    SQLExecutionClassifier(serving, database_manager, num_generations=10).run(storage)

    return storage.dataframe["sql_execution_difficulty"].tolist()


# The labels start at 0 (extra), 3 (hard), 6 (medium) and 10 (easy) right answers.
@pytest.mark.parametrize("replies, label", [
    pytest.param([RIGHT] * 10, "easy", id="all-right"),
    pytest.param([WRONG] * 10, "extra", id="all-wrong"),
    pytest.param([BROKEN] * 10, "extra", id="sql-that-fails-is-wrong"),
    pytest.param([NO_SQL] * 5 + [""] * 5, "extra", id="reply-without-sql-is-wrong"),
    pytest.param([FAILED] * 10, "response error", id="no-replies"),
    pytest.param([RIGHT] * 4 + [FAILED] * 6, "response error", id="four-right-could-be-easy"),
    pytest.param([RIGHT] * 9 + [FAILED], "response error", id="nine-right-could-be-easy"),
    pytest.param([RIGHT] * 6 + [WRONG] + [FAILED] * 3, "medium", id="six-to-nine-is-medium"),
    pytest.param([WRONG] * 8 + [FAILED] * 2, "extra", id="at-most-two-is-extra"),
    pytest.param([WRONG] * 7 + [FAILED] * 3, "response error", id="three-could-be-hard"),
])
def test_failed_requests_are_not_wrong_answers(database_manager, replies, label):
    assert difficulties(database_manager, [(GOLD, replies)]) == [label]


@pytest.mark.parametrize("replies", [
    pytest.param([RIGHT] * 10, id="all-replies"),
    pytest.param([RIGHT] * 5 + [FAILED] * 5, id="some-failed-requests"),
    pytest.param([RIGHT] * 9 + [NO_SQL], id="one-reply-without-sql"),
])
def test_failing_gold_sql_is_a_gold_error(database_manager, replies):
    assert difficulties(database_manager, [(BROKEN_GOLD, replies)]) == ["gold error"]


@pytest.mark.parametrize("last_reply, label", [
    pytest.param(NO_SQL, "medium", id="reply-without-sql"),
    pytest.param("", "medium", id="empty-reply"),
    pytest.param(RIGHT, "gold error", id="right-could-be-easy"),
    pytest.param(BROKEN, "gold error", id="both-failed-could-be-easy"),
])
def test_gold_sql_that_fails_only_for_the_last_reply(database_manager, monkeypatch, last_reply, label):
    compare = database_manager.batch_compare_queries

    def gold_fails_last(comparisons):
        results = compare(comparisons)
        results[-1].update(result2_success=False, equal=False)
        return results

    monkeypatch.setattr(database_manager, "batch_compare_queries", gold_fails_last)

    assert difficulties(database_manager, [(GOLD, [RIGHT] * 9 + [last_reply])]) == [label]


@pytest.mark.parametrize("replies", [
    pytest.param([RIGHT] * 10, id="all-replies"),
    pytest.param([RIGHT] * 9 + [NO_SQL], id="one-reply-without-sql"),
    pytest.param([NO_SQL] * 10, id="no-reply-has-sql"),
])
def test_missing_database_is_a_gold_error(tmp_path, replies):
    database_manager = DatabaseManager(db_type="sqlite", config={"root_path": str(tmp_path)})

    assert difficulties(database_manager, [(GOLD, replies)]) == ["gold error"]


def test_failed_batch_is_a_gold_error(database_manager, monkeypatch):
    def fail(comparisons):
        raise RuntimeError("no connection")

    monkeypatch.setattr(database_manager, "batch_compare_queries", fail)

    assert difficulties(database_manager, [(GOLD, [RIGHT] * 9 + [NO_SQL])]) == ["gold error"]


def test_failures_stay_with_their_question(database_manager):
    questions = [
        (GOLD, [FAILED] * 10),
        (GOLD, [FAILED, RIGHT] * 5),
        (GOLD, [RIGHT] * 10),
        (BROKEN_GOLD, [RIGHT] * 10),
        (GOLD, [WRONG] * 10),
    ]

    assert difficulties(database_manager, questions) == [
        "response error", "response error", "easy", "gold error", "extra"
    ]
