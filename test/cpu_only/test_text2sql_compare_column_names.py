import sqlite3

import pandas as pd
import pytest

from dataflow.operators.text2sql import SQLExecutionClassifier
from dataflow.utils.text2sql.database_manager import DatabaseManager

pytestmark = pytest.mark.cpu

WON = "FROM deals WHERE stage = 'won'"
NONE_OPEN = "FROM deals WHERE stage = 'open'"


@pytest.fixture
def database_manager(tmp_path):
    db_dir = tmp_path / "crm"
    db_dir.mkdir()
    conn = sqlite3.connect(db_dir / "crm.sqlite")
    conn.execute("CREATE TABLE deals (id INTEGER, owner TEXT, stage TEXT, amount INTEGER, cost INTEGER)")
    conn.execute(
        "INSERT INTO deals VALUES (1, 'Ana', 'won', 100, 30), (2, 'Ben', 'won', 250, 90), (3, 'Ana', 'lost', 400, 10)"
    )
    conn.commit()
    conn.close()
    return DatabaseManager(db_type="sqlite", config={"root_path": str(tmp_path)})


@pytest.mark.parametrize("gold, pred", [
    pytest.param(f"SELECT SUM(amount) AS total {WON}", f"SELECT SUM(amount) {WON}", id="alias"),
    pytest.param(f"SELECT SUM(amount) {WON}", f"SELECT sum(amount) {WON}", id="letter-case"),
    pytest.param(f"SELECT owner, amount {WON}", f"SELECT owner AS rep, amount AS value {WON} ORDER BY id DESC",
                 id="two-aliases-other-row-order"),
    pytest.param("SELECT owner FROM deals", "SELECT owner AS rep FROM deals ORDER BY id DESC", id="repeated-rows"),
    pytest.param(f"SELECT owner, amount {WON}", f"SELECT amount, owner {WON}", id="same-names-other-order"),
    pytest.param("SELECT NULL AS a", "SELECT NULL AS b", id="null-with-other-name"),
    pytest.param("SELECT NULL AS a UNION ALL SELECT '' UNION ALL SELECT 'x'",
                 "SELECT 'x' AS a UNION ALL SELECT '' UNION ALL SELECT NULL", id="null-empty-and-text-other-row-order"),
])
def test_same_result_is_equal(database_manager, gold, pred):
    result = database_manager.compare_queries("crm", gold, pred)

    assert result["equal"] is True
    assert result["differences"] == []


@pytest.mark.parametrize("gold, pred", [
    # 350 vs 750
    pytest.param(f"SELECT SUM(amount) AS total {WON}", "SELECT SUM(amount) FROM deals", id="other-total"),
    # 350 vs 120
    pytest.param(f"SELECT SUM(amount) AS total {WON}", f"SELECT SUM(cost) AS total {WON}", id="same-name-other-total"),
    # Ana, Ben, Ana vs Ana, Ben
    pytest.param("SELECT owner FROM deals", f"SELECT owner AS rep {WON}", id="missing-row"),
    # Ana, Ben, Ana vs Ana, Ben, Ben
    pytest.param("SELECT owner FROM deals", "SELECT CASE id WHEN 3 THEN 'Ben' ELSE owner END AS rep FROM deals",
                 id="other-row-repeated"),
    # (350, 120) vs (120, 350)
    pytest.param(f"SELECT SUM(amount) AS revenue, SUM(cost) AS cost {WON}", f"SELECT SUM(cost), SUM(amount) {WON}",
                 id="swapped-columns"),
    pytest.param(f"SELECT owner {WON}", f"SELECT owner AS rep, amount {WON}", id="extra-column"),
    pytest.param(f"SELECT owner {NONE_OPEN}", f"SELECT owner AS rep, amount {NONE_OPEN}", id="extra-column-no-rows"),
    pytest.param(f"SELECT owner {NONE_OPEN}", "", id="empty-reply-no-rows"),
    pytest.param("SELECT NULL AS a", "SELECT '' AS b", id="null-and-empty-string"),
    pytest.param("SELECT NULL AS a", "SELECT '' AS a", id="null-and-empty-string-same-name"),
    pytest.param("SELECT NULL AS a", "SELECT 'None' AS b", id="null-and-the-text-none"),
    # The first of two columns with one name is lost, so (owner, stage) and (id, stage) look alike
    pytest.param("SELECT owner AS a, stage AS a FROM deals", "SELECT id AS b, stage AS b FROM deals",
                 id="repeated-names"),
])
def test_other_result_is_not_equal(database_manager, gold, pred):
    result = database_manager.compare_queries("crm", gold, pred)

    assert result["result1_success"] and result["result2_success"]
    assert result["equal"] is False
    assert result["differences"]


def test_difference_shows_null_and_empty_string(database_manager):
    result = database_manager.compare_queries("crm", "SELECT NULL AS a", "SELECT '' AS a")

    assert result["differences"] == ["Row 0 differs: {'a': None} vs {'a': ''}"]


RIGHT = f"SELECT SUM(amount) {WON}"
WRONG = "SELECT SUM(amount) FROM deals"
BROKEN = "SELECT SUM(price) FROM deals"
GOLD = f"SELECT SUM(amount) AS total_revenue {WON}"


def test_failed_sql_stays_apart_from_wrong_sql(database_manager):
    [result] = SQLExecutionClassifier.execute_model_batch(
        [[RIGHT, WRONG, BROKEN, ""]], [GOLD], database_manager, ["crm"], [0], 5.0, None
    )

    assert result["cnt_true"] == 1
    assert [r["res"] for r in result["results"]] == [1, 0, 0, 0]
    assert [bool(r["error"]) for r in result["results"]] == [False, False, True, False]


class MemoryStorage:
    def __init__(self, dataframe):
        self.dataframe = dataframe

    def read(self, output_type):
        return self.dataframe

    def write(self, dataframe):
        self.dataframe = dataframe
        return "memory://text2sql"


class FixedServing:
    def __init__(self, sqls):
        self.sqls = sqls

    def generate_from_input(self, user_inputs, system_prompt):
        assert len(user_inputs) == len(self.sqls)
        return [f"```sql\n{sql}\n```" for sql in self.sqls]


@pytest.mark.parametrize("sqls, label", [
    ([RIGHT] * 10, "easy"),
    ([RIGHT] * 6 + [WRONG] * 2 + [BROKEN, ""], "medium"),
    ([WRONG] * 10, "extra"),
])
def test_difficulty_counts_right_sql_with_other_column_name(database_manager, sqls, label):
    storage = MemoryStorage(pd.DataFrame([{"db_id": "crm", "SQL": GOLD, "prompt": "Won revenue?"}]))

    SQLExecutionClassifier(FixedServing(sqls), database_manager, num_generations=10).run(storage)

    assert storage.dataframe["sql_execution_difficulty"].tolist() == [label]
