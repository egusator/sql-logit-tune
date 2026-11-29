"""
Мини-тесты для refactored/common.py.

Запуск (torch/GPU НЕ нужны):
    python tests.py

Проверяются только чистые хелперы, которые не требуют torch/transformers:
extract_sql (включая регрессии на строковые литералы с ';'), result_key,
interleave и статистика Макнемара. Два теста статистики - это контрольные
точки: p_exact = 0.0351 (b=23, c=10) и 0.0201 (b=23, c=9) - опубликованные
p-значения exp12 (last_layer и norm), они должны воспроизводиться 1:1.
"""
import argparse
import json
import re
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (
    bootstrap_ci,
    extract_sql,
    interleave,
    mcnemar_exact_p,
    mcnemar_normal_p,
    result_key,
    setup_console_encoding,
    summarize,
)

FAILED = []


def check(name, cond, detail=""):
    if cond:
        print(f"PASS  {name}")
    else:
        print(f"FAIL  {name}  {detail}")
        FAILED.append(name)


def approx(a, b, tol=1e-6):
    return abs(a - b) <= tol


# --------------------------------------------------------------------------- #
def _extract_sql_old(text):
    """Историческая версия extract_sql из exp11/exp12 (для проверки
    эквивалентности на обычных выходах модели)."""
    if not text:
        return None
    t = re.sub(r"```[a-zA-Z]*", "", text.strip()).replace("```", "")
    m = re.search(r"\bSELECT\b", t, re.IGNORECASE)
    if not m:
        return None
    t = t[m.start():]
    if ";" in t:
        t = t[: t.index(";") + 1]
    return t.strip() or None


def test_extract_sql_equivalence():
    """На типовых выходах модели новый extract_sql обязан давать тот же
    результат, что и старый (расхождения допустимы только там, где старый
    был сломан: ';' в литералах, преамбулы с SELECT)."""
    cases = [
        "SELECT * FROM t;",
        "  SELECT a, b FROM x WHERE y = 1;",
        "```sql\nSELECT COUNT(*) FROM tab;\n```",
        "SELECT name FROM people WHERE city = \"Москва\";",
        "\nSELECT a FROM b\nLIMIT 1;\nПояснение: ...",
        "SELECT CASE WHEN x > 0 THEN 1 ELSE 0 END AS f;",
        "SQL: SELECT * FROM t;",
        "SELECT DISTINCT c1, c2 FROM t1 JOIN t2 ON t1.id = t2.id;",
        "no sql here",
        "",
    ]
    diffs = []
    for c in cases:
        old, new = _extract_sql_old(c), extract_sql(c)
        if old != new:
            diffs.append((c, old, new))
    check(
        "extract_sql: эквивалентность со старой версией на типовых выходах",
        not diffs,
        "; ".join(f"old={o!r} new={n!r}" for _, o, n in diffs),
    )


def test_extract_sql():
    # базовое поведение старой версии должно сохраниться
    check("extract: обычный запрос", extract_sql("SELECT * FROM t;") == "SELECT * FROM t;")
    check("extract: без ';'", extract_sql("SELECT 1") == "SELECT 1")
    check("extract: пустая строка", extract_sql("") is None)
    check("extract: None", extract_sql(None) is None)
    check("extract: нет SELECT", extract_sql("здесь нет sql") is None)

    # главный баг старой версии: ';' внутри строковых литералов
    check(
        "extract: ';' внутри '...'",
        extract_sql("SELECT * FROM t WHERE note = 'a;b';")
        == "SELECT * FROM t WHERE note = 'a;b';",
    )
    check(
        "extract: ';' внутри \"...\"",
        extract_sql('SELECT "a;b" FROM t;') == 'SELECT "a;b" FROM t;',
    )
    check(
        "extract: экранированная кавычка '' внутри литерала",
        extract_sql("SELECT 'it''s;fine';") == "SELECT 'it''s;fine';",
    )

    # преамбула с упоминанием SELECT не должна сдвигать начало
    out = extract_sql("Размышляю: надо SELECT из таблицы. Вот запрос:\n```sql\nSELECT 1;")
    check("extract: преамбула с SELECT", out == "SELECT 1;", repr(out))

    # комментарии
    check("extract: SELECT в комментарии", extract_sql("-- про SELECT здесь\nSELECT 2;") == "SELECT 2;")
    check(
        "extract: ';' в комментарии",
        extract_sql("SELECT 1 -- x; y\n;") == "SELECT 1 -- x; y\n;",
    )
    check(
        "extract: ';' в блочном комментарии",
        extract_sql("SELECT 1 /* a;b */;") == "SELECT 1 /* a;b */;",
    )


def test_result_key():
    check("result_key: None -> <NULL>", result_key([(None,)]) == (("<NULL>",),))
    check("result_key: float округляется", result_key([(1.23456789,)]) == (("1.234568",),))
    check(
        "result_key: сортировка строк",
        result_key([(2,), (1,)]) == result_key([(1,), (2,)]),
    )
    check("result_key: bytes декодируются", result_key([(b"ab",)]) == (("ab",),))
    check(
        "result_key: смешанные значения",
        result_key([(None, 1.5), ("x",)]) == (("<NULL>", "1.5"), ("x",)),
    )


def test_interleave():
    pool = [
        {"db_id": "a", "i": 1},
        {"db_id": "a", "i": 2},
        {"db_id": "a", "i": 3},
        {"db_id": "b", "i": 4},
        {"db_id": "b", "i": 5},
        {"db_id": "c", "i": 6},
    ]
    out = interleave(pool)
    got = [e["i"] for e in out]
    check("interleave: round-robin по db_id", got == [1, 4, 6, 2, 5, 3], str(got))
    check("interleave: исходный список не мутируется", len(pool) == 6)


def test_statistics():
    # контрольные точки из опубликованного exp12 JSON:
    # last_layer b=23 c=10 -> p_exact 0.0351; norm b=23 c=9 -> p_exact 0.0201
    check("mcnemar exact: exp12 last_layer (0.0351)", approx(mcnemar_exact_p(23, 10), 0.03508, 1e-4))
    check("mcnemar exact: exp12 norm (0.0201)", approx(mcnemar_exact_p(23, 9), 0.02006, 1e-4))
    check("mcnemar exact: 0/0 -> 1.0", mcnemar_exact_p(0, 0) == 1.0)
    check(
        "mcnemar normal: exp12 last_layer (~0.037)",
        approx(mcnemar_normal_p(23, 10), 0.03708, 1e-3),
    )


def test_bootstrap():
    diffs = [1, 0, -1, 1, 1, 0, 0, 1, -1, 1]  # среднее = 0.3
    ci1 = bootstrap_ci(diffs, seed=0)
    ci2 = bootstrap_ci(diffs, seed=0)
    check("bootstrap: детерминизм по seed", ci1 == ci2)
    check("bootstrap: lo <= hi", ci1[0] <= ci1[1])
    check("bootstrap: среднее внутри CI", ci1[0] <= 0.3 <= ci1[1], str(ci1))
    check("bootstrap: пустой вход -> [0, 0]", bootstrap_ci([]) == [0.0, 0.0])


def test_summarize():
    per_ex = [
        {"A": 1, "A_val": 1, "L": {"l": {"ex": 1, "val": 1}}},
        {"A": 0, "A_val": 1, "L": {"l": {"ex": 1, "val": 1}}},
        {"A": 1, "A_val": 0, "L": {"l": {"ex": 0, "val": 1}}},
        {"A": 0, "A_val": 1, "L": {"l": {"ex": 0, "val": 0}}},
    ]
    s = summarize(per_ex, ["l"])["l"]
    check("summarize: n=4", s["n"] == 4)
    check("summarize: A=50%", approx(s["A"], 50.0))
    check("summarize: L=50%", approx(s["L"], 50.0))
    check("summarize: b=1 c=1", s["b"] == 1 and s["c"] == 1, f"b={s['b']} c={s['c']}")
    check("summarize: p_exact=1.0 при b=c=1", s["p_mcnemar_exact"] == 1.0)
    check("summarize: delta_pp=0", approx(s["delta_pp"], 0.0))
    check("summarize: CI есть", len(s["delta_ci95_pp"]) == 2)


def test_bird_pipeline():
    """Сквозной smoke без GPU: configure_bird -> open_db -> run_sql /
    gold_key / eval_sql / result_key -> промпт exp9-формата -> build_data.
    BIRD-дерево строится синтетически во временной папке."""
    import tempfile

    from common import (
        build_data,
        build_exp9_prompt,
        configure_bird,
        eval_sql,
        gold_key,
        open_db,
        run_sql,
    )

    tmp = tempfile.TemporaryDirectory()
    base = Path(tmp.name)
    split = base / "dev_20240627"
    db_a = split / "dev_databases" / "db_a"
    db_b = split / "dev_databases" / "db_b"
    db_a.mkdir(parents=True)
    db_b.mkdir(parents=True)

    examples = [
        {
            "question_id": 1, "db_id": "db_a",
            "question": "Сколько строк?", "SQL": "SELECT COUNT(*) FROM t",
            "evidence": "E1", "difficulty": "simple",
        },
        {
            "question_id": 2, "db_id": "db_b",
            "question": "Имена?", "SQL": "SELECT name FROM t",
            "evidence": "E2", "difficulty": "moderate",
        },
    ]
    (split / "dev.json").write_text(json.dumps(examples, ensure_ascii=False), encoding="utf-8")
    (split / "dev_tables.json").write_text("[]", encoding="utf-8")

    conn = sqlite3.connect(str(db_a / "db_a.sqlite"))
    conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, name TEXT)")
    conn.executemany("INSERT INTO t (name) VALUES (?)", [("a",), ("b",)])
    conn.commit()
    conn.close()
    desc = db_a / "database_description"
    desc.mkdir()
    (desc / "t.csv").write_text(
        "column_name,column_description\nname,имя пользователя\n", encoding="utf-8"
    )
    (desc / "table_description.csv").write_text(
        "table_name,table_description\nt,описание\n", encoding="utf-8"
    )

    conn = sqlite3.connect(str(db_b / "db_b.sqlite"))
    conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY)")
    conn.commit()
    conn.close()

    configure_bird(base)

    expected = (
        "Database: db_a\n\nSchema:\nCREATE TABLE t (id INTEGER PRIMARY KEY, name TEXT)"
        "\n\nColumn descriptions:\nt.name: имя пользователя"
        "\n\nExternal knowledge:\nE1\n\nQuestion: Сколько строк?\n\nSQL:"
    )
    p = build_exp9_prompt(examples[0])
    check("pipeline: промпт exp9-формата", p == expected, repr(p))

    conn = open_db("db_a")
    rows, err = run_sql(conn, "SELECT COUNT(*) FROM t")
    check("pipeline: run_sql без ошибки", err is None and rows == [(2,)], repr((rows, err)))
    gkey = gold_key(conn, "SELECT COUNT(*) FROM t")
    check("pipeline: gold_key", gkey == (("2",),), repr(gkey))
    ex, val = eval_sql(conn, "SELECT COUNT(*) FROM t", gkey)
    check("pipeline: eval_sql exact", (ex, val) == (1, 1))
    ex, val = eval_sql(conn, "SELECT COUNT(*) FROM t WHERE id > 100", gkey)
    check("pipeline: eval_sql wrong", (ex, val) == (0, 1))
    conn.close()

    args = argparse.Namespace(
        train_start=0, n_train=1, eval_start=1, n_eval=1,
        eval_ranges="", difficulty="", limit=0,
    )
    train, evalset = build_data(args, build_exp9_prompt)
    check("pipeline: build_data train/eval", len(train) == 1 and len(evalset) == 1)
    check("pipeline: _prompt проставлен", train[0].get("_prompt") == expected)

    tmp.cleanup()

    tmp2 = tempfile.TemporaryDirectory()
    try:
        configure_bird(Path(tmp2.name))
        check("pipeline: ошибка на неполном BIRD", False)
    except SystemExit:
        check("pipeline: ошибка на неполном BIRD", True)
    finally:
        tmp2.cleanup()


def main():
    setup_console_encoding()
    test_extract_sql()
    test_extract_sql_equivalence()
    test_result_key()
    test_interleave()
    test_statistics()
    test_bootstrap()
    test_summarize()
    test_bird_pipeline()
    print()
    if FAILED:
        print(f"{len(FAILED)} тест(ов) упало: {FAILED}")
        return 1
    print("все тесты прошли")
    return 0


if __name__ == "__main__":
    sys.exit(main())
