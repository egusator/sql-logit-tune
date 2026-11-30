"""
Дополнительные тесты для новых модулей (БЕЗ torch/GPU/xgrammar).

Запуск:
    python tests_extra.py

Проверяется:
  * sql_grammar: EBNF-правила на месте (select/joins/where/...), самопроверка
    спеки, сборка schema/generic грамматики, статическая валидация SQL
    (SELECT/FROM/JOIN-ON/баланс скобок/кавычек/whitelist таблиц), ленивый
    импорт xgrammar (RuntimeError с подсказкой, если пакета нет);
  * exp5-классификация ошибок (sqlglot) на синтетических парах gold/pred и
    сквозной прогон run_exp5 по синтетическому per_ex JSON;
  * exp6-oracle: headroom по синтетическому per_ex с руками full/oracle;
  * argparse новых скриптов через заглушки torch/transformers (как
    smoke_import.py): дефолты и --help.
"""
import argparse
import json
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import setup_console_encoding  # noqa: E402

FAILED = []


def check(name, cond, detail=""):
    if cond:
        print(f"PASS  {name}")
    else:
        print(f"FAIL  {name}  {detail}")
        FAILED.append(name)


# --------------------------------------------------------------------------- #
# Заглушки torch/transformers (как в smoke_import.py)
# --------------------------------------------------------------------------- #
def _install_torch_stubs():
    if "torch" in sys.modules:
        return
    torch = types.ModuleType("torch")
    torch.nn = types.ModuleType("torch.nn")
    torch.nn.Parameter = types.SimpleNamespace()
    torch.nn.functional = types.ModuleType("torch.nn.functional")
    torch.randn = lambda *a, **k: None
    torch.zeros = lambda *a, **k: None
    torch.manual_seed = lambda s: None
    torch.bfloat16 = None
    torch.float16 = None
    torch.no_grad = lambda: types.SimpleNamespace(
        __enter__=lambda s: None, __exit__=lambda *a: None
    )
    torch.save = lambda *a, **k: None
    torch.load = lambda *a, **k: {}
    torch.tanh = lambda x: x
    torch.optim = types.SimpleNamespace(Adam=lambda *a, **k: None)
    torch.cuda = types.SimpleNamespace(empty_cache=lambda: None)
    sys.modules["torch"] = torch
    sys.modules["torch.nn"] = torch.nn
    sys.modules["torch.nn.functional"] = torch.nn.functional

    tf = types.ModuleType("transformers")
    tf.AutoConfig = types.SimpleNamespace(
        from_pretrained=lambda *a, **k: types.SimpleNamespace(hidden_size=3584, vocab_size=152064)
    )
    tf.AutoModelForCausalLM = types.SimpleNamespace(from_pretrained=lambda *a, **k: None)
    tf.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda *a, **k: None)
    gen = types.ModuleType("transformers.generation")
    gen.logits_process = types.ModuleType("transformers.generation.logits_process")
    gen.logits_process.LogitsProcessor = object
    sys.modules["transformers"] = tf
    sys.modules["transformers.generation"] = gen
    sys.modules["transformers.generation.logits_process"] = gen.logits_process


# --------------------------------------------------------------------------- #
# sql_grammar
# --------------------------------------------------------------------------- #
def test_sql_grammar_rules():
    import sql_grammar as g

    rules = g.ebnf_rules()
    for name in ("root", "select", "joins", "where", "group", "order", "limit",
                 "cond", "atom", "expr", "term", "table-expr"):
        check(f"grammar: правило '{name}' есть", name in rules)
    ok, why = g.validate_ebnf()
    check("grammar: полная спека самосогласована", ok, why)
    # сломанная спека: ссылка на несуществующее правило
    bad, why = g.validate_ebnf("root ::= select\nselect ::= nosuch\n")
    check("grammar: битая спека ловится", not bad, why)


def test_sql_grammar_build():
    import sql_grammar as g

    spec = g.build_schema_grammar(["players", "teams"], ["id", "team_id"])
    check("grammar: таблица зашита в спеку", '"players"' in spec)
    check("grammar: колонка зашита в спеку", '"team_id"' in spec)
    check("grammar: backtick-форма колонки", "`team_id`" in spec)
    gen = g.build_generic_grammar()
    check("grammar: generic - ident для таблиц", "schema-table ::= ident" in gen)
    check("grammar: generic - ident|quoted для колонок", "schema-column ::= ident | quoted" in gen)


def test_static_validate():
    import sql_grammar as g

    good = [
        "SELECT * FROM t;",
        "SELECT COUNT(*) FROM a JOIN b ON a.id = b.id;",
        "SELECT * FROM t WHERE x = 'a;b';",
        "SELECT name FROM people WHERE city = \"Moscow\";",
        "SELECT CAST(x AS REAL) FROM t GROUP BY y ORDER BY y DESC LIMIT 5;",
    ]
    for sql in good:
        ok, why = g.static_validate(sql)
        check(f"static: валидный {sql[:40]!r}", ok, why)

    bad = [
        ("", "пустой"),
        ("нет sql", "не SELECT"),
        ("SELECT FROM t;", "SELECT без select-list"),
        ("SELECT 1", "без FROM"),
        ("SELECT * FROM a JOIN b;", "JOIN без ON"),
        ("SELECT (a FROM t;", "скобки"),
        ("SELECT * FROM t WHERE x = 'abc", "кавычки"),
    ]
    for sql, label in bad:
        ok, why = g.static_validate(sql)
        check(f"static: невалидный ({label}) {sql[:30]!r}", not ok, why)

    ok, _ = g.static_validate("SELECT * FROM players", tables=["players", "teams"])
    check("static: таблица из whitelist", ok)
    ok, why = g.static_validate("SELECT * FROM other", tables=["players", "teams"])
    check("static: таблица вне whitelist", not ok, why)


def test_xgrammar_lazy():
    import sql_grammar as g

    try:
        import xgrammar  # noqa: F401
        has_xgr = True
    except ImportError:
        has_xgr = False
    if has_xgr:
        print("SKIP  xgrammar установлен - RuntimeError не проверяем")
        return
    try:
        g._load_xgrammar()
        check("xgrammar: ленивый импорт поднимает RuntimeError", False)
    except RuntimeError as e:
        check("xgrammar: ленивый импорт поднимает RuntimeError", "xgrammar" in str(e), str(e))


# --------------------------------------------------------------------------- #
# exp5: классификация ошибок
# --------------------------------------------------------------------------- #
def test_classify():
    from exp5_6_analysis_refactored import classify, run_exp5

    cases = [
        # (gold, pred, ожидаемая метка)
        (
            "SELECT T2.power_name FROM hero_power AS T1 INNER JOIN superpower AS T2 "
            "ON T1.power_id = T2.id GROUP BY T2.power_name",
            "SELECT power_name FROM superpower GROUP BY power_name",
            "structural-table",
        ),
        ("SELECT COUNT(*) FROM t", "SELECT SUM(x) FROM t", "structural-agg"),
        ("SELECT a FROM t", "SELECT b FROM t", "column"),
        ("SELECT a FROM t", "SELECT a FROM t WHERE a > 1", "other"),
        ("SELECT a FROM t", "SELECT (((((", "parse-error"),
    ]
    for gold, pred, want in cases:
        got = classify(gold, pred)
        check(f"classify: {want} ({pred[:30]!r})", got == want, got)

    # сквозной run_exp5 на синтетическом per_ex (через временный JSON)
    per_ex = [
        {"qid": 1, "db": "a", "A": 1, "sql_a": "SELECT * FROM t", "gold": "SELECT * FROM t"},
        {"qid": 2, "db": "a", "A": 0, "sql_a": None, "gold": "SELECT * FROM t"},
        {"qid": 3, "db": "b", "A": 0, "sql_a": "SELECT b FROM t", "gold": "SELECT a FROM t"},
        {"qid": 4, "db": "b", "A": 0, "sql_a": "SELECT SUM(x) FROM t",
         "gold": "SELECT COUNT(*) FROM t"},
        {"qid": 5, "db": "b", "A": 0, "sql_a": "SELECT * FROM u", "gold": "SELECT * FROM t"},
    ]
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "per.json"
        p.write_text(json.dumps({"per_ex": per_ex}), encoding="utf-8")
        res = run_exp5(argparse.Namespace(in_path=str(p), arm="A"))
    check("exp5: n=5", res["n"] == 5)
    check("exp5: correct=1", res["correct"] == 1)
    check("exp5: no-sql=1", res["dist"].get("no-sql") == 1)
    check("exp5: column=1", res["dist"].get("column") == 1)
    check("exp5: structural-agg=1", res["dist"].get("structural-agg") == 1)
    check("exp5: structural-table=1", res["dist"].get("structural-table") == 1)


def test_arm_resolution():
    from exp5_6_analysis_refactored import _arm_sql_and_ex

    rec = {
        "qid": 1, "A": 0, "A_val": 1, "sql_a": "SELECT a FROM t",
        "L": {"last_layer:1": {"ex": 1, "val": 1, "sql": "SELECT b FROM t"}},
        "sql_c": "SELECT c FROM t", "C": 0, "C_val": 1,
    }
    sql, ex = _arm_sql_and_ex(rec, "A")
    check("arm A: sql и ex", sql == "SELECT a FROM t" and ex == 0)
    sql, ex = _arm_sql_and_ex(rec, "L")
    check("arm L: первый вариант", sql == "SELECT b FROM t" and ex == 1)
    sql, ex = _arm_sql_and_ex(rec, "L:last_layer:1")
    check("arm L:variant", sql == "SELECT b FROM t" and ex == 1)
    sql, ex = _arm_sql_and_ex(rec, "C")
    check("arm C: sql_c", sql == "SELECT c FROM t" and ex == 0)
    try:
        _arm_sql_and_ex(rec, "LC")
        check("arm LC без sql_lc: ошибка", False)
    except SystemExit as e:
        check("arm LC без sql_lc: ошибка", "sql_lc" in str(e), str(e))


# --------------------------------------------------------------------------- #
# exp6: oracle
# --------------------------------------------------------------------------- #
def test_exp6_oracle():
    from exp5_6_analysis_refactored import run_exp6

    import tempfile

    per_ex = [
        {"qid": 1, "full": 1, "oracle": 1},
        {"qid": 2, "full": 0, "oracle": 1},
        {"qid": 3, "full": 0, "oracle": 0},
        {"qid": 4, "full": {"ex": 0, "val": 1}, "oracle": {"ex": 0, "val": 1}},
    ]
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "per.json"
        p.write_text(json.dumps({"per_ex": per_ex}), encoding="utf-8")
        res = run_exp6(argparse.Namespace(in_path=str(p)))
    check("exp6: n=4", res["n"] == 4)
    check("exp6: full=1", res["full"] == 1)
    check("exp6: oracle=2", res["oracle"] == 2)
    check("exp6: headroom=+25 pp", abs(res["headroom_pp"] - 25.0) < 1e-9)

    # без рук full/oracle - честная ошибка
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "per.json"
        p.write_text(json.dumps({"per_ex": [{"qid": 1, "A": 0}]}), encoding="utf-8")
        try:
            run_exp6(argparse.Namespace(in_path=str(p)))
            check("exp6: без full/oracle - ошибка", False)
        except SystemExit as e:
            check("exp6: без full/oracle - ошибка", "full/oracle" in str(e), str(e))


# --------------------------------------------------------------------------- #
# argparse новых скриптов (через заглушки)
# --------------------------------------------------------------------------- #
def test_exp10_argparse():
    _install_torch_stubs()
    import exp10_xiyan_refactored as m

    sys.argv = ["exp10_xiyan_refactored.py", "--mode", "eval", "--bird-dir", "D:/data/bird",
                "--limit", "5"]
    a = m.parse_args()
    checks = [
        ("model дефолт XiYanSQL", a.model == "XGenerationLab/XiYanSQL-QwenCoder-7B-2504"),
        ("hooks дефолт last_layer,norm", a.hooks == "last_layer,norm"),
        ("train-hook дефолт norm", a.train_hook == "norm"),
        ("n_eval дефолт 150", a.n_eval == 150),
        ("eval_start дефолт 500", a.eval_start == 500),
        ("gold-timeout 30.0", a.gold_timeout == 30.0),
        ("limit=5", a.limit == 5),
    ]
    for name, ok in checks:
        check("exp10 args: " + name, ok)

    sys.argv = ["exp10_xiyan_refactored.py", "--cross-db"]
    a = m.parse_args()
    check("exp10 args: --cross-db ставит holdout",
          a.holdout_dbs == "financial,formula_1,thrombosis_prediction" and a.n_eval == 0)
    sys.argv = ["exp10_xiyan_refactored.py", "--no-evidence"]
    a = m.parse_args()
    check("exp10 args: --no-evidence -> no_evidence_only, n_eval=0",
          a.no_evidence_only and a.n_eval == 0)
    sys.argv = ["exp10_xiyan_refactored.py", "--seeds", "0,1,2", "--hooks", "last_layer"]
    a = m.parse_args()
    check("exp10 args: --seeds и --hooks", a.seeds == "0,1,2" and a.hooks == "last_layer")

    sys.argv = ["exp10_xiyan_refactored.py", "--help"]
    _check_help(m)


def test_exp14_argparse():
    _install_torch_stubs()
    import exp1_4_qwen15_refactored as m

    sys.argv = ["exp1_4_qwen15_refactored.py", "--exp", "1"]
    a = m.parse_args()
    checks = [
        ("model дефолт 1.5B", a.model == "Qwen/Qwen2.5-Coder-1.5B-Instruct"),
        ("seeds дефолт 0,1,2", a.seeds == "0,1,2"),
        ("rank=64", a.rank == 64),
        ("epochs=3", a.epochs == 3),
        ("SPLITS exp3 = (1000,200)", m.SPLITS["3"] == (1000, 200)),
        ("SPLITS exp4 = (500,200)", m.SPLITS["4"] == (500, 200)),
    ]
    for name, ok in checks:
        check("exp1-4 args: " + name, ok)

    sys.argv = ["exp1_4_qwen15_refactored.py", "--exp", "1", "--help"]
    _check_help(m)


def test_exp9_grammar_argparse():
    _install_torch_stubs()
    import exp9_grammar_refactored as m

    sys.argv = ["exp9_grammar_refactored.py"]
    a = m.parse_args()
    checks = [
        ("model дефолт Qwen 7B", a.model == "Qwen/Qwen2.5-Coder-7B-Instruct"),
        ("n_train=400", a.n_train == 400),
        ("eval_start=500", a.eval_start == 500),
        ("n_eval=150", a.n_eval == 150),
        ("seed=0", a.seed == 0),
        ("mode train_eval", a.mode == "train_eval"),
    ]
    for name, ok in checks:
        check("exp9 args: " + name, ok)
    sys.argv = ["exp9_grammar_refactored.py", "--oracle", "--timing"]
    a = m.parse_args()
    check("exp9 args: --oracle --timing", a.oracle and a.timing)
    sys.argv = ["exp9_grammar_refactored.py", "--help"]
    _check_help(m)


def test_analysis_argparse():
    import exp5_6_analysis_refactored as m

    sys.argv = ["exp5_6_analysis_refactored.py", "--exp", "5", "--in", "x.json"]
    a = m.parse_args()
    check("analysis args: exp5 + in", a.exp == "5" and a.in_path == "x.json")
    sys.argv = ["exp5_6_analysis_refactored.py", "--exp", "6", "--in", "x.json", "--arm", "A"]
    a = m.parse_args()
    check("analysis args: exp6", a.exp == "6")
    sys.argv = ["exp5_6_analysis_refactored.py", "--help"]
    _check_help(m)


def _check_help(mod):
    try:
        mod.parse_args()
        check(f"{mod.__name__}: --help не вышел", False)
    except SystemExit as e:
        check(f"{mod.__name__}: --help (exit {e.code})", e.code == 0, f"code={e.code}")


# --------------------------------------------------------------------------- #
# build_data: режимы сплитов exp11 (расширение common.py)
# --------------------------------------------------------------------------- #
def test_build_data_split_modes():
    import tempfile

    from common import build_data, build_exp9_prompt, configure_bird, interleave

    def make_tree(base):
        split = base / "dev_20240627"
        (split / "dev_databases").mkdir(parents=True)
        dbs = {}
        for db in ("a", "b", "c", "hold1", "hold2"):
            d = split / "dev_databases" / db
            d.mkdir(parents=True)
            import sqlite3

            conn = sqlite3.connect(str(d / f"{db}.sqlite"))
            conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY)")
            conn.commit()
            conn.close()
            dbs[db] = d
        return split

    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        split = make_tree(base)
        examples = []
        qid = 1
        for db in ("a", "b", "c", "hold1", "hold2"):
            for k in range(4):
                examples.append({
                    "question_id": qid, "db_id": db,
                    "question": f"Q{qid}", "SQL": "SELECT COUNT(*) FROM t",
                    "evidence": f"E{qid}" if k % 2 == 0 else "",
                    "difficulty": "simple",
                })
                qid += 1
        (split / "dev.json").write_text(
            json.dumps(examples, ensure_ascii=False), encoding="utf-8")
        (split / "dev_tables.json").write_text("[]", encoding="utf-8")
        configure_bird(base)

        def prompt_fn(e):
            return e["db_id"] + "|" + e["question"]

        # обычный режим (как exp12): train inter[:1], eval inter[1:2]
        a = argparse.Namespace(
            train_start=0, n_train=1, eval_start=1, n_eval=1, eval_ranges="",
            difficulty="", limit=0, qids="", no_evidence_only=False,
            stratified=False, holdout_dbs="", strip_evidence=False)
        tr, ev = build_data(a, prompt_fn)
        check("build_data: обычный режим", len(tr) == 1 and len(ev) == 1)

        # no_evidence_only: все примеры без evidence, train пуст
        a.no_evidence_only = True
        a.n_eval = 0
        tr, ev = build_data(a, prompt_fn)
        noev = [e for e in examples if not (e.get("evidence") or "").strip()]
        check("build_data: no_evidence_only", len(tr) == 0 and len(ev) == len(noev))

        # holdout_dbs: eval только на указанных базах
        a.no_evidence_only = False
        a.holdout_dbs = "hold1,hold2"
        a.n_eval = 0
        tr, ev = build_data(a, prompt_fn)
        held_ev = [e for e in examples
                   if e["db_id"] in ("hold1", "hold2") and e.get("evidence")]
        check("build_data: holdout", len(ev) == len(held_ev)
              and all(e["db_id"] in ("hold1", "hold2") for e in ev)
              and all(e["db_id"] not in ("hold1", "hold2") for e in tr))

        # неизвестная holdout-база - ошибка
        a.holdout_dbs = "no_such_db"
        try:
            build_data(a, prompt_fn)
            check("build_data: неизвестная holdout-база", False)
        except SystemExit as e:
            check("build_data: неизвестная holdout-база", "no_such_db" in str(e), str(e))

        # stratified: каждая база в train и в eval
        a.holdout_dbs = ""
        a.stratified = True
        a.test_frac = 0.5
        a.split_seed = 0
        a.n_train = 10
        a.n_eval = 0
        tr, ev = build_data(a, prompt_fn)
        tr_dbs = {e["db_id"] for e in tr}
        ev_dbs = {e["db_id"] for e in ev}
        check("build_data: stratified покрывает все базы",
              tr_dbs == ev_dbs and len(tr_dbs) == 5, f"tr={tr_dbs} ev={ev_dbs}")

        # strip_evidence и qids-фильтры
        a.stratified = False
        a.n_train = 1
        a.n_eval = 4
        a.qids = "5,9"
        a.strip_evidence = True
        tr, ev = build_data(a, prompt_fn)
        check("build_data: qids+strip_evidence",
              all(e.get("question_id") in (5, 9) for e in ev)
              and len(ev) == 2
              and all(not e.get("evidence") for e in ev))


def main():
    setup_console_encoding()
    test_sql_grammar_rules()
    test_sql_grammar_build()
    test_static_validate()
    test_xgrammar_lazy()
    test_classify()
    test_arm_resolution()
    test_exp6_oracle()
    test_exp10_argparse()
    test_exp14_argparse()
    test_exp9_grammar_argparse()
    test_analysis_argparse()
    test_build_data_split_modes()
    print()
    if FAILED:
        print(f"{len(FAILED)} тест(ов) упало: {FAILED}")
        return 1
    print("все тесты прошли")
    return 0


if __name__ == "__main__":
    sys.exit(main())
