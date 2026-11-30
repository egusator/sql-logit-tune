"""
Exp 5-6 (refactored): постобработка сохранённых JSON, БЕЗ GPU.

Исторические exp5.py/exp6.py гоняли модель (1.5B) и классифицировали ошибки
на лету. Здесь та же математика вынесена в offline-анализ сохранённых
результатов: на вход подаётся JSON с per_ex (путь - аргумент --in), на
выходе - те же сводки.

exp5 - классификация ошибок базовой руки через sqlglot (как exp5.py):
  для каждого неправильного предсказания сравниваются множества таблиц,
  агрегатов и колонок gold vs pred:
    structural-table - не совпал набор таблиц (джойны/таблицы);
    structural-agg   - не совпал набор агрегатов;
    column           - не совпал набор колонок (schema linking);
    parse-error      - sqlglot не распарсил;
    no-sql           - SQL не извлечён;
    other            - всё совпало, но результат другой.
  Работает на любом JSON с полями sql_a/gold (exp10-xiyan, exp12, exp11);
  рука выбирается через --arm (A, L, L:<variant>, C, LC).
  Опубликовано (exp5, 200 примеров 1.5B): 54.7% ошибок структурные
  (table+agg), 17.4% колоночные.

exp6 - потолок «идеального выбора таблиц» (как exp6.py):
  по per_ex с руками full (грамматика со всеми таблицами) и oracle
  (грамматика только с gold-таблицами) считается EX обеих рук и headroom.
  Такой per_ex даёт exp9_grammar_refactored.py с флагом --oracle.
  Опубликовано (exp6, 150 примеров 1.5B): full 18.7%, oracle 22.7%,
  headroom +4.0 pp.

Зависимость: sqlglot (pip install sqlglot). torch/GPU не нужны.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from common import setup_console_encoding

try:
    import sqlglot
    from sqlglot import exp as sqlglot_exp

    _HAS_SQLGLOT = True
except ImportError:  # pragma: no cover - машина без sqlglot
    sqlglot = None
    sqlglot_exp = None
    _HAS_SQLGLOT = False

_LABELS = ["structural-table", "structural-agg", "column", "other", "no-sql", "parse-error"]


def parse_args():
    ap = argparse.ArgumentParser(
        description="exp5-6 refactored: постобработка сохранённых JSON (без GPU)."
    )
    ap.add_argument("--exp", choices=["5", "6"], required=True)
    ap.add_argument("--in", dest="in_path", required=True,
                    help="путь к JSON с per_ex (exp11/exp12/exp10-xiyan формат)")
    ap.add_argument("--out", default="",
                    help="куда сохранить результат (по умолчанию печатаем и "
                         "пишем ./exp5_6_analysis_exp<N>_results.json)")
    ap.add_argument("--arm", default="A",
                    help="exp5: какую руку классифицировать: A, L, L:<variant>, C, LC")
    return ap.parse_args()


# --------------------------------------------------------------------------- #
# exp5: классификация ошибок (sqlglot) - 1:1 из exp5.py
# --------------------------------------------------------------------------- #
def feats(sql):
    """(tables, columns, aggs) из SQL через sqlglot (как exp5.py)."""
    tree = sqlglot.parse_one(sql, read="sqlite")
    tables = {t.name.lower() for t in tree.find_all(sqlglot_exp.Table)}
    columns = {c.name.lower() for c in tree.find_all(sqlglot_exp.Column)}
    aggs = {type(f).__name__.lower() for f in tree.find_all(sqlglot_exp.AggFunc)}
    return {"tables": tables, "columns": columns, "aggs": aggs}


def classify(gold_sql, pred_sql):
    """Метка ошибки: сравнение таблиц/агрегатов/колонок gold vs pred."""
    try:
        g = feats(gold_sql)
        p = feats(pred_sql)
    except Exception:
        return "parse-error"
    if g["tables"] != p["tables"]:
        return "structural-table"
    if g["aggs"] != p["aggs"]:
        return "structural-agg"
    if g["columns"] != p["columns"]:
        return "column"
    return "other"


def _arm_sql_and_ex(rec, arm):
    """Достаёт (sql, ex-флаг) выбранной руки из записи per_ex.

    Поддерживаются форматы exp11/exp12/exp10 (sql_a, L{variant:{ex,sql}}) и
    exp9 (sql_c/sql_lc, если SQL сохранялся). Если SQL для руки нет -
    честная ошибка с подсказкой, какие JSON подходят.
    """
    if arm == "A":
        return rec.get("sql_a"), rec.get("A")
    if arm == "L":
        l = rec.get("L") or {}
        key = next(iter(l), None)
        if key is None:
            raise SystemExit("в записи нет руки L (JSON не содержит L-вариантов)")
        return (l[key].get("sql"), l[key].get("ex"))
    if arm.startswith("L:"):
        variant = arm[2:]
        l = rec.get("L") or {}
        if variant not in l:
            raise SystemExit(f"в записи нет варианта L[{variant}]; есть: {sorted(l)}")
        return l[variant].get("sql"), l[variant].get("ex")
    if arm in ("C", "LC"):
        key = "sql_c" if arm == "C" else "sql_lc"
        if key not in rec:
            raise SystemExit(
                f"в записи нет {key}: для руки {arm} нужен JSON exp9-формата с SQL "
                "(или exp9_grammar_refactored.py)"
            )
        return rec.get(key), rec.get(arm)
    raise SystemExit(f"неизвестная рука: {arm}")


def run_exp5(args):
    if not _HAS_SQLGLOT:
        raise SystemExit("для exp5 нужен пакет sqlglot: pip install sqlglot")
    data = json.load(open(args.in_path, encoding="utf-8"))
    per_ex = data.get("per_ex")
    if not per_ex:
        raise SystemExit(f"{args.in_path}: нет per_ex")

    dist = Counter()
    errors = []
    for rec in per_ex:
        sql, ex = _arm_sql_and_ex(rec, args.arm)
        if ex == 1:
            dist["correct"] += 1
            continue
        gold = rec.get("gold", "")
        if sql is None:
            dist["no-sql"] += 1
        else:
            lab = classify(gold, sql)
            dist[lab] += 1
            errors.append({
                "qid": rec.get("qid"), "db": rec.get("db"),
                "difficulty": rec.get("difficulty", "?"), "label": lab,
                "gold": gold, "pred": sql,
            })

    n = len(per_ex)
    wrong = n - dist["correct"]
    print("\n" + "=" * 66, flush=True)
    print(f"EX (arm={args.arm}) = {dist['correct']}/{n} = "
          f"{100 * dist['correct'] / max(1, n):.1f}%", flush=True)
    print("-" * 66, flush=True)
    for lab in _LABELS:
        c = dist[lab]
        print(f"  {lab:18s} {c:3d}  ({100 * c / max(1, wrong):5.1f}% of wrong)", flush=True)
    struct = dist["structural-table"] + dist["structural-agg"]
    print("-" * 66, flush=True)
    print(f"  STRUCTURAL (table+agg): {struct} = "
          f"{100 * struct / max(1, wrong):.1f}% of wrong", flush=True)
    print(f"  COLUMN (schema link):   {dist['column']} = "
          f"{100 * dist['column'] / max(1, wrong):.1f}% of wrong", flush=True)
    print("=" * 66, flush=True)

    return {"n": n, "correct": dist["correct"], "dist": dict(dist), "errors": errors}


# --------------------------------------------------------------------------- #
# exp6: потолок oracle-таблиц
# --------------------------------------------------------------------------- #
def _arm_ex(rec, name):
    """ex-флаг руки full/oracle: число, dict с 'ex' либо 'C_full'/'C_oracle'."""
    for key in (name, f"C_{name}"):
        if key in rec:
            v = rec[key]
            if isinstance(v, dict):
                return int(bool(v.get("ex")))
            return int(bool(v))
    return None


def run_exp6(args):
    data = json.load(open(args.in_path, encoding="utf-8"))
    per_ex = data.get("per_ex")
    if not per_ex:
        raise SystemExit(f"{args.in_path}: нет per_ex")

    full = oracle = n = 0
    for rec in per_ex:
        f, o = _arm_ex(rec, "full"), _arm_ex(rec, "oracle")
        if f is None or o is None:
            raise SystemExit(
                "per_ex не содержит рук full/oracle: нужен JSON прогона с "
                "грамматикой (exp9_grammar_refactored.py --oracle) или "
                "синтетические данные для тестов"
            )
        full += f
        oracle += o
        n += 1

    headroom = (oracle - full) / max(1, n) * 100
    print("\n" + "=" * 66, flush=True)
    print(f"EX (n={n}):", flush=True)
    print(f"  full grammar          {100 * full / max(1, n):5.1f}%", flush=True)
    print(f"  ORACLE tables grammar {100 * oracle / max(1, n):5.1f}%", flush=True)
    print("=" * 66, flush=True)
    print(f"headroom from perfect table selection: +{headroom:.1f} pp", flush=True)

    return {"n": n, "full": full, "oracle": oracle, "headroom_pp": headroom}


def main():
    setup_console_encoding()
    args = parse_args()
    result = run_exp5(args) if args.exp == "5" else run_exp6(args)
    out_path = Path(args.out) if args.out else Path.cwd() / f"exp5_6_analysis_exp{args.exp}_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    json.dump(result, open(out_path, "w", encoding="utf-8"), indent=2)
    print("saved", out_path, flush=True)


if __name__ == "__main__":
    main()
