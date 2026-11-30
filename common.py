"""
Единый модуль хелперов для экспериментов NL-to-SQL (BIRD).

Зачем он: раньше open_db / run_sql / result_key / метрики EX / extract_sql /
build_prompt / interleave / статистика были скопированы в каждый exp-файл
(exp1...exp12), и правка одной функции требовала правки в 12 местах. Здесь -
одна reference-версия, собранная из exp11/exp12:

  * протокол оценки - из исправленного exp11 (gold исполняется один раз с
    таймаутом и ретраем, порядок исполнения рук рандомизируется, retry для
    предсказаний, точный McNemar + bootstrap CI);
  * промпты - два варианта: exp9/exp12 (Database / Schema / ... / SQL:) и
    M-Schema из exp11;
  * extract_sql - улучшен: ';' и SELECT внутри строковых литералов '...' / "..."
    и комментариев не считаются границей (в старой версии запрос с
    note = 'a;b' резался посередине).

Структура:
  * пути и данные:   configure_bird / load_bird_examples / load_bird_tables /
                     open_db / schema_text / column_descriptions / build_mschema
  * исполнение SQL:  run_sql / gold_key / eval_sql / result_key
  * промпты:         build_exp9_prompt / build_prompt_mschema
  * выборка:         has_evidence / interleave / build_data
  * статистика:      mcnemar_counts / mcnemar_normal_p / mcnemar_exact_p /
                     bootstrap_ci / summarize / breakdown
  * модель:          HiddenTap / attach_tap / detach_tap / ContextProcessor /
                     apply_chat / forward_loss / generate

torch и transformers подключаются лениво: чистые хелперы и tests.py работают
без GPU-окружения, а функции модели поднимут понятную ошибку, если torch нет.
"""
from __future__ import annotations

import csv
import io
import json
import math
import random
import re
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path


def setup_console_encoding() -> None:
    """Переключает stdout/stderr на UTF-8.

    На Windows консоль часто работает в cp1252/cp866, и русский текст в
    print падает с UnicodeEncodeError (например, при запуске tests.py).
    Вызывать в начале main() скриптов, которые печатают по-русски.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass

# torch/transformers нужны только функциям модели. Подключаем их лениво, чтобы
# хелперы данных/SQL/статистики и tests.py импортировались и без них.
try:
    import torch
    from transformers.generation.logits_process import LogitsProcessor

    _HAS_TORCH = True
except ImportError:  # pragma: no cover - машина без torch/transformers
    torch = None
    LogitsProcessor = object
    _HAS_TORCH = False

HOOK_KEYS = {"last_layer": "last", "norm": "norm"}


def _require_torch():
    """Поднимает понятную ошибку, если вызвана функция, которой нужен torch."""
    if not _HAS_TORCH:
        raise RuntimeError(
            "для этой функции нужны torch и transformers: "
            "pip install torch transformers accelerate"
        )


# --------------------------------------------------------------------------- #
# Пути к BIRD и загрузка данных (с проверками)
# --------------------------------------------------------------------------- #
_BASE: Path | None = None
SPLIT: Path | None = None
DB_DIR: Path | None = None
_examples_cache = None


def configure_bird(base) -> Path:
    """Настраивает пути к BIRD dev и проверяет целостность данных.

    Ожидаемая раскладка (как в оригинальных скриптах):
        <base>/dev_20240627/dev.json
        <base>/dev_20240627/dev_tables.json
        <base>/dev_20240627/dev_databases/<db_id>/<db_id>.sqlite

    Вызывается один раз в начале скрипта; после этого open_db() и загрузчики
    работают без явной передачи путей.
    """
    global _BASE, SPLIT, DB_DIR
    base = Path(base)
    split = base / "dev_20240627"
    required = {
        "dev.json": split / "dev.json",
        "dev_tables.json": split / "dev_tables.json",
        "dev_databases": split / "dev_databases",
    }
    missing = [name for name, p in required.items() if not p.exists()]
    if missing:
        raise SystemExit(
            f"BIRD dev неполон в {split}: отсутствует {missing}. "
            "Ожидается BIRD_DIR/dev_20240627/{dev.json, dev_tables.json, "
            "dev_databases/}. Скачайте данные через src/download_data.py."
        )
    _BASE = base
    SPLIT = split
    DB_DIR = split / "dev_databases"

    examples = load_bird_examples()
    missing_dbs = sorted(
        {
            e["db_id"]
            for e in examples
            if not (DB_DIR / e["db_id"] / f"{e['db_id']}.sqlite").exists()
        }
    )
    if missing_dbs:
        raise SystemExit(
            f"нет файлов баз для: {missing_dbs}; "
            f"ожидается {DB_DIR}/<db_id>/<db_id>.sqlite"
        )
    return split


def load_bird_examples():
    """Загружает dev.json (с кэшем) и проверяет обязательные поля."""
    global _examples_cache
    if _examples_cache is not None:
        return _examples_cache
    if SPLIT is None:
        raise RuntimeError("BIRD не сконфигурирован: сначала вызовите configure_bird()")
    path = SPLIT / "dev.json"
    with open(path, encoding="utf-8") as fh:
        examples = json.load(fh)
    if not isinstance(examples, list) or not examples:
        raise SystemExit(f"{path}: ожидался непустой список примеров")
    broken = sum(
        1
        for e in examples
        if e.get("question_id") is None or not e.get("db_id") or not e.get("SQL")
    )
    if broken:
        raise SystemExit(f"{path}: {broken} записей без question_id/db_id/SQL")
    _examples_cache = examples
    return examples


def load_bird_tables():
    """Загружает dev_tables.json (метаданные таблиц BIRD)."""
    if SPLIT is None:
        raise RuntimeError("BIRD не сконфигурирован: сначала вызовите configure_bird()")
    with open(SPLIT / "dev_tables.json", encoding="utf-8") as fh:
        return json.load(fh)


def open_db(db_id: str):
    """Открывает sqlite-базу примера. Требует предварительного configure_bird()."""
    if DB_DIR is None:
        raise RuntimeError("BIRD не сконфигурирован: сначала вызовите configure_bird()")
    p = DB_DIR / db_id / f"{db_id}.sqlite"
    if not p.exists():
        raise FileNotFoundError(f"база {p} не найдена")
    return sqlite3.connect(str(p))


# --------------------------------------------------------------------------- #
# Схемы и описания (для промптов)
# --------------------------------------------------------------------------- #
def _read_text(p: Path) -> str:
    data = p.read_bytes()
    for enc in ("utf-8", "cp1252", "cp1251", "latin-1"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def _col_descriptions(db_id: str) -> dict[str, str]:
    desc_dir = DB_DIR / db_id / "database_description"
    out: dict[str, str] = {}
    for p in sorted(desc_dir.glob("*.csv")):
        if p.stem == "table_description":
            continue
        for row in csv.DictReader(io.StringIO(_read_text(p))):
            name = row.get("column_name") or row.get("original_column_name", "")
            d = (row.get("column_description") or "").strip()
            if name:
                out[f"{p.stem}.{name}"] = d
    return out


def _table_descriptions(db_id: str) -> dict[str, str]:
    p = DB_DIR / db_id / "database_description" / "table_description.csv"
    out: dict[str, str] = {}
    if p.exists():
        for row in csv.DictReader(io.StringIO(_read_text(p))):
            t = (row.get("table_name") or "").strip()
            d = (row.get("table_description") or "").strip()
            if t:
                out[t] = d
    return out


def _simple_type(t: str) -> str:
    return (t or "").split("(")[0].strip().upper()


def _examples_for(conn, table: str, col: str, raw_type: str, n: int = 3):
    try:
        rows = conn.execute(f'SELECT "{col}" FROM "{table}" LIMIT {n}').fetchall()
    except Exception:
        return []
    vals = [r[0] for r in rows if r[0] is not None]
    vals = [re.sub(r"\s+", " ", str(v)).strip() for v in vals]
    if not vals:
        return []
    if raw_type in ("DATE", "TIME", "DATETIME", "TIMESTAMP"):
        vals = vals[:1]
    elif max(len(v) for v in vals) > 20:
        vals = [] if max(len(v) for v in vals) > 50 else vals[:1]
    return vals[:n]


_mschema_cache: dict[str, str] = {}


def build_mschema(db_id: str) -> str:
    """M-Schema базы (формат exp10/exp11, XiYanSQL)."""
    if db_id in _mschema_cache:
        return _mschema_cache[db_id]
    conn = open_db(db_id)
    col_desc = _col_descriptions(db_id)
    tab_desc = _table_descriptions(db_id)
    tables = [
        t
        for (t,) in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
    ]
    fks = []
    lines = [f"【DB_ID】 {db_id}", "【Schema】"]
    for t in tables:
        info = {r[1]: r for r in conn.execute(f'PRAGMA table_info("{t}")').fetchall()}
        pks = {r[1] for r in info.values() if r[5] > 0}
        comment = tab_desc.get(t, "")
        lines.append(f"# Table: {t}, {comment}" if comment else f"# Table: {t}")
        field_lines = []
        for col, r in info.items():
            ftype = _simple_type(r[2])
            d = col_desc.get(f"{t}.{col}", "")
            parts = [f"{col}:{ftype}"]
            if d:
                parts.append(d)
            if col in pks:
                parts.append("Primary Key")
            exs = _examples_for(conn, t, col, ftype)
            if exs:
                parts.append("Examples: [" + ", ".join(exs) + "]")
            field_lines.append("(" + ", ".join(parts) + ")")
        lines.append("[")
        lines.append(",\n".join(field_lines))
        lines.append("]")
        for fk in conn.execute(f'PRAGMA foreign_key_list("{t}")').fetchall():
            fks.append(f"{t}.{fk[3]}={fk[2]}.{fk[4]}")
    conn.close()
    if fks:
        lines.append("【Foreign keys】")
        lines.extend(fks)
    out = "\n".join(lines)
    _mschema_cache[db_id] = out
    return out


_schema_cache: dict[str, str] = {}
_descs_cache: dict[str, str] = {}


def schema_text(db_id: str) -> str:
    """SQL-определения таблиц из sqlite_master - как в exp9/exp12.

    Кэшируется по db_id: в exp12 схема перечитывалась из sqlite_master для
    каждого примера заново; содержимое статично, так что кэш меняет только
    скорость, не результат.
    """
    if db_id in _schema_cache:
        return _schema_cache[db_id]
    conn = open_db(db_id)
    try:
        rows = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
    finally:
        conn.close()
    out = "\n\n".join(r[0] for r in rows if r[0])
    _schema_cache[db_id] = out
    return out


def column_descriptions(db_id: str) -> str:
    """Описания колонок в виде 'таблица.колонка: описание' - как в exp9/exp12."""
    if db_id in _descs_cache:
        return _descs_cache[db_id]
    out = "\n".join(f"{k}: {v}" for k, v in _col_descriptions(db_id).items() if v)
    _descs_cache[db_id] = out
    return out


# --------------------------------------------------------------------------- #
# Промпты
# --------------------------------------------------------------------------- #
NL2SQLITE_TEMPLATE_EN = """You are a SQLite expert. You need to read and understand the following【Database Schema】description and the possible provided【Evidence】, and use valid SQLite knowledge to generate SQL for answering the【Question】.
【Question】
{question}

【Database Schema】
{db_schema}

【Evidence】
{evidence}

【Question】
{question}

```sql"""


def build_prompt_mschema(db_id: str, question: str, evidence: str) -> str:
    """M-Schema промпт из exp11 (для XiYanSQL и аналогов)."""
    return NL2SQLITE_TEMPLATE_EN.format(
        question=question, db_schema=build_mschema(db_id), evidence=evidence
    )


def build_exp9_prompt(example) -> str:
    """Промпт формата exp9 (Database / Schema / Column descriptions /
    External knowledge / Question / SQL:) - ровно тот, что строил exp12_qwen.py.
    """
    db_id = example["db_id"]
    parts = [f"Database: {db_id}", "", "Schema:", schema_text(db_id)]
    descs = column_descriptions(db_id)
    if descs:
        parts += ["", "Column descriptions:", descs]
    evidence = example.get("evidence") or ""
    if evidence:
        parts += ["", "External knowledge:", evidence]
    parts += ["", f"Question: {example['question']}", "", "SQL:"]
    return "\n".join(parts)


# --------------------------------------------------------------------------- #
# Исполнение SQL и метрика EX
# --------------------------------------------------------------------------- #
def _norm(v):
    if v is None:
        return "<NULL>"
    if isinstance(v, float):
        return repr(round(v, 6))
    if isinstance(v, bytes):
        return v.decode(errors="replace")
    return str(v)


def result_key(rows):
    """Каноническая нормализация результата запроса (подход BIRD):
    строки сортируются, NULL -> '<NULL>', float округляется до 6 знаков.
    Порядок строк результата не важен."""
    return tuple(sorted(tuple(_norm(v) for v in r) for r in rows))


def run_sql(conn, sql: str, timeout_s: float = 5.0):
    """Выполняет SQL с таймаутом через sqlite progress_handler.

    Возвращает (rows, err): rows - список строк либо None при ошибке/таймауте.
    """
    start = time.perf_counter()

    def handler():
        return 1 if time.perf_counter() - start > timeout_s else 0

    conn.set_progress_handler(handler, 10000)
    try:
        rows = conn.execute(sql).fetchall()
        return rows, None
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"
    finally:
        conn.set_progress_handler(None, 0)


def gold_key(conn, sql: str, timeout_s: float = 120.0):
    """Исполняет gold SQL один раз (одна ретрая на холодный кэш) и возвращает
    его result_key; None, если gold так и не исполнился (пример исключается
    из сводки как gold_failed).

    Это фикс EVAL_BUG: раньше gold исполнялся заново для каждой руки с
    таймаутом 5 с, и вторая рука систематически выигрывала на тёплом кэше.
    """
    for _ in range(2):
        rows, err = run_sql(conn, sql, timeout_s)
        if err is None and rows is not None:
            return result_key(rows)
    return None


def eval_sql(conn, sql, gkey, timeout_s: float = 15.0, retries: int = 1):
    """Возвращает (ex, valid) для сгенерированного SQL. Ретраи на
    таймаут/ошибку нейтрализуют случайный холодный кэш."""
    if not sql:
        return 0, 0
    for _ in range(retries + 1):
        rows, err = run_sql(conn, sql, timeout_s)
        if err is None and rows is not None:
            ex = int(gkey is not None and result_key(rows) == gkey)
            return ex, 1
    return 0, 0


def exec_match(conn, pred, gold, timeout_s: float = 5.0):
    """Старый протокол exp1-exp10: pred и gold исполняются каждый раз заново
    с коротким таймаутом, в порядке вызова.

    ВАЖНО: это историческая функция с известным артефактом (EVAL_BUG):
    gold исполняется отдельно для каждой руки, и на холодном кэше SQLite
    первая рука систематически не укладывается в таймаут, а вторая (тёплый
    кэш) - укладывается. Исправленный протокол - gold_key/eval_sql выше.
    exec_match оставлен только для экспериментов exp1-exp4/exp9, чьи
    опубликованные цифры получены старым протоколом и должны
    воспроизводиться 1:1.
    """
    if not pred:
        return False
    pr, _ = run_sql(conn, pred, timeout_s)
    if pr is None:
        return False
    gr, _ = run_sql(conn, gold, timeout_s)
    if gr is None:
        return False
    return result_key(pr) == result_key(gr)


def executable(conn, sql, timeout_s: float = 5.0):
    """True, если SQL исполнился без ошибки/таймаута (старый протокол)."""
    if not sql:
        return False
    rows, err = run_sql(conn, sql, timeout_s)
    return err is None


# --------------------------------------------------------------------------- #
# extract_sql: парсинг с учётом строковых литералов
# --------------------------------------------------------------------------- #
_SELECT_RE = re.compile(r"\bselect\b", re.IGNORECASE)


def _skip_string(text: str, i: int, quote: str) -> int:
    """Пропускает строковый литерал, начинающийся в text[i] с символа quote.
    Возвращает индекс сразу после закрывающей кавычки (или len(text), если
    литерал не закрыт). Удвоенная кавычка ('') считается экранированием
    (стандарт SQLite)."""
    j = i + 1
    n = len(text)
    while j < n:
        if text[j] == quote:
            if j + 1 < n and text[j + 1] == quote:
                j += 2
                continue
            return j + 1
        j += 1
    return n


def _skip_comment(text: str, i: int) -> int:
    """Пропускает комментарий, начинающийся в text[i]: '--' до конца строки
    (возвращает индекс символа '\n', если он есть, иначе len(text)) или '/*'
    до '* /' (возвращает индекс сразу после '* /')."""
    n = len(text)
    if text.startswith("--", i):
        nl = text.find("\n", i)
        return n if nl == -1 else nl
    close = text.find("*/", i + 2)
    return n if close == -1 else close + 2


def _find_select_start(text: str):
    """Индекс первого SELECT вне строковых литералов и комментариев.

    Предпочтение - SELECT в начале строки (после необязательных пробелов):
    если модель написала преамбулу «Сначала надо выбрать, какой SELECT
    использовать...», запрос обычно начинается с SELECT на новой строке.
    Если SELECT в начале строки нет - берём первый SELECT в тексте, как
    старая версия (например, вывод вида 'Ответ: SELECT * FROM t;').
    """
    first = None
    line_start = None
    at_line_start = True
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if ch == "\n":
            at_line_start = True
            i += 1
            continue
        if ch in ("'", '"'):
            i = _skip_string(text, i, ch)
            at_line_start = False
            continue
        if ch == "-" and text.startswith("--", i):
            i = _skip_comment(text, i)
            continue
        if ch == "/" and text.startswith("/*", i):
            i = _skip_comment(text, i)
            continue
        if _SELECT_RE.match(text, i):
            if first is None:
                first = i
            if at_line_start and line_start is None:
                line_start = i
        if not ch.isspace():
            at_line_start = False
        i += 1
    return line_start if line_start is not None else first


def _find_sql_end(text: str) -> int:
    """Индекс конца первого оператора: позиция после первого ';' вне
    строковых литералов и комментариев, либо len(text), если ';' нет."""
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if ch in ("'", '"'):
            i = _skip_string(text, i, ch)
            continue
        if ch == "-" and text.startswith("--", i):
            i = _skip_comment(text, i)
            continue
        if ch == "/" and text.startswith("/*", i):
            i = _skip_comment(text, i)
            continue
        if ch == ";":
            return i + 1
        i += 1
    return n


def extract_sql(text):
    """Достаёт SQL-запрос из сырого текста модели.

    Отличие от старой версии: та резала по первому ';' и первому 'SELECT' не
    различая строковые литералы - запрос вида `WHERE note = 'a;b'` обрезался
    посередине, а преамбула с упоминанием SELECT могла сдвинуть начало.
    Здесь ';' и SELECT внутри '...' / "..." (и в -- /* */ комментариях) не
    считаются границей, а первый SELECT ищется с предпочтением начала строки
    (см. _find_select_start). Далее - как раньше: текст до первого ';'
    включительно (или до конца, если ';' нет).
    """
    if not text:
        return None
    t = re.sub(r"```[a-zA-Z]*", "", text.strip()).replace("```", "")
    start = _find_select_start(t)
    if start is None:
        return None
    t = t[start:]
    end = _find_sql_end(t)
    return t[:end].strip() or None


# --------------------------------------------------------------------------- #
# Выборка данных
# --------------------------------------------------------------------------- #
def has_evidence(e) -> bool:
    return bool((e.get("evidence") or "").strip())


def interleave(pool):
    """Перемешивает примеры round-robin по db_id (порядок групп = порядок
    первого вхождения в dev.json). Логика как в exp11/exp12 - сплиты и
    диапазоны индексов зависят от этого порядка, поэтому он сохранён точно.
    """
    groups: dict[str, list] = {}
    for e in pool:
        groups.setdefault(e["db_id"], []).append(e)
    keys = list(groups)
    out = []
    k = 0
    while any(groups.values()):
        db = keys[k % len(keys)]
        if groups[db]:
            out.append(groups[db].pop(0))
        k += 1
    return out


def build_data(args, prompt_fn):
    """Собирает train/eval по правилам exp12/exp11: примеры с непустым
    evidence интерливаются, train = inter[train_start : train_start+n_train],
    eval = интервал eval_start/n_eval либо --eval-ranges; дальше фильтры
    difficulty и limit. Промпты строит переданная prompt_fn.

    Дополнительно поддержаны режимы сплитов из exp11 (в exp12 не
    используются, дефолты не меняют поведение exp12):
      * no_evidence_only - eval на примерах БЕЗ evidence (train пуст);
      * holdout_dbs - cross-DB: train без указанных баз, eval на них;
      * stratified - per-DB стратифицированный сплит (test_frac/split_seed);
      * qids, strip_evidence - дополнительные фильтры eval.

    Плюс проверка на пересечение train/eval по question_id.
    """
    examples = load_bird_examples()
    if getattr(args, "no_evidence_only", False):
        pool = [e for e in examples if not has_evidence(e)]
        inter = interleave(pool)
        train = []
        evalset = inter if args.n_eval <= 0 else inter[: args.n_eval]
    elif getattr(args, "stratified", False):
        # Per-DB сплит: каждая база попадает и в train, и в eval.
        groups: dict[str, list] = {}
        for e in examples:
            if has_evidence(e):
                groups.setdefault(e["db_id"], []).append(e)
        rng = random.Random(getattr(args, "split_seed", 0))
        train_rest, test_all = [], []
        for db in sorted(groups):
            items = groups[db][:]
            rng.shuffle(items)
            n_test = max(1, int(round(len(items) * getattr(args, "test_frac", 0.7))))
            test_all.extend(items[:n_test])
            train_rest.extend(items[n_test:])
        train_pool = interleave(train_rest)
        test_pool = interleave(test_all)
        train = train_pool[: args.n_train]
        evalset = test_pool if args.n_eval <= 0 else test_pool[: args.n_eval]
    elif getattr(args, "holdout_dbs", ""):
        held = {d.strip() for d in args.holdout_dbs.split(",") if d.strip()}
        known = {e["db_id"] for e in examples}
        missing = held - known
        if missing:
            raise SystemExit(f"неизвестные holdout-базы: {sorted(missing)}")
        train_pool = interleave(
            [e for e in examples if has_evidence(e) and e["db_id"] not in held]
        )
        eval_pool = interleave(
            [e for e in examples if has_evidence(e) and e["db_id"] in held]
        )
        train = train_pool[: args.n_train]
        evalset = eval_pool if args.n_eval <= 0 else eval_pool[: args.n_eval]
    else:
        inter = interleave([e for e in examples if has_evidence(e)])
        train = inter[args.train_start : args.train_start + args.n_train]
        if getattr(args, "eval_ranges", ""):
            evalset = []
            for part in args.eval_ranges.split(","):
                a, b = part.split(":")
                evalset.extend(inter[int(a) : int(b)])
        else:
            evalset = inter[args.eval_start : args.eval_start + args.n_eval]

    if getattr(args, "qids", ""):
        wanted = {int(x) for x in args.qids.split(",") if x.strip()}
        evalset = [e for e in evalset if e.get("question_id") in wanted]
    if getattr(args, "difficulty", ""):
        wanted = {x.strip() for x in args.difficulty.split(",") if x.strip()}
        evalset = [e for e in evalset if e.get("difficulty") in wanted]
    if getattr(args, "strip_evidence", False):
        for e in evalset:
            e["evidence"] = ""
    if getattr(args, "limit", 0) > 0:
        evalset = evalset[: args.limit]
    for e in train + evalset:
        e["_prompt"] = prompt_fn(e)
    train_qids = {e.get("question_id") for e in train if e.get("question_id") is not None}
    eval_qids = {e.get("question_id") for e in evalset if e.get("question_id") is not None}
    overlap = train_qids & eval_qids
    if overlap:
        raise SystemExit(f"пересечение train/eval: {len(overlap)} qids")
    return train, evalset


# --------------------------------------------------------------------------- #
# Статистика (из exp11, без изменений)
# --------------------------------------------------------------------------- #
def mcnemar_counts(per_ex, variant):
    b = c = 0
    for p in per_ex:
        a = p["A"]
        l = p["L"][variant]["ex"]
        if a == 0 and l == 1:
            b += 1
        elif a == 1 and l == 0:
            c += 1
    return b, c


def mcnemar_normal_p(b, c):
    if b + c == 0:
        return 1.0
    chi = (abs(b - c) - 1) ** 2 / (b + c)
    return math.erfc(math.sqrt(chi / 2))


def mcnemar_exact_p(b, c):
    """Двусторонний точный биномиальный тест Макнемара."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2.0 ** n)
    return min(1.0, p)


def bootstrap_ci(diffs, n_boot=10000, seed=0):
    """Парный bootstrap 95% CI для средней разности (перцентили)."""
    if not diffs:
        return [0.0, 0.0]
    rng = random.Random(seed)
    n = len(diffs)
    vals = []
    for _ in range(n_boot):
        s = 0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        vals.append(s / n)
    vals.sort()
    lo = vals[int(0.025 * n_boot)]
    hi = vals[int(0.975 * n_boot) - 1]
    return [lo, hi]


def summarize(per_ex, variants):
    out = {}
    if not per_ex:
        return out
    for v in variants:
        b, c = mcnemar_counts(per_ex, v)
        diffs = [p["L"][v]["ex"] - p["A"] for p in per_ex]
        n = len(per_ex)
        a_ex = sum(p["A"] for p in per_ex) / n * 100
        l_ex = sum(p["L"][v]["ex"] for p in per_ex) / n * 100
        a_val = sum(p["A_val"] for p in per_ex) / n * 100
        l_val = sum(p["L"][v]["val"] for p in per_ex) / n * 100
        out[v] = {
            "n": n,
            "A": a_ex,
            "L": l_ex,
            "delta_pp": l_ex - a_ex,
            "A_val": a_val,
            "L_val": l_val,
            "b": b,
            "c": c,
            "p_mcnemar_normal": mcnemar_normal_p(b, c),
            "p_mcnemar_exact": mcnemar_exact_p(b, c),
            "delta_ci95_pp": [x * 100 for x in bootstrap_ci(diffs)],
        }
    return out


def breakdown(per_ex, variants, key):
    groups = defaultdict(list)
    for p in per_ex:
        groups[p[key]].append(p)
    out = {}
    for g, items in sorted(groups.items()):
        out[g] = {"n": len(items)}
        for v in variants:
            out[g][v] = {
                "A": sum(p["A"] for p in items) / len(items) * 100,
                "L": sum(p["L"][v]["ex"] for p in items) / len(items) * 100,
            }
    return out


# --------------------------------------------------------------------------- #
# Перехват скрытых состояний: HiddenTap вместо глобального _captured
# --------------------------------------------------------------------------- #
class HiddenTap:
    """Явная точка съёма скрытых состояний модели.

    В оригинальных скриптах forward-хук писал в глобальный словарь
    `_captured`, а LogitsProcessor читал из него же: любая «лишняя»
    model.forward между шагами генерации молча перезаписала бы нужное
    состояние, а два генератора сразу сломали бы логику вовсе.

    Здесь вместо глобала - отдельный объект на один прогон: его создаёт
    attach_tap(), хуки пишут в него, а ContextProcessor и forward_loss
    получают на него явную ссылку. Вычисления те же самые: хуки срабатывают
    в тех же точках и отдают те же тензоры.
    """

    def __init__(self):
        self._states: dict[str, object] = {}

    def set(self, key: str, tensor) -> None:
        self._states[key] = tensor

    def get(self, key: str):
        if key not in self._states:
            raise RuntimeError(
                f"скрытое состояние для tap '{key}' не перехвачено: "
                "проверьте, что attach_tap() был вызван и forward модели "
                "прошёл после него (нарушен порядок forward -> чтение?)"
            )
        return self._states[key]


def _make_hook(tap: HiddenTap, key: str):
    def hook(module, inp, out):
        tap.set(key, out[0] if isinstance(out, tuple) else out)

    return hook


def attach_tap(model):
    """Вешает хуки на последний декодер-блок ('last', до финальной нормы) и
    финальную норму ('norm', после). Возвращает (tap, handles); handles
    нужны для detach_tap()."""
    tap = HiddenTap()
    handles = [model.model.layers[-1].register_forward_hook(_make_hook(tap, "last"))]
    if hasattr(model.model, "norm"):
        handles.append(model.model.norm.register_forward_hook(_make_hook(tap, "norm")))
    else:
        print("WARNING: у модели нет model.model.norm, tap 'norm' недоступен", flush=True)
    return tap, handles


def detach_tap(handles) -> None:
    """Снимает хуки, зарегистрированные attach_tap."""
    for h in handles:
        h.remove()


# --------------------------------------------------------------------------- #
# LogitsProcessor и генерация
# --------------------------------------------------------------------------- #
class ContextProcessor(LogitsProcessor):
    """bias_t = scale * tanh(h_t @ W_down) @ W_up.

    Формула и порядок вычислений не менялись относительно exp11/exp12:
    h_t - скрытое состояние последнего токена из выбранного tap'а, всё
    приводится к dtype логитов (scores). Разница одна: h_t читается из
    переданного объекта HiddenTap, а не из глобального словаря.
    """

    def __init__(self, W_down, W_up, scale: float = 1.0, hook_key: str = "last",
                 tap: HiddenTap = None):
        self.W_down = W_down
        self.W_up = W_up
        self.scale = scale
        self.hook_key = hook_key
        self.tap = tap

    def __call__(self, input_ids, scores):
        _require_torch()
        h = self.tap.get(self.hook_key)[:, -1, :].to(scores.dtype)
        z = torch.tanh(h @ self.W_down.to(scores.dtype))
        return scores + self.scale * (z @ self.W_up.to(scores.dtype))


class GlobalProcessor(LogitsProcessor):
    """Глобальный (не зависящий от контекста) bias: scores + scale * bias.

    Историческая абляция exp1/exp2 (рука G): тот же обучаемый вектор на все
    токены, без учёта скрытого состояния. Сравнение G vs L показывает,
    что выигрыш даёт именно контекстная зависимость поправки.
    """

    def __init__(self, bias, scale: float = 1.0):
        self.bias = bias
        self.scale = scale

    def __call__(self, input_ids, scores):
        _require_torch()
        return scores + self.scale * self.bias.to(scores.dtype)


class ConfidenceRecorder(LogitsProcessor):
    """Pass-through: записывает max-softmax-prob на каждом шаге генерации
    (используется в exp4 для разбивки по уверенности базовой модели)."""

    def __init__(self):
        self.probs = []

    def __call__(self, input_ids, scores):
        _require_torch()
        p = torch.softmax(scores.float(), dim=-1)
        self.probs.append(float(p[0].max().item()))
        return scores


def apply_chat(tok, prompt: str) -> str:
    """Оборачивает промпт в chat-шаблон модели (как в exp11/exp12)."""
    _require_torch()
    return tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )


def forward_loss(tok, model, prompt: str, sql: str, tap_key: str, tap: HiddenTap):
    """Прямой проход [prompt || gold_sql] для шага обучения.

    Возвращает (Hp, base_p, gids) либо None, если gold пуст. Hp/base_p -
    срезы скрытых состояний и логитов на позициях токенов gold-части
    (teacher forcing), как в exp11/exp12. Скрытое состояние читается из
    переданного HiddenTap (точка съёма - hook_key).
    """
    _require_torch()
    p_ids = tok(apply_chat(tok, prompt), return_tensors="pt").input_ids.to(model.device)
    g_ids = tok(sql, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
    if g_ids.shape[1] == 0:
        return None
    full = torch.cat([p_ids, g_ids], dim=1)
    with torch.no_grad():
        out = model(full)
    H = tap.get(tap_key)
    base = out.logits
    P = p_ids.shape[1]
    S = g_ids.shape[1]
    Hp = H[0, P - 1 : P - 1 + S].float()
    base_p = base[0, P - 1 : P - 1 + S].float()
    del out, full
    torch.cuda.empty_cache()
    return Hp, base_p, g_ids[0]


def forward_loss_hs(tok, model, prompt: str, sql: str):
    """Исторический вариант forward_loss из exp1-exp4/exp9/exp10.

    Отличие от forward_loss: скрытые состояния берутся из
    output_hidden_states=True (H = out.hidden_states[-1], т.е. ПОСЛЕ финальной
    нормы), а не из хука. В старых скриптах обучение шло на post-norm, а
    инференс-хук читал pre-norm (layers[-1]) - рассогласование, исправленное
    только в exp11/exp12. Оставлено для воспроизведения опубликованных цифр
    exp1-exp4 и exp9 1:1.
    """
    _require_torch()
    p_ids = tok(apply_chat(tok, prompt), return_tensors="pt").input_ids.to(model.device)
    g_ids = tok(sql, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
    if g_ids.shape[1] == 0:
        return None
    full = torch.cat([p_ids, g_ids], dim=1)
    with torch.no_grad():
        out = model(full, output_hidden_states=True)
    H = out.hidden_states[-1]
    base = out.logits
    P = p_ids.shape[1]
    S = g_ids.shape[1]
    Hp = H[0, P - 1 : P - 1 + S].float()
    base_p = base[0, P - 1 : P - 1 + S].float()
    del out, full
    torch.cuda.empty_cache()
    return Hp, base_p, g_ids[0]


def generate(tok, model, args, prompt: str, proc=None, sample_seed=None):
    """Генерация одного SQL; возвращает extract_sql(текста). Как в exp11/exp12:
    greedy по умолчанию, при --sampled seed = sample_seed одинаков для A и
    всех L-вариантов (парное сравнение корректно).

    proc может быть одним LogitsProcessor или списком (например, грамматика
    + bias в exp9: маска токенов и обучаемая поправка применяются подряд).
    """
    _require_torch()
    inputs = tok(apply_chat(tok, prompt), return_tensors="pt").to(model.device)
    kwargs = {}
    if proc is not None:
        procs = proc if isinstance(proc, (list, tuple)) else [proc]
        kwargs["logits_processor"] = list(procs)
    if args.sampled:
        kwargs.update({"do_sample": True, "temperature": args.temperature, "top_p": args.top_p})
        if sample_seed is not None:
            torch.manual_seed(sample_seed)
    else:
        kwargs["do_sample"] = False
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=args.max_new,
            pad_token_id=tok.eos_token_id,
            **kwargs,
        )
    gen = tok.decode(out[0][inputs.input_ids.shape[1] :], skip_special_tokens=True)
    del out, inputs
    torch.cuda.empty_cache()
    return extract_sql(gen)


# --------------------------------------------------------------------------- #
# Общий цикл оценки (exp11/exp12)
# --------------------------------------------------------------------------- #
def run_evaluation(tok, model, args, evalset, variants, processors, out_path):
    """Цикл оценки исправленным протоколом exp11/exp12.

    В exp12 этот цикл был написан прямо в main(); сюда он вынесен 1:1, чтобы
    exp10 (XiYanSQL) использовал тот же код. Логика не менялась:
      * gold исполняется один раз через gold_key (ретрая на холодный кэш),
        примеры с неисполнившимся gold исключаются из сводки как gold_failed;
      * все SQL генерируются ДО исполнения, порядок рук рандомизируется
        (random.Random(seed*100000+qid));
      * предсказания исполняются через eval_sql с retry;
      * чекпоинт каждые save_every примеров в *.partial.json, --resume
        продолжает с него;
      * итоговый JSON - ключи exp11/exp12: config / n_eval / n_gold_ok /
        n_gold_failed / variants / summary / difficulty / db / per_ex.

    Возвращает готовый словарь result (он же сохранён в out_path).
    """
    partial_path = out_path.with_suffix(".partial.json")

    per_ex = []
    done = set()
    if args.resume and partial_path.exists():
        try:
            prev = json.load(open(partial_path, encoding="utf-8"))
            per_ex = prev.get("per_ex", [])
            done = {p["qid"] for p in per_ex}
            print(f"resumed {len(done)} examples from {partial_path}", flush=True)
        except Exception as e:
            print(f"resume failed: {e}", flush=True)

    n_total = len(evalset)
    for i, ex in enumerate(evalset, 1):
        qid = ex.get("question_id", i)
        if qid in done:
            continue
        conn = open_db(ex["db_id"])
        gkey = gold_key(conn, ex["SQL"], args.gold_timeout)

        sample_seed = args.seed * 100000 + int(qid)
        sqls = {"A": generate(tok, model, args, ex["_prompt"], None, sample_seed)}
        for v in variants:
            sqls[v] = generate(tok, model, args, ex["_prompt"], processors[v], sample_seed)

        # Рандомизация порядка исполнения: холодный кэш SQLite не может
        # систематически помогать одной руке.
        order = ["A"] + variants
        if args.eval_order == "random":
            random.Random(args.seed * 100000 + int(qid)).shuffle(order)
        res = {}
        for name in order:
            res[name] = eval_sql(conn, sqls[name], gkey, args.sql_timeout, args.retries)

        a_ex, a_val = res["A"]
        rec = {
            "qid": qid,
            "db": ex["db_id"],
            "difficulty": ex.get("difficulty", "?"),
            "A": a_ex,
            "A_val": a_val,
            "sql_a": sqls["A"],
            "gold": ex["SQL"],
            "gold_ok": gkey is not None,
            "eval_order": order,
            "L": {},
        }
        for v in variants:
            l_ex, l_val = res[v]
            rec["L"][v] = {"ex": l_ex, "val": l_val, "sql": sqls[v]}
        conn.close()
        per_ex.append(rec)

        if i % args.save_every == 0 or i == n_total:
            partial = {
                "config": vars(args),
                "n_eval": n_total,
                "variants": variants,
                "per_ex": per_ex,
            }
            json.dump(partial, open(partial_path, "w", encoding="utf-8"), indent=2)
            print(f"eval [{i}/{n_total}] saved partial", flush=True)
        else:
            print(f"eval [{i}/{n_total}] qid={qid} A={a_ex}", flush=True)

    per_ex_eval = [p for p in per_ex if p.get("gold_ok", True)]
    summary = summarize(per_ex_eval, variants)
    result = {
        "config": vars(args),
        "n_eval": len(per_ex),
        "n_gold_ok": len(per_ex_eval),
        "n_gold_failed": len(per_ex) - len(per_ex_eval),
        "variants": variants,
        "summary": summary,
        "difficulty": breakdown(per_ex_eval, variants, "difficulty"),
        "db": breakdown(per_ex_eval, variants, "db"),
        "per_ex": per_ex,
    }
    json.dump(result, open(out_path, "w", encoding="utf-8"), indent=2)
    return result
