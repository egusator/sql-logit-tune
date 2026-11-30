"""
Модуль SQL-грамматики для schema-restricted decoding (xgrammar).

EBNF-грамматика найдена и проверена в ноутбуках курсового проекта
(sql_grammar.ipynb - режимы A/B/C, constrained_sql.ipynb - JSON-спеки) и
использована в exp2/exp6/exp9. Здесь она вынесена в один модуль:

  * TEMPLATE - исходная EBNF (не менялась относительно exp2/exp6/exp9);
  * build_generic_grammar() - синтаксис без ограничения имён (режим B ноутбука);
  * build_schema_grammar(tables, columns) - имена таблиц/колонок зашиты в
    грамматику (schema-restricted, режим C ноутбука и руки C/LC в exp9);
  * GrammarCompiler - ленивый враппер над xgrammar.GrammarCompiler с кэшем
    скомпилированных грамматик по ключу (как _CG в exp2/exp6/exp9);
  * make_grammar_processor(compiled) - LogitsProcessor грамматики для
    transformers (xgr.contrib.hf.LogitsProcessor);
  * static_validate(sql, tables, columns) - статическая проверка ключевых
    правил грамматики БЕЗ xgrammar (структура SELECT/FROM/JOIN-ON, баланс
    скобок и кавычек, whitelist таблиц). Используется в тестах.

xgrammar подключается лениво: модуль импортируется и без него, все функции
сборки спеки и статическая валидация работают; компиляция поднимает
понятную ошибку с подсказкой, если пакет не установлен.
"""
from __future__ import annotations

import re

# Исходная EBNF из sql_grammar.ipynb / exp2 / exp6 / exp9 - не менялась.
TEMPLATE = r'''
root ::= select ws? ";"? ws?
select ::= "SELECT " distinct? select-list " FROM " table-expr joins? where? group? order? limit?
distinct ::= "DISTINCT "
select-list ::= star | select-item (ws? "," ws? select-item)*
star ::= "*"
select-item ::= expr (ws? "AS " ident)?
expr ::= term (ws? ("+" | "-" | "*" | "/") ws? term)*
term ::= func "(" distinct? (star | column) ")" | cast | column | number
cast ::= "CAST" "(" expr " AS " ("REAL" | "FLOAT" | "INTEGER" | "TEXT") ")"
func ::= "COUNT" | "SUM" | "AVG" | "MIN" | "MAX"
column ::= (ident ".")? schema-column
table-expr ::= schema-table (ws? "AS " ident)?
joins ::= (ws? "JOIN " table-expr ws? " ON " cond)+
where ::= ws? "WHERE " cond
cond ::= atom (ws? ("AND " | "OR ") atom)*
atom ::= operand ws? ("=" | ">" | "<" | ">=" | "<=" | "!=") ws? operand | column ws? "IS NULL" | column ws? "IS NOT NULL" | column ws? "BETWEEN " operand ws? "AND " operand | column ws? "LIKE " value | column ws? "IN " "(" (operand (ws? "," ws? operand)* | select) ")"
operand ::= column | value
value ::= number | string
string ::= "'" [^']* "'"
number ::= "-"? [0-9]+ ("." [0-9]+)?
ident ::= [A-Za-z_][A-Za-z0-9_]*
quoted ::= "`" [^`]* "`"
group ::= ws? "GROUP BY " expr-list
expr-list ::= expr (ws? "," ws? expr)*
order ::= ws? "ORDER BY " order-item (ws? "," ws? order-item)*
order-item ::= expr ws? ("ASC" | "DESC")?
limit ::= ws? "LIMIT " [0-9]+
ws ::= " "+
'''

_RULE_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_-]*)\s*::=")


def ebnf_rules(spec: str = None) -> dict[str, str]:
    """Возвращает {имя_правила: строка_определения} из EBNF-спеки.

    Нужно тестам, чтобы проверять наличие правил (select, joins, where,
    limit и т.д.) не разбирая текст вручную.
    """
    text = spec or TEMPLATE
    lines = text.strip().splitlines()
    out = {}
    cur = None
    for line in lines:
        m = _RULE_RE.match(line)
        if m:
            cur = m.group(1)
            out[cur] = line[m.end():].strip()
        elif cur and line.strip():
            out[cur] += " " + line.strip()
    return out


def _esc(s: str) -> str:
    return s.replace("\\", "\\\\").replace('"', '\\"')


def _tbl_forms(tables) -> str:
    forms = ['"%s"' % _esc(t) for t in tables if t]
    return " | ".join(forms) if forms else '"__none__"'


def _col_forms(columns) -> str:
    forms = []
    for c in columns:
        if c and c[0].isalpha() and all(ch.isalnum() or ch == "_" for ch in c):
            forms.append('"%s"' % _esc(c))
        forms.append('"`%s`"' % _esc(c))
    return " | ".join(forms) if forms else '"__none__"'


def build_generic_grammar() -> str:
    """Синтаксическая грамматика без ограничения имён (режим B ноутбука)."""
    return TEMPLATE + "\nschema-table ::= ident\nschema-column ::= ident | quoted\n"


def build_schema_grammar(tables, columns) -> str:
    """Schema-restricted грамматика: таблицы и колонки БД зашиты в спека.

    Имена таблиц даются как литералы, колонки - как литерал или `backtick`
    (ровно как _tbl_forms/_col_forms в exp2/exp6/exp9).
    """
    return (
        TEMPLATE
        + "\nschema-table ::= " + _tbl_forms(tables) + "\n"
        + "schema-column ::= " + _col_forms(columns) + "\n"
    )


def db_schema_names(db_id: str):
    """(tables, columns) базы BIRD через common.open_db (как в exp2/exp6/exp9)."""
    from common import open_db

    conn = open_db(db_id)
    tables, columns = [], []
    for (t,) in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
    ):
        tables.append(t)
        for r in conn.execute('PRAGMA table_info("%s")' % t):
            columns.append(r[1])
    conn.close()
    return tables, columns


# --------------------------------------------------------------------------- #
# xgrammar (ленивый импорт)
# --------------------------------------------------------------------------- #
def _load_xgrammar():
    """Импортирует xgrammar или поднимает понятную ошибку.

    Модуль sql_grammar работает и без xgrammar: статическая валидация и сборка
    EBNF-спеки его не требуют. Нужен он только для компиляции грамматики и
    LogitsProcessor на его основе (руки C/LC/LG).
    """
    try:
        import xgrammar as xgr
    except ImportError as e:
        raise RuntimeError(
            "для компиляции грамматики нужен пакет xgrammar: "
            "pip install xgrammar (на GPU-машине с torch/transformers)"
        ) from e
    return xgr


class GrammarCompiler:
    """Ленивый враплер xgrammar.GrammarCompiler с кэшем по ключу.

    До первого compile() xgrammar не импортируется вовсе; если пакета нет,
    compile() поднимает RuntimeError с подсказкой (а не падение на импорте).

    Кэш повторяет поведение исторических _CG/_SCHEMA_CACHE из exp2/exp6/exp9:
    грамматика на пару (db_id, набор таблиц) компилируется один раз.
    """

    def __init__(self, tok, vocab_size: int):
        self._tok = tok
        self._vocab_size = vocab_size
        self._compiler = None
        self._cache: dict[tuple, object] = {}

    def _ensure(self):
        if self._compiler is None:
            xgr = _load_xgrammar()
            tokenizer_info = xgr.TokenizerInfo.from_huggingface(
                self._tok, vocab_size=self._vocab_size
            )
            self._compiler = xgr.GrammarCompiler(tokenizer_info)
        return self._compiler

    def compile(self, spec: str):
        return self._ensure().compile_grammar(spec)

    def schema_grammar(self, db_id: str, tables=None):
        """Скомпилированная грамматика базы (или её подмножества таблиц).

        tables=None - все таблицы базы (как schema_grammar в exp2/exp9);
        tables=[...] - только указанные таблицы, колонки все (как
        grammar_for в exp6, "oracle").
        """
        _, all_columns = db_schema_names(db_id)
        if tables is None:
            tables, _ = db_schema_names(db_id)
        key = (db_id, tuple(sorted(tables)) if tables is not None else None)
        if key not in self._cache:
            self._cache[key] = self.compile(build_schema_grammar(tables, all_columns))
        return self._cache[key]

    def generic(self):
        if "generic" not in self._cache:
            self._cache["generic"] = self.compile(build_generic_grammar())
        return self._cache["generic"]


def make_grammar_processor(compiled):
    """LogitsProcessor грамматики для model.generate (xgr.contrib.hf)."""
    xgr = _load_xgrammar()
    return xgr.contrib.hf.LogitsProcessor(compiled)


# --------------------------------------------------------------------------- #
# Статическая валидация (без xgrammar): ключевые правила EBNF
# --------------------------------------------------------------------------- #
_STRING_RE = re.compile(r"'(?:[^']|'')*'")
_QUOTED_RE = re.compile(r"`(?:[^`]|``)*`")


def _strip_strings(sql: str) -> str:
    """Убирает строковые литералы '...' и `...` (чтобы ';' и скобки в них не
    влияли на проверку структуры)."""
    return _QUOTED_RE.sub("", _STRING_RE.sub("", sql))


def _strip_aliases(sql: str) -> str:
    """Убирает 'AS alias' и 'JOIN t x ON' (алиас без AS) для извлечения
    имён таблиц. Работает грубо, по шаблону - для валидации достаточно."""
    sql = re.sub(r"\s+AS\s+[A-Za-z_][A-Za-z0-9_]*", " ", sql, flags=re.IGNORECASE)
    sql = re.sub(
        r"((?:FROM|JOIN)\s+[\w`\"]+)\s+[A-Za-z_][A-Za-z0-9_]*\s+ON\b",
        r"\1 ON", sql, flags=re.IGNORECASE,
    )
    return sql


def _table_tokens(sql: str):
    """Имена таблиц после FROM/JOIN (без алиасов), как видит их статическая
    проверка. Полный парсинг здесь не нужен: проверка - грубая, для тестов."""
    sql = _strip_strings(sql)
    sql = _strip_aliases(sql)
    toks = []
    for m in re.finditer(r"\b(?:FROM|JOIN)\s+([A-Za-z0-9_\"]+)", sql, re.IGNORECASE):
        toks.append(m.group(1).strip('"`').lower())
    return toks


def static_validate(sql: str, tables=None, columns=None) -> tuple[bool, str]:
    """Статическая проверка ключевых правил EBNF-грамматики без xgrammar.

    Проверяются только грубые, надёжно определимые правила:
      * запрос начинается с SELECT;
      * есть FROM (в EBNF select требует " FROM " table-expr);
      * скобки сбалансированы (term/cast/IN требуют парных скобок);
      * строковые литералы закрыты (в EBNF string ::= "'" [^']* "'");
      * JOIN только с ON (в EBNF joins требует " ON " cond);
      * если передан whitelist tables - имена таблиц после FROM/JOIN должны
        в нём быть (schema-table ::= ...).

    Это НЕ полный разбор грамматики (не проверяются выражения, порядок
    GROUP BY/ORDER BY и т.п.) - для полной проверки нужен xgrammar или
    sqlglot. Возвращает (ok, reason).
    """
    if not sql or not str(sql).strip():
        return False, "пустой SQL"
    text = str(sql).strip().rstrip(";").strip()
    if not re.match(r"^\s*SELECT\b", text, re.IGNORECASE):
        return False, "запрос начинается не с SELECT"
    if not re.match(r"^\s*SELECT\s+(?!FROM\b)", text, re.IGNORECASE):
        return False, "нет select-list между SELECT и FROM"
    if not re.search(r"\bFROM\s+", text, re.IGNORECASE):
        return False, "нет FROM"

    # баланс скобок (вне строковых литералов)
    body = _strip_strings(text)
    depth = 0
    for ch in body:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                return False, "несбалансированные скобки"
    if depth != 0:
        return False, "несбалансированные скобки"

    # незакрытые строковые литералы (после удаления закрытых пар)
    no_str = _strip_strings(text)
    if "'" in no_str:
        return False, "незакрытый строковый литерал"

    # JOIN без ON
    if re.search(r"\bJOIN\b", text, re.IGNORECASE):
        if not re.search(r"\bON\b", text, re.IGNORECASE):
            return False, "JOIN без ON"

    if tables is not None:
        allowed = {str(t).strip("`\"'").lower() for t in tables}
        for t in _table_tokens(text):
            if t not in allowed:
                return False, f"таблица '{t}' не в схеме"
    return True, ""


def validate_ebnf(spec: str = None) -> tuple[bool, str]:
    """Самопроверка EBNF-спеки: есть корневое правило, и все ссылки на
    правила (идентификаторы в правых частях) определены.

    Строковые литералы "..." и классы символов [...] вырезаются, остальные
    идентификаторы должны быть именами правил. По умолчанию проверяется
    полная спека (TEMPLATE + определения schema-table/schema-column, как в
    build_generic_grammar) - в голом TEMPLATE эти два правила подставляются
    отдельно и ожидаемо отсутствуют. Используется в тестах, чтобы поймать
    случайно сломанную грамматику.
    """
    rules = ebnf_rules(build_generic_grammar() if spec is None else spec)
    if not rules:
        return False, "правила не найдены"
    if "root" not in rules or "select" not in rules:
        return False, "нет правил root/select"
    for name, body in rules.items():
        cleaned = re.sub(r'"[^"]*"', " ", body)
        cleaned = re.sub(r"\[[^\]]*\]", " ", cleaned)
        refs = re.findall(r"\b[a-z][a-z0-9_-]*\b", cleaned)
        missing = [r for r in refs if r not in rules]
        if missing:
            return False, f"правило '{name}' ссылается на неопределённые: {sorted(missing)}"
    return True, ""
