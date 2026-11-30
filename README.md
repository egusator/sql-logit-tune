# sql-logit-tune - обучаемый LogitsProcessor для text-to-SQL

Итоговый код НИР: обучаемая контекстно-зависимая поправка логитов
(bias-only, rank 64, ~10 млн параметров) поверх замороженной LLM для
задачи NL-to-SQL (бенчмарк BIRD). Главный результат: Qwen2.5-Coder-7B
+8,7...+9,3 pp execution accuracy, значимо (McNemar p=0,020-0,035).

Репозиторий вынесен из курсового проекта
`D:\univer\bird-plan-aware-sql-generator\` как **новый слой кода поверх
исторического** `coursework_package\02_code\experiments\exp12_qwen.py`.
Оригинальные файлы (`exp1.py ... exp12_qwen.py`, `src/*`) **не изменялись** -
на них получены опубликованные цифры. Здесь тот же эксперимент, но без
копипасты хелперов, без глобального состояния и без захардкоженных
Linux-путей.

## Файлы

| Файл | Что это |
|---|---|
| `common.py` | Единый модуль хелперов (данные BIRD, исполнение SQL, промпты, статистика, модель, общий цикл оценки `run_evaluation`). Reference-версии взяты из exp11/exp12 |
| `exp12_refactored.py` | Переписанный `exp12_qwen.py` (Qwen2.5-Coder-7B, A vs L) - импортирует `common.py` |
| `exp10_xiyan_refactored.py` | Перенос exp10+exp11 на XiYanSQL-QwenCoder-7B-2504 (Таблица 2 сводки: fixed_150, primary 836, seeds, cross-DB, контроль, scale sweep, no-evidence) |
| `exp1_4_qwen15_refactored.py` | Перенос exp1-exp4 на Qwen2.5-Coder-1.5B-Instruct (Таблица 3: seeds/scale/global-bias, A/G/L/LG+грамматика, 1000 train, уверенность) |
| `exp9_grammar_refactored.py` | Перенос exp9: Qwen2.5-Coder-7B, руки A/L/C/LC (грамматика), --oracle и --timing |
| `sql_grammar.py` | EBNF-грамматика из ноутбуков (sql_grammar.ipynb) + ленивый xgrammar-враппер + статическая валидация без xgrammar |
| `exp5_6_analysis_refactored.py` | Offline-постобработка сохранённых JSON без GPU: exp5 (классификация ошибок через sqlglot), exp6 (потолок oracle-таблиц) |
| `tests.py` | Мини-тесты чистых хелперов и сквозного пайплайна (промпт -> sqlite -> EX); работают **без torch/GPU** |
| `tests_extra.py` | Тесты новых модулей (грамматика, exp5/exp6-анализ, argparse через заглушки); тоже **без torch/GPU** |
| `smoke_import.py` | Проверка импорта `exp12_refactored.py` и его argparse через заглушки torch/transformers - тоже без GPU |
| `README.md` | Этот файл |

## Что изменено и почему

### 1. Дублирование хелперов -> `common.py` (проблема: 12 копий)

`open_db / run_sql / result_key / exec-метрики / extract_sql / build_prompt /
interleave / статистика` были скопированы в каждый exp1-exp12. Теперь они живут
в одном месте, в исправленных reference-версиях:

- **протокол оценки** - из exp11 (фикс EVAL_BUG): `gold_key` исполняет gold один
  раз с таймаутом и одной ретраей; `eval_sql` ретраит предсказания; порядок рук
  рандомизируется;
- **статистика** - из exp11: точный двусторонний McNemar + нормальная аппроксимация
  + парный bootstrap 95% CI (10 000 ресемплов, seed 0);
- **промпты** - оба варианта: `build_exp9_prompt` (формат exp9/exp12:
  Database / Schema / Column descriptions / External knowledge / Question / SQL:)
  и `build_prompt_mschema` (M-Schema из exp11);
- **загрузка BIRD** - `configure_bird()` проверяет наличие `dev.json`,
  `dev_tables.json`, `dev_databases/` и файла `.sqlite` для **каждой** базы,
  упомянутой в dev.json; `load_bird_examples()` проверяет поля
  `question_id/db_id/SQL`. Ошибки - с указанием, чего именно не хватает.

Дополнительно: `schema_text` и `column_descriptions` кэшируются по `db_id`
(в exp12 схема перечитывалась из sqlite_master для каждого примера; содержимое
статично, так что кэш меняет только скорость, не результат).

### 2. Глобальный `_captured` -> объект `HiddenTap` (проблема: хрупкое глобальное состояние)

В оригинале forward-хук писал скрытое состояние в **глобальный словарь**, а
`ContextProcessor` читал из него. Любой «лишний» forward между шагами генерации
молча перезаписал бы кэш.

Заменено на явный объект: `attach_tap(model)` создаёт `HiddenTap` и вешает хуки,
которые пишут в него; `ContextProcessor` и `forward_loss` получают **ссылку** на
этот объект. Модульного состояния больше нет, а `tap.get()` поднимает понятную
ошибку, если хук не сработал.

Почему остались хуки, а не `output_hidden_states`:
- `LogitsProcessor` вызывается **внутри** `model.generate()` на каждом шаге
  декодирования, и ему нужно скрытое состояние именно текущего шага;
- `output_hidden_states=True` отдаёт скрытые состояния **после** генерации,
  целиком (все шаги x все слои) - это не то и заметно дороже по памяти;
- свой цикл декодирования вместо `model.generate()` даёт риск тонких расхождений
  с HF-реализацией (кэш, attention) и, как следствие, с опубликованными цифрами.

Поэтому хук остался, но состояние теперь принадлежит прогону, а не модулю.
**Тензоры и точки съёма (`layers[-1]` и `model.norm`) не изменились** - вычисления
бит-в-бит те же.

### 3. `extract_sql` с учётом строковых литералов (проблема: режет по первому `;`/`SELECT`)

Новый парсер идёт по символам и отслеживает литералы `'...'` и `"..."` (с
SQLite-экранированием `''`) и комментарии `--` / `/* */`:

- `SELECT ... WHERE note = 'a;b'` больше не обрезается посередине;
- преамбула «...надо SELECT...» перед запросом не сдвигает начало: первый SELECT
  ищется с предпочтением начала строки (запрос обычно начинается с новой
  строки), а если такого нет - берётся первый SELECT в тексте, как раньше
  (например, вывод вида `Ответ: SELECT * FROM t;` работает по-прежнему);
- поведение в обычных случаях идентично старому: текст от найденного SELECT
  до первого `;` включительно (или до конца, если `;` нет), markdown-обёртки
  ``` убираются, как раньше. На типовых выходах модели эквивалентность
  проверяется тестом `test_extract_sql_equivalence` в tests.py.

### 4. Пути -> конфиг (проблема: захардкожены под Linux-ВМ)

- `--bird-dir PATH` или переменная окружения `BIRD_DIR` - папка с `dev_20240627/`;
- `--hf-home PATH` или `HF_HOME` - кэш моделей HuggingFace;
- `--offline` - `HF_HUB_OFFLINE/TRANSFORMERS_OFFLINE=1` (по умолчанию `0`, как в exp12);
- `--model` - имя модели (дефолт `Qwen/Qwen2.5-Coder-7B-Instruct`).

Работает одинаково на Windows (cmd/PowerShell) и Linux. Никаких
`sys.path.insert("/mnt/vdb1/...")` и импорта exp11 из ВМ больше нет.

### 5. Чекпоинты (проблема: exp8/exp9 их не сохраняли)

- bias сохраняется **всегда** после обучения: `--bias-file`, дефолт
  `./qwen_bias.pt` (текущая папка);
- в режиме `eval` отсутствие чекпоинта - понятная ошибка с подсказкой;
- в чекпоинте - те же ключи, что в exp12 (`W_down, W_up, model, train_hook,
  rank, seed, config`).

### Что сохранено без изменений (важно для сравнимости)

- формула `bias_t = scale * tanh(h_t @ W_down) @ W_up`, rank 64, инициализация
  `randn*0.01` / `zeros`, Adam lr=1e-3 wd=1e-2, 3 эпохи, seed 0, teacher forcing,
  базовая модель заморожена;
- промпт формата exp9;
- сплиты по умолчанию: train `inter[:400]`, eval `inter[500:650]` (старый eval 150);
- протокол оценки: gold один раз (30 с, ретрая), генерация всех рук до исполнения,
  рандомизация порядка `random.Random(seed*100000+qid)`, retry предсказаний (15 с);
- greedy по умолчанию; при `--sampled` seed одинаков для A и всех L;
- **ключи выходного JSON - те же, что в exp12**: `config, n_eval, n_gold_ok,
  n_gold_failed, variants, summary, difficulty, db, per_ex` (в `per_ex`:
  `qid, db, difficulty, A, A_val, sql_a, gold, gold_ok, eval_order, L{variant:
  {ex, val, sql}}`).

## Остальные эксперименты (перенесены из курсового проекта)

Все скрипты ниже - структурные рефакторинги исторических exp*.py из
`D:\univer\bird-plan-aware-sql-generator\coursework_package\02_code\experiments\`.
Математика, промпты и протоколы сохранены (где протокол был «старый» - он
оставлен старым намеренно, см. докстринги скриптов), чтобы цифры совпадали
со сводкой результатов НИР.

### exp10_xiyan_refactored.py - XiYanSQL-QwenCoder-7B-2504 (Таблица 2 сводки)

Промпт - официальный XiYan `NL2SQLITE_TEMPLATE_EN` + M-Schema
(`common.build_prompt_mschema`), протокол оценки - исправленный exp11,
JSON-ключи - те же, что у exp11 (`config/n_eval/n_gold_ok/n_gold_failed/
variants/summary/difficulty/db/per_ex`).

```powershell
# обучение bias + оценка фиксированных 150 (интерлинг inter[500:650])
python exp10_xiyan_refactored.py --mode train_eval

# primary 836: чистые примеры, не входившие в train и старый eval
python exp10_xiyan_refactored.py --mode eval --bias-file xiyan_bias.pt `
    --eval-ranges 400:500,650:1386

# cross-DB holdout (financial, formula_1, thrombosis_prediction)
python exp10_xiyan_refactored.py --mode train_eval --cross-db

# контроль: bias обучается на перемешанных SQL
python exp10_xiyan_refactored.py --mode train_eval --shuffle-sql `
    --eval-ranges 400:500,650:850

# абляция evidence: eval на примерах без evidence
python exp10_xiyan_refactored.py --mode eval --bias-file xiyan_bias.pt --no-evidence

# три seed'а обучения (aligned last_layer, как в оригинальных seed-прогонах)
python exp10_xiyan_refactored.py --mode train_eval --seeds 0,1,2 `
    --hooks last_layer --train-hook last_layer

# scale sweep
python exp10_xiyan_refactored.py --mode eval --bias-file xiyan_bias.pt `
    --hooks last_layer --scales 0.5,0.75,1.0,1.25,1.5,2.0
```

Главные флаги: `--model` (дефолт `XGenerationLab/XiYanSQL-QwenCoder-7B-2504`),
`--eval-ranges`, `--cross-db` / `--holdout-dbs`, `--no-evidence`,
`--shuffle-sql`, `--seeds`, `--hooks` / `--scales` / `--train-hook`,
`--bias-file`, `--resume`, `--limit`, `--save-every`, `--prompts-only`.

### exp1_4_qwen15_refactored.py - Qwen2.5-Coder-1.5B-Instruct (Таблица 3 сводки)

Флаг `--exp 1|2|3|4` выбирает эксперимент; сплиты и руки - как в оригиналах
(exp1: 500/50, 3 seed, A/G/L0.5/L1.0/L2.0; exp2: 500/150, A/G/L/LG;
exp3: 1000/200, A vs L + сложность; exp4: 500/200, A vs L + уверенность).

```powershell
python exp1_4_qwen15_refactored.py --exp 1          # 3 seed, масштабы, глобальный bias
python exp1_4_qwen15_refactored.py --exp 2          # A/G/L/LG (LG требует xgrammar)
python exp1_4_qwen15_refactored.py --exp 3          # 1000 train, A vs L
python exp1_4_qwen15_refactored.py --exp 4          # 500 train + уверенность
```

Протокол оценки - старый (`exec_match`, gold переисполняется на каждую руку,
таймаут 5 с): так получены опубликованные цифры, поэтому он сохранён.
Обучение - на post-norm при инференс-хуке на pre-norm (историческое
рассогласование). Грамматика в exp2 - лениво через `sql_grammar.py`: руки
A/G/L работают без xgrammar, LG поднимает понятную ошибку с подсказкой
(либо `--skip-grammar` пропускает LG).

### exp9_grammar_refactored.py - Qwen2.5-Coder-7B, A/L/C/LC (грамматика)

Руки: A (baseline), L (bias), C (schema-restricted грамматика),
LC (грамматика + bias, порядок процессоров - как в exp9). Протокол и
сплиты - exp9 (train `inter[:400]`, eval `inter[500:650]`, старый
`exec_match`/`executable`).

```powershell
python exp9_grammar_refactored.py --mode train_eval        # A/L/C/LC
python exp9_grammar_refactored.py --mode train_eval --timing   # + латентность по рукам
python exp9_grammar_refactored.py --mode train_eval --oracle   # + рука O (gold-таблицы, для exp6)
```

`--timing` повторяет замер латентности из ноутбука sql_grammar.ipynb
(там на 1.5B было -39...-40% у руки C; на 7B замеряется здесь).
`--oracle` добавляет в per_ex руки `C_full`/`C_oracle` - вход для
`exp5_6_analysis_refactored.py --exp 6`.

### exp5_6_analysis_refactored.py - постобработка без GPU

```powershell
# exp5: классификация ошибок руки A в сохранённом JSON (нужен sqlglot)
python exp5_6_analysis_refactored.py --exp 5 --in exp12_refactored_eval_norm.json --arm A

# exp6: потолок oracle-таблиц по per_ex с руками full/oracle
python exp5_6_analysis_refactored.py --exp 6 --in exp9_grammar_refactored.json
```

exp5 работает на любом JSON с `per_ex` формата exp11/exp12/exp10-xiyan
(нужны `sql_a`/`gold`; рука - `--arm A|L|L:<variant>|C|LC`). exp6 требует
per_ex с руками full/oracle - его даёт `exp9_grammar_refactored.py --oracle`.

### sql_grammar.py - EBNF и xgrammar без жёсткой зависимости

EBNF извлечена из ноутбука sql_grammar.ipynb (та же, что в exp2/exp6/exp9).
`GrammarCompiler` компилирует грамматики лениво (xgrammar нужен только для
компиляции, модуль импортируется и без него), `static_validate()` проверяет
ключевые правила (SELECT/FROM/JOIN-ON/баланс скобок и кавычек/whitelist
таблиц) вообще без xgrammar - на этом построены тесты.

## Как запустить

Требования: `torch>=2.3`, `transformers>=4.44`, `accelerate>=0.30`; GPU ≥ 24 ГБ
VRAM для 7B в bf16 (1.5B - в fp16 и на меньших GPU); для грамматики -
`xgrammar` (exp2 LG, exp9 C/LC); для exp5/exp6-анализа - `sqlglot`. Данные
BIRD dev (скачать можно скриптом из курсового проекта:
`D:\univer\bird-plan-aware-sql-generator\coursework_package\02_code\src\download_data.py`).

### Windows (PowerShell)

```powershell
$env:BIRD_DIR = "D:\data\bird"
$env:HF_HOME  = "D:\hf"
cd D:\univer\sql-logit-tune
python exp12_refactored.py --mode train_eval
```

### Linux

```bash
export BIRD_DIR=/mnt/vdb1/home/egusator/bird
export HF_HOME=/mnt/vdb1/home/egusator/hf
python exp12_refactored.py --mode train_eval
```

### Только оценка (с готовым чекпоинтом)

```bash
python exp12_refactored.py --mode eval --bias-file ./qwen_bias.pt
```

Полезные флаги: `--eval-ranges 400:500,650:1386` (primary 836), `--hooks norm`,
`--scales 0.5,1.0,2.0`, `--difficulty challenging`, `--limit 10` (быстрый smoke),
`--resume` (продолжить из `.partial.json`), `--offline`.

## Как проверить эквивалентность с оригиналом

1. **Без GPU:** `python tests.py` - 43 теста, включая контрольные точки
   McNemar: `p_exact(23,10) = 0.0351` и `p_exact(23,9) = 0.0201` - это
   опубликованные p-значения exp12 (last_layer и norm). Их воспроизведение
   доказывает, что статистика не изменилась. `python tests_extra.py` -
   тесты грамматики (EBNF, статическая валидация), классификации exp5 на
   синтетических SQL, oracle exp6, argparse новых скриптов через заглушки.
   Плюс `python smoke_import.py` - импорт exp12_refactored и его
   argparse-дефолты.
2. **Синтаксис:** `python -m py_compile common.py sql_grammar.py exp12_refactored.py
   exp10_xiyan_refactored.py exp1_4_qwen15_refactored.py exp9_grammar_refactored.py
   exp5_6_analysis_refactored.py tests.py tests_extra.py smoke_import.py`.
3. **Детерминизм обучения:** потери эпох 1-3 должны совпасть с логами exp8/exp9
   (0.2272 / 0.2102 / 0.2091) - обучение детерминировано (seed 0, фиксированный
   порядок примеров). Это же - способ проверить перенос exp9_grammar_refactored.
4. **Сравнение SQL:** прогнать `--limit 20` и сверить `sql_a` с оригинальным
   прогоном (идеально - на той же машине/GPU; на другом железе bf16 может
   дать чуть иные логиты, это известная оговорка детерминизма, см. разбор кода,
   раздел 5.3).
5. **Структура JSON:** для exp10 - ключи `config/n_eval/.../per_ex` должны
   совпадать с `03_results/exp10-12/*.json`; для exp1-4/exp9 - ключи
   `seeds/summary/config`, `res/n/mcnemar/config` и т.д. с оригиналами.
6. **Числа Таблицы 2 (XiYan):** с одним и тем же обученным bias:
   fixed_150 A=58.0 L=60.0 (p=0.581); primary 836 A=54.7 L=54.7 (p=1.000);
   cross-DB A=47.8 L=45.8 (p=0.185); контроль A=55.7 L=55.0 (p=0.815);
   challenging 136 A=33.8 L=39.7 (p=0.039). Числа Таблицы 3 (1.5B): exp1
   A=8.0/L1.0=18.0, exp2 A=22.7 (всё незначимо), exp3 21.0->18.5 (p=0.52),
   exp4 19.5->20.0 (p=1.00); exp9: A=38.0 L=47.3 C=30.7 LC=27.3.

## Риски и что проверить перед боевым запуском

- **Что уже проверено запуском** (Windows, Python 3.12, без torch/GPU/BIRD):
  `py_compile` всех файлов, `tests.py` (43/43 PASS), `tests_extra.py`
  (все PASS), `smoke_import.py` (13/13 PASS), exp5-анализ на реальном
  `fixed_150.json` (A=58.0% совпало с опубликованным). **Не запускались**
  только части, которым нужны torch/transformers/GPU/xgrammar и данные
  BIRD: загрузка моделей, обучение bias, генерация, компиляция грамматик.
  Их первая проверка - smoke `--limit 2` на целевой машине.
- **Старые протоколы сохранены намеренно:** exp1-4 и exp9 воспроизводят
  опубликованные цифры, полученные старым `exec_match` (cold-cache
  артефакт EVAL_BUG). На исправленный протокол их НЕ переводили - это
  изменило бы цифры. Исправленные A/L для Qwen-7B - это exp12_refactored.
- **Чекпоинты оригиналов недоступны** (остались на ВМ): точное
  воспроизведение exp10-прогонов требует переобучить XiYan-bias, а потом
  гонять eval-режимы на нём. Обучение детерминировано (seed 0), так что
  сам bias воспроизводится, но bf16 на другом железе может дать чуть иные
  логиты (оговорка детерминизма).
- **Грамматика требует xgrammar** только в момент компиляции: руки A/L в
  exp9 и A/G/L в exp2 работают без него; при отсутствии пакета - понятная
  ошибка с подсказкой, а не падение на импорте.
- `extract_sql` стал умнее: если модель генерирует текст с незакрытой кавычкой
  до `;` или с преамбулой, результат может отличаться от старого (в старом он
  бы просто обрезался/сдвигался). Это осознанное улучшение; при сомнении
  сравнить десяток SQL со старым прогоном.
- Дефолт `HF_HUB_OFFLINE=0` (как в exp12): при отсутствии сети использовать
  `--offline` и локальный кэш моделей.
- Комментарии `--` в сгенерированном SQL теперь «проглатываются» до конца строки:
  если модель выдала `SELECT ... -- tail` без `;`, хвост-комментарий останется в
  SQL (как и в старой версии - там хвост оставался всегда). На исполнение это не
  влияет: SQLite принимает комментарии.

## Дальнейшие шаги (предложение)

- Коммитить по файлам/группам (порядок ниже в разделе «порядок заливки»);
  исторический код остаётся в `D:\univer\bird-plan-aware-sql-generator\` без git.
- CI-проверка статистики без GPU: `tests.py` + `tests_extra.py` + пересчёт
  McNemar/CI из сохранённых `per_ex` всех JSON `03_results/` (это уже делалось
  вручную при сверке разбора). exp5/exp6-анализ можно прогнать в CI прямо на
  сохранённых JSON курсового проекта.
- Прогнать exp5-классификацию на `fixed_150.json` и `primary_836_fixed.json`
  (руки A и L) - сравнение распределений ошибок XiYan до/после bias.
- Перевести цикл оценки exp12 на общий `common.run_evaluation` (он уже
  используется в exp10; exp12 оставлен как есть, чтобы не трогать проверенный
  файл).
