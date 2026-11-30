"""
Exp 9 (refactored): Qwen2.5-Coder-7B-Instruct, руки A / L / C / LC
(грамматика) из exp9.py.

Структурный рефакторинг исторического exp9.py. Математика, промпты и
протокол не менялись, чтобы цифры воспроизводились 1:1 (Таблица 3 сводки:
C = 30.7% (valid 53.3%), LC = 27.3% (valid 47.3%) - грамматика на 7B
точность не поднимает, а с bias конфликтует; 100% валидности и -39...-40%
латентности - это замеры ноутбука sql_grammar.ipynb на 1.5B, здесь их
можно повторить флагом --timing).

Что изменено относительно оригинала:
  * хелперы - из common.py (данные, промпт exp9-формата, статистика);
  * EBNF-грамматика - из sql_grammar.py (извлечена из ноутбуков), xgrammar
    подключается лениво: руки A/L работают без него, C/LC поднимают
    честную ошибку с подсказкой;
  * пути задаются через --bird-dir / BIRD_DIR и --hf-home / HF_HOME;
  * чекпоинт bias сохраняется всегда (--bias-file), в режиме eval -
    обязательная загрузка с понятной ошибкой;
  * опциональная рука --oracle: грамматика только с gold-таблицами
    (исторический exp6 на 1.5B) - её per_ex скармливается
    exp5_6_analysis_refactored.py --exp 6;
  * --timing замеряет латентность генерации по рукам (как ноутбук).

Что сохранено без изменений (важно для сравнимости):
  * протокол оценки - СТАРЫЙ (exec_match/executable из exp9): gold
    исполняется заново для каждой руки с таймаутом 5 с (в нём есть
    cold-cache артефакт EVAL_BUG; исправленные A/L - см. exp12_refactored);
  * обучение на post-norm (output_hidden_states=True -> hidden_states[-1])
    при инференс-хуке на pre-norm (layers[-1]) - историческое поведение;
  * порядок процессоров в LC: сначала грамматика, потом bias (как exp9);
  * сплиты: train inter[:400], eval inter[500:650] (150 примеров);
  * формула bias_t = scale * tanh(h_t @ W_down) @ W_up, rank 64,
    Adam lr=1e-3 wd=1e-2, 3 эпохи, seed 0;
  * ключи выходного JSON - как в exp9 (n / per_ex / mcnemar / summary /
    model), плюс config и SQL в per_ex.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from common import (
    ContextProcessor,
    attach_tap,
    build_data,
    build_exp9_prompt,
    configure_bird,
    detach_tap,
    exec_match,
    executable,
    forward_loss_hs,
    generate,
    mcnemar_normal_p,
    open_db,
    setup_console_encoding,
)

MODEL_DEFAULT = "Qwen/Qwen2.5-Coder-7B-Instruct"


def parse_args():
    ap = argparse.ArgumentParser(
        description="exp9 refactored: Qwen2.5-Coder-7B-Instruct, руки A/L/C/LC "
                    "(bias + schema-restricted грамматика), старый протокол exp9."
    )
    ap.add_argument("--mode", choices=["train", "eval", "train_eval"], default="train_eval")
    ap.add_argument("--model", default=MODEL_DEFAULT)

    ap.add_argument("--bird-dir", default="",
                    help="папка с dev_20240627/ (можно задать BIRD_DIR)")
    ap.add_argument("--hf-home", default="",
                    help="кэш моделей HF (можно задать HF_HOME)")
    ap.add_argument("--offline", action="store_true")

    ap.add_argument("--bias-file", default=str(Path.cwd() / "qwen9_bias.pt"),
                    help="чекпоинт bias: сохраняется при train*, загружается при eval")
    ap.add_argument("--out", default="",
                    help="путь к JSON результата (по умолчанию ./exp9_grammar_refactored.json)")

    ap.add_argument("--train-start", type=int, default=0)
    ap.add_argument("--n-train", type=int, default=400)
    ap.add_argument("--eval-start", type=int, default=500)
    ap.add_argument("--n-eval", type=int, default=150)

    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-new", type=int, default=256)

    ap.add_argument("--oracle", action="store_true",
                    help="добавить руку O: грамматика только с gold-таблицами "
                         "(данные для exp6-анализа; нужен sqlglot)")
    ap.add_argument("--timing", action="store_true",
                    help="замерять латентность генерации по рукам (как ноутбук)")
    ap.add_argument("--limit", type=int, default=0, help="обрезать eval (быстрый smoke)")
    return ap.parse_args()


def _setup_env(args) -> None:
    if args.hf_home:
        os.environ["HF_HOME"] = args.hf_home
    os.environ["HF_HUB_OFFLINE"] = "1" if args.offline else "0"
    os.environ["TRANSFORMERS_OFFLINE"] = "1" if args.offline else "0"
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def _mcnemar(records, x="A", y="L"):
    """McNemar с поправкой на непрерывность (как в exp9)."""
    b = c = 0
    for p in records:
        if p[x] == 0 and p[y] == 1:
            b += 1
        elif p[x] == 1 and p[y] == 0:
            c += 1
    return {"b": b, "c": c, "p": mcnemar_normal_p(b, c)}


def _gold_tables(gold_sql):
    """Таблицы gold SQL через sqlglot (как exp6.py, для руки --oracle)."""
    import sqlglot
    from sqlglot import exp as sqlglot_exp

    tree = sqlglot.parse_one(gold_sql, read="sqlite")
    return list(dict.fromkeys(t.name for t in tree.find_all(sqlglot_exp.Table)))


def _timed_generate(tok, model, args, prompt, proc, timing):
    """generate + замер времени (если timing)."""
    if timing:
        t0 = time.perf_counter()
        sql = generate(tok, model, args, prompt, proc)
        return sql, time.perf_counter() - t0
    return generate(tok, model, args, prompt, proc), None


def main():
    setup_console_encoding()
    args = parse_args()
    _setup_env(args)

    bird_base = args.bird_dir or os.environ.get("BIRD_DIR", "")
    if not bird_base:
        raise SystemExit(
            "не задан путь к BIRD: укажите --bird-dir PATH или переменную "
            "окружения BIRD_DIR (папка, содержащая dev_20240627/)"
        )
    configure_bird(bird_base)

    data_args = argparse.Namespace(
        train_start=args.train_start, n_train=args.n_train,
        eval_start=args.eval_start, n_eval=args.n_eval,
        eval_ranges="", difficulty="", limit=args.limit, qids="",
        no_evidence_only=False, stratified=False, holdout_dbs="", strip_evidence=False,
    )
    train, evalset = build_data(data_args, build_exp9_prompt)
    print(f"train={len(train)} eval={len(evalset)}", flush=True)

    out_path = Path(args.out) if args.out else Path.cwd() / "exp9_grammar_refactored.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bias_path = Path(args.bias_file)
    bias_path.parent.mkdir(parents=True, exist_ok=True)

    print("loading", args.model, flush=True)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    cfg = AutoConfig.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    D = cfg.hidden_size
    V = cfg.vocab_size
    print(f"model loaded D={D} V={V}", flush=True)

    # Инференс-хук на pre-norm (layers[-1]) - как в exp9; обучение идёт на
    # post-norm (forward_loss_hs), историческое рассогласование сохранено.
    tap, handles = attach_tap(model)

    W_down = W_up = None

    # ------------------------------ обучение ------------------------------ #
    if args.mode in ("train", "train_eval"):
        torch.manual_seed(args.seed)
        random.seed(args.seed)
        W_down = nn.Parameter(torch.randn(D, args.rank, device=model.device) * 0.01)
        W_up = nn.Parameter(torch.zeros(args.rank, V, device=model.device))
        opt = torch.optim.Adam([W_down, W_up], lr=args.lr, weight_decay=args.weight_decay)
        for epoch in range(args.epochs):
            tot = 0.0
            n = 0
            for ex in train:
                r = forward_loss_hs(tok, model, ex["_prompt"], ex["SQL"])
                if r is None:
                    continue
                Hp, base_p, gids = r
                logits = base_p + torch.tanh(Hp @ W_down.float()) @ W_up.float()
                loss = F.cross_entropy(logits, gids)
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += float(loss.item())
                n += 1
            print(f"epoch {epoch + 1}: loss={tot / max(1, n):.4f}", flush=True)
        torch.save(
            {
                "W_down": W_down.detach().cpu(),
                "W_up": W_up.detach().cpu(),
                "model": args.model,
                "rank": args.rank,
                "seed": args.seed,
                "config": vars(args),
            },
            bias_path,
        )
        print("bias saved to", bias_path, flush=True)

    if args.mode == "train":
        detach_tap(handles)
        return

    if not bias_path.exists():
        raise SystemExit(
            f"нет чекпоинта {bias_path}: запустите --mode train_eval (или train) "
            "либо укажите существующий --bias-file"
        )
    st = torch.load(bias_path, map_location=model.device, weights_only=False)
    W_down = st["W_down"].to(model.device)
    W_up = st["W_up"].to(model.device)
    print("bias loaded from", bias_path, flush=True)

    # Грамматика - лениво: руки C/LC требуют xgrammar, руки A/L - нет.
    from sql_grammar import GrammarCompiler, make_grammar_processor

    compiler = GrammarCompiler(tok, V)

    per_ex = []
    for i, ex in enumerate(evalset, 1):
        conn = open_db(ex["db_id"])
        qid = ex.get("question_id", i)

        sql_a, dt = _timed_generate(tok, model, args, ex["_prompt"], None, args.timing)
        sql_l, dt_l = _timed_generate(
            tok, model, args, ex["_prompt"], ContextProcessor(W_down, W_up, 1.0, "last", tap),
            args.timing)
        cg = compiler.schema_grammar(ex["db_id"])
        gram_lp = make_grammar_processor(cg)
        sql_c, dt_c = _timed_generate(tok, model, args, ex["_prompt"], gram_lp, args.timing)
        sql_lc, dt_lc = _timed_generate(
            tok, model, args, ex["_prompt"], [gram_lp, ContextProcessor(W_down, W_up, 1.0, "last", tap)],
            args.timing)

        rec = {
            "qid": qid, "db": ex["db_id"], "difficulty": ex.get("difficulty", "?"),
            "A": int(exec_match(conn, sql_a, ex["SQL"])),
            "A_val": int(executable(conn, sql_a)),
            "L": int(exec_match(conn, sql_l, ex["SQL"])),
            "L_val": int(executable(conn, sql_l)),
            "C": int(exec_match(conn, sql_c, ex["SQL"])),
            "C_val": int(executable(conn, sql_c)),
            "LC": int(exec_match(conn, sql_lc, ex["SQL"])),
            "LC_val": int(executable(conn, sql_lc)),
            "sql_a": sql_a, "sql_l": sql_l, "sql_c": sql_c, "sql_lc": sql_lc,
        }
        if args.timing:
            rec["sec"] = {"A": dt, "L": dt_l, "C": dt_c, "LC": dt_lc}

        if args.oracle:
            og = compiler.schema_grammar(ex["db_id"], _gold_tables(ex["SQL"]))
            sql_o, dt_o = _timed_generate(
                tok, model, args, ex["_prompt"], make_grammar_processor(og), args.timing)
            rec["C_full"] = {"ex": rec["C"], "val": rec["C_val"], "sql": sql_c}
            rec["C_oracle"] = {
                "ex": int(exec_match(conn, sql_o, ex["SQL"])),
                "val": int(executable(conn, sql_o)), "sql": sql_o,
            }
            if args.timing:
                rec["sec"]["O"] = dt_o

        conn.close()
        per_ex.append(rec)
        if i % 20 == 0:
            print(f"eval [{i}/{len(evalset)}]", flush=True)

    n = len(evalset)

    def pct(key):
        return sum(p[key] for p in per_ex) / n * 100

    m_la = _mcnemar(per_ex, "A", "L")
    m_lca = _mcnemar(per_ex, "A", "LC")
    m_lcl = _mcnemar(per_ex, "L", "LC")

    print("\n" + "=" * 64, flush=True)
    print(f"EX (n={n}, 7B):", flush=True)
    for arm, label in [("A", "baseline"), ("L", "learned bias"),
                       ("C", "grammar"), ("LC", "bias + grammar")]:
        print(f"  {arm:3s} {label:16s} {pct(arm):5.1f}%   (valid {pct(arm + '_val'):5.1f}%)",
              flush=True)
    if args.timing:
        for arm in ("A", "L", "C", "LC"):
            secs = [p["sec"][arm] for p in per_ex if p["sec"].get(arm) is not None]
            if secs:
                print(f"  {arm:3s} avg={sum(secs) / len(secs):5.2f}s", flush=True)
    print("-" * 64, flush=True)
    print(f"McNemar  A  vs L : b={m_la['b']} c={m_la['c']} p={m_la['p']:.5f}", flush=True)
    print(f"McNemar  A  vs LC: b={m_lca['b']} c={m_lca['c']} p={m_lca['p']:.5f}", flush=True)
    print(f"McNemar  L  vs LC: b={m_lcl['b']} c={m_lcl['c']} p={m_lcl['p']:.5f}", flush=True)
    print("=" * 64, flush=True)

    out = {
        "n": n,
        "per_ex": per_ex,
        "mcnemar": {"A_L": m_la, "A_LC": m_lca, "L_LC": m_lcl},
        "summary": {k: pct(k) for k in ["A", "L", "C", "LC", "A_val", "L_val", "C_val", "LC_val"]},
        "model": args.model,
        "config": vars(args),
    }
    json.dump(out, open(out_path, "w", encoding="utf-8"), indent=2)
    print("saved", out_path, flush=True)
    detach_tap(handles)


if __name__ == "__main__":
    main()
