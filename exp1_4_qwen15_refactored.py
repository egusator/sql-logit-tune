"""
Exp 1-4 (refactored): Qwen2.5-Coder-1.5B-Instruct, малые эксперименты.

Структурный рефакторинг исторических exp1.py ... exp4.py. Математика,
промпты и протокол не менялись, чтобы цифры воспроизводились 1:1
(Таблица 3 сводки: на 1.5B эффекта нет, Delta от -2.5 до +2.6 pp):

  exp1 - 50 примеров (inter[500:550]), 3 seed, руки A / G (глобальный bias) /
         L с scale 0.5 / 1.0 / 2.0. Опубликовано: A 8.0, G 14.0,
         L 12.7 / 18.0 / 12.7 (mean+-std по seed).
  exp2 - 150 примеров (inter[500:650]), руки A / G / L / LG (L + грамматика).
         Опубликовано: A 22.7, G 25.3, L 25.3, LG 23.3, все p >= 0.42.
  exp3 - 1000 train / 200 eval (inter[1000:1200]), руки A vs L, разбивка по
         сложности. Опубликовано: 21.0 -> 18.5, p=0.52 (переобучение).
  exp4 - 500 train / 200 eval (inter[500:700]), руки A vs L + разбивка по
         уверенности базовой модели (терцили max-softmax-prob). Опубликовано:
         19.5 -> 20.0, p=1.00.

Что изменено относительно оригиналов:
  * хелперы - из common.py (данные, промпт exp9-формата, статистика);
  * пути задаются через --bird-dir / BIRD_DIR и --hf-home / HF_HOME;
  * чекпоинты bias (контекстный и глобальный) сохраняются всегда;
  * грамматика (руки LG в exp2) вынесена в sql_grammar.py, xgrammar
    подключается лениво: руки A/G/L работают без него, LG поднимает
    честную ошибку с подсказкой (или пропускается с --skip-grammar);
  * в JSON добавлен per_ex со сгенерированным SQL (в оригиналах exp1-exp3
    его не сохраняли) - пригодится exp5-анализу.

Что сохранено без изменений (важно для сравнимости):
  * протокол оценки - СТАРЫЙ (exec_match/executable из exp1-exp4): gold
    исполняется заново для каждой руки с таймаутом 5 с. В нём есть
    cold-cache артефакт (EVAL_BUG), исправленный в exp11/exp12; здесь он
    оставлен намеренно, т.к. опубликованные цифры получены им;
  * обучение на post-norm (output_hidden_states=True -> hidden_states[-1])
    при инференс-хуке на pre-norm (layers[-1]) - историческое
    рассогласование tap'ов (см. common.forward_loss_hs);
  * модель в fp16, без батчинга (по одному примеру на forward), greedy;
  * сплиты: exp1 500/50, exp2 500/150, exp3 1000/200, exp4 500/200;
  * формула bias_t = scale * tanh(h_t @ W_down) @ W_up, rank 64,
    Adam lr=1e-3 wd=1e-2, 3 эпохи, seed 0 (exp1 - seeds 0,1,2);
  * ключи выходного JSON - как в оригиналах (seeds/summary/config для exp1,
    res/n/mcnemar/config для exp2, res/n/by_difficulty/mcnemar_overall/config
    для exp3, res/n/mcnemar/bins/per_ex/config для exp4), плюс per_ex.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from common import (
    ContextProcessor,
    ConfidenceRecorder,
    GlobalProcessor,
    attach_tap,
    build_data,
    build_exp9_prompt,
    configure_bird,
    detach_tap,
    exec_match,
    forward_loss_hs,
    generate,
    mcnemar_normal_p,
    open_db,
    setup_console_encoding,
)

MODEL_DEFAULT = "Qwen/Qwen2.5-Coder-1.5B-Instruct"

# Сплиты исторических exp1-exp4: train = inter[:N_TRAIN],
# eval = inter[N_TRAIN : N_TRAIN + N_EVAL].
SPLITS = {
    "1": (500, 50),
    "2": (500, 150),
    "3": (1000, 200),
    "4": (500, 200),
}


def parse_args():
    ap = argparse.ArgumentParser(
        description="exp1-4 refactored: Qwen2.5-Coder-1.5B-Instruct, "
                    "малые эксперименты (старый протокол оценки)."
    )
    ap.add_argument("--exp", choices=["1", "2", "3", "4"], required=True,
                    help="номер эксперимента: 1=seeds/scale/global-bias, "
                         "2=A/G/L/LG+грамматика, 3=1000train, 4=уверенность")
    ap.add_argument("--model", default=MODEL_DEFAULT)

    ap.add_argument("--bird-dir", default="",
                    help="папка с dev_20240627/ (можно задать BIRD_DIR)")
    ap.add_argument("--hf-home", default="",
                    help="кэш моделей HF (можно задать HF_HOME)")
    ap.add_argument("--offline", action="store_true")

    ap.add_argument("--seed", type=int, default=0, help="seed (exp2-4; exp1 - см. --seeds)")
    ap.add_argument("--seeds", default="0,1,2", help="seed'ы exp1 через запятую")

    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--max-new", type=int, default=256)

    ap.add_argument("--bias-file", default="",
                    help="папка/префикс чекпоинтов (по умолчанию ./qwen15_bias_exp<N>.pt)")
    ap.add_argument("--out", default="",
                    help="путь к JSON результата (по умолчанию ./exp1_4_qwen15_exp<N>_results.json)")
    ap.add_argument("--skip-grammar", action="store_true",
                    help="exp2: пропустить руку LG (запуск без xgrammar); "
                         "результат тогда не воспроизводит опубликованный exp2")
    ap.add_argument("--limit", type=int, default=0, help="обрезать eval (быстрый smoke)")
    return ap.parse_args()


def _setup_env(args) -> None:
    if args.hf_home:
        os.environ["HF_HOME"] = args.hf_home
    os.environ["HF_HUB_OFFLINE"] = "1" if args.offline else "0"
    os.environ["TRANSFORMERS_OFFLINE"] = "1" if args.offline else "0"
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def _load_model(args):
    """Загрузка модели (fp16, как в exp1-exp4) и хуки на layers[-1]."""
    print("loading", args.model, flush=True)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    cfg = AutoConfig.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float16, device_map="auto", trust_remote_code=True
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    D = cfg.hidden_size
    V = cfg.vocab_size
    print(f"model loaded D={D} V={V}", flush=True)
    # Инференс-хук на pre-norm (layers[-1]) - как в оригиналах; обучение при
    # этом идёт на post-norm (forward_loss_hs), это историческое поведение.
    tap, handles = attach_tap(model)
    return tok, model, D, V, tap, handles


def _train_context(tok, model, args, train, D, V):
    """Обучение контекстного bias (W_down, W_up) - 3 эпохи, как в exp1-exp4."""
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
        print(f"  context epoch {epoch + 1}: loss={tot / max(1, n):.4f}", flush=True)
    return W_down, W_up


def _train_global(tok, model, args, train, V):
    """Обучение глобального bias (вектор на весь словарь, без контекста)."""
    bias = nn.Parameter(torch.zeros(V, device=model.device))
    opt = torch.optim.Adam([bias], lr=args.lr, weight_decay=args.weight_decay)
    for epoch in range(args.epochs):
        tot = 0.0
        n = 0
        for ex in train:
            r = forward_loss_hs(tok, model, ex["_prompt"], ex["SQL"])
            if r is None:
                continue
            _, base_p, gids = r
            logits = base_p + bias.float()
            loss = F.cross_entropy(logits, gids)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.item())
            n += 1
        print(f"  global  epoch {epoch + 1}: loss={tot / max(1, n):.4f}", flush=True)
    return bias


def _mcnemar(records, x="A", y="L"):
    """McNemar с поправкой на непрерывность (как в exp2-exp4/exp9)."""
    b = c = 0
    for p in records:
        if p[x] == 0 and p[y] == 1:
            b += 1
        elif p[x] == 1 and p[y] == 0:
            c += 1
    return {"b": b, "c": c, "p": mcnemar_normal_p(b, c)}


def _pct(items, key):
    return sum(p[key] for p in items) / len(items) * 100


# --------------------------------------------------------------------------- #
# exp1
# --------------------------------------------------------------------------- #
def run_exp1(args, tok, model, D, V, tap, train, evalset):
    """exp1: 3 seed, руки A / G / L(0.5,1.0,2.0), 50 примеров."""
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    scales = [0.5, 1.0, 2.0]
    all_results = {}
    for seed in seeds:
        torch.manual_seed(seed)
        random.seed(seed)
        print(f"\n=== SEED {seed} ===", flush=True)

        W_down, W_up = _train_context(tok, model, args, train, D, V)
        bias = _train_global(tok, model, args, train, V)

        res = Counter()
        per_ex = []
        for i, ex in enumerate(evalset, 1):
            conn = open_db(ex["db_id"])
            a = int(exec_match(conn, generate(tok, model, args, ex["_prompt"]), ex["SQL"]))
            g = int(exec_match(conn, generate(tok, model, args, ex["_prompt"],
                                              GlobalProcessor(bias, 1.0)), ex["SQL"]))
            l_scores = {}
            for sc in scales:
                l_scores[sc] = int(exec_match(
                    conn, generate(tok, model, args, ex["_prompt"],
                                   ContextProcessor(W_down, W_up, sc, "last", tap)),
                    ex["SQL"]))
            conn.close()
            res["A"] += a
            res["G"] += g
            for sc in scales:
                res[f"L{sc}"] += l_scores[sc]
            per_ex.append({
                "qid": ex.get("question_id", i), "db": ex["db_id"],
                "difficulty": ex.get("difficulty", "?"),
                "A": a, "G": g, "L": l_scores,
            })
            if i % 10 == 0:
                print(f"  eval [{i}/{len(evalset)}]", flush=True)

        n = len(evalset)
        seed_res = {
            "A": res["A"] / n, "G": res["G"] / n,
            "L0.5": res["L0.5"] / n, "L1.0": res["L1.0"] / n, "L2.0": res["L2.0"] / n,
            "counts": dict(res), "n": n, "per_ex": per_ex,
        }
        all_results[str(seed)] = seed_res
        _save_bias(args, seed, W_down, W_up, bias)
        print(
            f"  SEED {seed} EX: A={seed_res['A']:.3f} G={seed_res['G']:.3f} "
            f"L0.5={seed_res['L0.5']:.3f} L1.0={seed_res['L1.0']:.3f} "
            f"L2.0={seed_res['L2.0']:.3f}",
            flush=True,
        )

    keys = ["A", "G", "L0.5", "L1.0", "L2.0"]
    print("\n" + "=" * 70, flush=True)
    print("MEAN +- STD (over seeds):", flush=True)
    summary = {}
    for kk in keys:
        vals = [all_results[str(s)][kk] for s in seeds]
        m = statistics.mean(vals)
        sd = statistics.stdev(vals)
        summary[kk] = {"mean": m, "std": sd}
        print(f"  {kk:6s}  {m:.3f} +- {sd:.3f}", flush=True)
    print("=" * 70, flush=True)

    out = {
        "seeds": all_results,
        "summary": summary,
        "config": {
            "MODEL": args.model, "N_TRAIN": len(train), "N_EVAL": len(evalset),
            "R": args.rank, "SEEDS": seeds, "L_SCALES": scales,
        },
    }
    return out


# --------------------------------------------------------------------------- #
# exp2
# --------------------------------------------------------------------------- #
def _grammar_for(args, tok, model):
    """Ленивый GrammarCompiler для руки LG. Поднимает понятную ошибку,
    если xgrammar не установлен (кроме --skip-grammar)."""
    if args.skip_grammar:
        return None
    from sql_grammar import GrammarCompiler

    return GrammarCompiler(tok, model.config.vocab_size)


def run_exp2(args, tok, model, D, V, tap, train, evalset):
    """exp2: руки A / G / L / LG (L + schema-restricted грамматика)."""
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    W_down, W_up = _train_context(tok, model, args, train, D, V)
    bias = _train_global(tok, model, args, train, V)

    compiler = _grammar_for(args, tok, model)

    per_ex = {}
    for i, ex in enumerate(evalset, 1):
        conn = open_db(ex["db_id"])
        qid = ex.get("question_id", i)
        a = int(exec_match(conn, generate(tok, model, args, ex["_prompt"]), ex["SQL"]))
        g = int(exec_match(conn, generate(tok, model, args, ex["_prompt"],
                                          GlobalProcessor(bias, 1.0)), ex["SQL"]))
        l = int(exec_match(conn, generate(tok, model, args, ex["_prompt"],
                                          ContextProcessor(W_down, W_up, 1.0, "last", tap)),
                           ex["SQL"]))
        if compiler is not None:
            from sql_grammar import make_grammar_processor

            cg = compiler.schema_grammar(ex["db_id"])
            lg = int(exec_match(
                conn,
                generate(tok, model, args, ex["_prompt"],
                         [ContextProcessor(W_down, W_up, 1.0, "last", tap),
                          make_grammar_processor(cg)]),
                ex["SQL"]))
        else:
            lg = None
        conn.close()
        per_ex[qid] = {"A": a, "G": g, "L": l, "LG": lg}
        if i % 20 == 0:
            print(f"eval [{i}/{len(evalset)}]", flush=True)

    n = len(evalset)
    modes = ["A", "G", "L"] + (["LG"] if compiler is not None else [])
    res = {}
    for mode in modes:
        res[mode] = sum(per_ex[q][mode] for q in per_ex) / n

    print("\n" + "=" * 70, flush=True)
    print(f"EX (n={n}):", flush=True)
    for mode in modes:
        print(f"  {mode:3s}  {res[mode]:.3f}", flush=True)
    print("-" * 70, flush=True)
    mcnemar = {}
    for y in ["G", "L"] + (["LG"] if compiler is not None else []):
        m = _mcnemar(list(per_ex.values()), "A", y)
        mcnemar[y] = m
        print(f"  McNemar A vs {y}: b={m['b']} c={m['c']} p={m['p']:.4f}", flush=True)
    print("=" * 70, flush=True)

    out = {
        "res": res, "n": n, "mcnemar": mcnemar, "per_ex": per_ex,
        "config": {"MODEL": args.model, "N_TRAIN": len(train), "N_EVAL": n, "R": args.rank},
    }
    return out


# --------------------------------------------------------------------------- #
# exp3
# --------------------------------------------------------------------------- #
def run_exp3(args, tok, model, D, V, tap, train, evalset):
    """exp3: 1000 train, руки A vs L, разбивка по сложности."""
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    W_down, W_up = _train_context(tok, model, args, train, D, V)

    per_ex = []
    for i, ex in enumerate(evalset, 1):
        conn = open_db(ex["db_id"])
        a = int(exec_match(conn, generate(tok, model, args, ex["_prompt"]), ex["SQL"]))
        l = int(exec_match(conn, generate(tok, model, args, ex["_prompt"],
                                          ContextProcessor(W_down, W_up, 1.0, "last", tap)),
                           ex["SQL"]))
        conn.close()
        per_ex.append({"qid": ex.get("question_id", i), "db": ex["db_id"],
                       "difficulty": ex.get("difficulty", "?"), "A": a, "L": l})
        if i % 20 == 0:
            print(f"eval [{i}/{len(evalset)}]", flush=True)

    n = len(evalset)
    res = {"A": sum(p["A"] for p in per_ex) / n, "L": sum(p["L"] for p in per_ex) / n}

    by_diff = defaultdict(lambda: {"A_c": 0, "A_n": 0, "L_c": 0, "L_n": 0})
    for p in per_ex:
        d = p["difficulty"]
        by_diff[d]["A_n"] += 1
        by_diff[d]["L_n"] += 1
        by_diff[d]["A_c"] += p["A"]
        by_diff[d]["L_c"] += p["L"]

    print("\n" + "=" * 70, flush=True)
    print(f"EX (n={n}): A={res['A']:.3f}  L={res['L']:.3f}", flush=True)
    m = _mcnemar(per_ex)
    print(f"McNemar A vs L: b={m['b']} c={m['c']} p={m['p']:.4f}", flush=True)
    print("-" * 70, flush=True)
    print("Breakdown by difficulty:", flush=True)
    for d in sorted(by_diff):
        dd = by_diff[d]
        am = dd["A_c"] / max(1, dd["A_n"])
        lm = dd["L_c"] / max(1, dd["L_n"])
        items = [p for p in per_ex if p["difficulty"] == d]
        mm = _mcnemar(items)
        print(f"  {d:14s} n={dd['A_n']:3d}  A={am:.3f}  L={lm:.3f}  "
              f"(dL={lm - am:+.3f})  McNemar p={mm['p']:.4f}", flush=True)
    print("=" * 70, flush=True)

    out = {
        "res": res, "n": n, "by_difficulty": {d: dict(by_diff[d]) for d in by_diff},
        "mcnemar_overall": m, "per_ex": per_ex,
        "config": {"MODEL": args.model, "N_TRAIN": len(train), "N_EVAL": n, "R": args.rank},
    }
    return out


# --------------------------------------------------------------------------- #
# exp4
# --------------------------------------------------------------------------- #
def run_exp4(args, tok, model, D, V, tap, train, evalset):
    """exp4: руки A vs L + разбивка по уверенности базовой модели."""
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    W_down, W_up = _train_context(tok, model, args, train, D, V)

    per_ex = []
    for i, ex in enumerate(evalset, 1):
        conn = open_db(ex["db_id"])
        rec = ConfidenceRecorder()
        sql_a = generate(tok, model, args, ex["_prompt"], proc=rec)
        a = int(exec_match(conn, sql_a, ex["SQL"]))
        conf = sum(rec.probs) / len(rec.probs) if rec.probs else 0.0
        l = int(exec_match(conn, generate(tok, model, args, ex["_prompt"],
                                          ContextProcessor(W_down, W_up, 1.0, "last", tap)),
                           ex["SQL"]))
        conn.close()
        per_ex.append({"qid": ex.get("question_id", i), "db": ex["db_id"],
                       "difficulty": ex.get("difficulty", "?"), "A": a, "L": l, "conf": conf})
        if i % 20 == 0:
            print(f"eval [{i}/{len(evalset)}]", flush=True)

    n = len(evalset)
    res = {"A": sum(p["A"] for p in per_ex) / n, "L": sum(p["L"] for p in per_ex) / n}

    sorted_ex = sorted(per_ex, key=lambda p: p["conf"])
    k = n // 3
    bins = {"low": sorted_ex[:k], "mid": sorted_ex[k:2 * k], "high": sorted_ex[2 * k:]}

    print("\n" + "=" * 70, flush=True)
    print(f"EX (n={n}): A={res['A']:.3f}  L={res['L']:.3f}", flush=True)
    m = _mcnemar(per_ex)
    print(f"McNemar A vs L: b={m['b']} c={m['c']} p={m['p']:.4f}", flush=True)
    print("-" * 70, flush=True)
    print("Breakdown by BASE-model confidence (max-softmax-prob):", flush=True)
    for label, items in bins.items():
        nn = len(items)
        am = sum(p["A"] for p in items) / nn
        lm = sum(p["L"] for p in items) / nn
        conf_lo = min(p["conf"] for p in items)
        conf_hi = max(p["conf"] for p in items)
        mm = _mcnemar(items)
        a_wrong = [p for p in items if p["A"] == 0]
        fixed = sum(1 for p in a_wrong if p["L"] == 1)
        print(f"  {label:5s} n={nn:3d} conf=[{conf_lo:.2f},{conf_hi:.2f}]  "
              f"A={am:.3f}  L={lm:.3f}  dL={lm - am:+.3f}  "
              f"fix(A->L)={fixed}/{len(a_wrong)}  p={mm['p']:.4f}", flush=True)
    print("=" * 70, flush=True)

    out = {
        "res": res, "n": n, "mcnemar": m,
        "bins": {label: {"n": len(items), "A": sum(p["A"] for p in items) / len(items),
                         "L": sum(p["L"] for p in items) / len(items),
                         "conf_range": [min(p["conf"] for p in items),
                                        max(p["conf"] for p in items)],
                         "fixed": sum(1 for p in items if p["A"] == 0 and p["L"] == 1),
                         "a_wrong": sum(1 for p in items if p["A"] == 0)}
                 for label, items in bins.items()},
        "per_ex": per_ex,
        "config": {"MODEL": args.model, "N_TRAIN": len(train), "N_EVAL": n, "R": args.rank},
    }
    return out


# --------------------------------------------------------------------------- #
# Общий каркас
# --------------------------------------------------------------------------- #
def _save_bias(args, seed, W_down, W_up, bias):
    """Чекпоинт контекстного и глобального bias (в exp1-exp4 не сохранялся,
    здесь - всегда, чтобы eval можно было повторить)."""
    path = _bias_path(args, seed)
    torch.save(
        {
            "W_down": W_down.detach().cpu(),
            "W_up": W_up.detach().cpu(),
            "bias": bias.detach().cpu(),
            "model": args.model,
            "exp": args.exp,
            "seed": seed,
            "config": vars(args),
        },
        path,
    )
    print("bias saved to", path, flush=True)


def _bias_path(args, seed=None):
    base = Path(args.bias_file) if args.bias_file else Path.cwd() / f"qwen15_bias_exp{args.exp}.pt"
    if seed is not None and args.exp == "1" and len(args.seeds.split(",")) > 1:
        base = base.with_name(base.stem + f"_seed{seed}" + base.suffix)
    return base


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

    n_train, n_eval = SPLITS[args.exp]
    data_args = argparse.Namespace(
        train_start=0, n_train=n_train, eval_start=n_train, n_eval=n_eval,
        eval_ranges="", difficulty="", limit=args.limit, qids="",
        no_evidence_only=False, stratified=False, holdout_dbs="", strip_evidence=False,
    )
    train, evalset = build_data(data_args, build_exp9_prompt)
    print(f"exp{args.exp}: train={len(train)} eval={len(evalset)}", flush=True)

    out_path = (
        Path(args.out) if args.out
        else Path.cwd() / f"exp1_4_qwen15_exp{args.exp}_results.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    tok, model, D, V, tap, handles = _load_model(args)
    try:
        torch.manual_seed(args.seed)
        random.seed(args.seed)
        runners = {"1": run_exp1, "2": run_exp2, "3": run_exp3, "4": run_exp4}
        result = runners[args.exp](args, tok, model, D, V, tap, train, evalset)
        json.dump(result, open(out_path, "w", encoding="utf-8"), indent=2)
        print("saved", out_path, flush=True)
    finally:
        detach_tap(handles)


if __name__ == "__main__":
    main()
