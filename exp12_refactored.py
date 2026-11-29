"""
Exp 12 (refactored): переоценка exp9 на Qwen2.5-Coder-7B-Instruct
исправленным протоколом exp11.

Это структурный рефакторинг исторического exp12_qwen.py - математика и
протокол не менялись, чтобы результаты оставались сравнимы с опубликованными
(exp12: last_layer Δ+8.7 pp, p=0.0351; norm Δ+9.3 pp, p=0.0201).

Что изменено относительно оригинала:
  * хелперы вынесены в common.py (было: sys.path-импорт exp11 с ВМ);
  * глобальный _captured заменён на объект HiddenTap из common.py;
  * пути задаются через --bird-dir / BIRD_DIR и --hf-home / HF_HOME
    (работает и на Windows, и на Linux);
  * чекпоинт bias сохраняется всегда (--bias-file, дефолт ./qwen_bias.pt),
    в режиме eval - обязательная загрузка с понятной ошибкой;
  * оба tap'а выбираются параметрами: --train-hook (обучение) и --hooks
    (оценка, перечисление через запятую).

Что сохранено без изменений:
  * формула bias_t = scale * tanh(h_t @ W_down) @ W_up, rank 64,
    инициализация, Adam lr=1e-3 wd=1e-2, 3 эпохи, seed 0, teacher forcing,
    базовая модель заморожена;
  * промпт формата exp9 (Database / Schema / Column descriptions /
    External knowledge / Question / SQL:);
  * протокол оценки exp11/exp12: gold исполняется один раз (--gold-timeout
    30 с, одна ретрая), все SQL генерируются до исполнения, порядок рук
    рандомизируется (seed*100000+qid), retry предсказаний;
  * ключи выходного JSON - те же, что в exp12 (config / n_eval / n_gold_ok /
    n_gold_failed / variants / summary / difficulty / db / per_ex).
"""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from common import (
    HOOK_KEYS,
    ContextProcessor,
    attach_tap,
    breakdown,
    build_data,
    build_exp9_prompt,
    configure_bird,
    detach_tap,
    eval_sql,
    forward_loss,
    generate,
    gold_key,
    open_db,
    setup_console_encoding,
    summarize,
)

MODEL_DEFAULT = "Qwen/Qwen2.5-Coder-7B-Instruct"


def parse_args():
    ap = argparse.ArgumentParser(
        description="exp12 refactored: Qwen2.5-Coder-7B, A vs L (bias LogitsProcessor), "
                    "исправленный протокол exp11."
    )
    ap.add_argument("--mode", choices=["train", "eval", "train_eval"], default="train_eval")
    ap.add_argument("--model", default=MODEL_DEFAULT)

    ap.add_argument("--bird-dir", default="",
                    help="папка с dev_20240627/ (можно задать BIRD_DIR)")
    ap.add_argument("--hf-home", default="",
                    help="кэш моделей HF (можно задать HF_HOME)")
    ap.add_argument("--offline", action="store_true",
                    help="HF_HUB_OFFLINE=1 / TRANSFORMERS_OFFLINE=1 (по умолчанию 0, как в exp12)")

    ap.add_argument("--bias-file", default=str(Path.cwd() / "qwen_bias.pt"),
                    help="чекпоинт bias: сохраняется при train*, загружается при eval")
    ap.add_argument("--out", default="",
                    help="путь к JSON результата (по умолчанию "
                         "./exp12_refactored_<mode>_<train-hook>.json)")

    ap.add_argument("--train-start", type=int, default=0)
    ap.add_argument("--n-train", type=int, default=400)
    ap.add_argument("--eval-start", type=int, default=500)
    ap.add_argument("--n-eval", type=int, default=150)
    ap.add_argument("--eval-ranges", default="",
                    help="интервалы inter[from:to] через запятую, напр. 400:500,650:1386")
    ap.add_argument("--difficulty", default="", help="фильтр: simple,moderate,challenging")

    ap.add_argument("--hooks", default="last_layer,norm",
                    help="tap'ы для оценки через запятую (last_layer, norm)")
    ap.add_argument("--scales", default="1.0")
    ap.add_argument("--train-hook", choices=list(HOOK_KEYS), default="norm",
                    help="tap для обучения: как в exp9/exp12 - post-norm ('norm')")

    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shuffle-train", action="store_true")

    ap.add_argument("--sampled", action="store_true")
    ap.add_argument("--temperature", type=float, default=0.1)
    ap.add_argument("--top-p", type=float, default=0.8)
    ap.add_argument("--max-new", type=int, default=256)

    ap.add_argument("--gold-timeout", type=float, default=30.0)
    ap.add_argument("--sql-timeout", type=float, default=15.0)
    ap.add_argument("--retries", type=int, default=1)
    ap.add_argument("--eval-order", choices=["random", "fixed"], default="random")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=20)
    ap.add_argument("--resume", action="store_true",
                    help="продолжить оценку из *.partial.json")
    return ap.parse_args()


def _setup_env(args) -> None:
    """HF_HOME и offline-флаги. Дефолт offline=0 - как в exp12_qwen.py."""
    if args.hf_home:
        os.environ["HF_HOME"] = args.hf_home
    os.environ["HF_HUB_OFFLINE"] = "1" if args.offline else "0"
    os.environ["TRANSFORMERS_OFFLINE"] = "1" if args.offline else "0"
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    print("HF_HOME =", os.environ.get("HF_HOME") or "(по умолчанию HF)", flush=True)


def main():
    setup_console_encoding()
    args = parse_args()
    _setup_env(args)

    # --- путь к BIRD: аргумент либо переменная окружения ---
    bird_base = args.bird_dir or os.environ.get("BIRD_DIR", "")
    if not bird_base:
        raise SystemExit(
            "не задан путь к BIRD: укажите --bird-dir PATH или переменную "
            "окружения BIRD_DIR (папка, содержащая dev_20240627/)"
        )
    configure_bird(bird_base)

    train, evalset = build_data(args, build_exp9_prompt)
    print(f"train={len(train)} eval={len(evalset)}", flush=True)

    out_path = (
        Path(args.out)
        if args.out
        else Path.cwd() / f"exp12_refactored_{args.mode}_{args.train_hook}.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    partial_path = out_path.with_suffix(".partial.json")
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

    # Перехват скрытых состояний: явный объект HiddenTap вместо глобального
    # словаря _captured (см. common.py). Формула и точки съёма не менялись.
    tap, handles = attach_tap(model)
    has_norm = hasattr(model.model, "norm")

    torch.manual_seed(args.seed)
    random.seed(args.seed)

    W_down = W_up = None

    # ------------------------------ обучение ------------------------------ #
    if args.mode in ("train", "train_eval"):
        if args.shuffle_train:
            train = train[:]
            random.Random(args.seed).shuffle(train)
        rank = args.rank
        W_down = nn.Parameter(torch.randn(D, rank, device=model.device) * 0.01)
        W_up = nn.Parameter(torch.zeros(rank, V, device=model.device))
        opt = torch.optim.Adam([W_down, W_up], lr=args.lr, weight_decay=args.weight_decay)
        tap_key = HOOK_KEYS[args.train_hook]
        for epoch in range(args.epochs):
            tot = 0.0
            n = 0
            for ex in train:
                r = forward_loss(tok, model, ex["_prompt"], ex["SQL"], tap_key, tap)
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

        # Чекпоинт сохраняется ВСЕГДА (в exp8/exp9 не сохранялся - пришлось
        # переобучать; в exp12 это уже исправлено, здесь сохранено).
        torch.save(
            {
                "W_down": W_down.detach().cpu(),
                "W_up": W_up.detach().cpu(),
                "model": args.model,
                "train_hook": args.train_hook,
                "rank": rank,
                "seed": args.seed,
                "config": vars(args),
            },
            bias_path,
        )
        print("bias saved to", bias_path, flush=True)

    if args.mode == "train":
        return

    # ------------------------------- оценка ------------------------------- #
    if not bias_path.exists():
        raise SystemExit(
            f"нет чекпоинта {bias_path}: запустите --mode train_eval (или train) "
            "либо укажите существующий --bias-file"
        )
    st = torch.load(bias_path, map_location=model.device, weights_only=False)
    W_down = st["W_down"].to(model.device)
    W_up = st["W_up"].to(model.device)
    print("bias loaded from", bias_path, "train_hook", st.get("train_hook"), flush=True)

    hooks = [h.strip() for h in args.hooks.split(",") if h.strip()]
    for h in hooks:
        if h not in HOOK_KEYS:
            raise SystemExit(f"неизвестный hook: {h}")
        if h == "norm" and not has_norm:
            raise SystemExit("hook 'norm' запрошен, но model.model.norm отсутствует")
    scales = [float(s) for s in args.scales.split(",") if s.strip()]
    variants = [f"{h}:{s:g}" for h in hooks for s in scales]
    processors = {
        f"{h}:{s:g}": ContextProcessor(W_down, W_up, s, HOOK_KEYS[h], tap)
        for h in hooks
        for s in scales
    }
    print("variants:", variants, flush=True)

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

    # Ключи JSON - те же, что в exp12, чтобы результаты были сравнимы 1:1.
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
    print("\n" + "=" * 72, flush=True)
    print(
        f"QWEN EX (n={len(per_ex_eval)}, gold_failed={len(per_ex) - len(per_ex_eval)}, "
        f"model={args.model})",
        flush=True,
    )
    for v in variants:
        s = summary[v]
        print(
            f"  {v:16s} A={s['A']:5.1f}% L={s['L']:5.1f}% delta={s['delta_pp']:+5.1f} pp "
            f"b={s['b']:3d} c={s['c']:3d} p_exact={s['p_mcnemar_exact']:.4f} "
            f"CI=[{s['delta_ci95_pp'][0]:+.1f},{s['delta_ci95_pp'][1]:+.1f}]",
            flush=True,
        )
    print("saved", out_path, flush=True)

    detach_tap(handles)


if __name__ == "__main__":
    main()
