"""
Exp 10 (refactored): обучаемый LogitsProcessor поверх XiYanSQL-QwenCoder-7B-2504.

Это структурный рефакторинг исторических exp10.py + exp11.py (XiYanSQL-прогоны):
математика, промпты и протокол не менялись, чтобы результаты оставались
сравнимы с опубликованными (Таблица 2 сводки: fixed_150 58.0->60.0 p=0.581,
primary 836 54.7->54.7 p=1.000, cross-DB 47.8->45.8 p=0.185, контроль
55.7->55.0 p=0.815, seeds около нуля, challenging +5.9 pp p=0.039).

Что изменено относительно оригиналов (как в exp12_refactored.py):
  * хелперы - из common.py (данные, M-Schema промпт, статистика, HiddenTap);
  * пути задаются через --bird-dir / BIRD_DIR и --hf-home / HF_HOME;
  * чекпоинт bias сохраняется всегда (--bias-file), в режиме eval -
    обязательная загрузка с понятной ошибкой;
  * цикл оценки - общий common.run_evaluation (протокол exp11/exp12);
  * режимы сплитов exp11 переименованы в читаемые флаги: --cross-db
    (holdout на financial/formula_1/thrombosis_prediction), --no-evidence
    (eval на примерах без evidence), --shuffle-sql (контроль);
  * --seeds "0,1,2" - несколько прогонов обучения с разными seed (в
    оригинале три seed-прогона запускались отдельными командами).

Что сохранено без изменений:
  * формула bias_t = scale * tanh(h_t @ W_down) @ W_up, rank 64,
    инициализация randn*0.01 / zeros, Adam lr=1e-3 wd=1e-2, 3 эпохи,
    teacher forcing, базовая модель заморожена;
  * промпт XiYan NL2SQLITE_TEMPLATE_EN + M-Schema (build_prompt_mschema);
  * протокол оценки exp11: gold один раз (gold_key), генерация всех рук до
    исполнения, рандомизация порядка, retry предсказаний, точный McNemar
    + bootstrap CI;
  * ключи выходного JSON - те же, что в exp11: config / n_eval / n_gold_ok /
    n_gold_failed / variants / summary / difficulty / db / per_ex.

Как воспроизвести прогоны Таблицы 2 (после обучения bias):
  fixed_150:  python exp10_xiyan_refactored.py --mode eval --bias-file xiyan_bias.pt
  primary:    ... --mode eval --eval-ranges 400:500,650:1386
  cross-DB:   ... --mode train_eval --cross-db
  контроль:   ... --mode train_eval --shuffle-sql --eval-ranges 400:500,650:850
  no-evidence:... --mode eval --no-evidence --bias-file xiyan_bias.pt
  seeds:      ... --mode train_eval --seeds 0,1,2 --hooks last_layer --train-hook last_layer
  scale sweep:... --mode eval --hooks last_layer --scales 0.5,0.75,1.0,1.25,1.5,2.0
"""
from __future__ import annotations

import argparse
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
    build_data,
    build_prompt_mschema,
    configure_bird,
    detach_tap,
    forward_loss,
    run_evaluation,
    setup_console_encoding,
)

MODEL_DEFAULT = "XGenerationLab/XiYanSQL-QwenCoder-7B-2504"

# Cross-DB holdout из оригинального прогона exp11 (crossdb_3dbs_last.json).
DEFAULT_HOLDOUT_DBS = "financial,formula_1,thrombosis_prediction"


def parse_args():
    ap = argparse.ArgumentParser(
        description="exp10 refactored: XiYanSQL-QwenCoder-7B-2504, A vs L "
                    "(bias LogitsProcessor), исправленный протокол exp11."
    )
    ap.add_argument("--mode", choices=["train", "eval", "train_eval"], default="train_eval")
    ap.add_argument("--model", default=MODEL_DEFAULT)

    ap.add_argument("--bird-dir", default="",
                    help="папка с dev_20240627/ (можно задать BIRD_DIR)")
    ap.add_argument("--hf-home", default="",
                    help="кэш моделей HF (можно задать HF_HOME)")
    ap.add_argument("--offline", action="store_true",
                    help="HF_HUB_OFFLINE=1 / TRANSFORMERS_OFFLINE=1")

    ap.add_argument("--bias-file", default=str(Path.cwd() / "xiyan_bias.pt"),
                    help="чекпоинт bias: сохраняется при train*, загружается при eval")
    ap.add_argument("--out", default="",
                    help="путь к JSON результата (по умолчанию ./exp10_xiyan_<mode>_<train-hook>.json)")

    # --- сплиты данных ---
    ap.add_argument("--train-start", type=int, default=0)
    ap.add_argument("--n-train", type=int, default=400)
    ap.add_argument("--eval-start", type=int, default=500)
    ap.add_argument("--n-eval", type=int, default=None,
                    help="число eval-примеров (по умолчанию 150; при --cross-db/--no-evidence - все)")
    ap.add_argument("--eval-ranges", default="",
                    help="интервалы inter[from:to] через запятую, напр. 400:500,650:1386")
    ap.add_argument("--difficulty", default="", help="фильтр: simple,moderate,challenging")
    ap.add_argument("--qids", default="", help="фильтр по question_id через запятую")

    ap.add_argument("--cross-db", action="store_true",
                    help="cross-DB holdout: train без holdout-баз, eval на них")
    ap.add_argument("--holdout-dbs", default="",
                    help=f"базы для --cross-db через запятую (по умолчанию {DEFAULT_HOLDOUT_DBS})")
    ap.add_argument("--no-evidence", dest="no_evidence_only", action="store_true",
                    help="eval на примерах БЕЗ evidence (абляция, как no_evidence_148)")

    # --- руки и вариант bias ---
    ap.add_argument("--hooks", default="last_layer,norm",
                    help="tap'ы для оценки через запятую (last_layer, norm)")
    ap.add_argument("--scales", default="1.0")
    ap.add_argument("--train-hook", choices=list(HOOK_KEYS), default="norm",
                    help="tap для обучения (в exp10 обучение шло на post-norm)")
    ap.add_argument("--seeds", default="",
                    help="несколько seed'ов обучения через запятую, напр. 0,1,2 "
                         "(для train/train_eval; каждому - свой чекпоинт и JSON)")

    # --- контроль ---
    ap.add_argument("--shuffle-sql", action="store_true",
                    help="контроль: обучать bias на случайно перемешанных SQL")

    # --- обучение ---
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shuffle-train", action="store_true")

    # --- генерация ---
    ap.add_argument("--sampled", action="store_true")
    ap.add_argument("--temperature", type=float, default=0.1)
    ap.add_argument("--top-p", type=float, default=0.8)
    ap.add_argument("--max-new", type=int, default=256)

    # --- протокол оценки ---
    ap.add_argument("--gold-timeout", type=float, default=30.0)
    ap.add_argument("--sql-timeout", type=float, default=15.0)
    ap.add_argument("--retries", type=int, default=1)
    ap.add_argument("--eval-order", choices=["random", "fixed"], default="random")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=20)
    ap.add_argument("--resume", action="store_true",
                    help="продолжить оценку из *.partial.json")
    ap.add_argument("--prompts-only", action="store_true",
                    help="только напечатать промпты и выйти (без загрузки модели)")

    args = ap.parse_args()
    if args.cross_db and not args.holdout_dbs:
        args.holdout_dbs = DEFAULT_HOLDOUT_DBS
    if args.n_eval is None:
        args.n_eval = 0 if (args.no_evidence_only or args.holdout_dbs) else 150
    return args


def _setup_env(args) -> None:
    """HF_HOME и offline-флаги (как в exp12_refactored.py)."""
    if args.hf_home:
        os.environ["HF_HOME"] = args.hf_home
    os.environ["HF_HUB_OFFLINE"] = "1" if args.offline else "0"
    os.environ["TRANSFORMERS_OFFLINE"] = "1" if args.offline else "0"
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    print("HF_HOME =", os.environ.get("HF_HOME") or "(по умолчанию HF)", flush=True)


def _check_split_modes(args):
    """Проверки сочетаемости режимов сплитов (как в exp11)."""
    if args.eval_ranges and (args.no_evidence_only or args.holdout_dbs):
        raise SystemExit("--eval-ranges несовместим с --cross-db / --no-evidence")
    if args.no_evidence_only and args.mode in ("train", "train_eval"):
        raise SystemExit("--no-evidence несовместим с обучением (train пуст): используйте --mode eval")


def _shuffle_gold_sqls(train, seed):
    """Контроль exp11: перемешать gold SQL между примерами (без неподвижных
    точек), чтобы bias учился на бессмысленных парах (вопрос -> чужой SQL)."""
    sqls = [e["SQL"] for e in train]
    rng = random.Random(seed)
    rng.shuffle(sqls)
    for i in range(len(train)):
        if sqls[i] == train[i]["SQL"]:
            j = (i + 1) % len(train)
            sqls[i], sqls[j] = sqls[j], sqls[i]
    return [dict(e, SQL=s) for e, s in zip(train, sqls)]


def train_bias(tok, model, args, train, tap_key, tap):
    """Обучение W_down/W_up на train (3 эпохи, teacher forcing).

    Логика и гиперпараметры - 1:1 из exp11/exp12. seed берётся из args.seed
    (для мульти-seed прогонов main() подменяет его на текущий). Возвращает
    (W_down, W_up).
    """
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    if args.shuffle_train:
        train = train[:]
        random.Random(args.seed).shuffle(train)
        print("training order shuffled with seed", args.seed, flush=True)
    if args.shuffle_sql:
        train = _shuffle_gold_sqls(train, args.seed)
        print("control: training on shuffled SQL", flush=True)

    D = model.config.hidden_size
    V = model.config.vocab_size
    W_down = nn.Parameter(torch.randn(D, args.rank, device=model.device) * 0.01)
    W_up = nn.Parameter(torch.zeros(args.rank, V, device=model.device))
    opt = torch.optim.Adam([W_down, W_up], lr=args.lr, weight_decay=args.weight_decay)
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
    return W_down, W_up


def run_one(args, out_path, bias_path):
    """Один полный прогон (train и/или eval); seed берётся из args.seed.

    Возвращает result-словарь (тот же, что сохранён в out_path).
    """
    train, evalset = build_data(args, _mschema_prompt)
    print(f"train={len(train)} eval={len(evalset)}", flush=True)
    if args.prompts_only:
        for e in evalset[: max(1, args.limit)]:
            print("=" * 80)
            print(f"[{e.get('question_id')}] ({e['db_id']}) {e['question']}")
            print("gold:", e["SQL"])
            print("----- PROMPT (XiYan EN + M-Schema) -----")
            print(e["_prompt"])
        raise SystemExit(0)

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

    # Перехват скрытых состояний: объект HiddenTap вместо глобального словаря
    # (см. common.py). Точки съёма не менялись.
    tap, handles = attach_tap(model)
    has_norm = hasattr(model.model, "norm")
    tap_key = HOOK_KEYS[args.train_hook]

    W_down = W_up = None

    if args.mode in ("train", "train_eval"):
        W_down, W_up = train_bias(tok, model, args, train, tap_key, tap)
        torch.save(
            {
                "W_down": W_down.detach().cpu(),
                "W_up": W_up.detach().cpu(),
                "model": args.model,
                "train_hook": args.train_hook,
                "rank": args.rank,
                "seed": args.seed,
                "shuffle_sql": args.shuffle_sql,
                "config": vars(args),
            },
            bias_path,
        )
        print("bias saved to", bias_path, flush=True)

    if args.mode == "train":
        detach_tap(handles)
        return None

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

    result = run_evaluation(tok, model, args, evalset, variants, processors, out_path)

    print("\n" + "=" * 72, flush=True)
    print(
        f"XIYAN EX (n={result['n_gold_ok']}, gold_failed={result['n_gold_failed']}, "
        f"model={args.model}, seed={args.seed}, sampled={args.sampled})",
        flush=True,
    )
    for v in variants:
        s = result["summary"][v]
        print(
            f"  {v:16s} A={s['A']:5.1f}% L={s['L']:5.1f}% delta={s['delta_pp']:+5.1f} pp "
            f"b={s['b']:3d} c={s['c']:3d} p_exact={s['p_mcnemar_exact']:.4f} "
            f"CI=[{s['delta_ci95_pp'][0]:+.1f},{s['delta_ci95_pp'][1]:+.1f}]",
            flush=True,
        )
    print("saved", out_path, flush=True)
    detach_tap(handles)
    return result


def _mschema_prompt(e):
    """Промпт для build_data: XiYan NL2SQLITE_TEMPLATE_EN + M-Schema."""
    return build_prompt_mschema(e["db_id"], e["question"], e.get("evidence") or "")


def main():
    setup_console_encoding()
    args = parse_args()
    _setup_env(args)
    _check_split_modes(args)

    bird_base = args.bird_dir or os.environ.get("BIRD_DIR", "")
    if not bird_base:
        raise SystemExit(
            "не задан путь к BIRD: укажите --bird-dir PATH или переменную "
            "окружения BIRD_DIR (папка, содержащая dev_20240627/)"
        )
    configure_bird(bird_base)

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()] if args.seeds else [args.seed]
    if len(seeds) > 1 and args.mode == "eval":
        raise SystemExit("--seeds имеет смысл только для train/train_eval (переобучение)")

    for seed in seeds:
        # Для каждого seed - своя копия args: seed влияет на обучение,
        # на random-порядок рук (seed*100000+qid) и на config в JSON.
        run_args = argparse.Namespace(**vars(args))
        run_args.seed = seed
        out_path = Path(args.out) if args.out else Path.cwd() / (
            f"exp10_xiyan_{args.mode}_{args.train_hook}.json"
        )
        bias_path = Path(args.bias_file)
        if len(seeds) > 1:
            out_path = out_path.with_name(out_path.stem + f"_seed{seed}" + out_path.suffix)
            bias_path = bias_path.with_name(bias_path.stem + f"_seed{seed}" + bias_path.suffix)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        bias_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"=== seed {seed}: out={out_path} bias={bias_path}", flush=True)
        run_one(run_args, out_path, bias_path)


if __name__ == "__main__":
    main()
