"""
Проверка импорта exp12_refactored.py без GPU и без torch/transformers.

Зачем: на машине без torch нельзя просто импортировать exp12_refactored.py -
он требует torch. Здесь в sys.modules подставляются заглушки torch/transformers,
и проверяется:
  * модуль импортируется (все имена из common.py на месте);
  * parse_args() принимает типовые флаги, дефолты совпадают с exp12
    (train-hook=norm, seed=0, rank=64, epochs=3, eval-start=500, n-eval=150,
    gold-timeout=30.0, sql-timeout=15.0);
  * --help отрабатывает и выходит с кодом 0.

Запуск:  python smoke_import.py
"""
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

torch = types.ModuleType("torch")
torch.nn = types.ModuleType("torch.nn")
torch.nn.Parameter = types.SimpleNamespace()
torch.nn.functional = types.ModuleType("torch.nn.functional")
torch.randn = lambda *a, **k: None
torch.zeros = lambda *a, **k: None
torch.manual_seed = lambda s: None
torch.bfloat16 = None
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

import exp12_refactored as m  # noqa: E402
from common import setup_console_encoding  # noqa: E402


def main():
    setup_console_encoding()
    sys.argv = [
        "exp12_refactored.py", "--mode", "eval", "--bird-dir", "D:/data/bird",
        "--hooks", "norm", "--bias-file", "./qwen_bias.pt", "--limit", "5",
    ]
    a = m.parse_args()
    checks = [
        ("mode=eval", a.mode == "eval"),
        ("hooks=norm", a.hooks == "norm"),
        ("limit=5", a.limit == 5),
        ("train-hook дефолт norm", a.train_hook == "norm"),
        ("rank=64", a.rank == 64),
        ("epochs=3", a.epochs == 3),
        ("seed=0", a.seed == 0),
        ("eval-start=500", a.eval_start == 500),
        ("n-eval=150", a.n_eval == 150),
        ("gold-timeout=30.0", a.gold_timeout == 30.0),
        ("sql-timeout=15.0", a.sql_timeout == 15.0),
        ("bias-file передан", a.bias_file == "./qwen_bias.pt"),
        ("HOOK_KEYS", m.HOOK_KEYS == {"last_layer": "last", "norm": "norm"}),
    ]
    bad = [name for name, ok in checks if not ok]
    for name, ok in checks:
        print(("PASS  " if ok else "FAIL  ") + name)
    if bad:
        print("упало:", bad)
        return 1

    sys.argv = ["exp12_refactored.py", "--help"]
    try:
        m.parse_args()
        print("FAIL  --help не вышел")
        return 1
    except SystemExit as e:
        print(("PASS  " if e.code == 0 else "FAIL  ") + f"--help (exit {e.code})")
        return 0 if e.code == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
