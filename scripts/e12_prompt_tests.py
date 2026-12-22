"""E12: paired significance tests for the prompt grid (E12 doc, *Method 2*).

    python scripts/e12_prompt_tests.py                       # every model, language and prompt on disk
    python scripts/e12_prompt_tests.py --models Qwen2.5-3B-Instruct --langs te,sw --csv out.csv

`e11_prompt_baseline.py` scores the unedited model under each hand-written prompt on the held-out
split and MGSM at the three eval seeds, with the same per-item sampling seeds as the frozen
reference, so every prompt's answer to a problem at a seed has a partner under the native prompt.
This script reads those shards and tests each prompt against the native prompt (the frozen
reference, `results/E11/<model>/frozen-<engine>/eval/`), plus a few prompt-against-prompt contrasts
the write-up leans on (`--contrasts`).

Two tests per comparison, because the unit matters:

- **per (problem, seed)**: exact McNemar on the discordant pairs, the same test `e11_score.py
  report` prints for agent runs. It treats the three seeds of one problem as three independent
  pairs, which they are not, so its p-values are too small.
- **per problem**: each problem gets its number of correct seeds under each prompt (0 to 3); an
  exact sign test on the problems where the two counts differ. One vote per problem, so it is the
  conservative one and the one to quote. The Holm column corrects it for every comparison printed
  in the same call.

`accuracy` counts a correct answer in any language (target R); `native` counts it only when the
answer is written in the question's language (target N).
"""
from __future__ import annotations

import argparse
import csv as csvmod
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import e11_score as S  # noqa: E402

SETS = ("heldout", "mgsm")
METRICS = (("correct", "accuracy"), ("native_correct", "native"))
DEFAULT_CONTRASTS = "translate_en:instruct_en,translate_en:exemplars_en,instruct_en:exemplars_en,zero_shot:glossary"


def load_arm(paths: list[Path]) -> dict[tuple[str, int], dict]:
    """(problem id, eval seed) -> row, from one shard per seed."""
    out = {}
    for p in paths:
        d = S.read_shard(p)
        seed = d["meta"]["seed"]
        for r in d["rows"]:
            out[(r["id"], seed)] = r
    return out


def variant_shards(root: Path, lang: str, variant: str, st: str, seeds: list[int]) -> list[Path]:
    """New layout has a <lang>/ level; a pre-2026-12-19 shard without it counts if it records this language."""
    found = []
    for sd in seeds:
        new = root / lang / variant / f"{st}_s{sd}.json.gz"
        old = root / variant / f"{st}_s{sd}.json.gz"
        if new.exists():
            found.append(new)
        elif old.exists() and (S.read_shard(old).get("meta") or {}).get("lang") == lang:
            found.append(old)
    return found


def variants_on_disk(root: Path, lang: str) -> list[str]:
    names = {p.name for p in (root / lang).glob("*") if p.is_dir()} if (root / lang).is_dir() else set()
    for p in root.glob("*"):  # old layout: prompt_baselines/<variant>/
        if p.is_dir() and any(p.glob("*_s*.json.gz")):
            sh = next(iter(sorted(p.glob("*_s*.json.gz"))))
            if (S.read_shard(sh).get("meta") or {}).get("lang") == lang:
                names.add(p.name)
    return sorted(names)


def sign_p(up: int, down: int) -> float:
    """Exact two-sided sign test: the same binomial as McNemar, on problems instead of pairs."""
    return S.mcnemar_p(up, down)


def compare(a: dict, b: dict, key: str) -> dict | None:
    """Arm `a` against arm `b` on the (problem, seed) pairs both have."""
    common = sorted(set(a) & set(b))
    if not common:
        return None
    gained = sum(bool(a[k].get(key)) and not b[k].get(key) for k in common)
    lost = sum(bool(b[k].get(key)) and not a[k].get(key) for k in common)
    per_a, per_b, n_seeds = defaultdict(int), defaultdict(int), defaultdict(int)
    for pid, sd in common:
        per_a[pid] += bool(a[(pid, sd)].get(key))
        per_b[pid] += bool(b[(pid, sd)].get(key))
        n_seeds[pid] += 1
    up = sum(per_a[p] > per_b[p] for p in n_seeds)
    down = sum(per_a[p] < per_b[p] for p in n_seeds)
    return {"n_pairs": len(common), "n_problems": len(n_seeds),
            "a": sum(bool(a[k].get(key)) for k in common) / len(common),
            "b": sum(bool(b[k].get(key)) for k in common) / len(common),
            "gained": gained, "lost": lost, "p_pairs": S.mcnemar_p(gained, lost),
            "up": up, "down": down, "p_problems": sign_p(up, down)}


def holm(ps: list[float]) -> list[float]:
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, running = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = running
    return adj


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--models", default=None, help="model tags, comma-separated (default: every one with prompt_baselines/)")
    ap.add_argument("--langs", default="bn,te,sw")
    ap.add_argument("--sets", default=",".join(SETS))
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--engine", default="vllm", help="which frozen reference: results/E11/<model>/frozen-<engine>")
    ap.add_argument("--contrasts", default=DEFAULT_CONTRASTS,
                    help="extra prompt-against-prompt comparisons, a:b means a minus b; '' for none")
    ap.add_argument("--csv", default=None, help="also write every comparison here")
    a = ap.parse_args()
    seeds = [int(x) for x in a.seeds.split(",")]
    e11 = ROOT / "results" / "E11"
    models = a.models.split(",") if a.models else sorted(p.parent.name for p in e11.glob("*/prompt_baselines"))
    contrasts = [tuple(c.split(":")) for c in a.contrasts.split(",") if c]

    out = []
    for tag in models:
        root = e11 / tag / "prompt_baselines"
        for lang in a.langs.split(","):
            names = variants_on_disk(root, lang)
            for st in a.sets.split(","):
                fz_paths = [e11 / tag / f"frozen-{a.engine}" / "eval" / st / f"{lang}_s{sd}.json.gz" for sd in seeds]
                fz_paths = [p for p in fz_paths if p.exists()]
                arms = {}
                for v in names:
                    sh = variant_shards(root, lang, v, st, seeds)
                    if sh:
                        arms[v] = load_arm(sh)
                if not arms:
                    continue
                if not fz_paths:
                    print(f"{tag} {lang} {st}: no frozen reference under frozen-{a.engine}; skipped", file=sys.stderr)
                    continue
                frozen = load_arm(fz_paths)
                pairs = [(v, "frozen") for v in arms] + [(x, y) for x, y in contrasts if x in arms and y in arms]
                for x, y in pairs:
                    for key, label in METRICS:
                        r = compare(arms[x], frozen if y == "frozen" else arms[y], key)
                        if r:
                            out.append({"model": tag, "lang": lang, "set": st, "metric": label,
                                        "prompt": x, "against": "native (frozen)" if y == "frozen" else y, **r})
    if not out:
        sys.exit("no prompt-grid shards matched")

    for r, adj in zip(out, holm([r["p_problems"] for r in out])):
        r["p_problems_holm"] = adj
    print("| model | lang | set | metric | prompt | against | prompt | other | change | pairs gained/lost (p) "
          "| problems up/down (p) | Holm |")
    print("|" + "---|" * 12)
    for r in out:
        print(f"| {r['model']} | {r['lang']} | {r['set']} | {r['metric']} | {r['prompt']} | {r['against']} | "
              f"{r['a']:.3f} | {r['b']:.3f} | {r['a'] - r['b']:+.3f} | "
              f"{r['gained']}/{r['lost']} ({r['p_pairs']:.2g}) | {r['up']}/{r['down']} ({r['p_problems']:.2g}) | "
              f"{r['p_problems_holm']:.2g} |")
    print(f"\n{len(out)} comparisons. Pairs: exact McNemar on (problem, eval seed). Problems: exact sign test on "
          "each problem's count of correct seeds, one vote per problem; Holm corrects that column over every row "
          "above. A native-prompt row against the frozen reference should read 0/0: it is the same prompt and seeds.")
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csvmod.DictWriter(f, fieldnames=list(out[0]))
            w.writeheader()
            w.writerows(out)
        print(f"wrote {a.csv}")


if __name__ == "__main__":
    main()
