"""Print the results of the notebook as Markdown tables, from models/test_metrics.json.

    python scripts/results_table.py models/test_metrics.json

Paste the output into the README after every run of the notebook, so that no number is copied by hand.
"""
import argparse
import json


def _f(value):
    return "n/a" if value is None else f"{value:.3f}"


def markdown_tables(metrics: dict) -> str:
    lines = ["| System | Test macro-F1 | 95% interval | Accuracy |", "|---|---|---|---|"]
    for name, v in metrics["systems"].items():
        lo, hi = v["ci95"]
        lines.append(f"| {name} | {_f(v['test_macro_f1'])} | {_f(lo)} - {_f(hi)} | {_f(v['test_accuracy'])} |")
    if metrics.get("paired_differences_test"):
        lines += ["", "| A | B | difference B - A (macro-F1) | 95% interval |", "|---|---|---|---|"]
        for r in metrics["paired_differences_test"]:
            lines.append(f"| {r['A']} | {r['B']} | {r['diff']:+.3f} | {_f(r['ci95'][0])} - {_f(r['ci95'][1])} |")
    if metrics.get("per_seed_test_macro_f1"):
        seeds = list(next(iter(metrics["per_seed_test_macro_f1"].values())))
        lines += ["", "| Model | " + " | ".join(f"seed {s}" for s in seeds) + " |", "|---|" + "---|" * len(seeds)]
        for name, scores in metrics["per_seed_test_macro_f1"].items():
            lines.append(f"| {name} | " + " | ".join(_f(scores[s]) for s in seeds) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", nargs="?", default="models/test_metrics.json")
    args = parser.parse_args()
    with open(args.path, encoding="utf-8") as handle:
        print(markdown_tables(json.load(handle)))


if __name__ == "__main__":
    main()
