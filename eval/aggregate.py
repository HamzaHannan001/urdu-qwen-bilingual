"""Turn Stage 4 outputs into report tables, figures, the RQ1/RQ2 answers and failure candidates.

    python -m eval.aggregate --results results \
        --models sft-on-cpt sft-on-base instruct base \
        --rq2 sft-on-cpt sft-on-base \
        --rq1-models abl-u50 abl-u70 abl-u75 abl-u80 abl-u90 abl-u100 --rq1-base base

Reads (any that exist): results/ppl/*.json, results/auto_metrics.json (+ _rows.jsonl),
results/judge/pointwise.jsonl, results/judge/pairwise.jsonl, results/generations/*.jsonl.
Writes results/report_tables.md, results/failure_candidates.md, results/figs/*.png, results/summary.json.

Statistics: mean +/- 95% percentile-bootstrap CI (2,000 resamples) per task x language; RQ2 uses
a paired bootstrap over prompt-level overall judge scores plus a Wilcoxon signed-rank test.
Pairwise win rate counts a win as 1 and a tie as 0.5 over both orderings; "consistent" wins are
prompts where both orderings agree.
"""
import argparse
import json
import os
import random
import re
from collections import defaultdict

from data_prep.common import read_jsonl, write_json
from eval.judge import CRITERIA, check_judges, current_scores, write_worksheet

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]  # fixed order
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"
CELLS = ["qa-en", "qa-ur", "summarization-en", "summarization-ur", "translation-en", "translation-ur"]
CELL_LABEL = {"qa-en": "QA (en)", "qa-ur": "QA (ur)", "summarization-en": "Summ. (en)",
              "summarization-ur": "Summ. (ur)", "translation-en": "Ur→En", "translation-ur": "En→Ur"}


def bootstrap_ci(xs, n=2000, seed=0):
    if not xs:
        return None, None, None
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(xs, k=len(xs))) / len(xs) for _ in range(n))
    return sum(xs) / len(xs), means[int(0.025 * n)], means[int(0.975 * n) - 1]


def fmt_ci(xs):
    m, lo, hi = bootstrap_ci(xs)
    return "–" if m is None else f"{m:.2f} [{lo:.2f}, {hi:.2f}]"


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def load_pointwise(path, gens_dir=None):
    by_model = defaultdict(dict)
    for row in current_scores(path, gens_dir):
        by_model[row["model"]][row["id"]] = row
    return by_model


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


# --- sections ---------------------------------------------------------------
def ppl_section(res_dir, models):
    files = {os.path.basename(p)[:-5]: json.load(open(os.path.join(res_dir, "ppl", p)))
             for p in sorted(os.listdir(os.path.join(res_dir, "ppl")))} if os.path.isdir(os.path.join(res_dir, "ppl")) else {}
    if not files:
        return "", {}
    datasets = sorted({d for r in files.values() for d in r if not d.startswith("_")})
    order = [m for m in models if m in files] + sorted(m for m in files if m not in models)
    rows = [[m] + [f"{files[m][d]['ppl']:.2f} / {files[m][d]['bpb']:.3f}" if d in files[m] else "–" for d in datasets]
            for m in order]
    contexts = sorted({r[d]["context"] for r in files.values() for d in datasets if d in r})
    txt = ("## Perplexity (PPL / bits per byte, lower is better)\n\n"
           f"Strided window sizes in tokens — {', '.join(map(str, contexts))}. "
           "PPL is comparable across models (shared Qwen tokenizer); bpb is tokenizer-independent.\n\n"
           + md_table(["model"] + datasets, rows))
    return txt, files


def rq1_section(ppl, rq1_models, base, ur_key, en_key, fig_dir):
    pts = []
    for m in rq1_models:
        if m in ppl and ur_key in ppl[m] and en_key in ppl[m]:
            mt = re.search(r"u(\d+)", m)
            pts.append((int(mt.group(1)) if mt else None, m, ppl[m][ur_key]["ppl"], ppl[m][en_key]["ppl"]))
    if not pts:
        return ""
    pts.sort(key=lambda x: (x[0] is None, x[0]))
    rows = [[f"{r}%" if r is not None else "?", m, f"{u:.2f}", f"{e:.2f}"] for r, m, u, e in pts]
    ref = ppl.get(base, {})
    if ur_key in ref and en_key in ref:
        rows.insert(0, ["– (no CPT)", base, f"{ref[ur_key]['ppl']:.2f}", f"{ref[en_key]['ppl']:.2f}"])
    txt = ("## RQ1: Urdu share in CPT vs. English retention\n\n"
           + md_table(["Urdu share", "model", f"Urdu PPL ({ur_key})", f"English PPL ({en_key})"], rows)
           + "\n\nReading: the best mix lowers Urdu PPL the most for the smallest English PPL increase over the base"
             " model; per the plan, a ratio inside the 70–80% Urdu window is preferred if it is not dominated.\n")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 4.2), dpi=160)
        xs, ys = [p[2] for p in pts], [p[3] for p in pts]
        ax.plot(xs, ys, color=SERIES[0], linewidth=2, zorder=2)
        ax.scatter(xs, ys, s=64, color=SERIES[0], edgecolor="white", linewidth=2, zorder=3)
        for r, m, u, e in pts:
            ax.annotate(f"{r}% Urdu" if r is not None else m, (u, e), textcoords="offset points", xytext=(7, 5),
                        fontsize=9, color=TEXT)
        if ur_key in ref and en_key in ref:
            ax.scatter([ref[ur_key]["ppl"]], [ref[en_key]["ppl"]], s=64, marker="D", color=TEXT2,
                       edgecolor="white", linewidth=2, zorder=3)
            ax.annotate("base (no CPT)", (ref[ur_key]["ppl"], ref[en_key]["ppl"]), textcoords="offset points",
                        xytext=(7, -12), fontsize=9, color=TEXT2)
        style(ax)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_xlabel("Urdu perplexity (A1 test) — lower is better", color=TEXT, fontsize=10)
        ax.set_ylabel("English perplexity — lower is better", color=TEXT, fontsize=10)
        ax.set_title("RQ1: Urdu gain vs. English forgetting by CPT mix", color=TEXT, fontsize=11, loc="left")
        fig.tight_layout()
        path = os.path.join(fig_dir, "rq1_tradeoff.png")
        fig.savefig(path)
        plt.close(fig)
        txt += f"\n![RQ1 trade-off](figs/{os.path.basename(path)})\n"
    except ImportError:
        pass
    return txt


def judge_section(point, models, fig_dir):
    present = [m for m in models if m in point] + sorted(m for m in point if m not in models)
    if not present:
        return "", {}
    rows, stats = [], {}
    for m in present:
        rs = list(point[m].values())
        cell = {c: [r["result"]["overall"] for r in rs if f"{r['task']}-{r['expected_lang']}" == c] for c in CELLS}
        stats[m] = {"overall": bootstrap_ci([r["result"]["overall"] for r in rs]),
                    **{c: bootstrap_ci(v) for c, v in cell.items()},
                    **{k: bootstrap_ci([r["result"][k] for r in rs]) for k in CRITERIA}}
        rows.append([m, len(rs), fmt_ci([r["result"]["overall"] for r in rs])] + [fmt_ci(cell[c]) for c in CELLS])
    crit_rows = [[m] + [f"{stats[m][k][0]:.2f}" for k in CRITERIA] for m in present]
    txt = ("## LLM-as-a-judge (1–10, mean [95% bootstrap CI])\n\n"
           "Overall = mean of the four criteria. Columns are task × required response language.\n\n"
           + md_table(["model", "n", "overall"] + [CELL_LABEL[c] for c in CELLS], rows)
           + "\n\n### By criterion\n\n" + md_table(["model"] + CRITERIA, crit_rows) + "\n")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        shown = present[:4]   # <= 4 series keeps the grouped bars readable
        fig, ax = plt.subplots(figsize=(8, 4), dpi=160)
        width = 0.8 / len(shown)
        for i, m in enumerate(shown):
            xs = [j + (i - (len(shown) - 1) / 2) * width for j in range(len(CELLS))]
            means = [stats[m][c][0] or 0 for c in CELLS]
            err = [[(stats[m][c][0] or 0) - (stats[m][c][1] or 0) for c in CELLS],
                   [(stats[m][c][2] or 0) - (stats[m][c][0] or 0) for c in CELLS]]
            ax.bar(xs, means, width=width * 0.9, color=SERIES[models.index(m) if m in models else i],
                   edgecolor="white", linewidth=1, label=m, zorder=2)
            ax.errorbar(xs, means, yerr=err, fmt="none", ecolor=TEXT2, elinewidth=1, capsize=2, zorder=3)
        style(ax)
        ax.set_xticks(range(len(CELLS)))
        ax.set_xticklabels([CELL_LABEL[c] for c in CELLS])
        ax.set_ylim(0, 10)
        ax.set_ylabel("Judge score (1–10)", color=TEXT, fontsize=10)
        ax.set_title("LLM-judge overall score by task and language (95% CI)", color=TEXT, fontsize=11, loc="left")
        ax.legend(frameon=False, fontsize=9, ncol=len(shown), loc="upper left", bbox_to_anchor=(0, -0.1))
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, "judge_scores.png"))
        plt.close(fig)
        txt += "\n![Judge scores](figs/judge_scores.png)\n"
    except ImportError:
        pass
    return txt, stats


def pairwise_section(path, gens_dir=None, expected=None):
    expected = expected or {}
    by_pair = defaultdict(lambda: defaultdict(dict))
    for r in current_scores(path, gens_dir):
        by_pair[r["pair"]][r["id"]][r["order"]] = r["result"]["winner_model"]
    if not by_pair:
        return "## Pairwise preference\n\nNo current pairwise scores available.", {}
    rows, out = [], {}
    for pair, items in sorted(by_pair.items()):
        m1, m2 = pair.split(":")
        complete = [orders for orders in items.values() if orders.keys() == {"12", "21"}]
        n = len(complete)
        incomplete = max(len(items), expected.get(m1, 0), expected.get(m2, 0)) - n
        # Bootstrap independent prompts, keeping the two presentations together.
        value = {m1: 1.0, "tie": 0.5, m2: 0.0}
        pts = [(value[r["12"]] + value[r["21"]]) / 2 for r in complete]
        cons = [r["12"] for r in complete if r["12"] == r["21"]]
        flips = n - len(cons)
        m, lo, hi = bootstrap_ci(pts)
        out[pair] = {"win_rate": m, "ci": [lo, hi], "consistent_wins": cons.count(m1),
                     "consistent_losses": cons.count(m2), "consistent_ties": cons.count("tie"),
                     "order_flips": flips, "prompts": n, "incomplete": incomplete}
        rate = f"{m:.2f} [{lo:.2f}, {hi:.2f}]" if n else "–"
        rows.append([f"{m1} vs {m2}", n, incomplete, rate, cons.count(m1), cons.count(m2), cons.count("tie"), flips])
    txt = ("## Pairwise preference (complete prompts only)\n\n"
           + md_table(["comparison", "prompts", "incomplete", "win rate of first (tie = 0.5)", "consistent wins",
                       "consistent losses", "consistent ties", "order-dependent"], rows) + "\n")
    return txt, out


def rq2_section(point, auto, ppl, a_name, b_name, ur_key):
    left, right = point.get(a_name, {}), point.get(b_name, {})
    ids = sorted(left.keys() & right.keys())
    expected = max(len(left.keys() | right.keys()),
                   *(auto.get(name, {}).get("overall", {}).get("n", 0) for name in (a_name, b_name)))
    title = f"## RQ2: CPT→SFT ({a_name}) vs. direct SFT ({b_name})"
    if not ids:
        return f"{title}\n\nNo matched judge scores available.\n", {"n": 0, "expected": expected}
    diffs = [point[a_name][i]["result"]["overall"] - point[b_name][i]["result"]["overall"] for i in ids]
    m, lo, hi = bootstrap_ci(diffs, n=5000, seed=1)
    rng = random.Random(2)
    boot = [sum(rng.choices(diffs, k=len(diffs))) / len(diffs) for _ in range(5000)]
    p_boot = min(1.0, 2 * min(sum(b <= 0 for b in boot), sum(b >= 0 for b in boot)) / len(boot))
    try:
        from scipy.stats import wilcoxon
        p_w = float(wilcoxon(diffs, zero_method="zsplit").pvalue) if any(diffs) else 1.0
    except Exception:
        p_w = None
    res = {"n": len(ids), "expected": expected, "mean_diff": m, "ci": [lo, hi], "p_bootstrap": p_boot, "p_wilcoxon": p_w}
    per_lang = {}
    for lang in ("ur", "en"):
        d = [x for x, i in zip(diffs, ids) if point[a_name][i]["expected_lang"] == lang]
        per_lang[lang] = bootstrap_ci(d, seed=3)
    res["by_lang"] = per_lang
    lines = [title, "",
             f"Paired over {len(ids)} prompts, judge overall score difference ({a_name} − {b_name}):", "",
             f"- mean difference **{m:+.2f}** (95% CI [{lo:+.2f}, {hi:+.2f}]), paired-bootstrap p = {p_boot:.3f}"
             + (f", Wilcoxon p = {p_w:.3f}" if p_w is not None else ""),
             f"- Urdu-response prompts: {per_lang['ur'][0]:+.2f}" if per_lang["ur"][0] is not None else "- Urdu: –",
             f"- English-response prompts: {per_lang['en'][0]:+.2f}" if per_lang["en"][0] is not None else "- English: –"]
    extra = []
    for name in (a_name, b_name):
        o = auto.get(name, {})
        u = ppl.get(name, {}).get(ur_key, {}).get("ppl")
        extra.append([name, f"{o.get('overall', {}).get('lang_match', float('nan')):.2f}",
                      o.get("corpus_chrf", {}).get("to_en", "–"), o.get("corpus_chrf", {}).get("to_ur", "–"),
                      f"{o.get('by_cell', {}).get('summarization-ur', {}).get('rougeL', float('nan')):.3f}",
                      f"{u:.2f}" if u else "–"])
    if len(ids) < expected:
        conclusion = f"Partial coverage ({len(ids)} of {expected} prompts). Defer conclusions until scoring finishes."
    elif len(ids) < 2:
        conclusion = "One paired score is insufficient for a significance claim."
    elif p_boot < 0.05 and (lo > 0 or hi < 0):
        winner = "CPT→SFT" if lo > 0 else "direct SFT"
        conclusion = f"The paired judge scores favor {winner} at n = {len(ids)}."
    else:
        conclusion = f"The paired bootstrap found no significant difference at n = {len(ids)}."
    lines += ["", md_table(["model", "language match", "chrF++ Ur→En", "chrF++ En→Ur", "ROUGE-L (ur summ.)",
                            f"Urdu PPL ({ur_key})"], extra), "", conclusion]
    return "\n".join(lines) + "\n", res


def auto_section(auto, models):
    if not auto:
        return ""
    present = [m for m in models if m in auto] + sorted(m for m in auto if m not in models)
    rows = []
    for m in present:
        o, c = auto[m]["overall"], auto[m].get("corpus_chrf", {})
        rows.append([m, f"{o['lang_match']:.2f}", f"{o['roman_urdu']:.2f}", f"{o['repetition']:.2f}",
                     f"{o['hit_max']:.2f}", c.get("to_en", "–"), c.get("to_ur", "–"),
                     f"{auto[m]['by_cell'].get('summarization-ur', {}).get('rougeL', float('nan')):.3f}",
                     f"{auto[m]['by_cell'].get('summarization-en', {}).get('rougeL', float('nan')):.3f}"])
    return ("## Automatic metrics\n\n" + md_table(
        ["model", "language match", "Roman Urdu", "repetition", "cut off", "chrF++ Ur→En", "chrF++ En→Ur",
         "ROUGE-L ur", "ROUGE-L en"], rows) + "\n")


ARABIC_VARIANTS = re.compile("[يكة٠-٩]")  # Arabic yeh/kaf/teh marbuta, Arabic-Indic digits


def failure_candidates(res_dir, point, models, compare, per_cat):
    rows = {}
    rp = os.path.join(res_dir, "auto_metrics_rows.jsonl")
    if os.path.exists(rp):
        for r in read_jsonl(rp):
            rows[(r["model"], r["id"])] = r
    gens = {}
    for m in models:
        gp = os.path.join(res_dir, "generations", f"{m}.jsonl")
        if os.path.exists(gp):
            gens[m] = {r["id"]: r for r in read_jsonl(gp)}
    cats = defaultdict(list)
    for m, g in gens.items():
        for pid, r in g.items():
            am = rows.get((m, pid), {})
            j = point.get(m, {}).get(pid, {}).get("result", {})
            if am and (not am["lang_match"] or am["roman_urdu"]):
                cats["code-switching / wrong language"].append((m, pid, "detected " + am["detected"]))
            if am.get("repetition"):
                cats["repetition loop"].append((m, pid, ""))
            if am.get("hit_max"):
                cats["cut off at max_new_tokens"].append((m, pid, ""))
            if j and j["correctness"] <= 3:
                cat = "translation omission / error" if r["task"] == "translation" else "hallucination / wrong facts"
                cats[cat].append((m, pid, f"correctness {j['correctness']}"))
            if r["expected_lang"] == "ur" and ARABIC_VARIANTS.search(r["response"]):
                cats["script errors (Arabic letter variants / digits)"].append((m, pid, ""))
    if compare and all(c in point and c in gens for c in compare):
        a, b = compare
        for pid, ra in point[a].items():
            rb = point[b].get(pid)
            if rb and ra["expected_lang"] == "en" and ra["result"]["overall"] <= rb["result"]["overall"] - 3:
                cats[f"English forgetting ({a} much worse than {b})"].append(
                    (a, pid, f"{ra['result']['overall']:.1f} vs {rb['result']['overall']:.1f}"))
    lines = ["# Failure-case candidates", "",
             "Auto-flagged; pick 8–12 for the report and annotate the *Why* line yourself.", ""]
    for cat, items in sorted(cats.items()):
        lines += [f"## {cat} ({len(items)} flagged)", ""]
        for m, pid, note in items[:per_cat]:
            r = gens[m][pid]
            resp = r["response"] if len(r["response"]) < 700 else r["response"][:700] + " …"
            lines += [f"### {m} · {pid} {('· ' + note) if note else ''}", "", "**Prompt:** " + r["prompt"][:500], "",
                      "**Response:** " + (resp or "_(empty)_"), ""]
            if r.get("reference"):
                lines += ["**Reference:** " + r["reference"][:400], ""]
            jr = point.get(m, {}).get(pid, {}).get("result", {}).get("rationale")
            if jr:
                lines += ["**Judge:** " + jr, ""]
            lines += ["**Why (annotate):** ______", ""]
    path = os.path.join(res_dir, "failure_candidates.md")
    write_worksheet(path, lines)
    return {k: len(v) for k, v in cats.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", default="results")
    p.add_argument("--models", nargs="+", default=["sft-on-cpt", "sft-on-base", "instruct", "base"],
                   help="table order; also fixes each model's chart colour")
    p.add_argument("--rq2", nargs=2, default=["sft-on-cpt", "sft-on-base"], metavar=("CPT_SFT", "DIRECT_SFT"))
    p.add_argument("--rq1-models", nargs="*", default=[])
    p.add_argument("--rq1-base", default="base")
    p.add_argument("--ur-ppl", default="ur", help="dataset key of the Urdu PPL set")
    p.add_argument("--en-ppl", default="en_fineweb", help="dataset key of the English PPL set for RQ1")
    p.add_argument("--failures-per-category", type=int, default=6)
    a = p.parse_args()
    fig_dir = os.path.join(a.results, "figs")
    os.makedirs(fig_dir, exist_ok=True)

    auto_path = os.path.join(a.results, "auto_metrics.json")
    auto = json.load(open(auto_path, encoding="utf-8")) if os.path.exists(auto_path) else {}
    judge_dir = os.path.join(a.results, "judge")
    gens_dir = os.path.join(a.results, "generations")
    check_judges(judge_dir)
    point = load_pointwise(os.path.join(judge_dir, "pointwise.jsonl"), gens_dir)
    expected = {name: info["overall"]["n"] for name, info in auto.items()}
    missing = [name for name in a.models if not point.get(name) or len(point[name]) < expected.get(name, 0)]
    ppl_txt, ppl = ppl_section(a.results, a.models)
    rq1_txt = rq1_section(ppl, a.rq1_models, a.rq1_base, a.ur_ppl, a.en_ppl, fig_dir) if a.rq1_models else ""
    judge_txt, judge_stats = judge_section(point, a.models, fig_dir)
    if missing:
        judge_txt = "Partial pointwise coverage for " + ", ".join(missing) + ".\n\n" + judge_txt
    pair_txt, pair_stats = pairwise_section(os.path.join(judge_dir, "pairwise.jsonl"), gens_dir, expected)
    # Standalone checkpoint evaluations may omit both matched SFT arms.
    comparison = a.rq2 if set(a.rq2) <= set(a.models) else None
    rq2_txt, rq2 = rq2_section(point, auto, ppl, *comparison, a.ur_ppl) if comparison else ("", None)
    fails = failure_candidates(a.results, point, a.models, comparison, a.failures_per_category)

    parts = ["# Results tables (generated by eval/aggregate.py)", "", ppl_txt, rq1_txt, auto_section(auto, a.models),
             judge_txt, pair_txt, rq2_txt]
    with open(os.path.join(a.results, "report_tables.md"), "w", encoding="utf-8") as f:
        f.write("\n\n".join(x for x in parts if x))
    write_json(os.path.join(a.results, "summary.json"),
               {"judge": judge_stats, "pairwise": pair_stats, "rq2": rq2, "failure_counts": fails})
    print(f"wrote {a.results}/report_tables.md ({sum(fails.values())} flags), figs/")


if __name__ == "__main__":
    main()
