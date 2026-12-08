"""Step 9: paper figures (PDF for LaTeX + PNG for quick viewing).

  fig1_efsearch_accuracy  strict@5 vs HNSW efSearch: search only / + reranker alone / + score fusion
                          (pool 10), with exact search and exact + fusion as reference lines
  fig2_hnsw_sweep         (a) ANN recall vs efSearch for several pool sizes
                          (b) single-query search latency vs efSearch, with exact search for reference
  fig3_pool_size          strict@5 vs reranking pool size on exact-search pools:
                          (a) MiniLM, all questions  (b) bge-reranker-base, eval questions
  fig4_llm_answers        Llama exact match / F1 difference vs exact search, paired CIs
                          (only if answer.py has finished)
  fig5_accuracy_latency   strict@5 vs latency for every configuration, with the Pareto frontier

Reads the files written by summarize.py, hnsw_search.py and answer.py. Uses only numpy + matplotlib.

Usage:
  pip install matplotlib
  python scripts/make_figures.py
Outputs: figures/*.pdf and figures/*.png
"""
import argparse
import ast
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Validated categorical palette (fixed order) + text inks. Marker shapes and line styles
# give every series a second, non-color cue so the figures also read in grayscale print.
C = {"blue": "#257de0", "orange": "#f47230", "aqua": "#00b894", "yellow": "#f2a600"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "lines.linewidth": 1.6, "lines.markersize": 5, "legend.frameon": False,
    "savefig.dpi": 300, "font.family": "serif",
})
TEXTWIDTH = 5.5  # inches, NeurIPS text width


def read_summary(path):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            for k in ("strict@5_ci", "answer@5_ci", "d_ci"):
                r[k] = ast.literal_eval(r[k]) if r.get(k) else None
            for k in ("search_ms", "rerank_ms", "total_ms", "strict@1", "strict@5", "answer@5", "d_strict5_vs_exact"):
                r[k] = float(r[k]) if r.get(k) not in ("", None) else None
            r["ef_search"] = int(float(r["ef_search"] or 0))
            r["pool"] = int(float(r["pool"] or 0))
            rows.append(r)
    return rows


def pick(rows, ef=None, kind="", pool=0, reranker=None):
    for r in rows:
        if r["ef_search"] == (ef or 0) and r["kind"] == kind and r["pool"] == pool and \
                (reranker is None or r["reranker"] == reranker):
            return r
    return None


def err(r, key="strict@5"):
    lo, hi = r[f"{key}_ci"]
    return [[100 * (r[key] - lo)], [100 * (hi - r[key])]]


def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out / name}.pdf / .png")


def fig1(rows, out):
    """Strict@5 vs efSearch: search only / + reranker alone / + fusion (pool 10), exact search as reference lines."""
    efs = sorted({r["ef_search"] for r in rows if r["ef_search"]})
    fig, ax = plt.subplots(figsize=(TEXTWIDTH, 2.9))
    ex, exf = pick(rows), pick(rows, None, "fuse", 10)
    ax.axhspan(100 * ex["strict@5_ci"][0], 100 * ex["strict@5_ci"][1], color=INK2, alpha=0.08, lw=0)
    ax.axhline(100 * ex["strict@5"], color=INK2, lw=0.9, ls=":")
    ax.axhline(100 * exf["strict@5"], color=C["aqua"], lw=0.9, ls=":")
    ax.text(efs[0] * 0.92, 100 * ex["strict@5"] + 0.2, f"exact search ({100 * ex['strict@5']:.1f}%)", fontsize=6.5,
            color=INK2, ha="left", va="bottom")
    ax.text(efs[0] * 0.92, 100 * exf["strict@5"] + 0.2, f"exact + fusion 10 ({100 * exf['strict@5']:.1f}%)",
            fontsize=6.5, color=INK2, ha="left", va="bottom")
    for label, kind, col, mk, ls in [("HNSW, search only", "", C["blue"], "o", "-"),
                                     ("HNSW + MiniLM rerank (pool 10)", "rr", C["orange"], "s", "--"),
                                     ("HNSW + score fusion (pool 10)", "fuse", C["aqua"], "^", "-")]:
        pts = [p for p in (pick(rows, ef, kind, 10 if kind else 0) for ef in efs) if p]
        xs = [p["ef_search"] for p in pts]
        ys = [100 * p["strict@5"] for p in pts]
        lo = [100 * p["strict@5_ci"][0] for p in pts]
        hi = [100 * p["strict@5_ci"][1] for p in pts]
        ax.fill_between(xs, lo, hi, color=col, alpha=0.12, lw=0)
        ax.plot(xs, ys, color=col, marker=mk, ls=ls, label=label, markeredgecolor="white", markeredgewidth=0.6)
        ax.annotate(label.replace("HNSW + ", "+ ").replace("HNSW, ", ""), (xs[-1], ys[-1]), xytext=(5, 0),
                    textcoords="offset points", fontsize=6.5, va="center", color=INK)
    ax.set_xscale("log", base=2)
    ax.set_xticks(efs, [str(e) for e in efs])
    ax.minorticks_off()
    ax.set_xlim(efs[0] * 0.85, efs[-1] * 4.2)
    ax.set_xlabel("HNSW efSearch")
    ax.set_ylabel("Strict gold hit@5 (%)")
    ax.legend(loc="lower right", handlelength=2.6, bbox_to_anchor=(0.80, 0.0))
    save(fig, out, "fig1_efsearch_accuracy")


def fig5(rows, out):
    """Accuracy-latency trade-off over every configuration, with the Pareto frontier."""
    def lat(r):
        return (r["search_ms"] or 0) + (r["rerank_ms"] or 0)
    groups = [("search only", "", C["blue"], "o"), ("+ MiniLM rerank", "rr", C["orange"], "s"),
              ("+ score fusion", "fuse", C["aqua"], "^")]
    fig, ax = plt.subplots(figsize=(TEXTWIDTH, 2.9))
    for label, kind, col, mk in groups:
        pts = [r for r in rows if r["kind"] == kind and r["reranker"] in ("", "MiniLM")]
        hn = [r for r in pts if r["ef_search"]]
        exs = [r for r in pts if not r["ef_search"]]
        ax.scatter([lat(r) for r in hn], [100 * r["strict@5"] for r in hn], color=col, marker=mk, s=18,
                   edgecolor="white", linewidth=0.5, label=f"HNSW {label}", zorder=3)
        ax.scatter([lat(r) for r in exs], [100 * r["strict@5"] for r in exs], color=col, marker="D", s=26,
                   edgecolor=INK, linewidth=0.7, zorder=4)
    allp = sorted([r for r in rows if r["reranker"] in ("", "MiniLM")], key=lat)
    front, best = [], -1
    for r in allp:
        if r["strict@5"] > best:
            front.append(r)
            best = r["strict@5"]
    ax.step([lat(r) for r in front], [100 * r["strict@5"] for r in front], where="post", color=INK, lw=0.9,
            label="Pareto frontier", zorder=2)
    ex = pick(rows)
    ax.axhline(100 * ex["strict@5"], color=INK2, lw=0.8, ls=":", zorder=1)
    for r, text, (dx, dy), ha in [(pick(rows, 10), "ef=10", (6, 2), "left"),
                                  (pick(rows, 512), "ef=512", (0, 6), "center"),
                                  (ex, "exact", (6, -8), "left"),
                                  (pick(rows, 64, "fuse", 10), "ef=64 + fusion 10", (-14, 10), "right"),
                                  (pick(rows, None, "fuse", 200), "exact + fusion 200", (-4, 7), "right")]:
        if r:
            ax.annotate(text, (lat(r), 100 * r["strict@5"]), xytext=(dx, dy), textcoords="offset points",
                        fontsize=6.5, ha=ha, color=INK,
                        arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5, shrinkA=0, shrinkB=2))
    ax.set_xscale("log")
    ax.set_xlabel("Latency per question (ms, log): search on 1 CPU thread + reranking on Apple GPU")
    ax.set_ylabel("Strict gold hit@5 (%)")
    from matplotlib.lines import Line2D
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Line2D([], [], marker="D", ls="", color="white", markeredgecolor=INK, markersize=5))
    labels.append("exact-search pool (any method)")
    ax.legend(handles, labels, loc="upper left", fontsize=6.5)
    save(fig, out, "fig5_accuracy_latency")


def fig2(hnsw, out):
    sweep = hnsw["sweep"]
    efs = [s["ef_search"] for s in sweep]
    fig, (a, b) = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.3))
    for (n, col, mk) in [(5, C["blue"], "o"), (20, C["orange"], "s"), (50, C["aqua"], "^"), (200, C["yellow"], "D")]:
        pts = [(s["ef_search"], s[f"ann_recall@{n}"]) for s in sweep if f"ann_recall@{n}" in s]
        if pts:
            xs, ys = zip(*pts)
            a.plot(xs, ys, color=col, marker=mk, label=f"top-{n}", markeredgecolor="white", markeredgewidth=0.5)
    a.set_xscale("log", base=2)
    a.set_xticks(efs, [str(e) for e in efs])
    a.minorticks_off()
    a.set_xlabel("efSearch")
    a.set_ylabel("ANN recall vs exact search")
    a.set_title("(a) Overlap with exact search's top-N")
    a.legend(loc="lower right")
    a.set_xlim(efs[0] / 1.25, efs[-1] * 1.25)

    lat = [s["single_query_ms_median"] for s in sweep]
    b.plot(efs, lat, color=C["blue"], marker="o", markeredgecolor="white", markeredgewidth=0.5)
    ex = hnsw["exact_single_query_ms"]["k200"]["median"]
    b.axhline(ex, color=INK2, ls=":", lw=0.9)
    b.text(efs[0], ex * 1.15, f"exact search: {ex:.1f} ms", fontsize=6.5, color=INK2)
    b.set_xscale("log", base=2)
    b.set_yscale("log")
    b.set_xticks(efs, [str(e) for e in efs])
    b.minorticks_off()
    b.set_xlabel("efSearch")
    b.set_ylabel("Median latency per question (ms, log)")
    b.set_title("(b) Search time, 1 CPU thread")
    fig.tight_layout(w_pad=2)
    save(fig, out, "fig2_hnsw_sweep")


def fig3(rows_all, rows_eval, out):
    panels = [(rows_all, "MiniLM", "(a) MiniLM-L6, all 6,515 questions")]
    if rows_eval and any(r["reranker"] == "bge-reranker-base" for r in rows_eval):
        panels.append((rows_eval, "bge-reranker-base", "(b) bge-reranker-base, 1,000 eval questions"))
    fig, axes = plt.subplots(1, len(panels), figsize=(TEXTWIDTH, 2.4), sharey=True, squeeze=False)
    for ax, (rows, rr, title) in zip(axes[0], panels):
        base = pick(rows)
        ax.axhline(100 * base["strict@5"], color=INK2, ls=":", lw=0.9)
        ax.text(0.03, 0.05, "dotted line: exact search,\nno reranking", transform=ax.transAxes,
                fontsize=6.5, color=INK2, ha="left", va="bottom")
        for kind, label, col, mk, ls in [("rr", "reranker alone", C["orange"], "s", "--"),
                                         ("fuse", "score fusion", C["aqua"], "^", "-")]:
            pts = sorted([r for r in rows if r["ef_search"] == 0 and r["kind"] == kind and r["reranker"] == rr],
                         key=lambda r: r["pool"])
            if not pts:
                continue
            xs = [p["pool"] for p in pts]
            ys = [100 * p["strict@5"] for p in pts]
            lo = [100 * p["strict@5_ci"][0] for p in pts]
            hi = [100 * p["strict@5_ci"][1] for p in pts]
            ax.fill_between(xs, lo, hi, color=col, alpha=0.15, lw=0)
            ax.plot(xs, ys, color=col, marker=mk, ls=ls, label=label, markeredgecolor="white", markeredgewidth=0.5)
            ax.annotate(label, (xs[-1], ys[-1]), xytext=(4, 0), textcoords="offset points",
                        fontsize=6.5, va="center", color=INK)
        ax.set_xscale("log")
        ax.set_xticks([10, 20, 50, 100, 200], ["10", "20", "50", "100", "200"])
        ax.minorticks_off()
        ax.set_xlim(8, 520)
        ax.set_xlabel("Reranking pool size N")
        ax.set_title(title)
    axes[0][0].set_ylabel("Strict gold hit@5 (%)")
    fig.tight_layout(w_pad=1.5)
    save(fig, out, "fig3_pool_size")


def fig4(llm, out):
    """Paired difference vs exact search (first row), so the CIs show what is and isn't significant."""
    base, rows = llm["rows"][0], llm["rows"][1:]
    nice = {"exact_top200_rows": "Exact", "exact_top200_fuse20_rows": "Exact + fusion 20",
            "hnsw_M32_efc200_ef10_rows": "HNSW ef=10", "hnsw_M32_efc200_ef32_fuse10_rows": "HNSW ef=32 + fusion 10",
            "hnsw_M32_efc200_ef64_fuse10_rows": "HNSW ef=64 + fusion 10",
            "hnsw_M32_efc200_ef128_fuse20_rows": "HNSW ef=128 + fusion 20",
            "exact_top200_rr50_rows": "Exact + MiniLM rerank 50"}
    labels = [nice.get(r["config"], r["config"]) for r in rows]
    y = np.arange(len(rows))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH, 0.3 * len(rows) + 1.0), sharey=True)
    for ax, key, title, col in [(axes[0], "EM", "Δ exact match (points)", C["blue"]),
                                (axes[1], "F1", "Δ F1 (points)", C["orange"])]:
        d = np.array([100 * r[f"d{key}_vs_base"] for r in rows])
        lo = np.array([100 * r[f"d{key}_ci"][0] for r in rows])
        hi = np.array([100 * r[f"d{key}_ci"][1] for r in rows])
        sig = (lo > 0) | (hi < 0)
        ax.axvline(0, color=INK2, ls=":", lw=0.9)
        ax.errorbar(d, y, xerr=[d - lo, hi - d], fmt="none", ecolor=col, elinewidth=1.0, capsize=0)
        ax.scatter(d[sig], y[sig], s=28, color=col, edgecolor=col, zorder=3)
        ax.scatter(d[~sig], y[~sig], s=28, color="white", edgecolor=col, linewidth=1.2, zorder=3)
        for di, yi in zip(d, y):
            ax.annotate(f"{di:+.1f}".replace("-", "\u2212"), (di, yi), xytext=(0, 5), textcoords="offset points", fontsize=6,
                        ha="center", color=INK)
        ax.set_title(f"{title}\n(exact search: {100 * base[key]:.1f}%)")
        ax.grid(axis="y", visible=False)
        m = max(abs(lo).max(), abs(hi).max()) * 1.15
        ax.set_xlim(-m, m)
    axes[0].set_yticks(y, labels)
    from matplotlib.lines import Line2D
    fig.legend([Line2D([], [], marker="o", ls="", color=INK2, markersize=5),
                Line2D([], [], marker="o", ls="", color=INK2, markerfacecolor="white", markersize=5)],
               ["filled: significant (95% CI excludes 0)", "hollow: not significant"],
               loc="lower center", ncol=2, fontsize=6.5, bbox_to_anchor=(0.55, 0.0))
    fig.suptitle(f"Llama 3.1 8B answers vs exact search, {llm['n_questions']:,} questions, top-5 passages "
                 "(paired 95% bootstrap CIs)", fontsize=7.5, y=1.0)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, out, "fig4_llm_answers")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res_dir", default="data/results/bge-small-en-v1.5")
    ap.add_argument("--hnsw", default="hnsw_M32_efc200")
    ap.add_argument("--out", default="figures")
    args = ap.parse_args()
    res, out = Path(args.res_dir), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows_all = read_summary(res / "summary_table_all.csv")
    eval_csv = res / "summary_table_eval.csv"
    rows_eval = read_summary(eval_csv) if eval_csv.exists() else None
    hnsw = json.loads((res / f"{args.hnsw}_summary.json").read_text())

    fig1(rows_all, out)
    fig5(rows_all, out)
    fig2(hnsw, out)
    fig3(rows_all, rows_eval, out)
    llm_file = res / "llm" / "llm_summary.json"
    if llm_file.exists() and json.loads(llm_file.read_text())["n_questions"] >= 1000:
        fig4(json.loads(llm_file.read_text()), out)
    else:
        print("skipping fig4: run answer.py on all 1,000 eval questions first")


if __name__ == "__main__":
    main()
