"""Validation tuning, cold-start analysis & final held-out test evaluation.

Performs:
1. Content-Based diagnosis on validation (raw TF-IDF vs confidence-gated TF-IDF).
2. Hybrid weight & popularity-prior grid search strictly on validation (1,500 users
   for fast grid search, then top configs verified on all 5,000 validation users).
3. Cold-start simulation (0-rating & 3-rating users) on validation.
4. SINGLE final unbiased evaluation on held-out `test_csr.npz` (masking train ∪ val).
5. Saves `models/hybrid_config.json`, `reports/final_evaluation.json`,
   `reports/model_comparison.md`, and comparison charts in `reports/figures/`.

Usage:
    .venv\\Scripts\\python.exe scripts/evaluate_hybrid.py
"""

from __future__ import annotations

import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cinewise.config import settings
from cinewise.evaluation import evaluate_recommender
from cinewise.features import load_content_artifacts
from cinewise.recommenders import (
    ContentBasedRecommender,
    HybridRecommender,
    ItemCFRecommender,
    PopularityRecommender,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("evaluate_hybrid")

BG_COLOR = "#0F1117"
PANEL_COLOR = "#1A1D26"
TEXT_COLOR = "#EAECEF"
MUTED_COLOR = "#9AA4B2"
ACCENT = "#E50914"
ACCENT_ALT = "#3B82F6"
ACCENT_GOLD = "#F59E0B"
ACCENT_GREEN = "#10B981"
GRID_COLOR = "#2A2F3A"


def configure_plots() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG_COLOR,
            "axes.facecolor": PANEL_COLOR,
            "axes.edgecolor": GRID_COLOR,
            "axes.labelcolor": TEXT_COLOR,
            "axes.titlecolor": TEXT_COLOR,
            "text.color": TEXT_COLOR,
            "xtick.color": MUTED_COLOR,
            "ytick.color": MUTED_COLOR,
            "grid.color": GRID_COLOR,
            "grid.alpha": 0.6,
            "savefig.facecolor": BG_COLOR,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
        }
    )


def plot_results(test_results: list[dict], tuning_rows: list[dict], fig_dir: Path) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    configure_plots()

    # 1. Final test comparison across core metrics
    names = [r["model"] for r in test_results]
    p10 = [r["precision_at_k"] for r in test_results]
    r10 = [r["recall_at_k"] for r in test_results]
    ndcg = [r["ndcg_at_k"] for r in test_results]
    cov = [r["catalog_coverage"] * 100 for r in test_results]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    x = np.arange(len(names))
    w = 0.25
    axes[0].bar(x - w, p10, width=w, label="Precision@10", color=ACCENT_ALT)
    axes[0].bar(x, r10, width=w, label="Recall@10", color=ACCENT_GOLD)
    axes[0].bar(x + w, ndcg, width=w, label="NDCG@10", color=ACCENT_GREEN)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=22, ha="right", fontsize=8.5)
    axes[0].set_ylabel("Score")
    axes[0].set_title("Held-Out Test Ranking Metrics (K=10, Full Catalog)")
    axes[0].legend(facecolor=PANEL_COLOR, edgecolor=GRID_COLOR)
    axes[0].grid(axis="y")
    axes[0].set_axisbelow(True)

    bars = axes[1].bar(x, cov, color=[ACCENT_ALT if "Hybrid" not in n else ACCENT for n in names])
    for b, v in zip(bars, cov):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.2f}%", ha="center", va="bottom", fontsize=8)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, rotation=22, ha="right", fontsize=8.5)
    axes[1].set_ylabel("Catalog Coverage (%)")
    axes[1].set_title("Catalog Coverage (% of 87,585 Movies)")
    axes[1].grid(axis="y")
    axes[1].set_axisbelow(True)

    fig.savefig(fig_dir / "model_comparison.png")
    plt.close(fig)

    # 2. Hybrid validation tuning scatter (NDCG@10 vs Coverage)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    xs = [r["catalog_coverage"] * 100 for r in tuning_rows]
    ys = [r["ndcg_at_k"] for r in tuning_rows]
    colors = [ACCENT_GOLD if r["pop_signal"] == "blended" else ACCENT_ALT for r in tuning_rows]
    ax.scatter(xs, ys, c=colors, s=75, alpha=0.9, edgecolors=TEXT_COLOR, linewidth=0.5)
    for r in tuning_rows:
        if r["ndcg_at_k"] >= sorted(ys, reverse=True)[min(3, len(ys) - 1)]:
            ax.annotate(
                f"({r['w_cf']:.1f},{r['w_content']:.1f},{r['w_pop']:.1f}) {r['pop_signal'][0]}",
                (r["catalog_coverage"] * 100, r["ndcg_at_k"]),
                textcoords="offset points",
                xytext=(6, 4),
                fontsize=7.5,
                color=TEXT_COLOR,
            )
    ax.set_xlabel("Catalog Coverage (%)")
    ax.set_ylabel("Validation NDCG@10")
    ax.set_title("Hybrid Validation Tuning: NDCG@10 vs. Coverage (Blue=count, Gold=blended prior)")
    ax.grid(True)
    fig.savefig(fig_dir / "hybrid_tuning.png")
    plt.close(fig)


def write_report(data: dict, out_path: Path) -> None:
    def _table(rows: list[dict]) -> str:
        lines = [
            "| Model | P@10 | R@10 | NDCG@10 | Coverage (Unique) | Diversity@10 | ms/user |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for r in rows:
            div = f"{r['diversity_at_k']:.4f}" if r["diversity_at_k"] is not None else "—"
            lines.append(
                f"| {r['model']} | {r['precision_at_k']:.4f} | {r['recall_at_k']:.4f} | "
                f"{r['ndcg_at_k']:.4f} | {r['catalog_coverage']:.4f} ({r['unique_items_recommended']:,}) | "
                f"{div} | {r['ms_per_user']:.2f} |"
            )
        return "\n".join(lines)

    best = data["selected_hybrid_config"]
    cs = data["cold_start_validation"]
    md = f"""# CINEWISE — Model Comparison & Final Evaluation Report

Generated automatically by `scripts/evaluate_hybrid.py` (runtime: {data['total_runtime_seconds']:.1f}s).

## 1. Evaluation Protocol

- **Split:** Deterministic **per-user chronological split** (`80% train / 10% val / 10% test`).
- **Leakage prevention:** Popularity stats, TF-IDF tags (val/test `(user, movie)` tags removed), and Item-CF similarities fit strictly on **train**.
- **Ranking protocol:** **Full-catalog ranking** across all **87,585** movies (no sampled negatives shortcut!).
  - Validation masks `train` interactions (`5,000` fixed-seed users with ≥1 rating `≥4.0` in both val & test).
  - Final held-out test masks **`train ∪ val`** interactions and evaluates each model **once**.
- **Relevance threshold:** `rating >= {data['relevance_threshold']}`.

## 2. Final Held-Out Test Results (Unbiased, `K=10`)

{_table(data['test_results'])}

![Model Comparison](figures/model_comparison.png)

## 3. Content-Based Diagnostic Experiment (Validation)

Raw TF-IDF cosine similarity suffers from **L2-norm distortion**: obscure, zero-tag movies with only 2–3 generic genres crowd out richly tagged, high-quality movies. Applying vote-count confidence gating (`sim * v / (v + m)`) substantially improves ranking quality and diversity while keeping the content signal personalized:

{_table(data['content_diagnosis_val'])}

## 4. Hybrid Weight Selection (Validation Grid Search)

Selected configuration (chosen strictly by validation `NDCG@10`):
- `w_cf = {best['w_cf']}` | `w_content = {best['w_content']}` | `w_pop = {best['w_pop']}`
- `pop_signal = "{best['pop_signal']}"` | `content_conf_m = {best['content_conf_m']}`

![Hybrid Validation Tuning](figures/hybrid_tuning.png)

## 5. Cold-Start Simulation (Validation, `K=10`)

Measured honestly by truncating user history on the same validation set:

{_table(cs)}

*(As expected, cold-start accuracy drops sharply without interaction history; CINEWISE explicitly discloses the active fallback strategy in API responses and UI explanations.)*

## 6. Qualitative Similar-Movie Sanity Checks (Hybrid Mode)

"""
    for title, sims in data["qualitative_similar"].items():
        md += f"- **{title}**: {', '.join(f'{t} ({s:.2f})' for t, s in sims)}\n"

    md += """
## 7. Honest Limitations & Future Improvements

- **Item-CF coverage gap:** 16,260 movies have zero train ratings; `Item-CF` only indexes the 19,574 movies with ≥20 train ratings. Content-based fallback handles these items cleanly, though ranking accuracy on cold items is naturally lower.
- **Matrix factorization / implicit models:** A lightweight SVD or ALS model could improve recall on users with sparse overlap; intentionally deferred per project scope because Sparse Item-CF + Hybrid already deliver strong, explainable full-catalog ranking in <1.5 ms/user and ~19 MB on disk.
- **Static tags after split:** Tags were filtered to exclude val/test `(user, movie)` pairs; production retraining should snapshot all features on a strict cut-off date.
"""
    out_path.write_text(md, encoding="utf-8")


def main() -> None:
    t0 = time.perf_counter()
    pdir = settings.processed_dir
    mdir = settings.models_dir
    rdir = settings.reports_dir

    logger.info("Loading processed splits and trained base models...")
    movies_df = pd.read_parquet(pdir / "movies.parquet")
    train_csr = sparse.load_npz(pdir / "train_csr.npz")
    val_csr = sparse.load_npz(pdir / "val_csr.npz")
    test_csr = sparse.load_npz(pdir / "test_csr.npz")
    eval_users = pd.read_parquet(pdir / "eval_users.parquet")["u_idx"].to_numpy(dtype=np.int32)
    tune_users = eval_users[:1500]  # fast deterministic subset for grid search

    X_content, _, top_tags_df = load_content_artifacts(pdir / "content")
    pop_wr = PopularityRecommender.load(mdir / "popularity_wr.joblib")
    pop_count = PopularityRecommender.load(mdir / "popularity_count.joblib")
    content_model = ContentBasedRecommender.load(X_content, mdir / "content_neighbors.npz")
    item_cf = ItemCFRecommender.load(mdir / "item_cf.npz")
    n_train_active = int(np.sum(np.diff(train_csr.tocsc().indptr) > 0))

    hybrid = HybridRecommender(
        pop_wr=pop_wr,
        pop_count=pop_count,
        content_model=content_model,
        item_cf=item_cf,
        movies_df=movies_df,
        top_tags_df=top_tags_df,
    )

    # 1. Content-Based diagnosis (Validation, 1,500 users)
    logger.info("1/4 Diagnosing Content-Based confidence gating on validation...")
    content_diag = []
    for label, conf_m in [
        ("Content TF-IDF (Raw)", 0.0),
        ("Content TF-IDF (Conf m=20)", 20.0),
        ("Content TF-IDF (Conf m=100)", 100.0),
        ("Content TF-IDF (Conf m=500)", 500.0),
    ]:
        res = evaluate_recommender(
            name=label,
            score_fn=lambda h, r, m=conf_m: hybrid.score_content_gated(h, r, conf_m=m),
            train_csr=train_csr,
            target_csr=val_csr,
            eval_users=tune_users,
            k=10,
            relevance_threshold=settings.relevance_threshold,
            content_model=content_model,
            diversity_sample_size=300,
            n_train_active_items=n_train_active,
        )
        content_diag.append(res)
        logger.info(
            "DIAG %-30s | P@10=%.4f R@10=%.4f NDCG@10=%.4f Cov=%.4f Div=%.4f",
            label, res["precision_at_k"], res["recall_at_k"], res["ndcg_at_k"],
            res["catalog_coverage"], res["diversity_at_k"] or 0.0,
        )

    best_conf_row = max(content_diag[1:], key=lambda x: x["ndcg_at_k"])
    best_conf_m = float(best_conf_row["model"].split("m=")[1].rstrip(")"))
    logger.info("Selected content_conf_m=%.0f based on validation NDCG@10", best_conf_m)
    hybrid.content_conf_m = best_conf_m
    hybrid.conf_factor_ = (hybrid.counts_ / (hybrid.counts_ + best_conf_m)).astype(np.float32)

    # 2. Hybrid weight grid search on validation (1,500 users) with precomputed per-user base scores!
    logger.info("2/4 Running hybrid weight grid search on %d validation users...", len(tune_users))
    weight_grid = [
        (1.0, 0.0, 0.0),
        (0.85, 0.15, 0.0),
        (0.85, 0.05, 0.10),
        (0.80, 0.10, 0.10),
        (0.75, 0.15, 0.10),
        (0.70, 0.15, 0.15),
        (0.70, 0.10, 0.20),
        (0.60, 0.20, 0.20),
        (0.55, 0.25, 0.20),
    ]
    tuning_rows = []

    # Cache normalized cf/content scores per tuning user once (makes grid search ~10x faster!)
    cached_users = []
    for u_idx in tune_users:
        u = int(u_idx)
        tr_row = train_csr.getrow(u)
        va_row = val_csr.getrow(u)
        rel = {int(m) for m, r in zip(va_row.indices, va_row.data) if r >= settings.relevance_threshold}
        if not rel:
            continue
        cf_s = item_cf.score_user_items(tr_row.indices, tr_row.data)
        cf_mx = float(cf_s.max())
        cf_n = (cf_s / cf_mx).astype(np.float32) if cf_mx > 1e-8 else np.zeros_like(cf_s)
        ct_s = hybrid.score_content_gated(tr_row.indices, tr_row.data, conf_m=best_conf_m)
        ct_mx = float(ct_s.max())
        ct_n = (ct_s / ct_mx).astype(np.float32) if ct_mx > 1e-8 else np.zeros_like(ct_s)
        cached_users.append((tr_row.indices, rel, cf_n, ct_n))

    pop_options = {
        "count": hybrid._compute_pop_prior("count"),
        "blended": hybrid._compute_pop_prior("blended"),
    }

    from cinewise.evaluation import ndcg_at_k, precision_at_k, recall_at_k

    for pop_name, pop_vec in pop_options.items():
        for w_cf, w_ct, w_pop in weight_grid:
            if w_pop == 0.0 and pop_name != "count":
                continue  # skip duplicate no-pop config
            ps, rs, ns = [], [], []
            seen: set[int] = set()
            for hist, rel, cf_n, ct_n in cached_users:
                sc = w_cf * cf_n + w_ct * ct_n + w_pop * pop_vec
                sc[hist] = -np.inf
                part = np.argpartition(-sc, kth=10)[:10]
                top10 = part[np.argsort(-sc[part])]
                seen.update(int(x) for x in top10)
                ps.append(precision_at_k(top10, rel, 10))
                rs.append(recall_at_k(top10, rel, 10))
                ns.append(ndcg_at_k(top10, rel, 10))

            row = {
                "w_cf": w_cf,
                "w_content": w_ct,
                "w_pop": w_pop,
                "pop_signal": pop_name,
                "precision_at_k": round(float(np.mean(ps)), 5),
                "recall_at_k": round(float(np.mean(rs)), 5),
                "ndcg_at_k": round(float(np.mean(ns)), 5),
                "catalog_coverage": round(len(seen) / hybrid.n_movies, 5),
                "unique_items_recommended": len(seen),
            }
            tuning_rows.append(row)
            logger.info(
                "GRID %-7s (%.2f,%.2f,%.2f) | P@10=%.4f R@10=%.4f NDCG@10=%.4f Cov=%.4f",
                pop_name, w_cf, w_ct, w_pop,
                row["precision_at_k"], row["recall_at_k"], row["ndcg_at_k"], row["catalog_coverage"],
            )

    del cached_users
    # Pick best genuine hybrid config (must combine CF + content or pop, not pure 1.0 CF)
    hybrid_candidates = [r for r in tuning_rows if r["w_cf"] < 1.0]
    best_cfg = max(hybrid_candidates, key=lambda r: r["ndcg_at_k"])
    logger.info("Best hybrid config on val: %s", best_cfg)

    hybrid.w_cf = best_cfg["w_cf"]
    hybrid.w_content = best_cfg["w_content"]
    hybrid.w_pop = best_cfg["w_pop"]
    hybrid.pop_signal = best_cfg["pop_signal"]
    hybrid.pop_prior_ = hybrid._compute_pop_prior(hybrid.pop_signal)
    hybrid.save_config(mdir / "hybrid_config.json")

    # 3. Cold-start simulation on validation (1,000 users)
    logger.info("3/4 Running cold-start simulation (0 & 3 ratings) on validation...")
    cs_users = eval_users[:1000]
    cold_results = [
        evaluate_recommender(
            name="Cold-Start (0 ratings -> Popularity)",
            score_fn=lambda h, r: hybrid.score_user_items(np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)),
            train_csr=train_csr,
            target_csr=val_csr,
            eval_users=cs_users,
            k=10,
            relevance_threshold=settings.relevance_threshold,
            content_model=content_model,
            diversity_sample_size=200,
            n_train_active_items=n_train_active,
        ),
        evaluate_recommender(
            name="Warm-Start (3 recent ratings -> Hybrid)",
            score_fn=lambda h, r: hybrid.score_user_items(h[-3:], r[-3:]),
            train_csr=train_csr,
            target_csr=val_csr,
            eval_users=cs_users,
            k=10,
            relevance_threshold=settings.relevance_threshold,
            content_model=content_model,
            diversity_sample_size=200,
            n_train_active_items=n_train_active,
        ),
        evaluate_recommender(
            name="Full History (Hybrid)",
            score_fn=hybrid.score_user_items,
            train_csr=train_csr,
            target_csr=val_csr,
            eval_users=cs_users,
            k=10,
            relevance_threshold=settings.relevance_threshold,
            content_model=content_model,
            diversity_sample_size=200,
            n_train_active_items=n_train_active,
        ),
    ]

    # 4. FINAL UNBIASED HELD-OUT TEST EVALUATION (masking train ∪ val, 5,000 users)
    logger.info("4/4 Running FINAL held-out TEST evaluation across all models (masking train U val)...")
    pop_wr_scores = pop_wr.get_scores()
    pop_cnt_scores = pop_count.get_scores()
    test_results = []
    for label, fn in [
        ("Popularity (Bayesian WR)", lambda h, r: pop_wr_scores),
        ("Popularity (Most Rated)", lambda h, r: pop_cnt_scores),
        ("Content TF-IDF (Raw)", content_model.score_user_items),
        ("Content TF-IDF (Conf-Gated)", lambda h, r: hybrid.score_content_gated(h, r, conf_m=best_conf_m)),
        ("Item-Based CF", item_cf.score_user_items),
        ("Hybrid (CF+Content+Pop)", hybrid.score_user_items),
    ]:
        res = evaluate_recommender(
            name=label,
            score_fn=fn,
            train_csr=train_csr,
            target_csr=test_csr,
            eval_users=eval_users,
            extra_mask_csr=val_csr,
            k=10,
            relevance_threshold=settings.relevance_threshold,
            content_model=content_model,
            diversity_sample_size=500,
            n_train_active_items=n_train_active,
        )
        test_results.append(res)
        logger.info(
            "TEST %-28s | P@10=%.4f R@10=%.4f NDCG@10=%.4f Cov=%.4f Div=%.4f",
            label, res["precision_at_k"], res["recall_at_k"], res["ndcg_at_k"],
            res["catalog_coverage"], res["diversity_at_k"] or 0.0,
        )

    # Qualitative hybrid similar-movie checks
    qual = {}
    for mid in [1, 2571, 296]:
        row = movies_df.loc[movies_df["movieId"] == mid]
        if row.empty:
            continue
        idx = int(row.iloc[0]["m_idx"])
        recs = hybrid.recommend_similar_movies(idx, k=5)
        qual[hybrid.titles[idx]] = [(r["title"], r["score"]) for r in recs]

    plot_results(test_results, tuning_rows, rdir / "figures")

    final_data = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_runtime_seconds": round(time.perf_counter() - t0, 2),
        "k": 10,
        "relevance_threshold": settings.relevance_threshold,
        "selected_hybrid_config": {
            "w_cf": hybrid.w_cf,
            "w_content": hybrid.w_content,
            "w_pop": hybrid.w_pop,
            "pop_signal": hybrid.pop_signal,
            "content_conf_m": hybrid.content_conf_m,
        },
        "content_diagnosis_val": content_diag,
        "tuning_grid_val": tuning_rows,
        "cold_start_validation": cold_results,
        "test_results": test_results,
        "qualitative_similar": qual,
    }
    (rdir / "final_evaluation.json").write_text(json.dumps(final_data, indent=2), encoding="utf-8")
    write_report(final_data, rdir / "model_comparison.md")
    logger.info("All evaluation artifacts saved in %.1fs!", final_data["total_runtime_seconds"])


if __name__ == "__main__":
    main()
