"""Recommendation Insights — preserves all existing charts/metrics plus clean SaaS hierarchy."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from client import (
    PLOTLY_COLORS,
    THEME,
    api_request,
    apply_plotly_theme,
    init_page,
    render_section_header,
)

user = init_page("Recommendation Insights — WATCHNEXT", "📊")

render_section_header(
    "Insights & Analytics",
    "Live user interaction analytics and held-out offline evaluation metrics from MovieLens 32M.",
)

# --- 1. User Interaction Analysis ---
render_section_header("User Interaction Analysis", "Your live database activity and rating patterns.")
if not user:
    st.info("Sign in to inspect your personal genre distribution and rating patterns.")
else:
    ok_u, stats = api_request("GET", "/api/v1/analytics/me")
    if not ok_u:
        st.error(stats)
    else:
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Personalization Stage", stats["stage"].replace("_", " ").title())
        c2.metric("Ratings", stats["total_ratings"])
        c3.metric("Avg Rating", f"{stats['avg_rating']:.2f}★" if stats["total_ratings"] else "—")
        c4.metric("Watchlist", stats["watchlist_count"])
        c5.metric("Likes / Dislikes", f"{stats['likes_count']} / {stats['dislikes_count']}")

        g_dist = stats["genre_distribution"]
        r_dist = stats["rating_distribution"]
        col_g, col_r = st.columns(2)
        with col_g:
            if g_dist:
                gdf = pd.DataFrame({"Genre": list(g_dist.keys()), "Count": list(g_dist.values())})
                fig = px.bar(gdf, x="Count", y="Genre", orientation="h", color_discrete_sequence=[THEME["blue"]])
                apply_plotly_theme(fig, "Your Rated Genre Distribution")
                fig.update_layout(yaxis={"categoryorder": "total ascending"})
                st.plotly_chart(fig, width="stretch")
            else:
                st.caption("Rate movies to see your genre distribution.")
        with col_r:
            if r_dist:
                rdf = pd.DataFrame({"Rating": list(r_dist.keys()), "Count": list(r_dist.values())})
                fig = px.bar(rdf, x="Rating", y="Count", color_discrete_sequence=[THEME["gold"]])
                apply_plotly_theme(fig, "Your Star Rating Pattern")
                st.plotly_chart(fig, width="stretch")
            else:
                st.caption("Rate movies to see your rating distribution.")

# --- 2. Model Performance & Evaluation Metrics ---
ok_m, metrics = api_request("GET", "/api/v1/analytics/model-metrics")
if not ok_m:
    st.error(f"Could not load model metrics: {metrics}")
    st.stop()

cfg = metrics["selected_hybrid_config"]
mode_txt = "Adaptive Tiered" if cfg.get("adaptive_mode") else "Fixed Weights"
svd_txt = f" · **SVD = {cfg.get('w_svd', 0.0)}**" if cfg.get("w_svd", 0.0) > 0 else ""

render_section_header(
    "Model Performance & Evaluation Metrics",
    "Held-out test set · full 87,585-movie catalog · K = 10 · chronological 80/10/10 split.",
)
st.caption(
    f"Selected Hybrid Mode: **{mode_txt}** · "
    f"**CF = {cfg['w_cf']}** · **Confidence-Gated Content = {cfg['w_content']}** (`m={cfg['content_conf_m']:.0f}`){svd_txt} · **Pop = {cfg['w_pop']}**"
)

test_rows = metrics["test_results"]
tdf = pd.DataFrame(
    [
        {
            "Model": r["model"],
            "Precision@10": r["precision_at_k"],
            "Recall@10": r["recall_at_k"],
            "NDCG@10": r["ndcg_at_k"],
            "Hit Rate@10": r.get("hit_rate_at_k"),
            "Novelty@10": r.get("novelty_at_k"),
            "Catalog Coverage": r["catalog_coverage"],
            "Unique Items": r["unique_items_recommended"],
            "Diversity@10": r["diversity_at_k"],
            "ms/user": r["ms_per_user"],
        }
        for r in test_rows
    ]
)
st.dataframe(tdf, width="stretch", hide_index=True)

# --- 3. Model Comparison Charts ---
render_section_header("Model Comparison", "Accuracy, catalog coverage, novelty, and intra-list diversity.")
mc1, mc2 = st.columns(2)
with mc1:
    melted = tdf.melt(id_vars="Model", value_vars=["Precision@10", "Recall@10", "NDCG@10"], var_name="Metric", value_name="Score")
    fig = px.bar(melted, x="Model", y="Score", color="Metric", barmode="group", color_discrete_sequence=[PLOTLY_COLORS[1], PLOTLY_COLORS[2], PLOTLY_COLORS[3]])
    apply_plotly_theme(fig, "Ranking Accuracy Comparison")
    fig.update_layout(xaxis_tickangle=-25)
    st.plotly_chart(fig, width="stretch")
with mc2:
    fig = px.bar(tdf, x="Model", y="Catalog Coverage", color_discrete_sequence=[THEME["accent"]])
    apply_plotly_theme(fig, "Catalog Coverage (% of 87,585 Movies)")
    fig.update_layout(xaxis_tickangle=-25, yaxis_tickformat=".2%")
    st.plotly_chart(fig, width="stretch")

if tdf["Novelty@10"].notna().any() and tdf["Diversity@10"].notna().any():
    mc3, mc4 = st.columns(2)
    with mc3:
        fig = px.bar(tdf, x="Model", y="Novelty@10", color_discrete_sequence=[THEME["violet"]])
        apply_plotly_theme(fig, "Novelty@10 (Mean Self-Information)")
        fig.update_layout(xaxis_tickangle=-25)
        st.plotly_chart(fig, width="stretch")
    with mc4:
        fig = px.bar(tdf, x="Model", y="Diversity@10", color_discrete_sequence=[THEME["green"]])
        apply_plotly_theme(fig, "Intra-List Diversity@10")
        fig.update_layout(xaxis_tickangle=-25)
        st.plotly_chart(fig, width="stretch")

# --- 4. Recommendation Analysis ---
render_section_header("Recommendation Analysis", "Statistical significance, user-activity tiers, cold-start behavior, and popularity concentration.")

paired = metrics.get("paired_bootstrap_tests")
if paired:
    with st.expander("Statistical Significance (Paired Bootstrap Tests)", expanded=False):
        rows_p = []
        for comp, d in paired.items():
            for metric_name, vals in d.items():
                rows_p.append(
                    {
                        "Comparison": comp,
                        "Metric": metric_name,
                        "Mean Diff": vals["mean_diff"],
                        "95% CI Low": vals["ci_low"],
                        "95% CI High": vals["ci_high"],
                        "p-value": vals["p_value"],
                        "Win Rate (B)": vals["win_rate_b"],
                    }
                )
        st.dataframe(pd.DataFrame(rows_p), width="stretch", hide_index=True)

with st.expander("Activity-Tier Breakdown (Low / Moderate / High History)", expanded=False):
    tier_rows = []
    for r in test_rows:
        for tier_label, vals in r.get("by_activity", {}).items():
            if vals.get("n_users", 0) > 0:
                tier_rows.append(
                    {
                        "Model": r["model"],
                        "Activity Tier": tier_label,
                        "Users": vals["n_users"],
                        "P@10": vals["precision_at_k"],
                        "NDCG@10": vals["ndcg_at_k"],
                        "Hit Rate@10": vals["hit_rate_at_k"],
                        "Novelty@10": vals["novelty_at_k"],
                    }
                )
    if tier_rows:
        st.dataframe(pd.DataFrame(tier_rows), width="stretch", hide_index=True)

cov_diag_rows = []
for r in test_rows:
    cd = r.get("coverage_diagnosis")
    if cd:
        cov_diag_rows.append(
            {
                "Model": r["model"],
                "Unique Items": cd.get("unique_items"),
                "Top 10 Share": f"{cd.get('top_10_items_share', 0) * 100:.1f}%",
                "Top 50 Share": f"{cd.get('top_50_items_share', 0) * 100:.1f}%",
                "Top 100 Share": f"{cd.get('top_100_items_share', 0) * 100:.1f}%",
                "Weighted Mean Votes": cd.get("recommended_weighted_mean_votes"),
                "Unique Median Votes": cd.get("recommended_unique_median_votes"),
            }
        )
if cov_diag_rows:
    with st.expander("Coverage Concentration Diagnosis", expanded=False):
        st.dataframe(pd.DataFrame(cov_diag_rows), width="stretch", hide_index=True)

if metrics.get("cold_start_validation"):
    with st.expander("Cold-Start Simulation (Validation Set)", expanded=False):
        cs_df = pd.DataFrame(metrics["cold_start_validation"])[
            ["model", "precision_at_k", "recall_at_k", "ndcg_at_k", "catalog_coverage", "diversity_at_k"]
        ]
        st.dataframe(cs_df, width="stretch", hide_index=True)

# --- 5. Movie Catalog Insights (Honest API Gap Disclosure) ---
render_section_header("Movie Catalog Insights", "Dataset-level EDA visuals.")
st.caption(
    "Note: Dataset-level EDA statistics are generated offline in `reports/eda_summary.json` and `reports/figures/`, "
    "and are not yet exposed by a backend API endpoint. No placeholder charts are rendered here."
)
