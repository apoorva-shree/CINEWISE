"""Recommendation Insights — real user preference analytics & offline model metrics."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from client import api_request, inject_theme, render_auth_sidebar

st.set_page_config(page_title="Recommendation Insights — CINEWISE", page_icon="📊", layout="wide")
inject_theme()
user = render_auth_sidebar()

st.title("📊 Recommendation Insights")
st.caption("All metrics and charts on this page come directly from live PostgreSQL records and held-out offline evaluation reports.")

st.subheader("Your Taste Profile")
if not user:
    st.info("Sign in via the sidebar to inspect your personal genre distribution and rating patterns.")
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
                fig = px.bar(gdf, x="Count", y="Genre", orientation="h", title="Your Rated Genre Distribution", template="plotly_dark", color_discrete_sequence=["#3B82F6"])
                fig.update_layout(yaxis={"categoryorder": "total ascending"}, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(20,24,33,1)")
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.caption("Rate movies to see your genre distribution.")
        with col_r:
            if r_dist:
                rdf = pd.DataFrame({"Rating": list(r_dist.keys()), "Count": list(r_dist.values())})
                fig = px.bar(rdf, x="Rating", y="Count", title="Your Star Rating Pattern", template="plotly_dark", color_discrete_sequence=["#F59E0B"])
                fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(20,24,33,1)")
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.caption("Rate movies to see your rating distribution.")

st.divider()
st.subheader("Offline Model Evaluation (MovieLens 32M — Held-Out Test, Full Catalog, K=10)")

ok_m, metrics = api_request("GET", "/api/v1/analytics/model-metrics")
if not ok_m:
    st.error(f"Could not load model metrics: {metrics}")
    st.stop()

cfg = metrics["selected_hybrid_config"]
mode_txt = "Adaptive Tiered" if cfg.get("adaptive_mode") else "Fixed Weights"
svd_txt = f" · **SVD = {cfg.get('w_svd', 0.0)}**" if cfg.get("w_svd", 0.0) > 0 else ""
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
st.dataframe(tdf, use_container_width=True, hide_index=True)

mc1, mc2 = st.columns(2)
with mc1:
    melted = tdf.melt(id_vars="Model", value_vars=["Precision@10", "Recall@10", "NDCG@10"], var_name="Metric", value_name="Score")
    fig = px.bar(melted, x="Model", y="Score", color="Metric", barmode="group", title="Ranking Accuracy Comparison", template="plotly_dark", color_discrete_sequence=["#3B82F6", "#F59E0B", "#10B981"])
    fig.update_layout(xaxis_tickangle=-25, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(20,24,33,1)")
    st.plotly_chart(fig, use_container_width=True)
with mc2:
    fig = px.bar(tdf, x="Model", y="Catalog Coverage", title="Catalog Coverage (% of 87,585 Movies)", template="plotly_dark", color_discrete_sequence=["#E50914"])
    fig.update_layout(xaxis_tickangle=-25, yaxis_tickformat=".2%", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(20,24,33,1)")
    st.plotly_chart(fig, use_container_width=True)

paired = metrics.get("paired_bootstrap_tests")
if paired:
    with st.expander("Statistical Significance (Paired Bootstrap Tests)"):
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
        st.dataframe(pd.DataFrame(rows_p), use_container_width=True, hide_index=True)

with st.expander("Activity-Tier Breakdown (Low / Moderate / High History)"):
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
        st.dataframe(pd.DataFrame(tier_rows), use_container_width=True, hide_index=True)

if metrics.get("cold_start_validation"):
    with st.expander("Cold-Start Simulation (Validation Set)"):
        cs_df = pd.DataFrame(metrics["cold_start_validation"])[
            ["model", "precision_at_k", "recall_at_k", "ndcg_at_k", "catalog_coverage", "diversity_at_k"]
        ]
        st.dataframe(cs_df, use_container_width=True, hide_index=True)
