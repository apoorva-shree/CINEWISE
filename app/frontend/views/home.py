"""Authenticated Home page — cinematic hero, discovery shelves, and genre exploration."""

from __future__ import annotations

import html

import streamlit as st

from client import (
    api_request,
    fetch_genres,
    fetch_tmdb_backdrop,
    init_page,
    render_poster_tile,
    render_section_header,
    strategy_label,
)

user = init_page("Home — WATCHNEXT", "🎬")
if not user:
    st.info("Please sign in on the main WATCHNEXT page.")
    st.stop()

ok_h, health = api_request("GET", "/health")
if not ok_h:
    st.error(f"Backend unavailable: {health}")
    st.stop()

with st.spinner("Loading your movie home..."):
    ok_rec, rec_data = api_request("GET", "/api/v1/recommendations/personalized", params={"k": 10})
    ok_pop, pop_items = api_request("GET", "/api/v1/recommendations/popular", params={"k": 10, "strategy": "weighted_rating"})

if not ok_rec:
    st.error(f"Could not load personalized recommendations: {rec_data}")
    st.stop()

rec_items = rec_data.get("items", [])
active_strat = strategy_label(rec_data.get("strategy", ""))
n_used = int(rec_data.get("total_ratings_used", 0))

# --- 1. Featured Hero Section (uses top real recommended or popular movie) ---
hero_entry = rec_items[0] if rec_items else (pop_items[0] if (ok_pop and pop_items) else None)
if hero_entry:
    hm = hero_entry["movie"]
    h_exp = hero_entry.get("explanation", {})
    h_title = html.escape(str(hm["title"]))
    h_year = str(hm.get("year") or "—")
    h_genres = " · ".join(html.escape(str(g)) for g in hm.get("genres", [])[:4]) or "Film"
    h_reason = html.escape(str(h_exp.get("reason", "")))
    backdrop = fetch_tmdb_backdrop(hm.get("tmdb_id"))
    bg_img = f'<img class="cw-bg-img" src="{html.escape(backdrop, quote=True)}" alt="" />' if backdrop else ""

    st.markdown(
        f"""
        <div class="cw-hero-backdrop">
            {bg_img}
            <div class="cw-hero-inner">
                <div class="cw-hero-eyebrow">Featured Pick · {html.escape(active_strat)}</div>
                <div class="cw-hero-title">{h_title}</div>
                <div class="cw-hero-meta">{h_year} · {hm['mean_rating']:.1f}★ ({hm['rating_count']:,} votes) · {h_genres}</div>
                <div style="color:#D4D4D8;font-size:0.9rem;line-height:1.45;">{h_reason}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    ha1, ha2, ha3, _ = st.columns([1.4, 1.4, 1.6, 5.6])
    with ha1:
        if st.button("View Details", key="hero_det", type="primary", width="stretch"):
            st.session_state["selected_movie_id"] = hm["movie_id"]
            st.switch_page("pages/2_Movie_Details.py")
    with ha2:
        if st.button("+ Watchlist", key="hero_wl", width="stretch"):
            ok_wl, res_wl = api_request("POST", f"/api/v1/watchlist/{hm['movie_id']}")
            if ok_wl:
                st.toast(f"Added {hm['title_clean']} to watchlist")
            else:
                st.error(res_wl)
    with ha3:
        if st.button("All Recommendations", key="hero_all_recs", width="stretch"):
            st.switch_page("views/recommendations.py")

# --- Onboarding for new / sparse users (<5 ratings) ---
if n_used < 5:
    with st.expander("Quick Onboarding — Pick 5–10 movies you love to personalize faster", expanded=(n_used == 0)):
        st.caption("Select movies you've enjoyed. We'll build your initial taste profile immediately using genres, tags, and collaborative signals.")
        ok_pool, pool_items = api_request("GET", "/api/v1/recommendations/popular", params={"k": 40, "strategy": "count"})
        if ok_pool and pool_items:
            options_map = {item["movie"]["title"]: item["movie"]["movie_id"] for item in pool_items}
            picked_titles = st.multiselect(
                "Pick 5–10 favorites",
                options=list(options_map.keys()),
                max_selections=10,
                key="home_onboarding_movies",
            )
            if st.button("Build My Taste Profile", type="primary", disabled=(len(picked_titles) == 0)):
                selected_ids = [options_map[t] for t in picked_titles]
                ok_ob, _ = api_request("POST", "/api/v1/recommendations/onboarding", json_body={"movie_ids": selected_ids, "k": 15})
                if ok_ob:
                    st.toast(f"Saved {len(selected_ids)} favorites — refreshing recommendations!")
                    st.rerun()
                else:
                    st.error("Could not save onboarding selections.")

# --- 2. Recommended For You shelf ---
render_section_header(
    "Recommended For You",
    f"Active engine: {active_strat} · {n_used} live ratings/likes used",
)
if rec_items:
    cols = st.columns(5)
    for col, item in zip(cols, rec_items[:5]):
        mv = item["movie"]
        with col:
            render_poster_tile(
                mv,
                reason_text=item.get("explanation", {}).get("reason"),
                score_text=f"{item.get('score', 0):.2f}",
            )
            if st.button("Open", key=f"home_rec_{mv['movie_id']}", width="stretch"):
                st.session_state["selected_movie_id"] = mv["movie_id"]
                st.switch_page("pages/2_Movie_Details.py")
else:
    st.info("Rate a few movies to unlock personalized recommendations.")

# --- 3. Popular Movies shelf ---
if ok_pop and pop_items:
    render_section_header("Critically Acclaimed & Popular", "Ranked by Bayesian weighted rating (m = 1,000).")
    cols = st.columns(5)
    for col, item in zip(cols, pop_items[:5]):
        mv = item["movie"]
        with col:
            render_poster_tile(mv, badge_text=f"WR {mv['weighted_rating']:.2f}")
            if st.button("Open", key=f"home_pop_{mv['movie_id']}", width="stretch"):
                st.session_state["selected_movie_id"] = mv["movie_id"]
                st.switch_page("pages/2_Movie_Details.py")

# --- 4. Similar to Movies You Like (real user top rating -> /similar) ---
ok_rat, user_ratings = api_request("GET", "/api/v1/ratings")
if ok_rat and user_ratings:
    top_rated = max(user_ratings, key=lambda r: float(r["rating"]))
    seed_m = top_rated["movie"]
    ok_sim, sim_items = api_request("GET", f"/api/v1/movies/{seed_m['movie_id']}/similar", params={"k": 5})
    if ok_sim and sim_items:
        render_section_header(
            f"Because You Rated {seed_m['title_clean']} ({top_rated['rating']:.1f}★)",
            "Hybrid similar-movie shelf (Item-CF + TF-IDF Content).",
        )
        cols = st.columns(5)
        for col, item in zip(cols, sim_items[:5]):
            mv = item["movie"]
            with col:
                render_poster_tile(mv, reason_text=item.get("explanation", {}).get("reason"))
                if st.button("Open", key=f"home_sim_{mv['movie_id']}", width="stretch"):
                    st.session_state["selected_movie_id"] = mv["movie_id"]
                    st.switch_page("pages/2_Movie_Details.py")

# --- 5. Explore by Genre ---
render_section_header("Explore by Genre", "Jump straight into the catalog filtered by genre.")
genres = fetch_genres()[:12]
g_cols = st.columns(6)
for i, g in enumerate(genres):
    with g_cols[i % 6]:
        if st.button(g, key=f"home_genre_{g}", width="stretch"):
            st.session_state["discover_genre"] = g
            st.switch_page("pages/1_Discover_Movies.py")

# --- 6. From Your Watchlist (if any unwatched items exist) ---
ok_wl, wl_items = api_request("GET", "/api/v1/watchlist", params={"watched": False})
if ok_wl and wl_items:
    render_section_header("Up Next on Your Watchlist", "Saved movies you haven't marked watched yet.")
    cols = st.columns(5)
    for col, entry in zip(cols, wl_items[:5]):
        mv = entry["movie"]
        with col:
            render_poster_tile(mv, badge_text="Watchlist")
            if st.button("Open", key=f"home_wl_{mv['movie_id']}", width="stretch"):
                st.session_state["selected_movie_id"] = mv["movie_id"]
                st.switch_page("pages/2_Movie_Details.py")
