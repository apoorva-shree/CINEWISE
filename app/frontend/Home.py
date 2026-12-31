"""CINEWISE Home / Personalized Recommendations (Streamlit entrypoint)."""

from __future__ import annotations

import streamlit as st

from client import (
    api_request,
    fetch_tmdb_poster,
    inject_theme,
    render_auth_sidebar,
    render_movie_card,
    strategy_label,
)

st.set_page_config(
    page_title="CINEWISE — Personalized Movie Recommendations",
    page_icon="🎬",
    layout="wide",
)
inject_theme()
user = render_auth_sidebar()

st.markdown(
    """
    <div class="cw-hero">
        <h1>🎬 CINEWISE</h1>
        <p>Hybrid ML recommendations combining Item-Based Collaborative Filtering and confidence-gated TF-IDF content features across 87,585 MovieLens movies.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Backend health check indicator
ok_h, health = api_request("GET", "/health")
if not ok_h:
    st.error(f"Backend unavailable: {health}")
    st.stop()

if user:
    c_top1, c_top2 = st.columns([3, 1])
    with c_top1:
        st.subheader("Recommended For You")
    with c_top2:
        top_k = st.selectbox("Results", [10, 15, 20, 30], index=1, label_visibility="collapsed")

    with st.spinner("Computing personalized recommendations..."):
        ok, data = api_request("GET", "/api/v1/recommendations/personalized", params={"k": top_k})

    if not ok:
        st.error(f"Could not load recommendations: {data}")
        st.stop()

    strat = strategy_label(data["strategy"])
    st.caption(
        f"Active engine: **{strat}** · Live ratings/likes used: **{data['total_ratings_used']}** "
        f"(updates immediately on new ratings or feedback — no full retraining needed)."
    )

    if data["total_ratings_used"] < 5:
        with st.expander("✨ Quick Onboarding — Pick 5–10 movies you love to personalize faster", expanded=(data["total_ratings_used"] == 0)):
            st.caption("Select movies you've enjoyed. We'll build your initial taste profile immediately using genres, tags, and collaborative signals.")
            ok_pop, pop_pool = api_request("GET", "/api/v1/recommendations/popular", params={"k": 40, "strategy": "count"})
            if ok_pop and pop_pool:
                options_map = {item["movie"]["title"]: item["movie"]["movie_id"] for item in pop_pool}
                picked_titles = st.multiselect(
                    "Pick 5–10 favorites",
                    options=list(options_map.keys()),
                    max_selections=10,
                    key="onboarding_movies",
                )
                if st.button("Build My Taste Profile", type="primary", disabled=(len(picked_titles) == 0)):
                    selected_ids = [options_map[t] for t in picked_titles]
                    ok_ob, _ = api_request(
                        "POST",
                        "/api/v1/recommendations/onboarding",
                        json_body={"movie_ids": selected_ids, "k": top_k},
                    )
                    if ok_ob:
                        st.toast(f"Saved {len(selected_ids)} favorites — refreshing recommendations!", icon="🎬")
                        st.rerun()
                    else:
                        st.error("Could not save onboarding selections.")

    for item in data["items"]:
        movie = item["movie"]
        col_poster, col_main, col_actions = st.columns([1.0, 5.2, 1.8])
        with col_poster:
            poster = fetch_tmdb_poster(movie.get("tmdb_id"))
            if poster:
                st.image(poster, use_container_width=True)
            else:
                st.markdown(f'<div class="cw-poster-fallback">{movie["title_clean"][:28]}</div>', unsafe_allow_html=True)

        with col_main:
            render_movie_card(movie, explanation=item["explanation"], signals=item["signal_breakdown"])

        with col_actions:
            if st.button("View Details", key=f"det_{movie['movie_id']}", use_container_width=True):
                st.session_state["selected_movie_id"] = movie["movie_id"]
                st.switch_page("pages/2_Movie_Details.py")

            b1, b2 = st.columns(2)
            with b1:
                if st.button("👍", key=f"like_{movie['movie_id']}", help="Like (boosts taste profile)", use_container_width=True):
                    ok_fb, res_fb = api_request("POST", "/api/v1/recommendations/feedback", json_body={"movie_id": movie["movie_id"], "action": "like"})
                    if ok_fb:
                        st.toast(f"Liked {movie['title_clean']}", icon="👍")
                        st.rerun()
                    else:
                        st.error(res_fb)
            with b2:
                if st.button("👎", key=f"dis_{movie['movie_id']}", help="Dislike (hides & adjusts profile)", use_container_width=True):
                    ok_fb, res_fb = api_request("POST", "/api/v1/recommendations/feedback", json_body={"movie_id": movie["movie_id"], "action": "dislike"})
                    if ok_fb:
                        st.toast(f"Disliked {movie['title_clean']} — updating feed", icon="👎")
                        st.rerun()
                    else:
                        st.error(res_fb)

            if st.button("+ Watchlist", key=f"wl_{movie['movie_id']}", use_container_width=True):
                ok_wl, res_wl = api_request("POST", f"/api/v1/watchlist/{movie['movie_id']}")
                if ok_wl:
                    st.toast(f"Added {movie['title_clean']} to watchlist", icon="📌")
                else:
                    st.error(res_wl)

else:
    st.info("Sign in or register in the left sidebar for personalized recommendations. Meanwhile, explore top acclaimed picks below!")
    col_a, col_b = st.columns([2, 1])
    with col_a:
        st.subheader("Critically Acclaimed & Popular")
    with col_b:
        pop_strat = st.selectbox(
            "Ranking Strategy",
            options=["weighted_rating", "count"],
            format_func=lambda x: "Bayesian Weighted Rating" if x == "weighted_rating" else "Most Rated",
            label_visibility="collapsed",
        )

    ok, pop_items = api_request("GET", "/api/v1/recommendations/popular", params={"k": 15, "strategy": pop_strat})
    if not ok:
        st.error(f"Could not fetch popular movies: {pop_items}")
        st.stop()

    for item in pop_items:
        movie = item["movie"]
        col_main, col_act = st.columns([6.0, 1.4])
        with col_main:
            render_movie_card(movie, explanation=item["explanation"])
        with col_act:
            if st.button("View Details", key=f"pop_det_{movie['movie_id']}", use_container_width=True):
                st.session_state["selected_movie_id"] = movie["movie_id"]
                st.switch_page("pages/2_Movie_Details.py")
