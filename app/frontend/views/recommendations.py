"""Dedicated Recommendations view — poster cards, signal breakdowns, filters, and live feedback."""

from __future__ import annotations

import streamlit as st

from client import (
    api_request,
    fetch_tmdb_poster,
    init_page,
    render_movie_card,
    render_section_header,
    strategy_label,
)

user = init_page("Recommendations — WATCHNEXT", "✨")
if not user:
    st.info("Please sign in to view personalized recommendations.")
    st.stop()

render_section_header(
    "Personalized Recommendations",
    "Generated live from your ratings and feedback — zero retraining per click.",
)

ctrl1, ctrl2, ctrl3, ctrl4 = st.columns([2.2, 1.4, 1.4, 1.0])
with ctrl1:
    filter_q = st.text_input("Filter titles", placeholder="Filter returned picks...")
with ctrl2:
    sort_opt = st.selectbox(
        "Sort",
        options=["score", "rating", "year", "popular"],
        format_func=lambda x: {"score": "Model Score", "rating": "Mean Rating", "year": "Release Year", "popular": "Vote Count"}[x],
    )
with ctrl3:
    genre_filter = st.text_input("Genre filter", placeholder="e.g., Sci-Fi")
with ctrl4:
    top_k = st.selectbox("Count", [10, 15, 20, 30], index=2)

with st.spinner("Computing recommendations..."):
    ok, data = api_request("GET", "/api/v1/recommendations/personalized", params={"k": top_k})

if not ok:
    st.error(f"Could not load recommendations: {data}")
    st.stop()

st.caption(
    f"Active strategy: **{strategy_label(data['strategy'])}** · "
    f"Live ratings/likes used: **{data['total_ratings_used']}**"
)

if data["total_ratings_used"] < 5:
    st.info("Rate or like at least 5 movies (or use Quick Onboarding on Home) to move from Warm-Start to full Hybrid+SVD personalization.")

items = list(data.get("items", []))
if filter_q.strip():
    fq = filter_q.strip().lower()
    items = [it for it in items if fq in it["movie"]["title"].lower()]
if genre_filter.strip():
    gf = genre_filter.strip().lower()
    items = [it for it in items if any(gf in g.lower() for g in it["movie"].get("genres", []))]

if sort_opt == "rating":
    items.sort(key=lambda x: x["movie"].get("mean_rating", 0), reverse=True)
elif sort_opt == "year":
    items.sort(key=lambda x: x["movie"].get("year") or 0, reverse=True)
elif sort_opt == "popular":
    items.sort(key=lambda x: x["movie"].get("rating_count", 0), reverse=True)
else:
    items.sort(key=lambda x: x.get("score", 0), reverse=True)

if not items:
    st.warning("No recommendations matched the current filter.")
else:
    for item in items:
        movie = item["movie"]
        c_poster, c_main, c_act = st.columns([0.9, 5.3, 1.8])
        with c_poster:
            poster = fetch_tmdb_poster(movie.get("tmdb_id"))
            if poster:
                st.image(poster, width="stretch")
            else:
                st.markdown(f'<div class="cw-poster-fallback">{movie["title_clean"][:28]}</div>', unsafe_allow_html=True)
        with c_main:
            render_movie_card(movie, explanation=item["explanation"], signals=item["signal_breakdown"])
        with c_act:
            st.caption(f"Score: **{item['score']:.3f}**")
            if st.button("View Details", key=f"rec_det_{movie['movie_id']}", width="stretch"):
                st.session_state["selected_movie_id"] = movie["movie_id"]
                st.switch_page("pages/2_Movie_Details.py")
            b1, b2 = st.columns(2)
            with b1:
                if st.button("👍", key=f"rec_like_{movie['movie_id']}", help="Like (boosts taste profile)", width="stretch"):
                    ok_fb, res_fb = api_request("POST", "/api/v1/recommendations/feedback", json_body={"movie_id": movie["movie_id"], "action": "like"})
                    if ok_fb:
                        st.toast(f"Liked {movie['title_clean']}")
                        st.rerun()
                    else:
                        st.error(res_fb)
            with b2:
                if st.button("👎", key=f"rec_dis_{movie['movie_id']}", help="Dislike (hides & adjusts profile)", width="stretch"):
                    ok_fb, res_fb = api_request("POST", "/api/v1/recommendations/feedback", json_body={"movie_id": movie["movie_id"], "action": "dislike"})
                    if ok_fb:
                        st.toast(f"Disliked {movie['title_clean']} — updating feed")
                        st.rerun()
                    else:
                        st.error(res_fb)
            if st.button("+ Watchlist", key=f"rec_wl_{movie['movie_id']}", width="stretch"):
                ok_wl, res_wl = api_request("POST", f"/api/v1/watchlist/{movie['movie_id']}")
                if ok_wl:
                    st.toast(f"Added {movie['title_clean']} to watchlist")
                else:
                    st.error(res_wl)
