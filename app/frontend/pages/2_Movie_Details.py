"""Movie Details & Hybrid Similar Movies page."""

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

st.set_page_config(page_title="Movie Details — CINEWISE", page_icon="🎞️", layout="wide")
inject_theme()
user = render_auth_sidebar()

st.title("🎞️ Movie Details & Similar Movies")

default_id = int(st.session_state.get("selected_movie_id", 2571))  # Default: The Matrix (1999)
mid = st.number_input("Movie ID", min_value=1, value=default_id, step=1)
if int(mid) != default_id:
    st.session_state["selected_movie_id"] = int(mid)

ok, movie = api_request("GET", f"/api/v1/movies/{int(mid)}")
if not ok:
    st.error(f"Could not load movie #{int(mid)}: {movie}")
    st.stop()

col_p, col_info = st.columns([1.4, 4.6])
with col_p:
    poster = fetch_tmdb_poster(movie.get("tmdb_id"))
    if poster:
        st.image(poster, use_container_width=True)
    else:
        st.markdown(f'<div class="cw-poster-fallback" style="height:220px;">{movie["title_clean"]}</div>', unsafe_allow_html=True)

with col_info:
    st.header(movie["title"])
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Release Year", str(movie.get("year") or "—"))
    m2.metric("Mean Rating", f"{movie['mean_rating']:.2f}★")
    m3.metric("Weighted Rating", f"{movie['weighted_rating']:.3f}")
    m4.metric("Total Votes", f"{movie['rating_count']:,}")

    if movie.get("genres"):
        st.write("**Genres:** " + " · ".join(movie["genres"]))
    if movie.get("top_tags"):
        st.write("**Top Community Tags (Train-Filtered):** " + ", ".join(movie["top_tags"][:12]))

    links = []
    if movie.get("imdb_id"):
        links.append(f"[IMDb](https://www.imdb.com/title/tt{movie['imdb_id']}/)")
    if movie.get("tmdb_id"):
        links.append(f"[TMDB](https://www.themoviedb.org/movie/{movie['tmdb_id']})")
    if links:
        st.markdown("External Links: " + " | ".join(links))

    st.divider()
    if user:
        ac1, ac2, ac3 = st.columns([2.2, 1.2, 1.4])
        with ac1:
            current_val = float(movie["user_rating"]) if movie.get("user_rating") else 4.0
            new_rating = st.slider("Your Rating", min_value=0.5, max_value=5.0, value=current_val, step=0.5)
        with ac2:
            st.write("")
            if st.button("Save Rating", type="primary", use_container_width=True):
                ok_r, res_r = api_request("POST", "/api/v1/ratings", json_body={"movie_id": movie["movie_id"], "rating": new_rating})
                if ok_r:
                    st.toast(f"Saved {new_rating:.1f}★ — recommendations updated!", icon="⭐")
                    st.rerun()
                else:
                    st.error(res_r)
        with ac3:
            st.write("")
            if movie.get("in_watchlist"):
                if st.button("Remove Watchlist", use_container_width=True):
                    ok_w, res_w = api_request("DELETE", f"/api/v1/watchlist/{movie['movie_id']}")
                    if ok_w:
                        st.toast("Removed from watchlist")
                        st.rerun()
                    else:
                        st.error(res_w)
            else:
                if st.button("+ Add Watchlist", use_container_width=True):
                    ok_w, res_w = api_request("POST", f"/api/v1/watchlist/{movie['movie_id']}")
                    if ok_w:
                        st.toast("Added to watchlist", icon="📌")
                        st.rerun()
                    else:
                        st.error(res_w)
    else:
        st.info("Sign in via the sidebar to rate this movie or add it to your watchlist.")

st.divider()
st.subheader("Similar Movies")
ok_s, sims = api_request("GET", f"/api/v1/movies/{int(mid)}/similar", params={"k": 10})
if not ok_s:
    st.error(f"Could not load similar movies: {sims}")
elif not sims:
    st.warning("No similar movies found.")
else:
    st.caption(f"Strategy: **{strategy_label(sims[0]['explanation']['strategy'])}**")
    for item in sims:
        sm = item["movie"]
        c_main, c_act = st.columns([6.0, 1.4])
        with c_main:
            render_movie_card(sm, explanation=item["explanation"], signals=item["signal_breakdown"])
        with c_act:
            if st.button("Open", key=f"sim_open_{sm['movie_id']}", use_container_width=True):
                st.session_state["selected_movie_id"] = sm["movie_id"]
                st.rerun()
