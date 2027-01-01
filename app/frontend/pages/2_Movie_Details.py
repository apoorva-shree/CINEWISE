"""Movie Details & Similar Movies — cinematic backdrop, metadata, actions, poster grid."""

from __future__ import annotations

import html

import streamlit as st

from client import (
    api_request,
    fetch_tmdb_backdrop,
    fetch_tmdb_poster,
    init_page,
    render_movie_card,
    render_poster_tile,
    render_section_header,
    strategy_label,
)

user = init_page("Movie Details — WATCHNEXT", "🎞️")

default_id = int(st.session_state.get("selected_movie_id", 2571))  # Default: The Matrix (1999)
with st.expander("Jump to movie by ID", expanded=False):
    mid_input = st.number_input("Movie ID", min_value=1, value=default_id, step=1)
    if int(mid_input) != default_id:
        st.session_state["selected_movie_id"] = int(mid_input)
        st.rerun()

mid = int(st.session_state.get("selected_movie_id", 2571))
ok, movie = api_request("GET", f"/api/v1/movies/{mid}")
if not ok:
    st.error(f"Could not load movie #{mid}: {movie}")
    st.stop()

backdrop_url = fetch_tmdb_backdrop(movie.get("tmdb_id"))
bg_img = f'<img class="cw-bg-img" src="{html.escape(backdrop_url, quote=True)}" alt="" />' if backdrop_url else ""
genres_html = "".join(f'<span class="cw-badge">{html.escape(str(g))}</span>' for g in movie.get("genres", []))

st.markdown(
    f"""
    <div class="cw-hero-backdrop">
        {bg_img}
        <div class="cw-hero-inner">
            <div class="cw-hero-eyebrow">Movie #{movie['movie_id']} · {movie.get('year') or 'Year N/A'}</div>
            <div class="cw-hero-title">{html.escape(str(movie['title']))}</div>
            <div class="cw-hero-meta">{movie['mean_rating']:.2f}★ mean · {movie['weighted_rating']:.3f} weighted · {movie['rating_count']:,} ratings</div>
            <div>{genres_html}</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

col_p, col_info = st.columns([1.3, 4.7], gap="large")
with col_p:
    poster = fetch_tmdb_poster(movie.get("tmdb_id"))
    if poster:
        st.image(poster, width="stretch")
    else:
        st.markdown(
            f'<div class="cw-poster-fallback" style="height:260px;">{html.escape(str(movie["title_clean"]))}</div>',
            unsafe_allow_html=True,
        )

with col_info:
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Release Year", str(movie.get("year") or "—"))
    m2.metric("Mean Rating", f"{movie['mean_rating']:.2f}★")
    m3.metric("Weighted Rating", f"{movie['weighted_rating']:.3f}")
    m4.metric("Total Votes", f"{movie['rating_count']:,}")

    st.caption("Overview: Plot synopsis is not included in the MovieLens 32M dataset.")
    if movie.get("top_tags"):
        tags_html = "".join(f'<span class="cw-badge">{html.escape(str(t))}</span>' for t in movie["top_tags"][:14])
        st.markdown(f'<div style="margin-top:0.5rem;font-size:0.82rem;color:#A1A1AA;">Top community tags (train-filtered)</div><div class="cw-tag-row">{tags_html}</div>', unsafe_allow_html=True)

    links = []
    if movie.get("imdb_id"):
        links.append(f"[IMDb](https://www.imdb.com/title/tt{movie['imdb_id']}/)")
    if movie.get("tmdb_id"):
        links.append(f"[TMDB](https://www.themoviedb.org/movie/{movie['tmdb_id']})")
    if links:
        st.markdown("<br>External links: " + " · ".join(links), unsafe_allow_html=True)

    st.divider()
    if user:
        ac1, ac2, ac3 = st.columns([2.2, 1.2, 1.4])
        with ac1:
            current_val = float(movie["user_rating"]) if movie.get("user_rating") else 4.0
            new_rating = st.slider("Your Rating", min_value=0.5, max_value=5.0, value=current_val, step=0.5)
        with ac2:
            st.write("")
            if st.button("Save Rating", type="primary", width="stretch"):
                ok_r, res_r = api_request("POST", "/api/v1/ratings", json_body={"movie_id": movie["movie_id"], "rating": new_rating})
                if ok_r:
                    st.toast(f"Saved {new_rating:.1f}★ — recommendations updated!")
                    st.rerun()
                else:
                    st.error(res_r)
        with ac3:
            st.write("")
            if movie.get("in_watchlist"):
                if st.button("Remove Watchlist", width="stretch"):
                    ok_w, res_w = api_request("DELETE", f"/api/v1/watchlist/{movie['movie_id']}")
                    if ok_w:
                        st.toast("Removed from watchlist")
                        st.rerun()
                    else:
                        st.error(res_w)
            else:
                if st.button("+ Add Watchlist", width="stretch"):
                    ok_w, res_w = api_request("POST", f"/api/v1/watchlist/{movie['movie_id']}")
                    if ok_w:
                        st.toast("Added to watchlist")
                        st.rerun()
                    else:
                        st.error(res_w)
    else:
        st.info("Sign in to rate this movie or add it to your watchlist.")

st.divider()
ok_s, sims = api_request("GET", f"/api/v1/movies/{mid}/similar", params={"k": 10})
if not ok_s:
    st.error(f"Could not load similar movies: {sims}")
elif not sims:
    st.warning("No similar movies found.")
else:
    render_section_header(
        "Similar Movies",
        f"Strategy: {strategy_label(sims[0]['explanation']['strategy'])} · Grounded explanations from actual model signals.",
    )
    for row_start in range(0, min(len(sims), 10), 5):
        row = sims[row_start : row_start + 5]
        cols = st.columns(5)
        for col, item in zip(cols, row):
            sm = item["movie"]
            with col:
                render_poster_tile(
                    sm,
                    reason_text=item.get("explanation", {}).get("reason"),
                    score_text=f"{item.get('score', 0):.2f}",
                )
                if st.button("Open", key=f"sim_open_{sm['movie_id']}", width="stretch"):
                    st.session_state["selected_movie_id"] = sm["movie_id"]
                    st.rerun()

    with st.expander("Detailed signal breakdown (CF / Content / Popularity)"):
        for item in sims:
            render_movie_card(item["movie"], explanation=item["explanation"], signals=item["signal_breakdown"])
