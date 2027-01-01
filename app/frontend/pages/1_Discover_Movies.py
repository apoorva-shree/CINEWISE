"""Discover Movies — Letterboxd-style poster grid with live search, filters, and pagination."""

from __future__ import annotations

import streamlit as st

from client import (
    api_request,
    fetch_genres,
    init_page,
    render_poster_tile,
    render_section_header,
)

user = init_page("Discover Movies — CINEWISE", "🔍")

render_section_header(
    "Discover Movies",
    "Search and filter all 87,585 MovieLens catalog entries.",
)

all_genres = ["All"] + fetch_genres()
preset_genre = st.session_state.pop("discover_genre", None)
default_genre_idx = all_genres.index(preset_genre) if preset_genre in all_genres else 0

c1, c2, c3, c4 = st.columns([3.0, 1.5, 1.5, 1.2])
with c1:
    query = st.text_input("Search title", placeholder="e.g., Matrix, Toy Story, Parasite...")
with c2:
    genre = st.selectbox("Genre", options=all_genres, index=default_genre_idx)
with c3:
    sort_by = st.selectbox(
        "Sort by",
        options=["popular", "rating", "year", "title"],
        format_func=lambda x: {"popular": "Most Popular", "rating": "Top Weighted Rating", "year": "Newest", "title": "Title A–Z"}[x],
    )
with c4:
    min_votes = st.number_input("Min votes", min_value=0, max_value=50000, value=0, step=100)

yc1, yc2, pc1 = st.columns([1.3, 1.3, 4.6])
with yc1:
    year_min = st.number_input("From year", min_value=1874, max_value=2023, value=1970)
with yc2:
    year_max = st.number_input("To year", min_value=1874, max_value=2023, value=2023)
with pc1:
    page = st.number_input("Page", min_value=1, value=1, step=1)

params = {
    "q": query or None,
    "genre": None if genre == "All" else genre,
    "year_min": int(year_min),
    "year_max": int(year_max),
    "min_votes": int(min_votes),
    "sort": sort_by,
    "page": int(page),
    "page_size": 15,
}
params = {k: v for k, v in params.items() if v is not None}

with st.spinner("Searching catalog..."):
    ok, data = api_request("GET", "/api/v1/movies", params=params)

if not ok:
    st.error(f"Search failed: {data}")
    st.stop()

st.caption(f"Showing **{len(data['items'])}** of **{data['total']:,}** matches · Page **{data['page']}** / **{data['pages']:,}**")

if not data["items"]:
    st.warning("No movies matched your filters. Try broadening the search or lowering minimum votes.")
else:
    items = data["items"]
    for row_start in range(0, len(items), 5):
        row = items[row_start : row_start + 5]
        cols = st.columns(5)
        for col, movie in zip(cols, row):
            with col:
                render_poster_tile(movie)
                b1, b2 = st.columns([1.3, 1.0]) if user else (st.container(), None)
                with b1:
                    if st.button("Details", key=f"disc_det_{movie['movie_id']}", width="stretch"):
                        st.session_state["selected_movie_id"] = movie["movie_id"]
                        st.switch_page("pages/2_Movie_Details.py")
                if user and b2 is not None:
                    with b2:
                        if st.button("+ List", key=f"disc_wl_{movie['movie_id']}", width="stretch"):
                            ok_wl, res_wl = api_request("POST", f"/api/v1/watchlist/{movie['movie_id']}")
                            if ok_wl:
                                st.toast(f"Added {movie['title_clean']}")
                            else:
                                st.error(res_wl)
