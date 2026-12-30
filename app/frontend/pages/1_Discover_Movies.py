"""Discover Movies — live search, filters, sorting, and pagination."""

from __future__ import annotations

import streamlit as st

from client import (
    api_request,
    fetch_genres,
    inject_theme,
    render_auth_sidebar,
    render_movie_card,
)

st.set_page_config(page_title="Discover Movies — CINEWISE", page_icon="🔍", layout="wide")
inject_theme()
user = render_auth_sidebar()

st.title("🔍 Discover Movies")
st.caption("Search and filter all 87,585 MovieLens catalog entries stored in PostgreSQL.")

c1, c2, c3, c4 = st.columns([3, 1.6, 1.4, 1.4])
with c1:
    query = st.text_input("Search title", placeholder="e.g., Matrix, Toy Story, Parasite, Nolan...")
with c2:
    genre = st.selectbox("Genre", options=["All"] + fetch_genres())
with c3:
    sort_by = st.selectbox(
        "Sort by",
        options=["popular", "rating", "year", "title"],
        format_func=lambda x: {"popular": "Most Popular", "rating": "Top Weighted Rating", "year": "Newest", "title": "Title A–Z"}[x],
    )
with c4:
    min_votes = st.number_input("Min votes", min_value=0, max_value=50000, value=0, step=100)

yc1, yc2, pc1 = st.columns([1.5, 1.5, 3])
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
    for movie in data["items"]:
        col_main, col_act = st.columns([6.0, 1.6])
        with col_main:
            render_movie_card(movie)
        with col_act:
            if st.button("Details & Similar", key=f"disc_det_{movie['movie_id']}", use_container_width=True):
                st.session_state["selected_movie_id"] = movie["movie_id"]
                st.switch_page("pages/2_Movie_Details.py")
            if user and st.button("+ Watchlist", key=f"disc_wl_{movie['movie_id']}", use_container_width=True):
                ok_wl, res_wl = api_request("POST", f"/api/v1/watchlist/{movie['movie_id']}")
                if ok_wl:
                    st.toast(f"Added {movie['title_clean']}", icon="📌")
                else:
                    st.error(res_wl)
