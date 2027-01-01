"""Watchlist, Ratings, and Interaction History — poster grid + watched filter."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from client import api_request, init_page, render_poster_tile, render_section_header

user = init_page("Watchlist & Ratings — WATCHNEXT", "📌")
render_section_header("Watchlist & Ratings", "Manage saved movies, watched status, ratings, and activity.")

if not user:
    st.info("Please sign in to view your watchlist, ratings, and interaction history.")
    st.stop()

tab_wl, tab_rat, tab_hist = st.tabs(["My Watchlist", "My Ratings", "Activity History"])

with tab_wl:
    wl_filter = st.radio(
        "Filter watchlist",
        options=["All", "Unwatched", "Watched"],
        horizontal=True,
        label_visibility="collapsed",
    )
    wl_params = {}
    if wl_filter == "Unwatched":
        wl_params["watched"] = False
    elif wl_filter == "Watched":
        wl_params["watched"] = True

    ok_w, wl_items = api_request("GET", "/api/v1/watchlist", params=wl_params)
    if not ok_w:
        st.error(wl_items)
    elif not wl_items:
        st.info("No watchlist movies match this filter. Save movies from Home or Discover.")
    else:
        for row_start in range(0, len(wl_items), 5):
            row = wl_items[row_start : row_start + 5]
            cols = st.columns(5)
            for col, entry in zip(cols, row):
                m = entry["movie"]
                is_watched = bool(entry.get("watched", False))
                with col:
                    render_poster_tile(m, badge_text=("Watched" if is_watched else "To Watch"))
                    if st.button("Mark Unwatched" if is_watched else "Mark Watched", key=f"wl_tog_{m['movie_id']}", width="stretch"):
                        ok_t, _ = api_request("PATCH", f"/api/v1/watchlist/{m['movie_id']}", json_body={"watched": not is_watched})
                        if ok_t:
                            st.toast(f"Updated {m['title_clean']}")
                            st.rerun()
                    b1, b2 = st.columns(2)
                    with b1:
                        if st.button("Open", key=f"wl_det_{m['movie_id']}", width="stretch"):
                            st.session_state["selected_movie_id"] = m["movie_id"]
                            st.switch_page("pages/2_Movie_Details.py")
                    with b2:
                        if st.button("Remove", key=f"wl_rm_{m['movie_id']}", width="stretch"):
                            ok_rm, _ = api_request("DELETE", f"/api/v1/watchlist/{m['movie_id']}")
                            if ok_rm:
                                st.toast(f"Removed {m['title_clean']}")
                                st.rerun()

with tab_rat:
    ok_r, ratings = api_request("GET", "/api/v1/ratings")
    if not ok_r:
        st.error(ratings)
    elif not ratings:
        st.info("You haven't rated any movies yet. Rate movies to personalize your feed!")
    else:
        for row_start in range(0, len(ratings), 5):
            row = ratings[row_start : row_start + 5]
            cols = st.columns(5)
            for col, entry in zip(cols, row):
                m = entry["movie"]
                with col:
                    render_poster_tile(m, badge_text=f"Rated {entry['rating']:.1f}★")
                    b1, b2 = st.columns(2)
                    with b1:
                        if st.button("Open", key=f"rat_det_{m['movie_id']}", width="stretch"):
                            st.session_state["selected_movie_id"] = m["movie_id"]
                            st.switch_page("pages/2_Movie_Details.py")
                    with b2:
                        if st.button("Delete", key=f"rat_del_{m['movie_id']}", width="stretch"):
                            ok_d, _ = api_request("DELETE", f"/api/v1/ratings/{m['movie_id']}")
                            if ok_d:
                                st.toast(f"Removed rating for {m['title_clean']}")
                                st.rerun()

with tab_hist:
    ok_h, hist = api_request("GET", "/api/v1/history", params={"limit": 100})
    if not ok_h:
        st.error(hist)
    elif not hist:
        st.info("No recorded activity yet.")
    else:
        df = pd.DataFrame(hist)[["created_at", "event_type", "title", "value", "movie_id"]]
        df["created_at"] = pd.to_datetime(df["created_at"]).dt.strftime("%Y-%m-%d %H:%M UTC")
        st.dataframe(df, width="stretch", hide_index=True)
