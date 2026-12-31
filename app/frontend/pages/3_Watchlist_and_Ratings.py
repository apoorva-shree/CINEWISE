"""Watchlist, Ratings, and Interaction History page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from client import api_request, inject_theme, render_auth_sidebar, render_movie_card

st.set_page_config(page_title="Watchlist & Ratings — CINEWISE", page_icon="📌", layout="wide")
inject_theme()
user = render_auth_sidebar()

st.title("📌 Watchlist, Ratings & History")

if not user:
    st.info("Please sign in via the sidebar to view your watchlist, ratings, and interaction history.")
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
        st.info("No watchlist movies match this filter. Save movies from **Home** or **Discover Movies**!")
    else:
        for entry in wl_items:
            m = entry["movie"]
            is_watched = bool(entry.get("watched", False))
            c1, c2 = st.columns([5.6, 2.0])
            with c1:
                render_movie_card(m)
            with c2:
                status_txt = "✅ Watched" if is_watched else "⏳ To Watch"
                st.caption(status_txt)
                toggle_label = "Mark Unwatched" if is_watched else "Mark Watched"
                if st.button(toggle_label, key=f"wl_tog_{m['movie_id']}", use_container_width=True):
                    ok_t, _ = api_request(
                        "PATCH",
                        f"/api/v1/watchlist/{m['movie_id']}",
                        json_body={"watched": not is_watched},
                    )
                    if ok_t:
                        st.toast(f"Updated {m['title_clean']}", icon="✅")
                        st.rerun()
                if st.button("Details", key=f"wl_det_{m['movie_id']}", use_container_width=True):
                    st.session_state["selected_movie_id"] = m["movie_id"]
                    st.switch_page("pages/2_Movie_Details.py")
                if st.button("Remove", key=f"wl_rm_{m['movie_id']}", use_container_width=True):
                    ok_rm, _ = api_request("DELETE", f"/api/v1/watchlist/{m['movie_id']}")
                    if ok_rm:
                        st.toast(f"Removed {m['title_clean']}")
                        st.rerun()

with tab_rat:
    ok_r, ratings = api_request("GET", "/api/v1/ratings")
    if not ok_r:
        st.error(ratings)
    elif not ratings:
        st.info("You haven't rated any movies yet. Rate movies to personalize your hybrid feed!")
    else:
        for entry in ratings:
            m = entry["movie"]
            c1, c2 = st.columns([5.8, 1.8])
            with c1:
                render_movie_card(m)
            with c2:
                st.metric("Your Rating", f"{entry['rating']:.1f}★")
                if st.button("Delete Rating", key=f"rat_del_{m['movie_id']}", use_container_width=True):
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
        st.dataframe(df, use_container_width=True, hide_index=True)
