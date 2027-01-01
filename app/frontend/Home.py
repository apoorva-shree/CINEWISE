"""WATCHNEXT Home entrypoint — split-screen landing (guest) or native top-nav shell (authenticated)."""

from __future__ import annotations

import streamlit as st

from client import (
    api_request,
    inject_theme,
    render_footer,
    render_landing_page,
)

st.set_page_config(
    page_title="WATCHNEXT — Your next great watch is waiting.",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="collapsed",
)
inject_theme()

# Phase 3: Unauthenticated users see the dedicated split-screen landing page
if not st.session_state.get("user"):
    st.session_state["_cw_shell"] = False
    ok_h, health = api_request("GET", "/health")
    render_landing_page(backend_ok=ok_h, backend_msg=health)
    st.stop()

# Phase 4: Authenticated application shell using native Streamlit top navigation
st.session_state["_cw_shell"] = True

pages = [
    st.Page("views/home.py", title="Home", icon=":material/home:", default=True),
    st.Page("pages/1_Discover_Movies.py", title="Discover", icon=":material/search:"),
    st.Page("views/recommendations.py", title="Recommendations", icon=":material/auto_awesome:"),
    st.Page("pages/4_Recommendation_Insights.py", title="Insights", icon=":material/bar_chart:"),
    st.Page("pages/3_Watchlist_and_Ratings.py", title="Watchlist", icon=":material/bookmark:"),
    st.Page("views/profile.py", title="Profile", icon=":material/person:"),
    st.Page("pages/2_Movie_Details.py", title="Movie Details", icon=":material/movie:"),
]
nav = st.navigation(pages, position="top")

# Compact global account strip with 1-click logout right below top navbar
user = st.session_state.get("user")
if user:
    col_brand, col_user, col_out = st.columns([7.8, 1.4, 0.9])
    with col_brand:
        st.markdown(
            '<div class="cw-brand" style="font-size:1.02rem;margin:0.15rem 0 0 0;"><span class="cw-brand-dot" style="width:8px;height:8px;"></span>WATCHNEXT</div>',
            unsafe_allow_html=True,
        )
    with col_user:
        st.markdown(
            f'<div class="cw-account-bar">Signed in as <strong style="color:#F5F5F5;">{user["username"]}</strong></div>',
            unsafe_allow_html=True,
        )
    with col_out:
        if st.button("Log Out", key="global_logout_btn", width="stretch"):
            st.session_state.pop("token", None)
            st.session_state.pop("user", None)
            st.session_state["_cw_shell"] = False
            st.rerun()

nav.run()
render_footer()
