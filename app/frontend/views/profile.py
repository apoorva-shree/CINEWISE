"""User Profile view (replaces sidebar account/preferences panel)."""

from __future__ import annotations

import streamlit as st

from client import api_request, fetch_genres, init_page, render_section_header

user = init_page("Profile — WATCHNEXT", "👤")
if not user:
    st.info("Please sign in to view your profile.")
    st.stop()

render_section_header("Profile & Preferences", "Manage your account details and taste seeds.")

c1, c2 = st.columns([1.2, 1.8], gap="large")
with c1:
    st.markdown(
        f'<div class="cw-profile-card">'
        f'<div class="cw-title" style="font-size:1.25rem;">{user["username"]}</div>'
        f'<div class="cw-meta">{user["email"]}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )
    ok_a, stats = api_request("GET", "/api/v1/analytics/me")
    if ok_a:
        m1, m2 = st.columns(2)
        m1.metric("Ratings", stats["total_ratings"])
        m2.metric("Watchlist", stats["watchlist_count"])
        m3, m4 = st.columns(2)
        m3.metric("Likes", stats["likes_count"])
        m4.metric("Dislikes", stats["dislikes_count"])
        st.caption(f"Stage: **{stats['stage'].replace('_', ' ').title()}**")

with c2:
    st.subheader("Preferred Genres")
    all_genres = fetch_genres()
    picked = st.multiselect(
        "Favorite genres (used for cold-start onboarding and tie-breaking)",
        options=all_genres,
        default=[g for g in user.get("preferred_genres", []) if g in all_genres],
        max_selections=8,
        key="profile_pref_genres",
    )
    if st.button("Save Preferences", type="primary"):
        ok_p, res_p = api_request("PUT", "/api/v1/auth/preferences", json_body={"preferred_genres": picked})
        if ok_p:
            st.session_state["user"] = res_p
            st.toast("Preferences updated!", icon="✅")
            st.rerun()
        else:
            st.error(res_p)

    st.divider()
    if st.button("Log Out", key="profile_logout_btn"):
        st.session_state.pop("token", None)
        st.session_state.pop("user", None)
        st.session_state["_cw_shell"] = False
        st.rerun()
