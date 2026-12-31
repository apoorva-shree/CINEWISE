"""Shared API client, auth sidebar, poster lookup, and dark cinematic UI helpers."""

from __future__ import annotations

import os
from typing import Any

import requests
import streamlit as st

API_BASE_URL = os.getenv("CINEWISE_API_URL", "http://localhost:8000").rstrip("/")
TMDB_API_KEY = os.getenv("TMDB_API_KEY", "").strip()


CINEMATIC_CSS = """
<style>
    .block-container { padding-top: 1.4rem; padding-bottom: 2.5rem; max-width: 1220px; }
    .cw-hero {
        background: linear-gradient(135deg, #161B26 0%, #0F1219 55%, #230B0F 100%);
        border: 1px solid #262C3A;
        border-radius: 14px;
        padding: 1.35rem 1.6rem;
        margin-bottom: 1.25rem;
    }
    .cw-hero h1 { margin: 0; font-size: 1.95rem; letter-spacing: -0.02em; }
    .cw-hero p { margin: 0.35rem 0 0 0; color: #9AA4B2; font-size: 0.96rem; }
    .cw-card {
        background: #141821;
        border: 1px solid #232A38;
        border-radius: 12px;
        padding: 0.95rem 1.05rem;
        margin-bottom: 0.65rem;
        transition: border-color 0.15s ease;
    }
    .cw-card:hover { border-color: #E50914; }
    .cw-title { font-weight: 700; font-size: 1.02rem; color: #F1F5F9; margin-bottom: 0.15rem; }
    .cw-meta { color: #9AA4B2; font-size: 0.83rem; margin-bottom: 0.45rem; }
    .cw-badge {
        display: inline-block;
        padding: 0.14rem 0.52rem;
        margin-right: 0.3rem;
        margin-bottom: 0.25rem;
        border-radius: 999px;
        font-size: 0.72rem;
        background: #1F2635;
        color: #CBD5E1;
        border: 1px solid #2D3748;
    }
    .cw-badge-red { background: rgba(229, 9, 20, 0.16); color: #FF8A90; border-color: rgba(229, 9, 20, 0.4); }
    .cw-badge-gold { background: rgba(245, 158, 11, 0.14); color: #FCD34D; border-color: rgba(245, 158, 11, 0.35); }
    .cw-badge-blue { background: rgba(59, 130, 246, 0.14); color: #93C5FD; border-color: rgba(59, 130, 246, 0.35); }
    .cw-reason {
        font-size: 0.82rem;
        color: #CBD5E1;
        background: #0F131B;
        border-left: 3px solid #E50914;
        padding: 0.4rem 0.65rem;
        border-radius: 4px;
        margin-top: 0.4rem;
    }
    .cw-poster-fallback {
        height: 112px;
        border-radius: 8px;
        background: linear-gradient(145deg, #1E2433, #11151E);
        border: 1px solid #283042;
        display: flex;
        align-items: center;
        justify-content: center;
        color: #64748B;
        font-weight: 700;
        font-size: 0.78rem;
        text-align: center;
        padding: 0.5rem;
    }
</style>
"""


def inject_theme() -> None:
    st.markdown(CINEMATIC_CSS, unsafe_allow_html=True)


def _headers() -> dict[str, str]:
    token = st.session_state.get("token")
    if token:
        return {"Authorization": f"Bearer {token}"}
    return {}


def api_request(
    method: str,
    path: str,
    *,
    params: dict[str, Any] | None = None,
    json_body: dict[str, Any] | None = None,
    timeout: float = 15.0,
) -> tuple[bool, Any]:
    """Send an HTTP request to the FastAPI backend; returns (ok, payload_or_error)."""
    url = f"{API_BASE_URL}{path}"
    try:
        resp = requests.request(
            method,
            url,
            params=params,
            json=json_body,
            headers=_headers(),
            timeout=timeout,
        )
    except requests.RequestException as exc:
        return False, f"Cannot reach backend API at {API_BASE_URL} ({exc.__class__.__name__})."

    if resp.status_code == 204:
        return True, None
    try:
        data = resp.json()
    except ValueError:
        data = resp.text

    if 200 <= resp.status_code < 300:
        return True, data
    detail = data.get("detail", str(data)) if isinstance(data, dict) else str(data)
    return False, detail


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_genres() -> list[str]:
    ok, data = api_request("GET", "/api/v1/movies/genres")
    if ok and isinstance(data, list):
        return data
    return [
        "Action", "Adventure", "Animation", "Children", "Comedy", "Crime",
        "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror", "IMAX",
        "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western",
    ]


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_tmdb_poster(tmdb_id: str | None) -> str | None:
    """Optionally resolve poster URL from TMDB if TMDB_API_KEY is configured."""
    if not TMDB_API_KEY or not tmdb_id:
        return None
    try:
        r = requests.get(
            f"https://api.themoviedb.org/3/movie/{tmdb_id}",
            params={"api_key": TMDB_API_KEY},
            timeout=3.0,
        )
        if r.status_code == 200:
            poster_path = r.json().get("poster_path")
            if poster_path:
                return f"https://image.tmdb.org/t/p/w342{poster_path}"
    except requests.RequestException:
        return None
    return None


def strategy_label(strategy: str) -> str:
    return {
        "personalized_hybrid": "Personalized Hybrid",
        "adaptive_hybrid": "Adaptive Hybrid",
        "warm_start_hybrid": "Warm-Start Hybrid",
        "cold_start_genre": "Genre Onboarding",
        "cold_start_popularity": "Popular Fallback",
        "hybrid_similar": "Hybrid Similar (CF + Content)",
        "content_cold_item": "Content Fallback (Cold Item)",
        "popularity_cold_item": "Popular Fallback (Cold Item)",
        "popular_weighted_rating": "Bayesian Weighted Rating",
        "popular_count": "Most Rated",
    }.get(strategy, strategy)


def render_movie_card(movie: dict[str, Any], explanation: dict[str, Any] | None = None, signals: dict[str, float] | None = None) -> None:
    genres_html = "".join(f'<span class="cw-badge">{g}</span>' for g in movie.get("genres", [])[:4])
    year_txt = str(movie.get("year")) if movie.get("year") else "—"
    rating_txt = f"{movie.get('mean_rating', 0):.1f}★ ({movie.get('rating_count', 0):,} votes)"

    reason_html = ""
    if explanation:
        strat = strategy_label(explanation.get("strategy", ""))
        reason = explanation.get("reason", "")
        sig_html = ""
        if signals:
            svd_badge = (
                f'<span class="cw-badge cw-badge-gold">SVD {signals["svd"]:.2f}</span>'
                if signals.get("svd")
                else ""
            )
            sig_html = (
                f' <span class="cw-badge cw-badge-blue">CF {signals.get("cf", 0):.2f}</span>'
                f'<span class="cw-badge cw-badge-gold">Content {signals.get("content", 0):.2f}</span>'
                f'{svd_badge}'
                f'<span class="cw-badge">Pop {signals.get("popularity", 0):.2f}</span>'
            )
        reason_html = (
            f'<div class="cw-reason">'
            f'<span class="cw-badge cw-badge-red">{strat}</span>{sig_html}'
            f'<div style="margin-top:0.25rem;">{reason}</div>'
            f'</div>'
        )

    st.markdown(
        f"""
        <div class="cw-card">
            <div class="cw-title">{movie['title']}</div>
            <div class="cw-meta">{year_txt} · {rating_txt} · ID #{movie['movie_id']}</div>
            <div>{genres_html}</div>
            {reason_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_auth_sidebar() -> dict[str, Any] | None:
    """Render sidebar login/register or active account summary; returns user dict if signed in."""
    with st.sidebar:
        st.markdown("## 🎬 CINEWISE")
        st.caption("ML Movie Discovery Platform")

        user = st.session_state.get("user")
        if user:
            st.success(f"Signed in as **{user['username']}**")
            if user.get("preferred_genres"):
                st.caption("Taste seeds: " + ", ".join(user["preferred_genres"]))

            with st.expander("Update Genre Preferences"):
                all_genres = fetch_genres()
                picked = st.multiselect(
                    "Preferred genres",
                    options=all_genres,
                    default=[g for g in user.get("preferred_genres", []) if g in all_genres],
                    max_selections=8,
                    key="sidebar_pref_genres",
                )
                if st.button("Save Preferences", use_container_width=True):
                    ok, res = api_request("PUT", "/api/v1/auth/preferences", json_body={"preferred_genres": picked})
                    if ok:
                        st.session_state["user"] = res
                        st.toast("Preferences updated!", icon="✅")
                        st.rerun()
                    else:
                        st.error(res)

            if st.button("Log Out", use_container_width=True):
                st.session_state.pop("token", None)
                st.session_state.pop("user", None)
                st.rerun()
            return user

        tab_login, tab_reg = st.tabs(["Sign In", "Register"])
        with tab_login:
            with st.form("login_form"):
                u = st.text_input("Username or Email")
                p = st.text_input("Password", type="password")
                submitted = st.form_submit_button("Sign In", type="primary", use_container_width=True)
                if submitted:
                    ok, res = api_request("POST", "/api/v1/auth/login", json_body={"username": u, "password": p})
                    if ok:
                        st.session_state["token"] = res["access_token"]
                        st.session_state["user"] = res["user"]
                        st.rerun()
                    else:
                        st.error(res)

        with tab_reg:
            with st.form("reg_form"):
                ru = st.text_input("Username", help="Letters, numbers, _, ., -")
                re_mail = st.text_input("Email")
                rp = st.text_input("Password (6+ chars)", type="password")
                rgenres = st.multiselect("Pick favorite genres (optional)", options=fetch_genres(), max_selections=6)
                reg_submit = st.form_submit_button("Create Account", type="primary", use_container_width=True)
                if reg_submit:
                    ok, res = api_request(
                        "POST",
                        "/api/v1/auth/register",
                        json_body={
                            "username": ru,
                            "email": re_mail,
                            "password": rp,
                            "preferred_genres": rgenres,
                        },
                    )
                    if ok:
                        st.session_state["token"] = res["access_token"]
                        st.session_state["user"] = res["user"]
                        st.toast("Account created!", icon="🎉")
                        st.rerun()
                    else:
                        st.error(res)

        st.divider()
        st.caption("Tip: Sign in to get live personalized hybrid recommendations powered by your ratings & feedback.")
        return None
