"""Shared API client, design system tokens, Plotly theme, and reusable UI helpers."""

from __future__ import annotations

import html
import json
import os
from pathlib import Path
from typing import Any

import requests
import streamlit as st
from dotenv import load_dotenv
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(_PROJECT_ROOT / ".env", override=False)

API_BASE_URL = os.getenv("CINEWISE_API_URL", "http://localhost:8000").rstrip("/")
TMDB_API_KEY = os.getenv("TMDB_API_KEY", "").strip()
TMDB_CACHE_PATH = _PROJECT_ROOT / "data" / "processed" / "tmdb_cache.json"
_tmdb_cache: dict[str, dict[str, str]] | None = None
_tmdb_session: requests.Session | None = None


def _get_tmdb_session() -> requests.Session:
    """Pooled HTTPS session with retry/backoff for transient TMDB connection resets."""
    global _tmdb_session
    if _tmdb_session is None:
        s = requests.Session()
        retry = Retry(
            total=4,
            connect=3,
            read=3,
            backoff_factor=0.35,
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=["GET"],
        )
        s.mount("https://", HTTPAdapter(max_retries=retry))
        _tmdb_session = s
    return _tmdb_session

# ---------------------------------------------------------------------------
# Phase 2 Design System Tokens
# ---------------------------------------------------------------------------
THEME: dict[str, str] = {
    "bg_main": "#0B0B0F",
    "bg_secondary": "#121218",
    "bg_card": "#191920",
    "bg_card_hover": "#1F1F28",
    "accent": "#E85D5D",
    "accent_hover": "#D94C4C",
    "accent_soft": "rgba(232, 93, 93, 0.14)",
    "accent_border": "rgba(232, 93, 93, 0.38)",
    "text_primary": "#F5F5F5",
    "text_secondary": "#A1A1AA",
    "text_muted": "#71717A",
    "border": "#272730",
    "border_subtle": "#1E1E26",
    "blue": "#60A5FA",
    "blue_soft": "rgba(96, 165, 250, 0.14)",
    "gold": "#F59E0B",
    "gold_soft": "rgba(245, 158, 11, 0.14)",
    "green": "#34D399",
    "green_soft": "rgba(52, 211, 153, 0.14)",
    "violet": "#A78BFA",
}

PLOTLY_COLORS: list[str] = [
    THEME["accent"],
    THEME["blue"],
    THEME["gold"],
    THEME["green"],
    THEME["violet"],
]

CINEMATIC_CSS = f"""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    :root {{
        --cw-bg: {THEME["bg_main"]};
        --cw-bg-secondary: {THEME["bg_secondary"]};
        --cw-card: {THEME["bg_card"]};
        --cw-card-hover: {THEME["bg_card_hover"]};
        --cw-accent: {THEME["accent"]};
        --cw-accent-hover: {THEME["accent_hover"]};
        --cw-accent-soft: {THEME["accent_soft"]};
        --cw-accent-border: {THEME["accent_border"]};
        --cw-text: {THEME["text_primary"]};
        --cw-text-secondary: {THEME["text_secondary"]};
        --cw-text-muted: {THEME["text_muted"]};
        --cw-border: {THEME["border"]};
        --cw-border-subtle: {THEME["border_subtle"]};
        --cw-radius: 10px;
        --cw-radius-sm: 6px;
        --cw-font: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    }}

    /* Global typography & spacing */
    html, body, .stApp {{
        background-color: var(--cw-bg);
        color: var(--cw-text);
        font-family: var(--cw-font);
    }}
    h1, h2, h3, h4, h5, h6, p, label, span, div {{
        font-family: var(--cw-font);
    }}
    h1 {{
        font-weight: 800;
        letter-spacing: -0.025em;
        color: var(--cw-text);
    }}
    h2 {{
        font-weight: 700;
        letter-spacing: -0.02em;
        color: var(--cw-text);
    }}
    h3 {{
        font-weight: 600;
        letter-spacing: -0.015em;
        color: var(--cw-text);
    }}
    .block-container {{
        padding-top: 1.5rem;
        padding-bottom: 2.75rem;
        max-width: 1240px;
    }}

    /* Sidebar surface alignment (phase 4 will replace with native top nav) */
    [data-testid="stSidebar"] {{
        background-color: var(--cw-bg-secondary);
        border-right: 1px solid var(--cw-border-subtle);
    }}

    /* Hero banner (restrained, clean) */
    .cw-hero {{
        background: var(--cw-bg-secondary);
        border: 1px solid var(--cw-border);
        border-left: 3px solid var(--cw-accent);
        border-radius: 12px;
        padding: 1.4rem 1.7rem;
        margin-bottom: 1.35rem;
    }}
    .cw-hero h1 {{
        margin: 0;
        font-size: 1.9rem;
        font-weight: 800;
        letter-spacing: -0.025em;
        color: var(--cw-text);
    }}
    .cw-hero p {{
        margin: 0.4rem 0 0 0;
        color: var(--cw-text-secondary);
        font-size: 0.95rem;
        line-height: 1.5;
    }}

    /* Section headers */
    .cw-section-header {{
        margin: 1.25rem 0 0.75rem 0;
        padding-bottom: 0.45rem;
        border-bottom: 1px solid var(--cw-border-subtle);
    }}
    .cw-section-title {{
        margin: 0;
        font-size: 1.2rem;
        font-weight: 700;
        letter-spacing: -0.015em;
        color: var(--cw-text);
    }}
    .cw-section-subtitle {{
        margin: 0.2rem 0 0 0;
        font-size: 0.85rem;
        color: var(--cw-text-secondary);
    }}

    /* Movie cards */
    .cw-card {{
        background: var(--cw-card);
        border: 1px solid var(--cw-border);
        border-radius: var(--cw-radius);
        padding: 1rem 1.15rem;
        margin-bottom: 0.65rem;
        transition: border-color 0.16s ease, background-color 0.16s ease, transform 0.16s ease;
    }}
    .cw-card:hover {{
        border-color: var(--cw-accent-border);
        background: var(--cw-card-hover);
    }}
    .cw-title {{
        font-weight: 700;
        font-size: 1.02rem;
        color: var(--cw-text);
        margin-bottom: 0.2rem;
        letter-spacing: -0.01em;
    }}
    .cw-meta {{
        color: var(--cw-text-secondary);
        font-size: 0.82rem;
        margin-bottom: 0.5rem;
    }}

    /* Badges / chips */
    .cw-badge {{
        display: inline-block;
        padding: 0.16rem 0.54rem;
        margin-right: 0.3rem;
        margin-bottom: 0.25rem;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 500;
        background: var(--cw-bg-secondary);
        color: var(--cw-text-secondary);
        border: 1px solid var(--cw-border);
    }}
    .cw-badge-red {{
        background: var(--cw-accent-soft);
        color: #F4A3A3;
        border-color: var(--cw-accent-border);
    }}
    .cw-badge-gold {{
        background: {THEME["gold_soft"]};
        color: #FCD34D;
        border-color: rgba(245, 158, 11, 0.32);
    }}
    .cw-badge-blue {{
        background: {THEME["blue_soft"]};
        color: #93C5FD;
        border-color: rgba(96, 165, 250, 0.32);
    }}
    .cw-badge-green {{
        background: {THEME["green_soft"]};
        color: #6EE7B7;
        border-color: rgba(52, 211, 153, 0.32);
    }}

    /* Explanation block inside cards */
    .cw-reason {{
        font-size: 0.82rem;
        line-height: 1.45;
        color: #D4D4D8;
        background: var(--cw-bg-secondary);
        border: 1px solid var(--cw-border-subtle);
        border-left: 2px solid var(--cw-accent);
        padding: 0.48rem 0.72rem;
        border-radius: var(--cw-radius-sm);
        margin-top: 0.45rem;
    }}

    /* Poster fallback tile */
    .cw-poster-fallback {{
        height: 112px;
        border-radius: 8px;
        background: var(--cw-card);
        border: 1px solid var(--cw-border);
        display: flex;
        align-items: center;
        justify-content: center;
        color: var(--cw-text-secondary);
        font-weight: 600;
        font-size: 0.78rem;
        line-height: 1.3;
        text-align: center;
        padding: 0.6rem;
    }}

    /* Buttons */
    .stButton > button {{
        border-radius: 8px;
        border: 1px solid var(--cw-border);
        background-color: var(--cw-card);
        color: var(--cw-text);
        font-weight: 500;
        font-size: 0.86rem;
        transition: border-color 0.15s ease, background-color 0.15s ease, color 0.15s ease;
    }}
    .stButton > button:hover {{
        border-color: var(--cw-accent-border);
        background-color: var(--cw-card-hover);
        color: var(--cw-text);
    }}
    .stButton > button[kind="primary"] {{
        background-color: var(--cw-accent);
        border-color: var(--cw-accent);
        color: #FFFFFF;
        font-weight: 600;
    }}
    .stButton > button[kind="primary"]:hover {{
        background-color: var(--cw-accent-hover);
        border-color: var(--cw-accent-hover);
    }}

    /* Inputs, selects, sliders */
    .stTextInput input,
    .stNumberInput input,
    [data-baseweb="select"] > div {{
        background-color: var(--cw-bg-secondary) !important;
        border-color: var(--cw-border) !important;
        border-radius: 8px !important;
        color: var(--cw-text) !important;
    }}
    .stTextInput input:focus,
    .stNumberInput input:focus {{
        border-color: var(--cw-accent) !important;
        box-shadow: none !important;
    }}

    /* Tabs */
    [data-baseweb="tab-list"] {{
        gap: 0.4rem;
        border-bottom: 1px solid var(--cw-border);
    }}
    [data-baseweb="tab"] {{
        color: var(--cw-text-secondary);
        font-weight: 500;
        padding: 0.5rem 0.9rem;
    }}
    [aria-selected="true"][data-baseweb="tab"] {{
        color: var(--cw-text) !important;
        font-weight: 600;
    }}

    /* Metrics & expanders */
    [data-testid="stMetric"] {{
        background: var(--cw-card);
        border: 1px solid var(--cw-border);
        border-radius: var(--cw-radius);
        padding: 0.85rem 1rem;
    }}
    [data-testid="stMetricLabel"] {{
        color: var(--cw-text-secondary);
        font-size: 0.78rem;
        font-weight: 500;
    }}
    [data-testid="stMetricValue"] {{
        color: var(--cw-text);
        font-weight: 700;
    }}
    [data-testid="stExpander"] {{
        background: var(--cw-bg-secondary);
        border: 1px solid var(--cw-border);
        border-radius: var(--cw-radius);
    }}

    /* Tables / dataframes */
    [data-testid="stDataFrame"] {{
        border: 1px solid var(--cw-border);
        border-radius: var(--cw-radius);
        overflow: hidden;
    }}

    /* Dividers */
    hr {{
        border-color: var(--cw-border-subtle);
        margin: 1.4rem 0;
    }}

    /* Phase 3 (Upgraded): Premium split-screen landing page */
    .cw-brand {{
        display: inline-flex;
        align-items: center;
        gap: 0.55rem;
        font-weight: 800;
        font-size: 1.55rem;
        letter-spacing: -0.03em;
        color: var(--cw-text);
        margin-bottom: 0.55rem;
    }}
    .cw-brand-dot {{
        width: 10px;
        height: 10px;
        border-radius: 50%;
        background: var(--cw-accent);
        display: inline-block;
    }}
    .cw-landing-tagline {{
        font-size: 1.55rem;
        font-weight: 600;
        line-height: 1.28;
        letter-spacing: -0.02em;
        color: #E4E4E7;
        margin: 0 0 1.35rem 0;
        max-width: 440px;
    }}
    /* Genuine elevated floating auth card (wraps Streamlit widgets via container key) */
    .st-key-cw_auth_card {{
        background: #14141C;
        border: 1px solid #2C2C38;
        border-radius: 16px;
        padding: 1.5rem 1.65rem 1.3rem 1.65rem;
        box-shadow: 0 22px 54px rgba(0, 0, 0, 0.55), 0 0 0 1px rgba(255, 255, 255, 0.02);
        max-width: 460px;
    }}
    .st-key-cw_auth_card [data-baseweb="tab-list"] {{
        gap: 0.25rem;
        border-bottom: 1px solid #262632;
        margin-bottom: 0.65rem;
    }}
    .st-key-cw_auth_card [data-baseweb="tab"] {{
        padding: 0.45rem 0.95rem;
        font-size: 0.9rem;
        color: var(--cw-text-secondary);
        border-radius: 8px 8px 0 0;
    }}
    .st-key-cw_auth_card [aria-selected="true"][data-baseweb="tab"] {{
        color: var(--cw-text) !important;
        font-weight: 700;
        background: rgba(232, 93, 93, 0.08);
    }}
    .st-key-cw_auth_card [data-baseweb="tab-highlight"] {{
        background-color: var(--cw-accent) !important;
        height: 2px !important;
    }}
    .st-key-cw_auth_card [data-testid="stForm"] {{
        border: none;
        padding: 0.25rem 0 0 0;
    }}
    .st-key-cw_auth_card .stTextInput label,
    .st-key-cw_auth_card [data-testid="stMultiSelect"] label {{
        color: #D4D4D8 !important;
        font-size: 0.82rem !important;
        font-weight: 500 !important;
    }}
    .st-key-cw_auth_card .stTextInput input {{
        background-color: #0E0E14 !important;
        border: 1px solid #2A2A36 !important;
        padding: 0.62rem 0.78rem !important;
        font-size: 0.92rem !important;
    }}
    .st-key-cw_auth_card .stTextInput input:focus {{
        border-color: var(--cw-accent) !important;
        background-color: #111118 !important;
        box-shadow: 0 0 0 2px rgba(232, 93, 93, 0.22) !important;
    }}
    .st-key-cw_auth_card [data-testid="stFormSubmitButton"] > button {{
        padding: 0.62rem 1rem !important;
        font-size: 0.94rem !important;
        font-weight: 600 !important;
        margin-top: 0.35rem;
        border-radius: 9px !important;
    }}
    .cw-stat-row {{
        display: flex;
        flex-wrap: wrap;
        gap: 1.25rem;
        margin-top: 1.15rem;
        padding-top: 0.85rem;
        border-top: 1px solid var(--cw-border-subtle);
        max-width: 460px;
    }}
    .cw-stat-item {{
        display: flex;
        flex-direction: column;
    }}
    .cw-stat-val {{
        font-size: 0.94rem;
        font-weight: 700;
        color: var(--cw-text);
    }}
    .cw-stat-lbl {{
        font-size: 0.72rem;
        color: var(--cw-text-muted);
    }}

    /* Unified cinematic poster mosaic wall (single cohesive composition) */
    .cw-mosaic-shell {{
        position: relative;
        border-radius: 18px;
        overflow: hidden;
        background: #0D0D12;
        border: 1px solid #20202A;
        box-shadow: 0 26px 64px rgba(0, 0, 0, 0.62);
        height: 610px;
    }}
    .cw-mosaic-grid {{
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        grid-template-rows: repeat(4, minmax(0, 1fr));
        gap: 6px;
        width: 100%;
        height: 100%;
        padding: 6px;
        box-sizing: border-box;
    }}
    .cw-mosaic-tile {{
        position: relative;
        overflow: hidden;
        border-radius: 6px;
        background: linear-gradient(155deg, #1B1B24 0%, #111117 65%, #231317 100%);
    }}
    .cw-mosaic-tile img {{
        width: 100%;
        height: 100%;
        object-fit: cover;
        display: block;
        filter: saturate(0.95) contrast(1.04);
    }}
    .cw-mosaic-tile-fallback {{
        width: 100%;
        height: 100%;
        display: flex;
        align-items: flex-end;
        padding: 0.55rem;
        box-sizing: border-box;
        font-size: 0.72rem;
        font-weight: 700;
        color: rgba(245, 245, 245, 0.78);
    }}
    /* Asymmetric feature spans for cinematic wall variety (12-14 tiles fill 16 cells) */
    .cw-m-span-hero {{ grid-column: span 2; grid-row: span 2; }}
    .cw-m-span-tall {{ grid-row: span 2; }}
    .cw-m-span-wide {{ grid-column: span 2; }}
    /* Cohesive dark cinematic overlay + subtle left-edge blend into page background */
    .cw-mosaic-vignette {{
        position: absolute;
        inset: 0;
        pointer-events: none;
        background:
            linear-gradient(90deg, rgba(11, 11, 15, 0.58) 0%, rgba(11, 11, 15, 0.12) 28%, rgba(11, 11, 15, 0.08) 100%),
            linear-gradient(180deg, rgba(11, 11, 15, 0.25) 0%, rgba(11, 11, 15, 0.04) 40%, rgba(11, 11, 15, 0.62) 100%);
    }}
    .cw-mosaic-caption {{
        position: absolute;
        left: 16px;
        bottom: 12px;
        pointer-events: none;
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: rgba(245, 245, 245, 0.68);
    }}

    /* Authenticated poster tile cards (unchanged for Home/Discover/Watchlist/Details) */
    .cw-collage {{
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 0.75rem;
        padding: 0.25rem 0;
    }}
    .cw-poster-tile {{
        position: relative;
        aspect-ratio: 2 / 3;
        border-radius: 10px;
        overflow: hidden;
        background: var(--cw-card);
        border: 1px solid var(--cw-border);
        display: flex;
        flex-direction: column;
        justify-content: flex-end;
        padding: 0.78rem;
        transition: border-color 0.18s ease, transform 0.18s ease;
    }}
    .cw-poster-tile:hover {{
        border-color: var(--cw-accent-border);
        transform: translateY(-2px);
    }}
    .cw-poster-tile img {{
        position: absolute;
        inset: 0;
        width: 100%;
        height: 100%;
        object-fit: cover;
        z-index: 0;
    }}
    .cw-poster-scrim {{
        position: absolute;
        inset: 0;
        background: linear-gradient(180deg, rgba(11,11,15,0.08) 0%, rgba(11,11,15,0.52) 55%, rgba(11,11,15,0.92) 100%);
        z-index: 1;
    }}
    .cw-poster-tile-typo {{
        background: linear-gradient(160deg, #1E1E28 0%, #14141B 62%, #241518 100%);
        justify-content: space-between;
    }}
    .cw-poster-top-meta {{
        position: relative;
        z-index: 2;
        font-size: 0.68rem;
        font-weight: 600;
        color: #F4A3A3;
        letter-spacing: 0.04em;
        text-transform: uppercase;
    }}
    .cw-poster-caption {{
        position: relative;
        z-index: 2;
    }}
    .cw-poster-title {{
        font-size: 0.86rem;
        font-weight: 700;
        line-height: 1.25;
        color: var(--cw-text);
        margin-bottom: 0.22rem;
    }}
    .cw-poster-sub {{
        font-size: 0.71rem;
        color: var(--cw-text-secondary);
    }}

    /* Phase 4: Top navigation shell & shared footer */
    [data-testid="stSidebar"] {{
        display: none;
    }}
    [data-testid="collapsedControl"] {{
        display: none;
    }}
    header[data-testid="stHeader"] {{
        background-color: var(--cw-bg-secondary);
        border-bottom: 1px solid var(--cw-border-subtle);
    }}
    [data-testid="stTopNavLink"] {{
        font-family: var(--cw-font);
        font-size: 0.88rem;
        font-weight: 500;
        color: var(--cw-text-secondary);
        border-radius: 6px;
        transition: color 0.15s ease, background-color 0.15s ease;
    }}
    [data-testid="stTopNavLink"]:hover {{
        color: var(--cw-text);
        background-color: var(--cw-card);
    }}
    [data-testid="stTopNavLink"][aria-current="page"] {{
        color: var(--cw-text);
        font-weight: 600;
    }}
    .cw-account-bar {{
        display: flex;
        align-items: center;
        justify-content: flex-end;
        gap: 0.6rem;
        font-size: 0.8rem;
        color: var(--cw-text-secondary);
        padding: 0.25rem 0 0.5rem 0;
    }}
    .cw-footer {{
        margin-top: 3rem;
        padding: 1.5rem 0 0.5rem 0;
        border-top: 1px solid var(--cw-border-subtle);
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        gap: 1.2rem;
        color: var(--cw-text-secondary);
        font-size: 0.8rem;
        line-height: 1.5;
    }}
    .cw-footer-brand {{
        font-weight: 700;
        font-size: 0.92rem;
        color: var(--cw-text);
        letter-spacing: -0.02em;
        margin-bottom: 0.25rem;
    }}
    .cw-footer-meta {{
        color: var(--cw-text-muted);
        font-size: 0.76rem;
    }}

    /* Phase 5: Hero backdrop, poster grid, detail layout */
    .cw-hero-backdrop {{
        position: relative;
        border-radius: 14px;
        overflow: hidden;
        border: 1px solid var(--cw-border);
        background: linear-gradient(125deg, #171720 0%, #101016 58%, #221418 100%);
        padding: 1.75rem 2rem;
        margin-bottom: 1.35rem;
    }}
    .cw-hero-backdrop img.cw-bg-img {{
        position: absolute;
        inset: 0;
        width: 100%;
        height: 100%;
        object-fit: cover;
        opacity: 0.28;
        z-index: 0;
    }}
    .cw-hero-inner {{
        position: relative;
        z-index: 1;
        max-width: 720px;
    }}
    .cw-hero-eyebrow {{
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #F4A3A3;
        margin-bottom: 0.35rem;
    }}
    .cw-hero-title {{
        font-size: 2.05rem;
        font-weight: 800;
        letter-spacing: -0.025em;
        line-height: 1.15;
        color: var(--cw-text);
        margin: 0 0 0.45rem 0;
    }}
    .cw-hero-meta {{
        font-size: 0.88rem;
        color: var(--cw-text-secondary);
        margin-bottom: 0.65rem;
    }}
    .cw-grid-caption {{
        margin-top: 0.38rem;
        margin-bottom: 0.25rem;
    }}
    .cw-grid-title {{
        font-size: 0.84rem;
        font-weight: 600;
        color: var(--cw-text);
        line-height: 1.25;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }}
    .cw-grid-sub {{
        font-size: 0.73rem;
        color: var(--cw-text-secondary);
        line-height: 1.35;
    }}
    .cw-grid-reason {{
        font-size: 0.72rem;
        color: #D4D4D8;
        line-height: 1.32;
        margin-top: 0.22rem;
        display: -webkit-box;
        -webkit-line-clamp: 2;
        -webkit-box-orient: vertical;
        overflow: hidden;
        min-height: 1.9rem;
    }}
    .cw-profile-card {{
        background: var(--cw-card);
        border: 1px solid var(--cw-border);
        border-radius: 12px;
        padding: 1.25rem 1.35rem;
        margin-bottom: 0.9rem;
    }}
    .cw-tag-row {{
        display: flex;
        flex-wrap: wrap;
        gap: 0.3rem;
        margin-top: 0.35rem;
    }}

    /* Subtle mobile responsiveness */
    @media (max-width: 768px) {{
        .block-container {{
            padding-left: 0.9rem;
            padding-right: 0.9rem;
            padding-top: 1rem;
        }}
        .cw-hero {{ padding: 1rem 1.1rem; }}
        .cw-hero h1 {{ font-size: 1.45rem; }}
        .cw-landing-title {{ font-size: 1.65rem; }}
        .cw-collage {{ gap: 0.5rem; }}
    }}
</style>
"""


def inject_theme() -> None:
    st.markdown(CINEMATIC_CSS, unsafe_allow_html=True)


def init_page(page_title: str, page_icon: str = "🎬") -> dict[str, Any] | None:
    """Page bootstrap compatible with both the top-nav shell and standalone AppTest runs."""
    if not st.session_state.get("_cw_shell"):
        st.set_page_config(page_title=page_title, page_icon=page_icon, layout="wide")
        inject_theme()
    return st.session_state.get("user")


def render_footer() -> None:
    """Minimal shared footer rendered consistently across authenticated pages."""
    st.markdown(
        """
        <div class="cw-footer">
            <div>
                <div class="cw-footer-brand">WATCHNEXT</div>
                <div>ML-powered movie discovery and personalized recommendations built on MovieLens 32M.</div>
            </div>
            <div>
                <div style="color:#F5F5F5;font-weight:600;margin-bottom:0.2rem;">Technology</div>
                <div>FastAPI · PostgreSQL / SQLAlchemy · SciPy Sparse · Scikit-learn (TF-IDF, TruncatedSVD) · Streamlit</div>
            </div>
            <div style="text-align:right;">
                <div class="cw-footer-meta">Data: GroupLens MovieLens 32M</div>
                <div class="cw-footer-meta">© WATCHNEXT · Portfolio Engineering Project</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_header(title: str, subtitle: str | None = None) -> None:
    """Render a consistent section heading with optional muted subtitle."""
    sub_html = f'<p class="cw-section-subtitle">{html.escape(subtitle)}</p>' if subtitle else ""
    st.markdown(
        f'<div class="cw-section-header">'
        f'<h2 class="cw-section-title">{html.escape(title)}</h2>'
        f"{sub_html}"
        f"</div>",
        unsafe_allow_html=True,
    )


def apply_plotly_theme(fig: Any, title: str | None = None) -> Any:
    """Apply consistent CINEWISE SaaS-dark styling to any Plotly figure."""
    layout_kwargs: dict[str, Any] = {
        "template": "plotly_dark",
        "font": {
            "family": "Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif",
            "color": THEME["text_primary"],
            "size": 12,
        },
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": THEME["bg_card"],
        "colorway": PLOTLY_COLORS,
        "margin": {"l": 16, "r": 16, "t": 44 if title else 36, "b": 16},
        "legend": {
            "bgcolor": "rgba(0,0,0,0)",
            "borderwidth": 0,
            "font": {"color": THEME["text_secondary"], "size": 11},
        },
        "hoverlabel": {
            "bgcolor": THEME["bg_secondary"],
            "bordercolor": THEME["border"],
            "font": {"color": THEME["text_primary"], "size": 12},
        },
    }
    if title is not None:
        layout_kwargs["title"] = {
            "text": title,
            "font": {"size": 14, "color": THEME["text_primary"]},
            "x": 0.0,
            "xanchor": "left",
        }
    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(
        gridcolor=THEME["border_subtle"],
        zerolinecolor=THEME["border"],
        tickfont={"color": THEME["text_secondary"], "size": 11},
        title_font={"color": THEME["text_secondary"], "size": 12},
    )
    fig.update_yaxes(
        gridcolor=THEME["border_subtle"],
        zerolinecolor=THEME["border"],
        tickfont={"color": THEME["text_secondary"], "size": 11},
        title_font={"color": THEME["text_secondary"], "size": 12},
    )
    return fig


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


def _clean_tmdb_id(tmdb_id: Any) -> str:
    if tmdb_id is None:
        return ""
    s = str(tmdb_id).strip()
    if s.endswith(".0"):
        s = s[:-2]
    return s if s.isdigit() else ""


def _load_tmdb_cache() -> dict[str, dict[str, str]]:
    global _tmdb_cache
    if _tmdb_cache is None:
        try:
            if TMDB_CACHE_PATH.exists():
                raw = json.loads(TMDB_CACHE_PATH.read_text(encoding="utf-8"))
                _tmdb_cache = raw if isinstance(raw, dict) else {}
            else:
                _tmdb_cache = {}
        except (OSError, ValueError):
            _tmdb_cache = {}
    return _tmdb_cache


def _save_tmdb_cache(cache: dict[str, dict[str, str]]) -> None:
    try:
        TMDB_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        TMDB_CACHE_PATH.write_text(json.dumps(cache), encoding="utf-8")
    except OSError:
        pass


def _clean_imdb_id(imdb_id: Any) -> str:
    if imdb_id is None:
        return ""
    s = str(imdb_id).strip().removeprefix("tt")
    return s if s.isdigit() else ""


def _fetch_tmdb_paths(tmdb_id: str | None, imdb_id: str | None = None) -> dict[str, str]:
    """Fetch and locally cache poster_path/backdrop_path, verifying IMDb ID when provided."""
    tid = _clean_tmdb_id(tmdb_id)
    iid = _clean_imdb_id(imdb_id)
    if not tid and not iid:
        return {"poster_path": "", "backdrop_path": ""}

    cache = _load_tmdb_cache()
    # If a verified IMDb-keyed correction exists, prefer it
    if iid and f"imdb:{iid}" in cache:
        return cache[f"imdb:{iid}"]
    if tid and tid in cache and cache[tid].get("poster_path"):
        cached_iid = cache[tid].get("imdb_id", "")
        if not iid or not cached_iid or cached_iid == iid:
            return cache[tid]

    if not TMDB_API_KEY:
        return cache.get(tid, {"poster_path": "", "backdrop_path": ""})

    # Support both TMDB v3 API key and v4 read-access Bearer token
    if TMDB_API_KEY.startswith("eyJ") and len(TMDB_API_KEY) > 40:
        req_params: dict[str, str] = {}
        req_headers = {"Authorization": f"Bearer {TMDB_API_KEY}"}
    else:
        req_params = {"api_key": TMDB_API_KEY}
        req_headers = {}

    sess = _get_tmdb_session()
    try:
        if tid:
            r = sess.get(
                f"https://api.themoviedb.org/3/movie/{tid}",
                params=req_params,
                headers=req_headers,
                timeout=6.0,
            )
            if r.status_code == 200:
                payload = r.json()
                returned_iid = _clean_imdb_id(payload.get("imdb_id"))
                # Guard against wrong MovieLens tmdbId mapping by checking IMDb ID match
                if not iid or not returned_iid or returned_iid == iid:
                    entry = {
                        "poster_path": str(payload.get("poster_path") or ""),
                        "backdrop_path": str(payload.get("backdrop_path") or ""),
                        "imdb_id": returned_iid,
                    }
                    cache[tid] = entry
                    _save_tmdb_cache(cache)
                    return entry

        # Fallback: resolve exact movie via TMDB /find using verified IMDb ID
        if iid:
            rf = sess.get(
                f"https://api.themoviedb.org/3/find/tt{iid}",
                params={**req_params, "external_source": "imdb_id"},
                headers=req_headers,
                timeout=6.0,
            )
            if rf.status_code == 200:
                hits = rf.json().get("movie_results") or []
                if hits:
                    hit = hits[0]
                    entry = {
                        "poster_path": str(hit.get("poster_path") or ""),
                        "backdrop_path": str(hit.get("backdrop_path") or ""),
                        "imdb_id": iid,
                    }
                    cache[f"imdb:{iid}"] = entry
                    _save_tmdb_cache(cache)
                    return entry
            entry = {"poster_path": "", "backdrop_path": "", "imdb_id": iid}
            cache[f"imdb:{iid}"] = entry
            _save_tmdb_cache(cache)
            return entry

        if tid and r.status_code == 404:
            entry = {"poster_path": "", "backdrop_path": ""}
            cache[tid] = entry
            _save_tmdb_cache(cache)
            return entry
    except requests.RequestException:
        pass
    return {"poster_path": "", "backdrop_path": ""}


def fetch_tmdb_poster(tmdb_id: str | None, imdb_id: str | None = None) -> str | None:
    """Resolve poster URL from local cache or TMDB API when TMDB_API_KEY is configured."""
    path = _fetch_tmdb_paths(tmdb_id, imdb_id=imdb_id).get("poster_path", "")
    return f"https://image.tmdb.org/t/p/w342{path}" if path else None


def fetch_tmdb_backdrop(tmdb_id: str | None, imdb_id: str | None = None) -> str | None:
    """Resolve widescreen backdrop URL from local cache or TMDB API."""
    path = _fetch_tmdb_paths(tmdb_id, imdb_id=imdb_id).get("backdrop_path", "")
    return f"https://image.tmdb.org/t/p/w1280{path}" if path else None


def render_poster_tile(
    movie: dict[str, Any],
    *,
    badge_text: str | None = None,
    reason_text: str | None = None,
    score_text: str | None = None,
) -> None:
    """Render a vertical Letterboxd/Netflix-style poster card using real movie data."""
    title = html.escape(str(movie.get("title_clean") or movie.get("title") or ""))
    year = str(movie.get("year") or "—")
    genres = movie.get("genres") or []
    top_genre = html.escape(str(genres[0])) if genres else "Film"
    rating = f"{float(movie.get('mean_rating', 0)):.1f}★"
    votes = f"{int(movie.get('rating_count', 0)):,}"

    badge_html = (
        f'<div class="cw-poster-top-meta">{html.escape(badge_text)}</div>'
        if badge_text
        else f'<div class="cw-poster-top-meta">{top_genre} · {year}</div>'
    )

    poster_url = fetch_tmdb_poster(movie.get("tmdb_id"), movie.get("imdb_id"))
    if poster_url:
        safe_url = html.escape(poster_url, quote=True)
        tile_html = (
            f'<div class="cw-poster-tile">'
            f'<img src="{safe_url}" alt="{title}" loading="lazy" onerror="this.style.display=\'none\';" />'
            f'<div class="cw-poster-scrim"></div>'
            f'<div class="cw-poster-caption">'
            f'<div class="cw-poster-title">{title}</div>'
            f'<div class="cw-poster-sub">{year} · {rating}</div>'
            f"</div></div>"
        )
    else:
        tile_html = (
            f'<div class="cw-poster-tile cw-poster-tile-typo">'
            f"{badge_html}"
            f'<div class="cw-poster-caption">'
            f'<div class="cw-poster-title">{title}</div>'
            f'<div class="cw-poster-sub">{rating} · {votes} votes</div>'
            f"</div></div>"
        )

    score_part = f" · Score {html.escape(score_text)}" if score_text else ""
    reason_html = f'<div class="cw-grid-reason">{html.escape(reason_text)}</div>' if reason_text else ""
    st.markdown(
        f"{tile_html}"
        f'<div class="cw-grid-caption">'
        f'<div class="cw-grid-title" title="{title}">{title}</div>'
        f'<div class="cw-grid-sub">{year} · {rating}{score_part}</div>'
        f"{reason_html}"
        f"</div>",
        unsafe_allow_html=True,
    )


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


def render_movie_card(
    movie: dict[str, Any],
    explanation: dict[str, Any] | None = None,
    signals: dict[str, float] | None = None,
) -> None:
    genres_html = "".join(
        f'<span class="cw-badge">{html.escape(str(g))}</span>'
        for g in movie.get("genres", [])[:4]
    )
    year_txt = str(movie.get("year")) if movie.get("year") else "—"
    rating_txt = f"{movie.get('mean_rating', 0):.1f}★ ({movie.get('rating_count', 0):,} votes)"
    title_txt = html.escape(str(movie["title"]))

    reason_html = ""
    if explanation:
        strat = html.escape(strategy_label(explanation.get("strategy", "")))
        reason = html.escape(str(explanation.get("reason", "")))
        sig_html = ""
        if signals:
            svd_badge = (
                f'<span class="cw-badge cw-badge-green">SVD {signals["svd"]:.2f}</span>'
                if signals.get("svd")
                else ""
            )
            sig_html = (
                f' <span class="cw-badge cw-badge-blue">CF {signals.get("cf", 0):.2f}</span>'
                f'<span class="cw-badge cw-badge-gold">Content {signals.get("content", 0):.2f}</span>'
                f"{svd_badge}"
                f'<span class="cw-badge">Pop {signals.get("popularity", 0):.2f}</span>'
            )
        reason_html = (
            f'<div class="cw-reason">'
            f'<span class="cw-badge cw-badge-red">{strat}</span>{sig_html}'
            f'<div style="margin-top:0.28rem;">{reason}</div>'
            f"</div>"
        )

    st.markdown(
        f"""
        <div class="cw-card">
            <div class="cw-title">{title_txt}</div>
            <div class="cw-meta">{year_txt} · {rating_txt} · ID #{movie['movie_id']}</div>
            <div>{genres_html}</div>
            {reason_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_auth_forms(key_prefix: str = "sidebar") -> None:
    """Reusable Sign In / Register form tabs hitting the existing FastAPI auth endpoints."""
    tab_login, tab_reg = st.tabs(["Sign In", "Create Account"])
    with tab_login:
        with st.form(f"{key_prefix}_login_form"):
            u = st.text_input("Username or Email", key=f"{key_prefix}_login_user")
            p = st.text_input("Password", type="password", key=f"{key_prefix}_login_pass")
            submitted = st.form_submit_button("Sign In", type="primary", width="stretch")
            if submitted:
                ok, res = api_request("POST", "/api/v1/auth/login", json_body={"username": u, "password": p})
                if ok:
                    st.session_state["token"] = res["access_token"]
                    st.session_state["user"] = res["user"]
                    st.rerun()
                else:
                    st.error(res)

    with tab_reg:
        with st.form(f"{key_prefix}_reg_form"):
            ru = st.text_input("Username", help="Letters, numbers, _, ., -", key=f"{key_prefix}_reg_user")
            re_mail = st.text_input("Email", key=f"{key_prefix}_reg_email")
            rp = st.text_input("Password (6+ chars)", type="password", key=f"{key_prefix}_reg_pass")
            rgenres = st.multiselect(
                "Favorite genres (optional)",
                options=fetch_genres(),
                max_selections=6,
                key=f"{key_prefix}_reg_genres",
            )
            reg_submit = st.form_submit_button("Create Account", type="primary", width="stretch")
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


@st.cache_data(ttl=3600, show_spinner=False)
def _fetch_landing_collage_movies() -> list[dict[str, Any]]:
    """Dynamically fetch recent, highest-rated catalog movies with sensible vote thresholds."""
    candidates: list[dict[str, Any]] = []
    seen_ids: set[int] = set()
    for yr_min, min_votes in ((2018, 500), (2015, 250)):
        ok, payload = api_request(
            "GET",
            "/api/v1/movies",
            params={
                "year_min": yr_min,
                "year_max": 2023,
                "min_votes": min_votes,
                "sort": "rating",
                "page": 1,
                "page_size": 30,
            },
        )
        if ok and isinstance(payload, dict):
            for mv in payload.get("items", []):
                mid = int(mv.get("movie_id", -1))
                if mid not in seen_ids:
                    seen_ids.add(mid)
                    candidates.append(mv)
        if len(candidates) >= 16:
            break

    # Prioritize movies with available posters & diverse primary genres (max 3 per genre first)
    with_posters: list[dict[str, Any]] = []
    without_posters: list[dict[str, Any]] = []
    for mv in candidates:
        p_url = fetch_tmdb_poster(mv.get("tmdb_id"), mv.get("imdb_id"))
        if p_url:
            mv_copy = dict(mv)
            mv_copy["_poster_url"] = p_url
            with_posters.append(mv_copy)
        else:
            without_posters.append(mv)

    selected: list[dict[str, Any]] = []
    genre_counts: dict[str, int] = {}
    overflow: list[dict[str, Any]] = []
    for mv in with_posters + without_posters:
        genres = mv.get("genres") or ["Other"]
        g0 = str(genres[0])
        if genre_counts.get(g0, 0) < 3 and len(selected) < 12:
            selected.append(mv)
            genre_counts[g0] = genre_counts.get(g0, 0) + 1
        else:
            overflow.append(mv)
    for mv in overflow:
        if len(selected) >= 12:
            break
        selected.append(mv)
    return selected[:12]


def _render_poster_collage(movies: list[dict[str, Any]]) -> None:
    """Render ONE unified cinematic poster mosaic wall (4x4 grid, 12 varied tiles)."""
    # 12 tiles summing to 16 cells (1 hero 2x2 + 1 wide 2x1 + 10 standard 1x1? = 4+2+10 = 16!)
    span_classes = [
        "cw-m-span-hero",  # 4 cells
        "", "", "", "",    # 4 cells
        "", "cw-m-span-wide", "",  # 4 cells
        "", "", "", "",    # 4 cells
    ]
    tiles: list[str] = []
    for idx, movie in enumerate(movies[:12]):
        title = html.escape(str(movie.get("title_clean") or movie.get("title") or ""))
        span = span_classes[idx] if idx < len(span_classes) else ""
        poster_url = movie.get("_poster_url") or fetch_tmdb_poster(movie.get("tmdb_id"), movie.get("imdb_id"))
        if poster_url:
            safe_url = html.escape(poster_url, quote=True)
            inner = f'<img src="{safe_url}" alt="{title}" loading="lazy" onerror="this.style.display=\'none\';" />'
        else:
            inner = f'<div class="cw-mosaic-tile-fallback">{title}</div>'
        tiles.append(f'<div class="cw-mosaic-tile {span}">{inner}</div>')

    if tiles:
        st.markdown(
            f'<div class="cw-mosaic-shell">'
            f'<div class="cw-mosaic-grid">{"".join(tiles)}</div>'
            f'<div class="cw-mosaic-vignette"></div>'
            f'<div class="cw-mosaic-caption">Top-rated recent releases</div>'
            f'</div>',
            unsafe_allow_html=True,
        )


def render_landing_page(backend_ok: bool, backend_msg: Any = None) -> None:
    """Premium split-screen landing page for unauthenticated users."""
    st.markdown(
        """
        <style>
            [data-testid="stSidebar"] { display: none; }
            [data-testid="collapsedControl"] { display: none; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    col_left, col_right = st.columns([0.92, 1.28], gap="large")

    with col_left:
        st.markdown(
            """
            <div class="cw-brand"><span class="cw-brand-dot"></span>WATCHNEXT</div>
            <h1 class="cw-landing-tagline">Your next great watch is waiting.</h1>
            """,
            unsafe_allow_html=True,
        )

        if not backend_ok:
            st.warning(f"Backend API is currently unreachable: {backend_msg}")

        with st.container(key="cw_auth_card"):
            _render_auth_forms(key_prefix="landing")

        st.markdown(
            """
            <div class="cw-stat-row">
                <div class="cw-stat-item">
                    <span class="cw-stat-val">87,585</span>
                    <span class="cw-stat-lbl">Films indexed</span>
                </div>
                <div class="cw-stat-item">
                    <span class="cw-stat-val">32M</span>
                    <span class="cw-stat-lbl">Ratings analyzed</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_right:
        if backend_ok:
            collage_movies = _fetch_landing_collage_movies()
            if collage_movies:
                _render_poster_collage(collage_movies)
            else:
                st.info("Could not load catalog preview right now.")
        else:
            st.info("Start the FastAPI backend to load live cinema artwork and sign in.")


def render_auth_sidebar() -> dict[str, Any] | None:
    """Render sidebar login/register or active account summary; returns user dict if signed in."""
    with st.sidebar:
        st.markdown("## 🎬 WATCHNEXT")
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
                if st.button("Save Preferences", width="stretch"):
                    ok, res = api_request("PUT", "/api/v1/auth/preferences", json_body={"preferred_genres": picked})
                    if ok:
                        st.session_state["user"] = res
                        st.toast("Preferences updated!", icon="✅")
                        st.rerun()
                    else:
                        st.error(res)

            if st.button("Log Out", width="stretch"):
                st.session_state.pop("token", None)
                st.session_state.pop("user", None)
                st.rerun()
            return user

        _render_auth_forms(key_prefix="sidebar")

        st.divider()
        st.caption("Tip: Sign in to get live personalized hybrid recommendations powered by your ratings & feedback.")
        return None
