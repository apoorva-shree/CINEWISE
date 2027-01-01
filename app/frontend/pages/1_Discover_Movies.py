"""Discover Movies — curated catalog exploration, genre collections, and advanced search."""

from __future__ import annotations

import streamlit as st

from client import (
    api_request,
    fetch_genres,
    init_page,
    render_poster_tile,
    render_section_header,
)

# File modified: app/frontend/pages/1_Discover_Movies.py only.
user = init_page("Discover Movies — WATCHNEXT", "🔍")

all_genres = ["All"] + fetch_genres()
genre_choices = all_genres[1:]

# Accept genre handoff from Home page or genre pill clicks
if "discover_genre" in st.session_state:
    preset = st.session_state.pop("discover_genre")
    if preset in all_genres:
        st.session_state["disc_genre"] = preset
        st.session_state["disc_page"] = 1

st.session_state.setdefault("disc_query", "")
st.session_state.setdefault("disc_genre", "All")
st.session_state.setdefault("disc_sort", "popular")
st.session_state.setdefault("disc_min_votes", 0)
st.session_state.setdefault("disc_year_min", 1970)
st.session_state.setdefault("disc_year_max", 2023)
st.session_state.setdefault("disc_page", 1)


def _reset_filters() -> None:
    st.session_state["disc_query"] = ""
    st.session_state["disc_genre"] = "All"
    st.session_state["disc_sort"] = "popular"
    st.session_state["disc_min_votes"] = 0
    st.session_state["disc_year_min"] = 1970
    st.session_state["disc_year_max"] = 2023
    st.session_state["disc_page"] = 1


def _select_genre(g_name: str) -> None:
    st.session_state["disc_genre"] = g_name
    st.session_state["disc_page"] = 1


def _set_page(target_page: int) -> None:
    st.session_state["disc_page"] = max(1, int(target_page))


@st.cache_data(ttl=600, show_spinner=False)
def _fetch_catalog_slice(sort: str, min_votes: int, page_size: int, page: int = 1) -> list[dict]:
    ok, payload = api_request(
        "GET",
        "/api/v1/movies",
        params={"sort": sort, "min_votes": min_votes, "page": page, "page_size": page_size},
    )
    return payload.get("items", []) if ok and isinstance(payload, dict) else []


def _fetch_hidden_gems(limit: int = 5) -> list[dict]:
    """Select well-rated movies with fewer votes using existing catalog ratings/counts."""
    gems: list[dict] = []
    # Query top weighted-rating pages (capped) and filter to genuine low-to-mid vote acclaim
    for pg in (1, 2, 3, 4):
        batch = _fetch_catalog_slice(sort="rating", min_votes=50, page_size=100, page=pg)
        if not batch:
            break
        for m in batch:
            votes = int(m.get("rating_count", 0))
            mean_r = float(m.get("mean_rating", 0.0))
            if 50 <= votes <= 2500 and mean_r >= 3.9:
                gems.append(m)
                if len(gems) >= limit:
                    return gems
    return gems


def _render_movie_grid(items: list[dict], key_prefix: str, *, badge_fn=None) -> None:
    """Render a consistent 5-column poster grid reusing client.render_poster_tile."""
    for row_start in range(0, len(items), 5):
        row = items[row_start : row_start + 5]
        cols = st.columns(5)
        for col, movie in zip(cols, row):
            mid = movie["movie_id"]
            with col:
                badge = badge_fn(movie) if badge_fn else None
                render_poster_tile(movie, badge_text=badge)
                if user:
                    b1, b2 = st.columns([1.3, 1.0])
                    with b1:
                        if st.button("Details", key=f"{key_prefix}_det_{mid}", width="stretch"):
                            st.session_state["selected_movie_id"] = mid
                            st.switch_page("pages/2_Movie_Details.py")
                    with b2:
                        if st.button("+ List", key=f"{key_prefix}_wl_{mid}", width="stretch"):
                            ok_wl, res_wl = api_request("POST", f"/api/v1/watchlist/{mid}")
                            if ok_wl:
                                st.toast(f"Added {movie['title_clean']}")
                            else:
                                st.error(res_wl)
                else:
                    if st.button("Details", key=f"{key_prefix}_det_{mid}", width="stretch"):
                        st.session_state["selected_movie_id"] = mid
                        st.switch_page("pages/2_Movie_Details.py")


# --- Header ---
render_section_header(
    "Discover Movies",
    "Explore popular favorites, top-rated classics, hidden gems, and search all 87,585 MovieLens titles.",
)

# --- Search & Advanced Filters (all existing controls preserved) ---
s1, s2, s3 = st.columns([3.2, 1.5, 0.9])
with s1:
    query = st.text_input(
        "Search title",
        key="disc_query",
        placeholder="Search by title (e.g., Matrix, Parasite, Toy Story)...",
        label_visibility="collapsed",
    )
with s2:
    genre = st.selectbox("Genre", options=all_genres, key="disc_genre", label_visibility="collapsed")
with s3:
    st.button("Reset", key="disc_reset", on_click=_reset_filters, width="stretch")

filters_active = (
    bool(query.strip())
    or genre != "All"
    or st.session_state["disc_sort"] != "popular"
    or int(st.session_state["disc_min_votes"]) != 0
    or int(st.session_state["disc_year_min"]) != 1970
    or int(st.session_state["disc_year_max"]) != 2023
    or int(st.session_state["disc_page"]) != 1
)

with st.expander("Advanced Filters & Sorting", expanded=filters_active):
    fc1, fc2, fc3, fc4, fc5 = st.columns([1.6, 1.2, 1.2, 1.2, 1.0])
    with fc1:
        sort_by = st.selectbox(
            "Sort by",
            options=["popular", "rating", "year", "title"],
            format_func=lambda x: {
                "popular": "Most Popular",
                "rating": "Top Weighted Rating",
                "year": "Newest",
                "title": "Title A–Z",
            }[x],
            key="disc_sort",
        )
    with fc2:
        min_votes = st.number_input("Min votes", min_value=0, max_value=50000, step=100, key="disc_min_votes")
    with fc3:
        year_min = st.number_input("From year", min_value=1874, max_value=2023, key="disc_year_min")
    with fc4:
        year_max = st.number_input("To year", min_value=1874, max_value=2023, key="disc_year_max")
    with fc5:
        page = st.number_input("Page", min_value=1, step=1, key="disc_page")

# --- Explore by Genre (clicking applies existing genre filter) ---
render_section_header("Explore by Genre", "Click a genre to filter the catalog.")
g_cols = st.columns(6)
for idx, g_name in enumerate(genre_choices[:12]):
    with g_cols[idx % 6]:
        btn_type = "primary" if genre == g_name else "secondary"
        st.button(
            g_name,
            key=f"disc_gbtn_{g_name}",
            type=btn_type,
            on_click=_select_genre,
            args=(g_name,),
            width="stretch",
        )

# --- Curated Exploration Shelves (shown on default browse view to keep UI clean) ---
if not filters_active:
    popular_items = _fetch_catalog_slice(sort="popular", min_votes=0, page_size=5)
    if popular_items:
        render_section_header("Popular Movies", "Most-rated movies across the MovieLens 32M catalog.")
        _render_movie_grid(popular_items, "disc_pop", badge_fn=lambda m: f"{int(m.get('rating_count', 0)):,} votes")

    top_rated_items = _fetch_catalog_slice(sort="rating", min_votes=1000, page_size=5)
    if top_rated_items:
        render_section_header("Top Rated Movies", "Highest Bayesian weighted ratings (1,000+ votes).")
        _render_movie_grid(top_rated_items, "disc_top", badge_fn=lambda m: f"WR {float(m.get('weighted_rating', 0)):.2f}")

    gem_items = _fetch_hidden_gems(limit=5)
    if gem_items:
        render_section_header("Hidden Gems", "Strong ratings (3.9★+) with 50–2,500 votes.")
        _render_movie_grid(gem_items, "disc_gem", badge_fn=lambda m: f"Gem · {int(m.get('rating_count', 0)):,} votes")

# --- Full Catalog Results Grid (always backed by existing /api/v1/movies) ---
params = {
    "q": query.strip() or None,
    "genre": None if genre == "All" else genre,
    "year_min": int(year_min),
    "year_max": int(year_max),
    "min_votes": int(min_votes),
    "sort": sort_by,
    "page": int(page),
    "page_size": 15,
}
params = {k: v for k, v in params.items() if v is not None}

render_section_header(
    "Search Results" if filters_active else "Browse Full Catalog",
    f"Filtered by {genre}" if genre != "All" else "All genres · paginated catalog view.",
)

with st.spinner("Loading movies..."):
    ok, data = api_request("GET", "/api/v1/movies", params=params)

if not ok:
    st.error(f"Search failed: {data}")
    st.stop()

st.caption(
    f"Showing **{len(data['items'])}** of **{data['total']:,}** matches · "
    f"Page **{data['page']}** / **{data['pages']:,}**"
)

if not data["items"]:
    st.warning("No movies matched your filters. Try broadening the search or lowering minimum votes.")
else:
    _render_movie_grid(data["items"], "disc_res")

    # Quick pagination controls
    if data["pages"] > 1:
        _, p_prev, p_info, p_next, _ = st.columns([3.0, 1.2, 1.6, 1.2, 3.0])
        with p_prev:
            st.button(
                "← Previous",
                key="disc_prev",
                disabled=(data["page"] <= 1),
                on_click=_set_page,
                args=(max(1, int(data["page"]) - 1),),
                width="stretch",
            )
        with p_info:
            st.markdown(
                f'<div style="text-align:center;color:#A1A1AA;font-size:0.85rem;padding-top:0.45rem;">'
                f'Page {data["page"]} of {data["pages"]:,}</div>',
                unsafe_allow_html=True,
            )
        with p_next:
            st.button(
                "Next →",
                key="disc_next",
                disabled=(data["page"] >= data["pages"]),
                on_click=_set_page,
                args=(min(int(data["pages"]), int(data["page"]) + 1),),
                width="stretch",
            )
