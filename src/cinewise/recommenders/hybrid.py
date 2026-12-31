"""Hybrid recommendation engine with cold-start routing and grounded explanations."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cinewise.recommenders.content import ContentBasedRecommender
from cinewise.recommenders.item_cf import ItemCFRecommender
from cinewise.recommenders.popularity import PopularityRecommender
from cinewise.recommenders.svd import TruncatedSVDRecommender

logger = logging.getLogger(__name__)

DEFAULT_ADAPTIVE_TIERS: list[dict[str, float]] = [
    {"max_ratings": 20, "w_cf": 0.55, "w_content": 0.35, "w_pop": 0.10, "w_svd": 0.0},
    {"max_ratings": 80, "w_cf": 0.75, "w_content": 0.25, "w_pop": 0.0, "w_svd": 0.0},
    {"max_ratings": 1_000_000, "w_cf": 0.90, "w_content": 0.10, "w_pop": 0.0, "w_svd": 0.0},
]


def _max_normalize(scores: np.ndarray) -> np.ndarray:
    """Scale non-negative score vector into [0, 1] by its max positive value."""
    s = np.maximum(scores, 0.0)
    mx = float(s.max())
    if mx <= 1e-8:
        return np.zeros_like(s, dtype=np.float32)
    return (s / mx).astype(np.float32)


def _norm_01(arr: np.ndarray) -> np.ndarray:
    lo, hi = float(arr.min()), float(arr.max())
    if hi <= lo + 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - lo) / (hi - lo)).astype(np.float32)


class HybridRecommender:
    """Combines Item-Based CF, TF-IDF Content, and Popularity signals.

    Features:
    - Separate personalized user recommendation and item-to-item similarity modes.
    - Explicit cold-start routing (0 ratings -> popularity/genre onboarding;
      1-4 ratings -> content + popularity heavy blend; 5+ ratings -> full hybrid).
    - Confidence gating on content scores (`content_sim * v / (v + content_prior_m)`)
      to prevent zero-tag 1-vote movies from dominating cosine ranking.
    - Grounded explanations derived strictly from actual seed movies, overlapping
      genres/tags, or popularity statistics (no fabricated reasons).
    """

    def __init__(
        self,
        pop_wr: PopularityRecommender,
        pop_count: PopularityRecommender,
        content_model: ContentBasedRecommender,
        item_cf: ItemCFRecommender,
        movies_df: pd.DataFrame,
        top_tags_df: pd.DataFrame,
        w_cf: float = 0.70,
        w_content: float = 0.10,
        w_pop: float = 0.20,
        w_svd: float = 0.0,
        pop_signal: str = "count",
        content_conf_m: float = 50.0,
        warm_start_threshold: int = 5,
        sim_w_cf: float = 0.70,
        sim_w_content: float = 0.30,
        adaptive_mode: bool = False,
        adaptive_tiers: list[dict[str, float]] | None = None,
        svd_model: TruncatedSVDRecommender | None = None,
    ) -> None:
        self.pop_wr = pop_wr
        self.pop_count = pop_count
        self.content_model = content_model
        self.item_cf = item_cf
        self.svd_model = svd_model

        self.w_cf = float(w_cf)
        self.w_content = float(w_content)
        self.w_pop = float(w_pop)
        self.w_svd = float(w_svd)
        self.pop_signal = pop_signal
        self.content_conf_m = float(content_conf_m)
        self.warm_start_threshold = int(warm_start_threshold)
        self.sim_w_cf = float(sim_w_cf)
        self.sim_w_content = float(sim_w_content)
        self.adaptive_mode = bool(adaptive_mode)
        self.adaptive_tiers: list[dict[str, float]] = list(adaptive_tiers) if adaptive_tiers else []

        # Compact metadata lookups aligned to m_idx
        movies_sorted = movies_df.sort_values("m_idx").reset_index(drop=True)
        tags_sorted = top_tags_df.sort_values("m_idx").reset_index(drop=True)

        self.n_movies: int = len(movies_sorted)
        self.titles: list[str] = movies_sorted["title"].tolist()
        self.genres: list[str] = movies_sorted["genres_clean"].fillna("").tolist()
        self.tags: list[str] = tags_sorted["top_tags"].fillna("").tolist()
        self.movie_ids: np.ndarray = movies_sorted["movieId"].to_numpy(dtype=np.int32)

        # Popularity confidence & prior arrays
        self.counts_: np.ndarray = pop_wr.item_counts_.astype(np.float32)  # type: ignore[union-attr]
        self.means_: np.ndarray = pop_wr.item_means_.astype(np.float32)  # type: ignore[union-attr]
        self.conf_factor_: np.ndarray = (
            self.counts_ / (self.counts_ + max(self.content_conf_m, 1e-6))
        ).astype(np.float32)

        self.norm_count_: np.ndarray = _norm_01(np.log1p(self.counts_))
        self.norm_wr_: np.ndarray = pop_wr.get_normalized_scores()
        self.pop_prior_: np.ndarray = self._compute_pop_prior(self.pop_signal)

        # Genre bitmask/sets for onboarding cold-start
        self._genre_sets: list[set[str]] = [
            {g for g in gs.split("|") if g} for gs in self.genres
        ]

    def _compute_pop_prior(self, pop_signal: str) -> np.ndarray:
        if pop_signal == "count":
            return self.norm_count_
        if pop_signal == "weighted_rating":
            return self.norm_wr_
        if pop_signal == "blended":
            return (0.6 * self.norm_count_ + 0.4 * self.norm_wr_).astype(np.float32)
        raise ValueError(f"Unsupported pop_signal: {pop_signal}")

    def score_content_gated(
        self,
        item_indices: np.ndarray,
        ratings: np.ndarray,
        conf_m: float | None = None,
    ) -> np.ndarray:
        """Content TF-IDF user profile score damped by vote-count confidence."""
        raw = self.content_model.score_user_items(item_indices, ratings)
        if conf_m is None:
            conf = self.conf_factor_
        elif conf_m <= 0:
            return raw
        else:
            conf = self.counts_ / (self.counts_ + float(conf_m))
        return (raw * conf).astype(np.float32)

    def resolve_weights(
        self,
        n_hist: int,
        w_cf: float | None = None,
        w_content: float | None = None,
        w_pop: float | None = None,
        w_svd: float | None = None,
        adaptive: bool | None = None,
    ) -> tuple[float, float, float, float]:
        """Resolve `(w_cf, w_content, w_pop, w_svd)` for a user's history size."""
        if w_cf is not None or w_content is not None or w_pop is not None or w_svd is not None:
            return (
                float(self.w_cf if w_cf is None else w_cf),
                float(self.w_content if w_content is None else w_content),
                float(self.w_pop if w_pop is None else w_pop),
                float(self.w_svd if w_svd is None else w_svd),
            )

        if n_hist < self.warm_start_threshold:
            return 0.25, 0.35, 0.40, 0.0

        use_adaptive = self.adaptive_mode if adaptive is None else bool(adaptive)
        if use_adaptive and self.adaptive_tiers:
            for tier in self.adaptive_tiers:
                if n_hist <= int(tier.get("max_ratings", 1_000_000)):
                    return (
                        float(tier.get("w_cf", self.w_cf)),
                        float(tier.get("w_content", self.w_content)),
                        float(tier.get("w_pop", self.w_pop)),
                        float(tier.get("w_svd", 0.0)),
                    )

        return self.w_cf, self.w_content, self.w_pop, self.w_svd

    def _blend_signals(
        self,
        cf_norm: np.ndarray | None,
        ct_norm: np.ndarray | None,
        svd_norm: np.ndarray | None,
        pop: np.ndarray,
        eff_cf: float,
        eff_content: float,
        eff_pop: float,
        eff_svd: float,
        disliked_indices: np.ndarray | None = None,
    ) -> np.ndarray:
        # If CF returned no signal (e.g., user rated only cold-start items), redistribute weight
        if eff_cf > 0 and (cf_norm is None or float(cf_norm.max()) <= 0):
            eff_content += eff_cf * 0.6
            eff_pop += eff_cf * 0.4
            eff_cf = 0.0
        if eff_svd > 0 and (svd_norm is None or float(svd_norm.max()) <= 0):
            eff_cf += eff_svd * 0.7 if cf_norm is not None else 0.0
            eff_content += eff_svd * 0.3 if cf_norm is not None else eff_svd
            eff_svd = 0.0

        scores = np.zeros(self.n_movies, dtype=np.float32)
        if eff_cf > 0 and cf_norm is not None:
            scores += eff_cf * cf_norm
        if eff_content > 0 and ct_norm is not None:
            scores += eff_content * ct_norm
        if eff_svd > 0 and svd_norm is not None:
            scores += eff_svd * svd_norm
        if eff_pop > 0:
            scores += eff_pop * pop

        if disliked_indices is not None and len(disliked_indices) > 0:
            neg_vec = np.ones(len(disliked_indices), dtype=np.float32) * 4.5
            neg_content = self.score_content_gated(disliked_indices, neg_vec)
            scores = scores - 0.15 * _max_normalize(neg_content)
            scores[disliked_indices] = -np.inf
        return scores.astype(np.float32)

    def score_user_items(
        self,
        item_indices: np.ndarray,
        ratings: np.ndarray,
        w_cf: float | None = None,
        w_content: float | None = None,
        w_pop: float | None = None,
        w_svd: float | None = None,
        pop_prior: np.ndarray | None = None,
        disliked_indices: np.ndarray | None = None,
        preferred_genres: list[str] | None = None,
        adaptive: bool | None = None,
    ) -> np.ndarray:
        """Fast full-catalog hybrid scoring (used both for evaluation & serving)."""
        pop = self.pop_prior_ if pop_prior is None else pop_prior
        n_hist = len(item_indices)

        # Case 1: Cold-start user (0 ratings)
        if n_hist == 0:
            scores = pop.copy()
            if preferred_genres:
                pref = {g.strip() for g in preferred_genres if g.strip()}
                if pref:
                    boost = np.array(
                        [1.0 + 0.6 * len(pref & gs) for gs in self._genre_sets],
                        dtype=np.float32,
                    )
                    scores = scores * boost
            return scores

        eff_cf, eff_content, eff_pop, eff_svd = self.resolve_weights(
            n_hist, w_cf=w_cf, w_content=w_content, w_pop=w_pop, w_svd=w_svd, adaptive=adaptive
        )
        if self.svd_model is None:
            eff_svd = 0.0

        cf_norm = _max_normalize(self.item_cf.score_user_items(item_indices, ratings)) if eff_cf > 0 else None
        ct_norm = _max_normalize(self.score_content_gated(item_indices, ratings)) if eff_content > 0 else None
        svd_norm = _max_normalize(self.svd_model.score_user_items(item_indices, ratings)) if (eff_svd > 0 and self.svd_model is not None) else None

        return self._blend_signals(
            cf_norm=cf_norm,
            ct_norm=ct_norm,
            svd_norm=svd_norm,
            pop=pop,
            eff_cf=eff_cf,
            eff_content=eff_content,
            eff_pop=eff_pop,
            eff_svd=eff_svd,
            disliked_indices=disliked_indices,
        )

    def _build_user_explanation(
        self,
        target_idx: int,
        item_indices: np.ndarray,
        ratings: np.ndarray,
        cf_val: float,
        content_val: float,
        strategy: str,
        preferred_genres: list[str] | None = None,
        svd_val: float = 0.0,
    ) -> dict[str, Any]:
        """Construct a strictly factual explanation from actual model signals."""
        seed_info = None
        shared_genres: list[str] = []
        shared_tags: list[str] = []
        reason = ""

        if strategy == "cold_start_genre" and preferred_genres:
            matched = sorted(set(preferred_genres) & self._genre_sets[target_idx])
            if matched:
                reason = f"Matches your interest in {', '.join(matched)} ({int(self.counts_[target_idx]):,} ratings, {float(self.means_[target_idx]):.1f}★ avg)"
                shared_genres = matched
            else:
                reason = (
                    f"Popular acclaimed pick ({int(self.counts_[target_idx]):,} ratings, "
                    f"{float(self.means_[target_idx]):.1f}★ avg)"
                )
        elif strategy == "cold_start_popularity" or len(item_indices) == 0:
            reason = (
                f"Popular acclaimed pick ({int(self.counts_[target_idx]):,} ratings, "
                f"{float(self.means_[target_idx]):.1f}★ avg)"
            )
        else:
            # Prefer Item-CF seed explanation when collaborative signal contributed meaningfully
            seeds = self.item_cf.find_top_seed_movies(item_indices, ratings, target_idx, max_seeds=1)
            if seeds and cf_val > 0.05 and cf_val >= content_val * 0.6:
                seed_idx, _ = seeds[0]
                pos = np.flatnonzero(item_indices == seed_idx)
                seed_rating = float(ratings[pos[0]]) if len(pos) > 0 else 0.0
                seed_info = {
                    "movieId": int(self.movie_ids[seed_idx]),
                    "title": self.titles[seed_idx],
                    "rating": seed_rating,
                }
                ov = ContentBasedRecommender.explain_overlap(
                    self.genres[seed_idx],
                    self.genres[target_idx],
                    self.tags[seed_idx],
                    self.tags[target_idx],
                    max_tags=3,
                )
                shared_genres = ov["shared_genres"]
                shared_tags = ov["shared_tags"]
                reason = f"Because you liked '{self.titles[seed_idx]}' ({seed_rating:.1f}★) — users with similar rating patterns enjoyed this"
                if shared_genres:
                    reason += f" · Genres: {', '.join(shared_genres[:2])}"
                if shared_tags:
                    reason += f" · Tags: {', '.join(shared_tags[:2])}"
            elif content_val > 0.05:
                # Find the user's highest-rated movie with strongest genre/tag overlap
                pos_order = np.argsort(-ratings)[:10]
                best_seed = None
                best_score = -1
                best_ov: dict[str, list[str]] = {"shared_genres": [], "shared_tags": []}
                for p in pos_order:
                    si = int(item_indices[p])
                    if ratings[p] < 3.5:
                        continue
                    ov = ContentBasedRecommender.explain_overlap(
                        self.genres[si],
                        self.genres[target_idx],
                        self.tags[si],
                        self.tags[target_idx],
                        max_tags=3,
                    )
                    ov_score = len(ov["shared_genres"]) + 2 * len(ov["shared_tags"])
                    if ov_score > best_score:
                        best_score = ov_score
                        best_seed = (si, float(ratings[p]))
                        best_ov = ov

                if best_seed and best_score > 0:
                    si, sr = best_seed
                    shared_genres = best_ov["shared_genres"]
                    shared_tags = best_ov["shared_tags"]
                    seed_info = {
                        "movieId": int(self.movie_ids[si]),
                        "title": self.titles[si],
                        "rating": sr,
                    }
                    parts = []
                    if shared_genres:
                        parts.append(f"genres ({', '.join(shared_genres[:2])})")
                    if shared_tags:
                        parts.append(f"tags ({', '.join(shared_tags[:2])})")
                    reason = f"Similar {' & '.join(parts)} to '{self.titles[si]}'"
                else:
                    reason = (
                        f"Popular highly rated pick ({int(self.counts_[target_idx]):,} ratings, "
                        f"{float(self.means_[target_idx]):.1f}★ avg)"
                    )
            elif svd_val > 0.10:
                reason = "Matches latent viewing patterns learned from movies you rated"
            else:
                reason = (
                    f"Popular acclaimed pick ({int(self.counts_[target_idx]):,} ratings, "
                    f"{float(self.means_[target_idx]):.1f}★ avg)"
                )

        return {
            "reason": reason,
            "strategy": strategy,
            "seed_movie": seed_info,
            "shared_genres": shared_genres,
            "shared_tags": shared_tags,
        }

    def recommend_for_user(
        self,
        item_indices: np.ndarray,
        ratings: np.ndarray,
        k: int = 10,
        exclude_indices: np.ndarray | None = None,
        disliked_indices: np.ndarray | None = None,
        preferred_genres: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Generate top-K explained personalized recommendations (single-pass scoring)."""
        n_hist = len(item_indices)
        if n_hist == 0:
            strategy = "cold_start_genre" if preferred_genres else "cold_start_popularity"
            cf_norm = np.zeros(self.n_movies, dtype=np.float32)
            ct_norm = np.zeros(self.n_movies, dtype=np.float32)
            svd_norm = np.zeros(self.n_movies, dtype=np.float32)
            scores = self.score_user_items(
                item_indices=item_indices,
                ratings=ratings,
                disliked_indices=disliked_indices,
                preferred_genres=preferred_genres,
            )
        else:
            if n_hist < self.warm_start_threshold:
                strategy = "warm_start_hybrid"
            elif self.adaptive_mode and self.adaptive_tiers:
                strategy = "adaptive_hybrid"
            else:
                strategy = "personalized_hybrid"

            eff_cf, eff_content, eff_pop, eff_svd = self.resolve_weights(n_hist)
            if self.svd_model is None:
                eff_svd = 0.0

            # Compute each active signal ONCE (fixes duplicate scoring overhead)
            cf_norm = _max_normalize(self.item_cf.score_user_items(item_indices, ratings))
            ct_norm = _max_normalize(self.score_content_gated(item_indices, ratings))
            svd_norm = (
                _max_normalize(self.svd_model.score_user_items(item_indices, ratings))
                if (eff_svd > 0 and self.svd_model is not None)
                else np.zeros(self.n_movies, dtype=np.float32)
            )
            scores = self._blend_signals(
                cf_norm=cf_norm,
                ct_norm=ct_norm,
                svd_norm=svd_norm,
                pop=self.pop_prior_,
                eff_cf=eff_cf,
                eff_content=eff_content,
                eff_pop=eff_pop,
                eff_svd=eff_svd,
                disliked_indices=disliked_indices,
            )

        # Mask already rated/excluded items
        if len(item_indices) > 0:
            scores[item_indices] = -np.inf
        if exclude_indices is not None and len(exclude_indices) > 0:
            scores[exclude_indices] = -np.inf
        if disliked_indices is not None and len(disliked_indices) > 0:
            scores[disliked_indices] = -np.inf

        k_eff = min(k, self.n_movies)
        part = np.argpartition(-scores, kth=k_eff)[:k_eff]
        top_idx = part[np.argsort(-scores[part])]

        results: list[dict[str, Any]] = []
        for idx in top_idx:
            ii = int(idx)
            if not np.isfinite(scores[ii]):
                continue
            cf_v = float(cf_norm[ii])
            ct_v = float(ct_norm[ii])
            svd_v = float(svd_norm[ii])
            pop_v = float(self.pop_prior_[ii])
            explanation = self._build_user_explanation(
                target_idx=ii,
                item_indices=item_indices,
                ratings=ratings,
                cf_val=cf_v,
                content_val=ct_v,
                svd_val=svd_v,
                strategy=strategy,
                preferred_genres=preferred_genres,
            )
            breakdown: dict[str, float] = {
                "cf": round(cf_v, 4),
                "content": round(ct_v, 4),
                "popularity": round(pop_v, 4),
            }
            if svd_v > 0:
                breakdown["svd"] = round(svd_v, 4)
            results.append(
                {
                    "m_idx": ii,
                    "movieId": int(self.movie_ids[ii]),
                    "title": self.titles[ii],
                    "score": round(float(scores[ii]), 4),
                    "signal_breakdown": breakdown,
                    "explanation": explanation,
                }
            )
        return results

    def recommend_similar_movies(
        self,
        m_idx: int,
        k: int = 10,
        exclude_indices: set[int] | None = None,
    ) -> list[dict[str, Any]]:
        """Generate explained similar-movie recommendations (Item-CF + Content hybrid)."""
        excl = set(exclude_indices or set())
        excl.add(m_idx)

        cf_ids, cf_sims = self.item_cf.get_similar(m_idx, k=max(k * 3, 30), exclude_indices=excl)
        ct_ids, ct_sims = self.content_model.get_similar(m_idx, k=max(k * 3, 30), exclude_indices=excl)

        cf_map = {int(i): float(s) for i, s in zip(cf_ids, cf_sims)}
        ct_map = {int(i): float(s) for i, s in zip(ct_ids, ct_sims)}

        # Item cold-start fallback when movie lacks sufficient CF ratings
        if not cf_map:
            strategy = "content_cold_item"
            w_cf_eff, w_ct_eff = 0.0, 1.0
        else:
            strategy = "hybrid_similar"
            w_cf_eff, w_ct_eff = self.sim_w_cf, self.sim_w_content

        candidates = set(cf_map.keys()) | set(ct_map.keys())
        if not candidates:
            # Extreme fallback: no CF and empty TF-IDF vector
            top_ids, top_sc = self.pop_wr.recommend_top_k(k=k, exclude_indices=excl)
            return [
                {
                    "m_idx": int(i),
                    "movieId": int(self.movie_ids[int(i)]),
                    "title": self.titles[int(i)],
                    "score": round(float(s), 4),
                    "signal_breakdown": {"cf": 0.0, "content": 0.0, "popularity": round(float(self.pop_prior_[int(i)]), 4)},
                    "explanation": {
                        "reason": "Popular fallback (limited metadata and rating history)",
                        "strategy": "popularity_cold_item",
                        "shared_genres": [],
                        "shared_tags": [],
                    },
                }
                for i, s in zip(top_ids, top_sc)
            ]

        max_cf = max(cf_map.values(), default=1.0) or 1.0
        max_ct = max(ct_map.values(), default=1.0) or 1.0

        scored: list[tuple[int, float, float, float]] = []
        for cid in candidates:
            c_cf = cf_map.get(cid, 0.0) / max_cf
            c_ct = (ct_map.get(cid, 0.0) / max_ct) * (0.5 + 0.5 * float(self.conf_factor_[cid]))
            blended = w_cf_eff * c_cf + w_ct_eff * c_ct
            scored.append((cid, blended, c_cf, c_ct))

        scored.sort(key=lambda x: x[1], reverse=True)
        out: list[dict[str, Any]] = []
        for cid, blended, c_cf, c_ct in scored[:k]:
            ov = ContentBasedRecommender.explain_overlap(
                self.genres[m_idx],
                self.genres[cid],
                self.tags[m_idx],
                self.tags[cid],
                max_tags=4,
            )
            parts = []
            if c_cf > 0.15:
                parts.append("frequently liked by the same viewers")
            if ov["shared_genres"]:
                parts.append(f"genres: {', '.join(ov['shared_genres'][:2])}")
            if ov["shared_tags"]:
                parts.append(f"tags: {', '.join(ov['shared_tags'][:2])}")
            reason = " · ".join(parts).capitalize() if parts else "Similar metadata profile"

            out.append(
                {
                    "m_idx": cid,
                    "movieId": int(self.movie_ids[cid]),
                    "title": self.titles[cid],
                    "score": round(blended, 4),
                    "signal_breakdown": {
                        "cf": round(c_cf, 4),
                        "content": round(c_ct, 4),
                        "popularity": round(float(self.pop_prior_[cid]), 4),
                    },
                    "explanation": {
                        "reason": reason,
                        "strategy": strategy,
                        "shared_genres": ov["shared_genres"],
                        "shared_tags": ov["shared_tags"],
                    },
                }
            )
        return out

    def save_config(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        cfg = {
            "w_cf": self.w_cf,
            "w_content": self.w_content,
            "w_pop": self.w_pop,
            "w_svd": self.w_svd,
            "pop_signal": self.pop_signal,
            "content_conf_m": self.content_conf_m,
            "warm_start_threshold": self.warm_start_threshold,
            "sim_w_cf": self.sim_w_cf,
            "sim_w_content": self.sim_w_content,
            "adaptive_mode": self.adaptive_mode,
            "adaptive_tiers": self.adaptive_tiers,
        }
        path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    @classmethod
    def load_from_artifacts(
        cls,
        processed_dir: Path,
        models_dir: Path,
    ) -> "HybridRecommender":
        from cinewise.features import load_content_artifacts

        movies_df = pd.read_parquet(processed_dir / "movies.parquet")
        X_content, _, top_tags_df = load_content_artifacts(processed_dir / "content")
        pop_wr = PopularityRecommender.load(models_dir / "popularity_wr.joblib")
        pop_count = PopularityRecommender.load(models_dir / "popularity_count.joblib")
        content_model = ContentBasedRecommender.load(X_content, models_dir / "content_neighbors.npz")
        item_cf = ItemCFRecommender.load(models_dir / "item_cf.npz")

        svd_path = models_dir / "svd_cf.npz"
        svd_model = TruncatedSVDRecommender.load(svd_path) if svd_path.exists() else None

        cfg_path = models_dir / "hybrid_config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}

        return cls(
            pop_wr=pop_wr,
            pop_count=pop_count,
            content_model=content_model,
            item_cf=item_cf,
            movies_df=movies_df,
            top_tags_df=top_tags_df,
            svd_model=svd_model,
            **cfg,
        )
