# MovieLens 32M — Exploratory Data Analysis Report

Generated automatically by `scripts/run_eda.py` (runtime: 13.7s).

## 1. Dataset Overview & Integrity

| File | Rows | Key Quality Checks |
| --- | ---: | --- |
| `movies.csv` | 87,585 | 0 nulls; 203 duplicate titles; 7,080 (8.08%) with `(no genres listed)` |
| `links.csv` | 87,585 | Exact `movieId` match with `movies.csv`: **True**; missing `tmdbId`: 124 (0.14%) |
| `tags.csv` | 2,000,072 | 17 null tags; 23 empty after strip; 15 duplicate `(user, movie, normalized_tag)` pairs |
| `ratings.csv` | 32,000,204 | 0 nulls; sorted by `(userId, movieId)`: **True**; duplicate `(userId, movieId)` pairs: **0** |

## 2. Movie & Rating Overlap (Cold-Start Reality)

- Total movies in catalog: **87,585**
- Rated **and** tagged: **48,170**
- Rated only (no tags): **36,262**
- Tagged only (0 ratings — cold-start items): **3,153**
- Neither rated nor tagged: **0**

## 3. Rating Behavior & Sparsity

- Unique users: **200,948** (all users have ≥20 ratings: **True**)
- Unique rated movies: **84,432**
- Matrix density: **0.1886%** (sparsity: **99.8114%**)
- Global rating mean: **3.5404**, std: **1.059**
- Ratings per user percentiles: p10=25, median=73, p90=364, p99=1290, max=33332
- Ratings per movie percentiles: p10=1, median=5, p90=249, p99=9263, max=102929

![Rating Distribution](figures/rating_distribution.png)

## 4. Long-Tail Popularity & Small-Sample Bias

- **18,607** movies have only **1 rating**; **40,548** have <5 ratings; **61,082** have <20 ratings.
- **12,191** movies have ≥100 ratings; **4,397** have ≥1,000 ratings.
- Popularity concentration: top **1%** of movies capture **54.85%**, top **5%** capture **88.58%**, and top **10%** capture **95.7%** of all ratings.
- **1,445** movies have a raw average rating of **5.00** (max vote count among them: **4**). This quantitatively justifies using a Bayesian/weighted rating formula for the popularity baseline.

![Long-Tail Analysis](figures/long_tail_analysis.png)
![Small-Sample Bias](figures/small_sample_bias.png)

## 5. Genres & Release Years

- Titles ending in `(YYYY)`: **86,968** (99.3%); without single year: **617** (range titles: 1).
- Release year range parsed: **1874–2023**.
- Average genres per movie: **1.68**; `7,080` movies have `(no genres listed)`.
- Top 5 genres: Drama (34,175), Comedy (23,124), Thriller (11,823), Romance (10,369), Action (9,668).

![Genres Analysis](figures/genres_analysis.png)
![Release Years](figures/release_years.png)

## 6. Tags Quality & Coverage

- Unique normalized tags: **131,644** across **51,323** movies (58.6% catalog coverage).
- Singleton tags (used only once): **67,831** (**51.53%**) — strong evidence that TF-IDF needs `min_df` filtering to drop noise.
- Tags with ≥5 uses: **30,774**; ≥20 uses: **10,932**.
- Movies with ≥5 tags: **28,801**; ≥10 tags: **18,299**.
- Date range: `2005-12-24` to `2023-10-12` (tags only begin in late 2005, 10 years after ratings).

## 7. Temporal Trends & Split Implications

- Ratings span `1995-01-09` to `2023-10-13`.
- Approximate global timestamp quantiles:
  - 70%: `2016-10-15`
  - 80%: `2018-10-04`
  - 85%: `2019-11-12`
  - 90%: `2020-11-07`

![Temporal Trends](figures/temporal_trends.png)

## 8. Key Decisions Informed for Milestone 2

1. **Temporal split strategy:** Use a **per-user chronological split** (latest interactions for val/test per user, e.g., 80% / 10% / 10% by timestamp within each user, or holdout latest $N$ positive interactions) so every evaluated user has training history while strictly enforcing future prediction (`max_train_ts <= min_val_ts <= min_test_ts` per user) and preventing leakage. Also evaluate **tags strictly from the training window** when building content TF-IDF features to avoid tag leakage.
2. **Duplicate & null cleanup:** `ratings.csv` has 0 nulls and exact duplicate check is recorded above. Drop 17 null/empty tags and deduplicate normalized `(userId, movieId, tag)` entries.
3. **Cold-start handling:** 3,153 catalog movies have 0 ratings; these must gracefully fall back to content-based / genre similarity and popularity rather than failing in item-CF.
4. **Feature filtering:** Filter rare/singleton tags (`min_df >= 5` or `>= 10`) in TF-IDF to remove typo/personal noise while preserving high-signal tags.
5. **Memory efficiency:** Convert `ratings.csv` once to typed Parquet (`int32`, `float32`, `int64`) and build sparse CSR matrices in Milestone 2. For item-CF evaluation & serving, store top-K sparse neighbors rather than dense `N × N` matrices.
