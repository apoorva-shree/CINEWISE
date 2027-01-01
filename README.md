# CINEWISE 🎬
### A Full-Stack Movie Recommendation System

CINEWISE is a movie recommendation platform built to explore how collaborative filtering, content-based filtering, and latent-factor modelling can work together to generate personalized movie recommendations.

Built using the **MovieLens 32M dataset**, the project combines an offline machine learning pipeline with a FastAPI backend, PostgreSQL database, and Streamlit frontend.

The goal is not just to recommend popular movies, but to build and evaluate recommendation algorithms, understand their trade-offs, and make the resulting system accessible through a functional application.

---

## Key Highlights

- Trained and evaluated multiple recommendation approaches on MovieLens 32M.
- Implemented popularity-based, content-based, collaborative-filtering, and SVD-based recommenders.
- Developed a hybrid recommendation strategy combining three recommendation signals.
- Evaluated recommendation quality using Precision@10, Recall@10, NDCG@10, and Hit Rate@10.
- Built a full-stack application with FastAPI, PostgreSQL, and Streamlit.
- Implemented user authentication and persistent user-specific application data.

## Recommendation Performance

The final evaluation compares recommendation models on **5,000 held-out test users**, using a top-10 recommendation setting and a relevance threshold of 4.0.

| Model | Precision@10 | Recall@10 | NDCG@10 |
|---|---:|---:|---:|
| Bayesian Popularity | 0.02112 | 0.03448 | 0.03349 |
| Most Rated | 0.03008 | 0.04951 | 0.04768 |
| Content-Based (Confidence-Gated) | 0.01992 | 0.03446 | 0.03321 |
| Item-Based Collaborative Filtering | 0.04944 | 0.08372 | 0.07947 |
| TruncatedSVD (k=32) | 0.05596 | 0.09567 | 0.08806 |
| Fixed Hybrid (85% CF / 15% Content) | 0.05104 | 0.08728 | 0.08182 |
| Adaptive Hybrid | 0.05174 | 0.08764 | 0.08285 |
| **Hybrid + SVD** | **0.05606** | **0.09450** | **0.08921** |

### Selected Hybrid Configuration

The best-performing evaluated hybrid configuration combines:

- **40%** Item-Based Collaborative Filtering
- **15%** Confidence-Gated Content-Based Filtering
- **45%** TruncatedSVD

Compared with the earlier fixed hybrid, the Hybrid + SVD configuration achieved:

- **9.84% improvement** in Precision@10.
- **8.27% improvement** in Recall@10.
- **9.03% improvement** in NDCG@10.

The improvement comes with a reduction in recommendation diversity: the number of distinct movies recommended across the evaluation users decreased from 908 to 789.

This highlights an important recommendation-system trade-off between relevance and catalog coverage.

*Evaluation source: `reports/final_evaluation.json`.*

## System Architecture

CINEWISE separates model training, API logic, data persistence, and user interface responsibilities.

```text
                 ┌──────────────────────┐
                 │    Streamlit UI      │
                 │                      │
                 │ Discover / Recommend │
                 │ Watchlist / Profile  │
                 └──────────┬───────────┘
                            │
                            ▼
                 ┌──────────────────────┐
                 │     FastAPI          │
                 │                      │
                 │ Authentication       │
                 │ Recommendation APIs  │
                 │ Application Logic    │
                 └──────────┬───────────┘
                            │
                ┌───────────┴───────────┐
                ▼                       ▼
       ┌─────────────────┐     ┌─────────────────┐
       │   PostgreSQL    │     │  ML Artifacts   │
       │                 │     │                 │
       │ Users           │     │ CF Model        │
       │ Ratings         │     │ Content Index   │
       │ Watchlists      │     │ SVD Model       │
       │ User Data       │     │ Model Metadata  │
       └─────────────────┘     └─────────────────┘

                 Offline ML Pipeline
                          │
                          ▼
                 MovieLens 32M Data
```

## Machine Learning Pipeline

### 1. Data Processing

- Uses MovieLens 32M ratings and movie metadata.
- Cleans and transforms the raw dataset.
- Prepares structured movie and rating data for recommendation algorithms.
- Uses efficient sparse representations for user-item interactions.

### 2. Recommendation Algorithms

**Popularity-Based Recommendation**

Establishes baseline recommendations using movie popularity and rating information.

**Content-Based Filtering**

Uses movie metadata and TF-IDF representations to identify movies with similar content.

**Item-Based Collaborative Filtering**

Uses user-rating patterns to identify relationships between movies and recommend items based on collaborative behaviour.

**TruncatedSVD**

Applies matrix factorization to learn lower-dimensional representations of the user-item interaction matrix and capture latent preference patterns.

**Hybrid Recommendation**

Combines collaborative, content-based, and latent-factor recommendation signals to improve recommendation relevance.

### 3. Model Evaluation

Models are compared using:

- Precision@10
- Recall@10
- NDCG@10
- Hit Rate@10
- Novelty
- Catalog Coverage

The evaluation process also includes validation-based model selection and paired bootstrap comparisons for assessing differences between recommendation approaches.

## Application Features

### Home
A personalized entry point for discovering movies and accessing recommendations.

### Discover Movies
Browse and explore movies through the application interface.

### Personalized Recommendations
Access recommendations generated by the recommendation system.

### Movie Details
View available movie information and interact with movie-related features.

### Watchlist and Ratings
Manage saved movies and personal ratings.

### Recommendation Insights
Explore recommendation-related information and model insights exposed by the application.

### User Profile
Access account and user-specific application features.

## Technology Stack

| Component | Technologies |
|---|---|
| Programming Language | Python |
| Machine Learning | Scikit-learn, NumPy, SciPy |
| Data Processing | Pandas, PyArrow |
| Recommendation Models | TF-IDF, Collaborative Filtering, TruncatedSVD |
| Backend | FastAPI |
| Frontend | Streamlit |
| Database | PostgreSQL |
| Authentication | JWT, Argon2 |
| Model Persistence | Joblib, NumPy |
| Containerization | Docker, Docker Compose |
| Testing | Pytest |

## Project Structure

```text
CINEWISE/
│
├── app/
│   ├── backend/
│   │   ├── main.py
│   │   ├── ...
│   │   └──
│   │
│   └── frontend/
│       ├── Home.py
│       ├── client.py
│       ├── pages/
│       └── views/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│
├── reports/
│   └── final_evaluation.json
│
├── scripts/
│   └── train_models.py
│
├── tests/
│
├── pyproject.toml
├── docker-compose.yml
├── .env.example
├── .gitignore
└── README.md
```

*The structure above is a high-level overview; individual modules and supporting files are omitted for readability.*

## Running Locally

### Prerequisites

- Python 3.11+
- Docker Desktop
- Git

### 1. Clone the Repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd CINEWISE
```

### 2. Configure Environment Variables

```powershell
Copy-Item .env.example .env
```

Update the environment variables in `.env`, including the database password and JWT secret.

### 3. Start the Application

```bash
docker compose up --build
```

### 4. Access the Application

| Service | URL |
|---|---|
| Streamlit Frontend | http://localhost:8501 |
| FastAPI Backend | http://localhost:8000 |
| API Documentation | http://localhost:8000/docs |

*These are the expected local service addresses; they assume the corresponding ports are configured in Docker Compose.*

## Testing

Run the automated test suite from the project root:

```bash
pytest
```

The project has previously passed its backend and ML regression suite with **21 passed tests**.

## Design Decisions and Trade-offs

A few important engineering decisions shaped this project:

- **Sparse representations:** Used to handle large user-item interaction data more efficiently.
- **Offline model training:** Keeps computationally intensive model fitting separate from application requests.
- **Hybrid recommendations:** Combines complementary recommendation signals instead of relying on one algorithm.
- **PostgreSQL persistence:** Separates persistent user data from offline model artifacts.
- **FastAPI and Streamlit:** Keeps backend services and user interface responsibilities separate without introducing unnecessary frontend complexity.
- **Docker Compose:** Provides a consistent way to run the application services together.

## Limitations and Future Improvements

CINEWISE is an evolving project. Some areas that can be improved include:

- Better handling of cold-start users and movies.
- Improving recommendation diversity without sacrificing relevance.
- Incorporating richer movie metadata, such as plot descriptions and additional contextual signals.
- Adding more extensive live integration and end-to-end tests.
- Deploying the complete application to a cloud environment.
- Monitoring recommendation quality as new user interactions become available.

## Dataset

This project uses the **MovieLens 32M dataset** provided by GroupLens.

Dataset: https://grouplens.org/datasets/movielens/32m/

The raw dataset is not included in this repository due to its size.

## Author

**Apoorva Shree**

B.Tech — Artificial Intelligence & Data Engineering  
IIIT Kota

GitHub: [https://github.com/apoorva-shree]  
LinkedIn: [www.linkedin.com/in/apoorvashree]

---

*Built as an end-to-end machine learning and software engineering project to explore recommendation algorithms, model evaluation, backend development, and application integration.*