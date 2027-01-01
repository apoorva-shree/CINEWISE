# 🎬 WatchNext
### An End-to-End Movie Recommendation Platform

**Discover movies. Find your next favourite.**

WatchNest is a full-stack movie recommendation platform powered by machine learning, built using the MovieLens 32M dataset. It combines multiple recommendation algorithms with REST APIs, persistent database storage, and an interactive application interface to deliver personalized movie discovery.

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Frontend-FF4B4B?logo=streamlit&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-Database-4169E1?logo=postgresql&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Containerization-2496ED?logo=docker&logoColor=white)

---

## 🎯 Project Overview

WatchNest addresses the challenge of discovering relevant movies from a large movie catalog.

Instead of relying exclusively on popularity or average ratings, the platform uses multiple recommendation strategies to identify movies based on metadata, user-rating interactions, and latent preference patterns.

The platform integrates:

- Content-based filtering using TF-IDF and cosine similarity.
- Item-based collaborative filtering.
- Truncated Singular Value Decomposition (SVD).
- Hybrid recommendation strategies.
- User authentication and personalized application features.
- RESTful APIs for frontend-backend communication.
- PostgreSQL for persistent application data.

The project combines machine learning experimentation with practical full-stack application development.

---

## ✨ Key Features

| Feature | Description |
|---|---|
| 🎬 Movie Discovery | Explore the available movie catalog. |
| 🤖 Personalized Recommendations | Get movie suggestions using trained ML models. |
| 🧠 Multiple Algorithms | Popularity, content-based, collaborative and SVD approaches. |
| 🔀 Hybrid Recommendations | Combine multiple recommendation signals. |
| 🎞️ Movie Details | Explore individual movie information. |
| ⭐ Ratings | Rate movies and store personal ratings. |
| 📋 Watchlist | Save movies for later. |
| 🔐 Authentication | Register and log in securely. |
| 👤 User Profiles | Access user-specific information. |
| 📊 Recommendation Insights | Explore model and recommendation information. |

---

## ⚙️ Recommendation System

WatchNest uses an offline machine learning pipeline to process the MovieLens dataset, train recommendation models, and evaluate their performance.

### Algorithms

**1. Popularity-Based Filtering**

Provides baseline recommendations using movie popularity and Bayesian weighted ratings.

**2. Content-Based Filtering**

Uses TF-IDF to represent movie metadata as numerical vectors and cosine similarity to identify similar movies.

\[
Similarity(A,B)=
\frac{A\cdot B}{\|A\|\|B\|}
\]

**3. Item-Based Collaborative Filtering**

Identifies relationships between movies using user-rating interactions.

**4. Truncated SVD**

Uses matrix factorization to capture latent relationships between users and movies.

**5. Hybrid Recommendation System**

Combines collaborative filtering, content-based filtering, and SVD outputs to generate personalized recommendations.

The selected evaluation configuration uses:

| Component | Weight |
|---|---:|
| Item-Based Collaborative Filtering | 40% |
| Confidence-Gated Content-Based Filtering | 15% |
| Truncated SVD | 45% |

The deployed model configuration should be verified against the currently loaded model artifacts.

---

## 📊 Model Evaluation

Models are evaluated using ranking-based metrics.

| Metric | Purpose |
|---|---|
| Precision@10 | Relevance of the top 10 recommendations. |
| Recall@10 | Relevant movies successfully retrieved. |
| NDCG@10 | Quality of recommendation ranking. |
| Hit Rate@10 | Users receiving at least one relevant recommendation. |
| Novelty | Ability to recommend less common movies. |
| Catalog Coverage | Diversity of movies recommended across users. |

### Evaluation Results

Dataset: MovieLens 32M  
Test users: 5,000  
Recommendation cut-off: Top 10  
Relevance threshold: Rating ≥ 4.0

| Model | Precision@10 | Recall@10 | NDCG@10 |
|---|---:|---:|---:|
| Bayesian Popularity | 0.02112 | 0.03448 | 0.03349 |
| Most Rated | 0.03008 | 0.04951 | 0.04768 |
| Content-Based | 0.01992 | 0.03446 | 0.03321 |
| Item-Based CF | 0.04944 | 0.08372 | 0.07947 |
| Truncated SVD | 0.05596 | 0.09567 | 0.08806 |
| Fixed Hybrid | 0.05104 | 0.08728 | 0.08182 |
| Adaptive Hybrid | 0.05174 | 0.08764 | 0.08285 |
| **Hybrid + SVD** | **0.05606** | **0.09450** | **0.08921** |

Hybrid + SVD achieved the highest Precision@10 and NDCG@10 among the evaluated configurations.

Compared with Fixed Hybrid, it improved:

- Precision@10 by 9.84%.
- Recall@10 by 8.27%.
- NDCG@10 by 9.03%.

However, catalog coverage decreased from 1.037% to 0.901%, highlighting the trade-off between recommendation relevance and diversity.

Source: `reports/final_evaluation.json`.

---

## 🏗️ System Architecture

WatchNest follows a layered architecture with separate frontend, backend, database, and machine learning components.

```text
              STREAMLIT FRONTEND
                      |
                      | HTTP Requests
                      | REST API
                      v
                FASTAPI BACKEND
                      |
          +-----------+-----------+
          |           |           |
          v           v           v
    AUTHENTICATION  MOVIE      RECOMMENDATION
      SERVICES     SERVICES      SERVICES
          |           |           |
          +-----------+-----------+
                      |
             +--------+--------+
             |                 |
             v                 v
         POSTGRESQL        ML ARTIFACTS
             |                 |
             v                 v
       User Data          Trained Models
       Ratings            Similarity Data
       Watchlists         Model Metadata
```

### Component Responsibilities

**Streamlit — Frontend**

Provides the interactive user interface for movie discovery, recommendations, ratings, watchlists, and account management.

**FastAPI — Backend**

Handles incoming HTTP requests, authentication, business logic, recommendation services, and database communication.

**PostgreSQL — Database**

Stores persistent application data, including user accounts, ratings, and watchlists.

**Machine Learning Layer**

Contains trained recommendation models and supporting artifacts used to generate personalized movie suggestions.

**Docker Compose**

Orchestrates the application services and provides a consistent local development environment.

---

## 🔌 REST API Architecture

WatchNest uses FastAPI to expose backend functionality through RESTful endpoints.

The frontend communicates with the backend over HTTP instead of directly accessing the database or loading recommendation models.

### API Responsibilities

| API Module | Responsibility |
|---|---|
| Authentication API | User registration, login and authentication. |
| Movie API | Retrieve movie information and movie details. |
| Recommendation API | Generate personalized movie recommendations. |
| Rating API | Submit and retrieve movie ratings. |
| Watchlist API | Add, retrieve and remove saved movies. |
| User API | Retrieve user-related information. |

### Request-Response Workflow

```text
       USER ACTION
            |
            v
      STREAMLIT UI
            |
            v
       API CLIENT
            |
            | HTTP Request
            v
      FASTAPI ROUTER
            |
            v
     SERVICE / BUSINESS LOGIC
            |
       +----+----+
       |         |
       v         v
   POSTGRESQL   ML MODELS
       |         |
       +----+----+
            |
            v
       API RESPONSE
            |
            v
      STREAMLIT UI
            |
            v
      DISPLAY RESULTS
```

### API Documentation

FastAPI automatically generates interactive API documentation.

Once the backend is running, access:

- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`
- API root: `http://localhost:8000/`

Swagger UI allows developers to inspect available endpoints, understand request parameters, view response schemas, and test supported API operations.

**Note:** Actual endpoint paths and HTTP methods are defined by the backend implementation and can be inspected through Swagger UI.

---

## 🔐 Authentication and Data Management

WatchNest supports user accounts and authenticated application functionality.

- Passwords are protected using Argon2 hashing.
- JWT-based authentication is used for authenticated requests.
- PostgreSQL provides persistent storage.
- User-specific ratings and watchlists are maintained separately from the offline ML model artifacts.

This separation allows the recommendation engine and application data layer to operate independently.

---

## 🛠️ Technology Stack

| Layer | Technology | Purpose |
|---|---|---|
| Language | Python | Backend and ML development |
| Data Processing | Pandas, NumPy, PyArrow | Data preparation |
| Machine Learning | Scikit-learn, SciPy | Recommendation algorithms |
| Text Processing | TF-IDF | Movie metadata representation |
| Matrix Factorization | TruncatedSVD | Latent preference patterns |
| Backend | FastAPI | REST API development |
| Frontend | Streamlit | User interface |
| Database | PostgreSQL | Persistent storage |
| Authentication | JWT, Argon2 | Secure authentication |
| Model Persistence | Joblib, NumPy | Model artifacts |
| Containerization | Docker, Docker Compose | Service orchestration |
| Testing | Pytest | Automated testing |

---

## 🚀 Running Locally

### Prerequisites

- Python 3.11+
- Docker Desktop
- Git

### 1. Clone the Repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd WatchNest
```

### 2. Configure Environment Variables

```powershell
Copy-Item .env.example .env
```

Configure the required database credentials and JWT secret in `.env`.

Never commit actual secrets or your local `.env` file.

### 3. Start the Application

Make sure Docker Desktop is running.

```bash
docker compose up --build
```

Docker Compose starts the PostgreSQL database, FastAPI backend, and Streamlit frontend.

### 4. Access the Application

| Service | URL |
|---|---|
| WatchNest Frontend | http://localhost:8501 |
| FastAPI Backend | http://localhost:8000 |
| Swagger API Docs | http://localhost:8000/docs |
| ReDoc | http://localhost:8000/redoc |

---

## 🧪 Testing and Quality Assurance

WatchNest includes automated testing and application-level workflow validation.

The latest focused end-to-end QA run verified seven application workflows successfully.

The verification included:

- User registration and authentication.
- Movie discovery.
- Recommendation generation.
- Movie ratings.
- Watchlist operations.
- Database-backed application workflows.
- Backend and frontend integration.

The QA run used the live FastAPI application, PostgreSQL 16, and the loaded Hybrid + SVD recommender containing 87,585 movies.

Automated tests can be executed using:

```bash
pytest
```

The automated test suite and end-to-end workflow validation are separate verification activities.

---

## 🔭 Limitations and Future Improvements

- Improve catalog coverage while maintaining recommendation relevance.
- Address cold-start problems for new users and movies.
- Incorporate richer movie metadata.
- Explore additional hybrid recommendation strategies.
- Introduce cloud deployment and production monitoring.
- Add broader browser-based end-to-end testing.
- Explore model updates based on newly collected user interactions.

---

## 📚 Dataset and Acknowledgements

WatchNest uses the **MovieLens 32M dataset** provided by GroupLens Research.

Dataset: https://grouplens.org/datasets/movielens/32m/

Raw dataset files are excluded from version control because of their size.

---

## 👩‍💻 Author

**Apoorva Shree**

B.Tech — Artificial Intelligence & Data Engineering  
IIIT Kota

- GitHub: https://github.com/apoorva-shree
- LinkedIn: https://www.linkedin.com/in/apoorvashree

---

<div align="center">

### WatchNest 🎬

*Discover more. Watch better.*

</div>
