 <div align="center">

# 🎬 CINEWISE

### An End-to-End Movie Recommendation Platform

**Discover movies through data-driven recommendations.**

Built with MovieLens 32M, combining recommendation algorithms with a full-stack application.

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Frontend-FF4B4B?logo=streamlit&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-Database-4169E1?logo=postgresql&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Containerization-2496ED?logo=docker&logoColor=white)

</div>

---

## 📌 Table of Contents

- [Overview](#-project-overview)
- [Key Features](#-key-features)
- [Recommendation Pipeline](#-how-the-recommendation-system-works)
- [Recommendation Algorithms](#-recommendation-algorithms)
- [Model Evaluation](#-model-evaluation)
- [System Architecture](#-system-architecture)
- [Application Workflow](#-application-workflow)
- [Technology Stack](#-technology-stack)
- [Project Structure](#-project-structure)
- [Running Locally](#-running-locally)
- [Testing](#-testing)
- [Limitations and Future Improvements](#-limitations--future-improvements)
- [Dataset and Acknowledgements](#-dataset--acknowledgements)
- [Author](#-author)

---

## 🎯 Project Overview

CINEWISE is a full-stack movie recommendation platform built using the **MovieLens 32M dataset**.

Traditional movie discovery often relies on popularity, ratings, or manually browsing large catalogs. Recommendation systems make this process more personalized by identifying patterns in user preferences and similarities between movies.

CINEWISE explores this problem through multiple recommendation strategies:

- **Movie metadata** to identify movies with similar characteristics.
- **User-rating interactions** to identify patterns in movie preferences.
- **Latent-factor representations** to capture hidden relationships between users and movies.
- **Hybrid recommendation logic** to combine complementary model outputs.

The project focuses on two aspects:

| Area | Focus |
|---|---|
| Machine Learning | Building, comparing, and evaluating recommendation algorithms. |
| Software Engineering | Integrating trained models into an application with APIs, authentication, persistent storage, and a user interface. |

The trained recommendation models are integrated into a backend service, which communicates with a Streamlit application and a PostgreSQL database.

---

## ✨ Key Features

| Feature | Description |
|---|---|
| 🎬 Movie Discovery | Browse and explore movies available in the catalog. |
| 🤖 Personalized Recommendations | Receive movie suggestions through the recommendation system. |
| 🧠 Multiple Recommendation Models | Compare popularity, content-based, collaborative, and SVD approaches. |
| 🔀 Hybrid Recommendations | Combine collaborative, content-based, and latent-factor signals. |
| 🎞️ Movie Details | View available information about individual movies. |
| ⭐ Movie Ratings | Record personal movie ratings. |
| 📋 Watchlist | Save movies for later viewing. |
| 🔐 User Authentication | Account registration and login. |
| 👤 User Profiles | Access user-specific application information. |
| 📊 Recommendation Insights | Explore recommendation-related information and model insights. |

---

## Application Preview

### Home Page
![Home Page](docs/screenshots/home.png)

### Discover Movies
![Discover Movies](docs/screenshots/discover.png)

### Personalized Recommendations
![Recommendations](docs/screenshots/recommendations.png)

### Recommendation Insights
![Insights](docs/screenshots/insights.png)

### Watchlist & Ratings
![Watchlist](docs/screenshots/watchlist.png)

---

## ⚙️ How the Recommendation System Works

CINEWISE uses an offline machine learning pipeline to prepare data, train recommendation models, and evaluate their performance.

### Recommendation Pipeline

```text
                 MOVIELENS 32M DATASET
                           |
                           v
                    DATA PROCESSING
                           |
                +----------+----------+
                |                     |
                v                     v
          MOVIE METADATA         USER RATINGS
                |                     |
                v                     v
         CONTENT FEATURES       INTERACTION DATA
                |                     |
                v              +------+------+
             TF-IDF            |             |
                |              v             v
                |           ITEM-CF        Truncated
                |                           SVD
                |              |             |
                +--------------+-------------+
                               |
                               v
                       HYBRID RECOMMENDER
                               |
                               v
                        MODEL EVALUATION
                               |
                               v
                       SAVED MODEL ARTIFACTS
                               |
                               v
                         FASTAPI BACKEND
                               |
                               v
                       STREAMLIT FRONTEND
```

### 1. Data Processing

The MovieLens dataset contains movie information and user-rating interactions.

The preprocessing pipeline prepares the data for different recommendation approaches.

Key operations include:

- Loading and validating source data.
- Cleaning and transforming movie and rating information.
- Preparing user-item interaction data.
- Generating sparse representations for computational efficiency.
- Preparing features required by individual recommendation models.

Sparse representations are particularly useful because most users have rated only a small fraction of the available movies.

### 2. Model Training

Individual recommendation models are trained and evaluated using the processed data.

Each model captures a different type of relationship:

- Popularity models capture overall movie preference signals.
- Content-based filtering captures movie similarity.
- Collaborative filtering captures relationships from user-rating behaviour.
- SVD captures latent patterns in the user-item interaction matrix.

### 3. Model Evaluation

Models are compared using ranking-based recommendation metrics.

Evaluation results help identify which approaches produce more relevant recommendations and which configuration performs best on the evaluation data.

### 4. Application Integration

Trained models and supporting artifacts are saved for reuse.

The backend exposes application functionality through APIs, while the frontend provides the user-facing experience.

---

## 🧠 Recommendation Algorithms

CINEWISE implements multiple recommendation approaches to understand their individual strengths and limitations.

### 1. Popularity-Based Recommendation

Popularity-based recommenders provide a baseline by ranking movies using rating information.

Two approaches are evaluated:

**Most Rated**

Prioritizes movies with a larger number of ratings.

**Bayesian Weighted Rating**

Uses a weighted rating formula to balance a movie's average rating against the overall rating distribution and number of ratings.

These approaches are useful as simple baselines, but they do not capture individual user preferences.

### 2. Content-Based Filtering

Content-based filtering recommends movies based on their metadata and similarity to other movies.

CINEWISE uses **TF-IDF (Term Frequency–Inverse Document Frequency)** to represent movie metadata as numerical feature vectors.

Cosine similarity measures the similarity between movie representations.

$$
\operatorname{Similarity}(A,B)=
\frac{A\cdot B}{\|A\|\|B\|}
$$

Movies with more similar feature representations receive higher similarity scores.

A confidence-gated version is also evaluated to control the contribution of content-based recommendations.

**Limitation:** Content-based recommendations depend on the quality and availability of movie metadata. They also have limited ability to discover preferences that are not represented in the metadata.

### 3. Item-Based Collaborative Filtering

Item-Based Collaborative Filtering identifies relationships between movies using user-rating interactions.

The underlying idea is that movies rated similarly by users may be relevant to similar audiences.

The system uses a sparse user-item interaction representation to calculate movie relationships and generate recommendations.

This approach can capture preference patterns that are not directly available in movie metadata.

**Limitation:** Its effectiveness depends on sufficient rating interactions and can be affected by sparse user-item data.

### 4. Truncated Singular Value Decomposition (SVD)

SVD is a matrix factorization technique used to discover latent relationships in user-item interaction data.

Instead of relying only on direct movie similarity, it represents users and movies in a lower-dimensional latent space.

This allows the model to capture hidden preference patterns from rating interactions.

CINEWISE evaluates TruncatedSVD with different latent dimensions and includes its output in hybrid recommendation experiments.

### 5. Hybrid Recommendation System

A hybrid recommender combines multiple recommendation approaches to leverage their complementary strengths.

CINEWISE evaluates:

- Fixed-weight hybrid recommendations.
- Adaptive hybrid recommendations.
- SVD-enhanced hybrid recommendations.

The selected configuration in the latest evaluation report is:

| Recommendation Component | Weight |
|---|---:|
| Item-Based Collaborative Filtering | 40% |
| Confidence-Gated Content-Based Filtering | 15% |
| TruncatedSVD | 45% |
| **Total** | **100%** |

The weighted combination uses collaborative patterns, movie metadata, and latent user-item relationships together.

The configuration was selected through model evaluation. The live application's loaded artifact should be verified separately before assuming that it serves this exact configuration.

---

## 📊 Model Evaluation

A recommendation system should not be judged only by whether it produces recommendations. It should also be evaluated on how relevant those recommendations are and how effectively relevant movies are ranked.

### Evaluation Metrics

| Metric | What It Measures |
|---|---|
| Precision@10 | Proportion of the top 10 recommendations that are relevant. |
| Recall@10 | Proportion of relevant movies successfully recommended. |
| NDCG@10 | Quality of the ordering of relevant recommendations. |
| Hit Rate@10 | Proportion of users receiving at least one relevant recommendation. |
| Novelty | How uncommon or less popular the recommended movies are. |
| Catalog Coverage | Fraction of the movie catalog represented in recommendations. |

### Evaluation Setup

| Parameter | Value |
|---|---:|
| Dataset | MovieLens 32M |
| Test Users | 5,000 |
| Recommendation Cut-off | Top 10 |
| Relevance Threshold | Rating ≥ 4.0 |
| Selected Model | Hybrid + SVD |
| Evaluation Report | `reports/final_evaluation.json` |

### Final Test Results

The following results are from the latest test evaluation.

| Model | Precision@10 | Recall@10 | NDCG@10 |
|---|---:|---:|---:|
| Bayesian Popularity | 0.02112 | 0.03448 | 0.03349 |
| Most Rated | 0.03008 | 0.04951 | 0.04768 |
| Content-Based (Confidence-Gated) | 0.01992 | 0.03446 | 0.03321 |
| Item-Based CF | 0.04944 | 0.08372 | 0.07947 |
| TruncatedSVD (k=32) | 0.05596 | 0.09567 | 0.08806 |
| Fixed Hybrid | 0.05104 | 0.08728 | 0.08182 |
| Adaptive Hybrid | 0.05174 | 0.08764 | 0.08285 |
| **Hybrid + SVD** | **0.05606** | **0.09450** | **0.08921** |

### 🏆 Key Result: Hybrid + SVD

The Hybrid + SVD configuration achieved the strongest **Precision@10 and NDCG@10** among the evaluated models.

Compared with the fixed hybrid configuration:

| Metric | Fixed Hybrid | Hybrid + SVD | Improvement |
|---|---:|---:|---:|
| Precision@10 | 0.05104 | 0.05606 | **+9.84%** |
| Recall@10 | 0.08728 | 0.09450 | **+8.27%** |
| NDCG@10 | 0.08182 | 0.08921 | **+9.03%** |

The comparison shows that incorporating the SVD signal improved the measured ranking metrics over the fixed hybrid baseline.

### Recommendation Diversity Trade-off

Improving recommendation relevance does not necessarily improve catalog diversity.

| Metric | Fixed Hybrid | Hybrid + SVD |
|---|---:|---:|
| Distinct Movies Recommended | 908 | 789 |
| Catalog Coverage | 1.037% | 0.901% |

The Hybrid + SVD model improves relevance metrics, but recommends a smaller set of distinct movies across the evaluated users.

This highlights an important recommendation-system trade-off between relevance and catalog coverage.

### Statistical Comparison

Paired bootstrap comparisons were also performed.

For Hybrid + SVD versus Fixed Hybrid:

- NDCG@10 mean difference: **0.00739**
- NDCG@10 95% confidence interval: **[0.00540, 0.00942]**
- Precision@10 mean difference: **0.00502**
- Precision@10 95% confidence interval: **[0.00386, 0.00630]**

Both reported confidence intervals are above zero, supporting an improvement over the fixed hybrid baseline on these evaluated metrics.

*Source: `reports/final_evaluation.json` (generated 31 December 2026).*

---

## 🏗️ System Architecture

CINEWISE follows a layered architecture that separates the user interface, backend services, database, and machine learning components.

```text
+--------------------------------------------------+
|                 STREAMLIT FRONTEND               |
|                                                  |
| Home | Discover | Recommendations | Insights     |
| Watchlist | Profile | Movie Details              |
+-------------------------+------------------------+
                          |
                          | HTTP API Requests
                          v
+--------------------------------------------------+
|                  FASTAPI BACKEND                 |
|                                                  |
| Authentication                                   |
| Recommendation Services                          |
| Movie and User Operations                        |
| Application Logic                                |
+--------------------+-----------------------------+
                     |
            +--------+--------+
            |                 |
            v                 v
+---------------------+  +-------------------------+
|     POSTGRESQL      |  |    ML MODEL ARTIFACTS   |
|                     |  |                         |
| Users               |  | Recommendation Models  |
| Ratings             |  | Similarity Data         |
| Watchlists          |  | Model Metadata          |
| Application Data    |  |                         |
+---------------------+  +-------------------------+

                  DOCKER COMPOSE
                Service Orchestration
```

### Component Responsibilities

**Streamlit Frontend**

Provides the user-facing interface for movie discovery, recommendations, ratings, watchlists, and account-related functionality.

**FastAPI Backend**

Handles API requests, authentication, application logic, and communication between the frontend, database, and recommendation components.

**PostgreSQL**

Stores persistent application data, including user-related information and interactions.

**Machine Learning Components**

Contain trained recommendation models and supporting artifacts used by recommendation services.

**Docker Compose**

Defines and runs the application's services together in a consistent local environment.

---

## 🔄 Application Workflow

### User Authentication

```text
User
 |
 v
Streamlit Login / Registration
 |
 v
FastAPI Authentication Endpoint
 |
 v
Password Verification / Account Creation
 |
 v
PostgreSQL
 |
 v
Authentication Token
 |
 v
Authenticated Application Session
```

Passwords are protected using **Argon2 hashing**, and JWT-based authentication is used for authenticated requests.

### Recommendation Request

```text
User Opens Recommendations
          |
          v
Frontend Sends API Request
          |
          v
FastAPI Backend
          |
          v
Recommendation Service
          |
          v
Loads / Uses Model Artifacts
          |
          v
Generates Ranked Movie Results
          |
          v
Backend Returns Response
          |
          v
Frontend Displays Recommendations
```

### User Interactions

Movie ratings and watchlist operations are handled through the application backend and persisted in PostgreSQL.

This keeps user-specific application data separate from the offline recommendation model artifacts.

---

## 🛠️ Technology Stack

| Layer | Technology | Purpose |
|---|---|---|
| Language | Python | ML pipeline and backend |
| Data Processing | Pandas, NumPy, PyArrow | Data preparation and processing |
| Machine Learning | Scikit-learn, SciPy | Recommendation algorithms |
| Text Representation | TF-IDF | Content-based movie similarity |
| Matrix Factorization | TruncatedSVD | Latent user-item patterns |
| Backend | FastAPI | API development |
| Frontend | Streamlit | Application interface |
| Database | PostgreSQL | Persistent application data |
| Authentication | JWT, Argon2 | Authentication and password hashing |
| Model Persistence | Joblib, NumPy | Saving model artifacts |
| Containerization | Docker, Docker Compose | Service orchestration |
| Testing | Pytest | Automated testing |

---

## 📁 Project Structure

```text
CINEWISE/
│
├── app/
│   ├── backend/
│   │   ├── main.py
│   │   └── ...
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
├── notebooks/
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

*This is a high-level project structure. Individual implementation modules and supporting files are omitted.*

---

## 🚀 Running Locally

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

Create a local environment file.

**Windows PowerShell**

```powershell
Copy-Item .env.example .env
```

Update the required values in `.env`, including the PostgreSQL password and JWT secret.

> Do not commit your actual `.env` file.

### 3. Start the Application

Make sure Docker Desktop is running, then execute:

```bash
docker compose up --build
```

Docker Compose starts the PostgreSQL database, FastAPI backend, and Streamlit frontend according to the project configuration.

### 4. Open CINEWISE

| Service | Local Address |
|---|---|
| Frontend | http://localhost:8501 |
| Backend API | http://localhost:8000 |
| API Documentation | http://localhost:8000/docs |

*The addresses assume the corresponding ports are configured in Docker Compose.*

---

## 🧪 Testing

CINEWISE includes automated tests for backend and machine learning functionality.

Run the test suite from the project root:

```bash
pytest
```

The previously executed backend and ML regression suite passed:

**21 tests passed.**

The result covers the previously executed automated test suite. It should not be interpreted as a completed live-browser end-to-end test.

---

## 🔭 Limitations & Future Improvements

CINEWISE provides an end-to-end foundation, but several areas can be improved.

### Recommendation Quality and Diversity

- Explore methods to improve catalog coverage without significantly reducing recommendation relevance.
- Investigate additional hybrid weighting strategies.

### Cold-Start Problem

- Improve recommendations for users with little or no rating history.
- Explore additional movie metadata and onboarding preferences.

### Movie Metadata

- Integrate richer movie descriptions and contextual metadata to improve content-based recommendations.

### Deployment and Reliability

- Deploy the application to a cloud environment.
- Add more extensive browser-based end-to-end testing.
- Introduce monitoring for API performance and recommendation quality.

### Model Improvements

- Explore additional latent-factor approaches and recommendation strategies.
- Evaluate model performance as new user interactions become available.

---

## 📚 Dataset & Acknowledgements

CINEWISE uses the **MovieLens 32M dataset**, provided by GroupLens Research.

**Dataset:** [MovieLens 32M](https://grouplens.org/datasets/movielens/32m/)

The dataset contains movie-rating interactions and associated movie information.

Raw dataset files are excluded from version control because of their size.

---

## 👩‍💻 Author

**Apoorva Shree**

B.Tech — Artificial Intelligence & Data Engineering  
IIIT Kota

- GitHub: [https://github.com/apoorva-shree]
- LinkedIn: [www.linkedin.com/in/apoorvashree]

---

<div align="center">

### CINEWISE 🎬

*Exploring the intersection of machine learning, recommendation systems, and full-stack software engineering.*

</div>
