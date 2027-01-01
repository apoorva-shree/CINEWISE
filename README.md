 <div align="center">

# 🎬 WatchNEXT

### An End-to-End Machine Learning Movie Recommendation Platform

**Your next great watch is waiting.**

Discover personalized movies through machine learning, collaborative intelligence, and data-driven recommendations.

Built using the MovieLens 32M dataset, WatchNEXT combines recommendation algorithms, model evaluation, RESTful APIs, persistent database storage, and a full-stack application into one integrated platform.

![Python](https://img.shields.io/badge/Python-3.12+-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Frontend-FF4B4B?logo=streamlit&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-Database-4169E1?logo=postgresql&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine%20Learning-F7931E?logo=scikitlearn&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Containerization-2496ED?logo=docker&logoColor=white)
![Pytest](https://img.shields.io/badge/Pytest-Testing-0A9EDC?logo=pytest&logoColor=white)

</div>

---

# 📖 Table of Contents

1. [What is WatchNEXT?](#-what-is-watchnext)
2. [Live Demo and Application](#-application)
3. [Application Screenshots](#-application-screenshots)
4. [Core Features](#-core-features)
5. [Dataset Understanding](#-dataset-understanding)
6. [Inside WatchNEXT: Recommendation Algorithms](#-inside-watchnext-recommendation-algorithms)
   - [Popularity-Based Filtering](#1-popularity-based-filtering)
   - [Content-Based Filtering](#2-content-based-filtering)
   - [Item-Based Collaborative Filtering](#3-item-based-collaborative-filtering)
   - [Truncated SVD](#4-truncated-singular-value-decomposition)
   - [Hybrid Recommendation System](#5-hybrid-recommendation-system)
7. [Recommendation Workflow](#-complete-recommendation-workflow)
8. [Model Evaluation and Comparative Analysis](#-model-evaluation-and-comparative-analysis)
9. [System Architecture](#-system-architecture)
10. [Backend and REST API Architecture](#-backend-and-rest-api-architecture)
11. [Authentication and Database Management](#-authentication-and-database-management)
12. [Project Structure](#-project-structure)
13. [Data Flow and Application Workflows](#-data-flow-and-application-workflows)
14. [API Reference](#-api-reference)
15. [Model Artifacts and Persistence](#-model-artifacts-and-persistence)
16. [Testing and Quality Assurance](#-testing-and-quality-assurance)
17. [Technology Stack](#-technology-stack)
18. [Local Development](#-local-development)
19. [Limitations and Future Scope](#-limitations-and-future-scope)
20. [Dataset and Acknowledgements](#-dataset-and-acknowledgements)
21. [Author](#-author)

---

# 🎯 What is WatchNEXT?

WatchNEXT is a full-stack movie recommendation platform designed to solve the problem of discovering relevant movies from a large movie catalog.

With thousands of available movies, finding content that matches individual preferences can be challenging.

WatchNEXT addresses this problem by combining multiple machine learning recommendation strategies that analyze movie metadata, historical user-rating interactions, and latent preference patterns.

Unlike a basic recommendation application that relies only on popularity or average ratings, WatchNEXT implements and evaluates multiple recommendation approaches before combining complementary recommendation signals through a hybrid architecture.

The platform consists of two major components:

**1. Machine Learning Recommendation Engine**

An offline ML pipeline responsible for processing MovieLens data, constructing recommendation models, generating predictions, and evaluating recommendation quality.

**2. Full-Stack Application**

An interactive application built with Streamlit and FastAPI, supported by PostgreSQL for persistent user data and Docker for service orchestration.

### Engineering Objectives

- Build and compare multiple recommendation algorithms.
- Improve recommendation relevance through hybrid modeling.
- Evaluate models using ranking-based metrics.
- Separate model training and inference from application logic.
- Build RESTful APIs for frontend-backend communication.
- Implement authentication and persistent user data.
- Integrate trained recommendation models into a usable application.

---

# 🌐 Application

WatchNEXT provides an interactive environment for discovering movies and managing personalized movie preferences.

The application combines machine learning recommendations with user-facing features such as ratings, watchlists, and account management.

**Application Components**

| Component | Technology |
|---|---|
| Interactive Application | Streamlit |
| Backend Services | FastAPI |
| Database | PostgreSQL |
| Recommendation Engine | Python / Scikit-learn |
| Deployment Environment | Docker Compose |
| Movie Poster Artwork | TMDB API |

---

# 📸 Application Screenshots

Explore the WatchNEXT interface and its key application workflows.

### 🏠 Home

![Home](docs/screenshots/home.png)

### 🔍 Discover Movies

![Discover](docs/screenshots/discover.png)

### 🎯 Personalized Recommendations

![Recommendations](docs/screenshots/recommendations.png)

### 📋 Watchlist

![Watchlist](docs/screenshots/watchlist.png)

### 📊 Model Insights

![Insights](docs/screenshots/insights.png)

---

# ✨ Core Features

| Feature | Description |
|---|---|
| 🎬 Movie Discovery | Explore a catalog containing 87,585 movies. |
| 🤖 Personalized Recommendations | Generate recommendations using trained ML models. |
| 🧠 Multiple Recommendation Models | Compare popularity, content-based, collaborative, and matrix-factorization approaches. |
| 🔀 Hybrid Recommendations | Combine multiple recommendation signals. |
| 🎞️ Movie Details | Explore individual movie information. |
| ⭐ Rating System | Submit and persist personal movie ratings. |
| 📋 Watchlist Management | Save and manage movies for later viewing. |
| 🔐 Authentication | User registration and login with secure password hashing. |
| 👤 User Profiles | Maintain user-specific application information. |
| 📊 Model Insights | Explore recommendation performance and evaluation metrics. |
| 🗄️ Persistent Storage | Store user information and interactions in PostgreSQL. |
| 🖼️ Dynamic Movie Posters | Integrates the TMDB API to fetch and display movie poster artwork. |

---

# 📊 Dataset Understanding

WatchNEXT uses the **MovieLens 32M dataset**, provided by GroupLens Research.

The dataset contains millions of user-rating interactions and movie metadata, making it suitable for experimenting with collaborative filtering, content-based recommendation, and matrix factorization.

### Dataset Statistics

| Dataset Property | Value |
|---|---:|
| Total Ratings | 32,000,204 |
| Unique Users | 200,948 |
| Rated Movies | 84,432 |
| Total Movie Catalog | 87,585 |
| Tag Interactions | 2,000,072 |
| Catalog-Only Movies | 3,153 |
| Rating Matrix Sparsity | 99.8114% |

### Understanding the Sparsity Problem

A user-item interaction matrix contains users as rows and movies as columns.

Most users rate only a small fraction of the available movie catalog.

Consequently, the matrix is highly sparse.

$$
\mathrm{Similarity}(A,B)=
\frac{A\cdot B}{\|A\|\times\|B\|}
$$

For MovieLens 32M, the sparsity is approximately 99.8114%.

This presents an important recommendation challenge: the system must identify meaningful preference patterns despite having relatively few observed interactions for each user.

### Why Multiple Algorithms?

Different recommendation strategies address different aspects of the problem.

| Challenge | Recommendation Approach |
|---|---|
| Lack of sufficient user interactions | Popularity-based filtering |
| Similarity between movie metadata | Content-based filtering |
| Shared user preferences | Collaborative filtering |
| Hidden preference patterns | Matrix factorization |
| Combining complementary signals | Hybrid recommendation |

---

# 🧠 Inside WatchNEXT: Recommendation Algorithms

WatchNEXT implements multiple recommendation strategies and evaluates their effectiveness through a common offline evaluation pipeline.

## 1. Popularity-Based Filtering

Popularity-based filtering establishes a baseline recommendation strategy.

Instead of considering individual user preferences, it ranks movies using aggregate popularity signals.

WatchNEXT includes:

- Bayesian weighted popularity.
- Most-rated movie recommendations.

### Bayesian Weighted Rating

A Bayesian weighted rating balances a movie's average rating against the overall dataset average.

$$
R \approx U_k\Sigma_kV_k^T
$$

Where:

| Symbol | Meaning |
|---|---|
| \(R\) | Average rating of the movie |
| \(v\) | Number of ratings received |
| \(C\) | Mean rating across the dataset |
| \(m\) | Minimum rating-count threshold |

A movie with very few ratings should not automatically rank above a movie with substantial positive feedback.

Bayesian weighting reduces the influence of unreliable ratings from movies with limited interactions.

### Why It Is Used

Popularity-based filtering provides a baseline against which more sophisticated recommendation algorithms can be evaluated.

---

## 2. Content-Based Filtering

Content-based filtering recommends movies based on their similarity to other movies.

Instead of relying entirely on user-rating interactions, this approach analyzes movie metadata.

### TF-IDF Representation

Term Frequency–Inverse Document Frequency (TF-IDF) transforms textual movie metadata into numerical feature vectors.

TF-IDF gives greater importance to terms that are informative within a document while reducing the influence of terms that appear frequently across documents.

The general TF-IDF formulation is:

\[
TFIDF(t,d)=TF(t,d)\times IDF(t)
\]

Where:

- \(TF(t,d)\) represents the frequency of term \(t\) in document \(d\).
- \(IDF(t)\) measures how informative the term is across the collection.

### Cosine Similarity

After generating movie feature vectors, cosine similarity measures how closely two movies are related.

\[
\operatorname{Similarity}(A,B)=
\frac{A\cdot B}{\|A\|\times\|B\|}
\]

A higher similarity score indicates that two movie feature vectors point in a more similar direction.

### Workflow

```text
       MOVIE METADATA
              |
              v
       TEXT PROCESSING
              |
              v
        TF-IDF VECTORS
              |
              v
     COSINE SIMILARITY
              |
              v
    SIMILAR MOVIE SCORES
              |
              v
     RANKED RECOMMENDATIONS
```

### Why It Is Used

Content-based filtering can identify similar movies even when user-rating interactions are limited.

However, it may repeatedly recommend movies with similar characteristics and may not capture broader user preferences.

---

## 3. Item-Based Collaborative Filtering

Item-based collaborative filtering identifies relationships between movies using user-rating interactions.

The underlying idea is that movies receiving similar rating patterns from users may have related audience preferences.

### Concept

Consider a user-item rating matrix:

| User | Movie A | Movie B | Movie C |
|---|---:|---:|---:|
| User 1 | 5 | 4 | 1 |
| User 2 | 4 | 5 | 2 |
| User 3 | 1 | 2 | 5 |

Movies A and B have similar interaction patterns.

The algorithm uses these relationships to identify movies that may be relevant to a user based on their existing ratings.

### Workflow

```text
       USER-MOVIE RATINGS
                |
                v
       ITEM INTERACTION DATA
                |
                v
        ITEM SIMILARITIES
                |
                v
       USER RATING HISTORY
                |
                v
       PREDICT RELEVANCE
                |
                v
       RANK MOVIE CANDIDATES
```

### Why It Is Used

Item-based collaborative filtering captures preference relationships that may not be obvious from movie metadata alone.

Unlike content-based filtering, it learns relationships from collective user behavior.

---

## 4. Truncated Singular Value Decomposition

Truncated Singular Value Decomposition (SVD) is a matrix-factorization technique used to discover latent patterns in user-item interactions.

It represents a large rating matrix using lower-dimensional factor matrices.

### Mathematical Foundation

A matrix \(R\) can be approximated using:

\[
R\approx U_k\Sigma_kV_k^T
\]

Where:

- \(R\) represents the user-item interaction matrix.
- \(U_k\) represents user latent factors.
- \(\Sigma_k\) contains the selected singular values.
- \(V_k^T\) represents item latent factors.
- \(k\) is the selected reduced dimensionality.

The objective is to represent high-dimensional interaction patterns in a more compact latent space.

### Why It Is Used

Two users may have similar movie preferences even when they have not rated exactly the same movies.

Similarly, movies may share latent preference patterns despite having different metadata.

SVD helps capture these hidden relationships.

### Role in WatchNEXT

Truncated SVD provides a strong recommendation signal and forms an important component of the selected Hybrid + SVD configuration.

---

## 5. Hybrid Recommendation System

A single recommendation algorithm may not capture every aspect of user preferences.

WatchNEXT evaluates multiple hybrid strategies to combine complementary recommendation signals.

The selected Hybrid + SVD configuration uses:

| Recommendation Component | Weight |
|---|---:|
| Item-Based Collaborative Filtering | 40% |
| Confidence-Gated Content-Based Filtering | 15% |
| Truncated SVD | 45% |
| **Total** | **100%** |

### Hybrid Scoring

Conceptually, the combined recommendation score is:

\[
S_{\text{hybrid}}(u,i)=
0.40S_{\text{CF}}(u,i)
+
0.15S_{\text{Content}}(u,i)
+
0.45S_{\text{SVD}}(u,i)
\]

Where:

- \(u\) represents a user.
- \(i\) represents a candidate movie.
- \(S_{\text{CF}}\) represents the collaborative filtering signal.
- \(S_{\text{Content}}\) represents the content-based signal.
- \(S_{\text{SVD}}\) represents the SVD signal.

The content-based contribution is confidence-gated in the selected configuration.

The equation above expresses the component weighting; it does not specify the internal confidence transformation or score-normalization implementation.

### Why Hybrid + SVD?

The evaluation results show that combining Item-Based CF, Content-Based Filtering, and Truncated SVD produces a strong balance of recommendation relevance and ranking quality.

The selected configuration achieved the highest Precision@10 and NDCG@10 among the evaluated configurations.

---

# 🔄 Complete Recommendation Workflow

The following workflow describes the relationship between user interactions, recommendation models, and the application.

```text
                USER
                  |
                  v
          STREAMLIT FRONTEND
                  |
                  v
           FASTAPI BACKEND
                  |
                  v
         USER PREFERENCE DATA
                  |
                  v
          RECOMMENDATION API
                  |
                  v
         RECOMMENDATION ENGINE
                  |
       +----------+----------+
       |          |          |
       v          v          v
   ITEM-CF     CONTENT      SVD
       |          |          |
       +----------+----------+
                  |
                  v
          HYBRID SCORING
                  |
                  v
          RANKED MOVIES
                  |
                  v
          FILTER RESULTS
                  |
                  v
        API RESPONSE TO UI
                  |
                  v
       PERSONALIZED DISCOVERY
```

### Step-by-Step Explanation

**Step 1 — User Interaction**

A user registers, logs in, explores movies, or interacts with the application.

**Step 2 — Backend Processing**

The frontend communicates with FastAPI through HTTP requests.

**Step 3 — Preference Information**

The backend retrieves the relevant user and interaction information from PostgreSQL.

**Step 4 — Recommendation Generation**

The recommendation service accesses the trained recommendation models.

**Step 5 — Model Combination**

The selected hybrid configuration combines the available recommendation signals.

**Step 6 — Ranking**

Movie candidates are ranked according to their combined recommendation scores.

**Step 7 — Result Delivery**

The backend returns the recommendation results to the frontend.

**Step 8 — User Interaction Persistence**

Ratings and watchlist operations are maintained through the database-backed application services.

---

# 📈 Model Evaluation and Comparative Analysis

Model evaluation is an essential part of WatchNEXT.

Instead of selecting an algorithm based on intuition, multiple recommendation configurations are compared using ranking-based evaluation metrics.

### Evaluation Methodology

| Parameter | Configuration |
|---|---|
| Dataset | MovieLens 32M |
| Test Users | 5,000 |
| Data Split | Chronological per-user 80/10/10 |
| Recommendation Cut-off | Top 10 |
| Relevance Threshold | Rating ≥ 4.0 |
| Evaluation Type | Offline Recommendation Evaluation |

### Evaluation Metrics

**1. Precision@10**

Measures how many of the top 10 recommended movies are relevant.

\[
Precision@10=
\frac{\text{Relevant Recommended Movies}}
{10}
\]

**2. Recall@10**

Measures how many relevant movies are successfully retrieved in the top 10.

\[
Recall@10=
\frac{\text{Relevant Recommended Movies}}
{\text{Total Relevant Movies}}
\]

**3. Normalized Discounted Cumulative Gain (NDCG@10)**

Measures ranking quality while assigning greater importance to relevant movies appearing higher in the recommendation list.

\[
NDCG@10=\frac{DCG@10}{IDCG@10}
\]

**4. Hit Rate@10**

Measures the proportion of evaluated users who receive at least one relevant recommendation in their top 10 results.

**5. Novelty@10**

Evaluates the ability of the recommendation system to surface less commonly interacted-with movies.

**6. Catalog Coverage**

Measures the proportion of the available movie catalog represented across generated recommendations.

**7. Diversity@10**

Evaluates the variety of movies within recommendation lists.

### Comparative Model Results

The following results are from the project's final evaluation report.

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

### Key Findings

The Hybrid + SVD configuration achieved:

- **0.05606 Precision@10**
- **0.09450 Recall@10**
- **0.08921 NDCG@10**

Compared with Fixed Hybrid:

| Metric | Improvement |
|---|---:|
| Precision@10 | +9.84% |
| Recall@10 | +8.27% |
| NDCG@10 | +9.03% |

### Recommendation Relevance vs Catalog Coverage

Recommendation relevance is not the only important measure of recommendation quality.

A model can achieve strong ranking performance while repeatedly recommending a smaller subset of the catalog.

The evaluation revealed the following coverage trade-off:

| Model | Unique Recommended Movies | Catalog Coverage |
|---|---:|---:|
| Fixed Hybrid | 908 | 1.037% |
| Hybrid + SVD | 789 | 0.901% |

Hybrid + SVD improved the primary ranking metrics but covered fewer distinct movies.

This highlights an important recommendation-system trade-off between relevance and catalog diversity.

**Evaluation Report:** `reports/final_evaluation.json`

---

# 🏗️ System Architecture

WatchNEXT follows a layered architecture that separates frontend presentation, backend business logic, persistent storage, and machine learning inference.

```text
                    USER
                     |
                     v
          +----------------------+
          |  STREAMLIT FRONTEND  |
          |                      |
          |  Movie Discovery     |
          |  Recommendations     |
          |  Ratings             |
          |  Watchlists          |
          |  Insights            |
          +----------+-----------+
                     |
                     | HTTP / REST
                     |
                     v
          +----------------------+
          |    FASTAPI BACKEND   |
          |                      |
          |  Authentication      |
          |  Movie Services      |
          |  Recommendation API  |
          |  Rating Services     |
          |  Watchlist Services  |
          +----------+-----------+
                     |
            +--------+--------+
            |                 |
            v                 v
    +---------------+  +----------------+
    |  POSTGRESQL   |  | RECOMMENDATION |
    |               |  | ENGINE         |
    |  Users        |  |                |
    |  Ratings      |  | Item-CF        |
    |  Interactions |  | Content-Based  |
    |  Watchlists   |  | Truncated SVD  |
    +---------------+  | Hybrid Model   |
                       +----------------+
```

### Architecture Responsibilities

**Streamlit — Frontend**

Responsible for the interactive application interface, movie discovery, recommendation display, ratings, watchlists, and insights.

**FastAPI — Backend**

Responsible for HTTP request handling, authentication, application services, recommendation requests, and database communication.

**PostgreSQL — Persistent Database**

Maintains application data such as user accounts, ratings, and user interactions.

**Machine Learning Layer**

Contains the trained recommendation models and supporting artifacts used during inference.

**TMDB API — Movie Artwork Integration**

WatchNEXT integrates The Movie Database (TMDB) API to retrieve movie poster artwork and enhance the visual movie discovery experience.

TMDB provides movie artwork, while MovieLens 32M remains the primary dataset powering the recommendation algorithms and model evaluation.

**Docker Compose**

Provides a consistent environment for orchestrating the application services.

### Why Separate the ML and Application Layers?

The recommendation engine should not depend on the user interface.

Keeping recommendation logic separate from the frontend allows the application to:

- Reuse trained models through backend services.
- Keep database operations separate from model computation.
- Expose recommendation functionality through APIs.
- Maintain independent ML experimentation and application development.

---

# 🔌 Backend and REST API Architecture

WatchNEXT uses FastAPI to expose application functionality through RESTful endpoints.

The frontend communicates with the backend over HTTP rather than accessing the database or recommendation models directly.

### Backend Responsibilities

| Module | Responsibility |
|---|---|
| Authentication | User registration, login, and token-based authentication. |
| Movie Services | Movie catalog and movie details. |
| Recommendation Services | Personalized movie recommendations. |
| Rating Services | Rating submission and retrieval. |
| Watchlist Services | Watchlist management. |
| User Services | User-specific application information. |

### Request-Response Architecture

```text
          USER ACTION
               |
               v
        STREAMLIT FRONTEND
               |
               v
            API CLIENT
               |
               | HTTP REQUEST
               v
         FASTAPI ROUTER
               |
               v
       BUSINESS LOGIC LAYER
               |
          +----+----+
          |         |
          v         v
      DATABASE   ML ENGINE
          |         |
          +----+----+
               |
               v
         API RESPONSE
               |
               v
        FRONTEND UPDATE
```

### API Documentation

FastAPI provides automatically generated interactive API documentation.

| Documentation | Endpoint |
|---|---|
| Swagger UI | `/docs` |
| ReDoc | `/redoc` |
| API Root | `/` |

Local documentation URLs:

- `http://localhost:8000/docs`
- `http://localhost:8000/redoc`

Swagger UI allows developers to inspect available endpoints, understand request and response schemas, and test API operations.

---

# 🔐 Authentication and Database Management

WatchNEXT implements user authentication and persistent application data management.

### Authentication

The authentication system uses:

- Argon2id for secure password hashing.
- JWT with HS256 for token-based authentication.
- Protected backend operations for authenticated users.

Passwords are not stored as plain text.

### Database

PostgreSQL 16 is used for persistent application storage.

Application data includes:

- User accounts.
- User ratings.
- User interactions.
- User-specific watchlist information.

### Why PostgreSQL?

PostgreSQL provides structured relational storage and supports consistent data management across application workflows.

### Separation of Data

An important architectural distinction is that application data and offline ML model artifacts are maintained separately.

| Application Data | ML Artifacts |
|---|---|
| User accounts | Trained recommendation models |
| User ratings | Similarity information |
| User interactions | Model metadata |
| Watchlists | Supporting inference data |

This separation keeps the application data layer independent of the offline model-training process.

---

# 📁 Project Structure

The project separates application services, frontend components, machine learning functionality, and supporting resources.

```text
WatchNEXT/
│
├── app/
│   ├── backend/
│   │   ├── API routes
│   │   ├── authentication
│   │   ├── database services
│   │   └── recommendation services
│   │
│   └── frontend/
│       ├── Home.py
│       ├── client.py
│       └── pages/
│
├── models/
│   └── Trained model artifacts
│
├── reports/
│   └── final_evaluation.json
│
├── scripts/
│   └── ML pipeline and utility scripts
│
├── tests/
│   └── Automated tests
│
├── docker-compose.yml
├── pyproject.toml
├── .env.example
├── .gitignore
└── README.md
```

*This is a high-level project map. Individual filenames and nested modules should be aligned with the actual repository tree.*

---

# 🔄 Data Flow and Application Workflows

## 1. User Registration and Authentication

```text
       USER REGISTRATION
              |
              v
        STREAMLIT UI
              |
              v
       POST /auth/register
              |
              v
        FASTAPI BACKEND
              |
              v
       PASSWORD HASHING
          (Argon2id)
              |
              v
        POSTGRESQL
              |
              v
       USER ACCOUNT CREATED
```

During login, the backend verifies the supplied credentials and issues a JWT token for authenticated requests.

## 2. Personalized Recommendation Workflow

```text
        AUTHENTICATED USER
                 |
                 v
       PERSONALIZED REQUEST
                 |
                 v
          FASTAPI BACKEND
                 |
                 v
       USER INTERACTION DATA
                 |
                 v
        RECOMMENDATION ENGINE
                 |
        +--------+--------+
        |        |        |
        v        v        v
      ITEM-CF  CONTENT    SVD
        |        |        |
        +--------+--------+
                 |
                 v
           HYBRID MODEL
                 |
                 v
          RANKED RESULTS
                 |
                 v
          FRONTEND DISPLAY
```

## 3. Rating Workflow

```text
         USER RATES MOVIE
                |
                v
          FRONTEND CLIENT
                |
                v
          RATING API
                |
                v
          FASTAPI BACKEND
                |
                v
            POSTGRESQL
                |
                v
        RATING PERSISTED
```

## 4. Watchlist Workflow

```text
        USER SELECTS MOVIE
                 |
                 v
          ADD TO WATCHLIST
                 |
                 v
           WATCHLIST API
                 |
                 v
          DATABASE UPDATE
                 |
                 v
        UPDATED WATCHLIST
                 |
                 v
          FRONTEND DISPLAY
```

---

# 🌐 API Reference

The following are verified application endpoint paths from the tested backend workflows.

| Endpoint | Purpose |
|---|---|
| `POST /auth/register` | Register a user. |
| `POST /auth/login` | Authenticate a user. |
| `GET /movies` | Retrieve movie catalog information. |
| `GET /recommendations/personalized` | Request personalized recommendations. |
| `/ratings` | Rating operations. |
| Watchlist routes | Watchlist management operations. |

### HTTP and Validation Behaviour

The backend includes handling for common API response conditions:

| Status Code | Meaning |
|---|---|
| 401 | Unauthorized request. |
| 404 | Requested resource not found. |
| 409 | Resource conflict. |
| 422 | Request validation failure. |

FastAPI and Pydantic provide request validation and structured API schemas.

For exact HTTP methods, query parameters, request bodies, and response schemas, refer to the generated Swagger documentation.

---

# 🧩 Model Artifacts and Persistence

WatchNEXT separates offline model preparation from application-time recommendation requests.

The ML pipeline produces model artifacts that can be loaded by the recommendation services.

### Model Persistence Technologies

| Technology | Purpose |
|---|---|
| Joblib | Python model and object persistence. |
| NumPy | Numerical arrays and supporting data. |
| SciPy | Sparse matrix and numerical operations. |
| PyArrow | Efficient columnar data processing. |

The loaded Hybrid + SVD recommender was verified with a catalog of **87,585 movies** during the latest QA run.

The model artifacts are separate from the PostgreSQL application database.

---

# 🧪 Testing and Quality Assurance

Testing is important for ensuring that the recommendation engine and application services work together correctly.

WatchNEXT includes automated tests and focused end-to-end application workflow validation.

### Latest End-to-End QA Results

<ins>7 out of 7 workflows passed.</ins>

The latest focused QA run used:

| Component | Verified Environment |
|---|---|
| Backend | Live FastAPI application |
| Database | PostgreSQL 16 |
| Recommender | Loaded Hybrid + SVD |
| Movie Catalog | 87,585 movies |
| Workflow Checks | 7/7 passed |

### Verified Application Workflows

- User registration and authentication.
- Movie discovery.
- Recommendation generation.
- Movie rating operations.
- Watchlist operations.
- Database-backed application workflows.
- Frontend-backend integration.

A temporary QA user was cleaned up after verification.

### Automated Tests

The project uses:

- Pytest for automated testing.
- HTTPX for HTTP-level application testing.

Run the automated test suite:

```bash
pytest
```

**Important:** The seven-workflow end-to-end QA result and the automated Pytest suite are separate verification activities.

---

# 🛠️ Technology Stack

| **Category** | **Technologies** | **Purpose** |
|---|---|---|
| Language | Python 3.12+ | Core development |
| Data Processing | NumPy, Pandas, PyArrow | Data manipulation and processing |
| Machine Learning | Scikit-learn, SciPy | Recommendation algorithms and numerical computing |
| Model Persistence | Joblib | Saving and loading model artifacts |
| Backend | FastAPI, Uvicorn | REST API development and serving |
| Data Validation & Configuration | Pydantic, Pydantic Settings, python-dotenv | Data validation and configuration management |
| Database | PostgreSQL, SQLAlchemy, Psycopg | Relational database and application data access |
| Authentication | PyJWT, pwdlib (Argon2) | JWT authentication and password hashing |
| Frontend | Streamlit | Interactive application interface |
| HTTP Client | Requests, HTTPX | HTTP communication and API testing |
| External API | TMDB API | Movie poster artwork |
| Visualization | Matplotlib, Plotly | Data visualization and model insights |
| Testing | Pytest | Automated testing |
| Database Migrations | Alembic | Database schema migration support |
| Utilities | tqdm | Progress bars for processing tasks |
| Containerization | Docker, Docker Compose | Containerization and service orchestration |

---

# 🚀 Local Development

## Prerequisites

- Python 3.12+
- Docker Desktop
- Git

## 1. Clone the Repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd WatchNEXT
```

## 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

## 3. Install Dependencies

```bash
pip install -e .
```

Use the repository's dependency configuration if additional development dependencies are required.

## 4. Configure Environment Variables

Create your local environment file from the provided template:

```powershell
Copy-Item .env.example .env
```

Configure the required database connection and authentication secrets.

Never commit actual credentials or your local `.env` file.

## 5. Start Docker Services

Make sure Docker Desktop is running.

```bash
docker compose up --build
```

## 6. Access the Application

| Service | Local URL |
|---|---|
| Streamlit Frontend | http://localhost:8501 |
| FastAPI Backend | http://localhost:8000 |
| Swagger UI | http://localhost:8000/docs |
| ReDoc | http://localhost:8000/redoc |

*The application URLs assume the default local port configuration.*

## 7. Run Tests

```bash
pytest
```

---

# 🔭 Limitations and Future Scope

Although WatchNEXT implements multiple recommendation strategies, recommendation systems have several challenges that can be explored further.

### 1. Cold-Start Problem

New users and newly introduced movies may not have sufficient interaction data.

Future improvements:

- Incorporate onboarding-based user preferences.
- Improve metadata-driven recommendations.
- Explore additional hybrid cold-start strategies.

### 2. Recommendation Diversity

The evaluation revealed a decrease in catalog coverage when using Hybrid + SVD compared with Fixed Hybrid.

Future improvements:

- Introduce diversity-aware ranking.
- Explore novelty and relevance trade-offs.
- Evaluate alternative candidate-generation strategies.

### 3. Model Pipeline Improvements

Future work can focus on making the complete training and inference pipeline more reproducible and consistent.

- Integrate every deployed model component into the retraining pipeline.
- Improve model versioning.
- Automate evaluation after model updates.
- Track model performance over time.

### 4. Production Readiness

Further engineering improvements include:

- Cloud deployment.
- Database migration management.
- More restrictive production CORS configuration.
- Browser-based end-to-end testing.
- Application monitoring and logging.
- Performance and scalability testing.

### 5. Advanced Recommendation Strategies

Potential future research directions:

- Neural collaborative filtering.
- Context-aware recommendation.
- Time-aware preference modeling.
- Learning-to-rank approaches.
- Diversity-aware hybrid optimization.

---

# 📚 Dataset and Acknowledgements

### MovieLens 32M Dataset

WatchNEXT uses the **MovieLens 32M dataset**, provided by GroupLens Research.

- **Dataset:** [MovieLens 32M](https://grouplens.org/datasets/movielens/32m/)

**Research Reference:**

Harper, F. M., & Konstan, J. A. (2015). *The MovieLens Datasets: History and Context.* ACM Transactions on Interactive Intelligent Systems.

> Raw dataset files are excluded from version control due to their size.

### TMDB API Integration

WatchNEXT integrates **The Movie Database (TMDB) API** to retrieve movie poster artwork displayed throughout the application.

- **Website:** [The Movie Database](https://www.themoviedb.org/)
- **API Documentation:** [TMDB Developer Documentation](https://developer.themoviedb.org/docs)

TMDB provides movie artwork for the frontend, while MovieLens 32M powers the recommendation engine and model evaluation.

---

# 👩‍💻 Author

**Apoorva Shree**

B.Tech — Artificial Intelligence & Data Engineering

Indian Institute of Information Technology, Kota (IIIT Kota)

- GitHub: https://github.com/apoorva-shree
- LinkedIn: https://www.linkedin.com/in/apoorvashree

---

<div align="center">

# 🎬 WatchNEXT

### Your next great watch is waiting.

*Turning movie data into personalized discovery.*

</div>
