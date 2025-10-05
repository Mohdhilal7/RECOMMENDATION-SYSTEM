# Recommendation System (Matrix Factorization / Collaborative Filtering)

## Project Overview
This repository demonstrates building a recommendation system using **matrix factorization (FunkSVD)** for collaborative filtering. The included Jupyter notebook shows data preparation, model training (SGD-based matrix factorization), evaluation (RMSE and precision@K / recall@K), and generating top-K recommendations for users.

## Contents
- `notebook.ipynb` - Jupyter notebook with end-to-end implementation and explanations.
- `ratings.csv` - Sample synthetic ratings dataset (columns: `userId`, `itemId`, `rating`, `timestamp`).
- `requirements.txt` - Python dependencies.
- `LICENSE` - MIT License.

## How it works (brief)
1. Load user-item ratings and split into train/test by leaving out some interactions for testing (leave-one-out).
2. Learn low-dimensional user and item latent factors with SGD (FunkSVD) to predict ratings.
3. Evaluate using RMSE on held-out ratings, and compute ranking metrics like Precision@K and Recall@K.
4. Generate top-K recommendations per user by predicting scores for unrated items.

## How to run
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Launch Jupyter Notebook:
   ```bash
   jupyter notebook notebook.ipynb
   ```
3. Run cells to train the model and view recommendations.

## Notes
- The sample dataset is synthetic and small for demo purposes. Replace `ratings.csv` with MovieLens or your dataset for realistic results.
- You can improve the model by tuning hyperparameters or using ALS/implicit methods for implicit feedback data.
