\# Netflix-Style Recommendation System: Spark ALS + Offline Evaluation



A small, end-to-end recommendation system built to explore the engineering patterns behind production recsys: training a collaborative filtering model at scale with Spark, and building an offline evaluation harness to compare model variants before any model would go to an online A/B test.



\## What this project does



1\. Loads the MovieLens 100K dataset (943 users, 1,682 movies, 100,000 ratings) into Spark.

2\. Splits ratings into train/test sets.

3\. Trains a matrix factorization model (Spark MLlib's ALS) on the training set.

4\. Builds an offline evaluation harness that computes:

&#x20;  - RMSE: rating-prediction accuracy

&#x20;  - Recall@K: what fraction of a user's actually-liked held-out items appear in their top-K recommendations

&#x20;  - NDCG@K: like Recall@K, but rewards relevant items appearing higher in the ranked list

5\. Trains a second model with different hyperparameters and compares both through the same harness.



\## Results



| Metric | Model A (rank=10, reg=0.1) | Model B (rank=25, reg=0.05) |

|---|---|---|

| RMSE | 0.9197 | 0.9773 |

| Recall@10 | 0.0223 | 0.0280 |

| NDCG@10 | 0.0285 | 0.0392 |



Observation: Model B has worse rating-prediction accuracy (higher RMSE) but better ranking quality (higher Recall@10 and NDCG@10), a real and common tension in recommender systems between predicting exact ratings and ranking the right items near the top of a list.



\## Tech stack



Apache Spark (PySpark), Spark MLlib (ALS), Python, pandas, numpy, Jupyter



\## Setup



python -m venv venv

venv\\Scripts\\Activate.ps1

pip install -r requirements.txt

jupyter notebook



Requires Java 17 (Spark 3.5.x is not compatible with newer JDKs).



\## Limitations and next steps



\- Random train/test split, not time-based

\- No popularity baseline for context

\- Tested only on MovieLens 100K; larger datasets (1M/25M) are a natural next step

\- No serving layer yet

\- No online A/B testing; this project covers the offline evaluation piece only

