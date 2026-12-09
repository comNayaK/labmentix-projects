# Project 1 — Netflix Movies and TV Shows Clustering

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/comNayaK/labmentix-projects/blob/main/project-1-netflix-clustering/Netflix_Clustering_OmkarnathNayak.ipynb)

## Overview

An end-to-end Exploratory Data Analysis, statistical hypothesis testing, NLP preprocessing, and Unsupervised Machine Learning (Text Clustering) capstone project on the Netflix Movies and TV Shows catalog. The notebook analyzes catalog composition, geographic content specialization, the recent strategic shift toward TV Shows, and segments titles into 7 coherent, business-ready content verticals using text metadata.

## Dataset Information

- **File:** `netflix_titles.csv` (sourced from Flixable)
- **Raw Dimensions:** 7,787 rows × 12 columns (`show_id`, `type`, `title`, `director`, `cast`, `country`, `date_added`, `release_year`, `rating`, `duration`, `listed_in`, `description`)
- **Cleaned Dimensions:** 7,777 titles — **5,377 Movies (69.14%)** and **2,400 TV Shows (30.86%)**
- **Handling Missing Data:** `director`, `cast`, and `country` imputed with `"Unknown"`; 7 missing `rating` entries imputed with content-type mode (`TV-MA`); 10 rows missing `date_added` dropped.

## How to Run

### Google Colab (Recommended)
1. Open `Netflix_Clustering_OmkarnathNayak.ipynb` in Google Colab.
2. Upload `netflix_titles.csv` to the Colab session's working directory (`/content/`).
3. Click **Runtime → Run all** to execute all cells end-to-end.

### Local Jupyter
```bash
pip install -r requirements.txt
jupyter notebook Netflix_Clustering_OmkarnathNayak.ipynb
```

## Requirements

See [`requirements.txt`](./requirements.txt): `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `scipy`, `nltk`, `joblib`, `contractions`, `wordcloud`.

## Folder Contents

- `Netflix_Clustering_OmkarnathNayak.ipynb` — Complete, executed Jupyter/Colab notebook with all 15 EDA charts, 3 hypothesis tests, NLP pipeline, 3 clustering models, cluster profiling, and business strategies.
- `README.md` — Project documentation and results summary.
- `requirements.txt` — Python package dependencies.
- `netflix_titles.csv` — Netflix catalog dataset.
- `netflix_clustering_pipeline.joblib` — Serialized inference artifact (`TfidfVectorizer` + `TruncatedSVD` + Tuned `KMeans` + cluster names).

## Key Results

### Model Comparison (`random_state=42`, L2-Normalized 100-Component TruncatedSVD over 4,000 TF-IDF Unigrams/Bigrams)

| Model | Clusters | Silhouette Score (Higher = Better) | Davies-Bouldin Index (Lower = Better) | Calinski-Harabasz Index (Higher = Better) |
| :--- | :---: | :---: | :---: | :---: |
| K-Means (Baseline, `n_init=10`) | 7 | 0.0840 | 3.1653 | 299.96 |
| **K-Means (Tuned, `k-means++`, `n_init=25`)** | **7** | **0.0867** | **3.1216** | **306.34** |
| Agglomerative (Baseline, Ward) | 7 | 0.0541 | 3.5238 | 226.93 |
| Agglomerative (Tuned, Ward) | 8 | 0.0613 | 3.2929 | 217.71 |
| GMM (Baseline, `diag`) | 7 | 0.0491 | 4.1847 | 210.69 |
| GMM (Tuned, `tied`) | 7 | 0.0826 | 3.2111 | 294.95 |

**Final Model:** Tuned **K-Means (`k = 7`, `init = 'k-means++'`, `n_init = 25`)**, which achieved the strongest performance across all three internal validity metrics and partitioned the catalog into 7 distinct verticals:
- **C0:** Feature Documentaries & Music Specials (771 titles, 9.9%)
- **C1:** International TV Dramas, Crime & Anime (1,298 titles, 16.7%)
- **C2:** International & Bollywood Feature Films (2,168 titles, 27.9%)
- **C3:** US TV Series: Kids' TV, Comedies & Docuseries (1,035 titles, 13.3%)
- **C4:** Stand-Up Comedy & Talk Specials (377 titles, 4.8%)
- **C5:** Children & Family Movies (526 titles, 6.8%)
- **C6:** US & Western Mainstream & Indie Movies (1,602 titles, 20.6%)

## Limitations

- **Low Absolute Silhouette Score on Sparse Text Embeddings:** A Silhouette score of `0.0867` is typical for high-dimensional sparse TF-IDF + TruncatedSVD text corpora (100 latent components retaining 20.87% of 4,000-term sparse variance), where multi-genre titles naturally sit near cluster boundaries (e.g., an international crime documentary or a romantic comedy drama). While cluster profiles are highly cohesive and interpretable, dense pretrained sentence embeddings (e.g., Sentence-BERT) could further sharpen boundary separation in future iterations.
- **Catalog Snapshot Timing:** The dataset reflects additions through mid-January 2021 (`2021` is partial), so full-year trend conclusions apply through `2020`.
