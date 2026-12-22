# IMDB Movie Review Sentiment Analysis

A Natural Language Processing (NLP) and machine learning project that classifies 50,000 IMDB movie reviews into **positive** or **negative** sentiment using TF-IDF vectorization and supervised classification models.

## Dataset
* **Source:** IMDB Movie Reviews Dataset (`IMDB Dataset.csv`)
* **Total Records:** 50,000 reviews (balanced: 25,000 positive, 25,000 negative)
* **Missing Values:** 0
* **Target Encoding:** `positive` → `0`, `negative` → `-1`

## NLP Preprocessing Pipeline
1. **Tokenization & Length Filtering:** Tokenized reviews using NLTK `word_tokenize` and retained words with at least 3 characters.
2. **Stopword Removal:** Filtered out standard English stopwords using NLTK's `stopwords` corpus.
3. **Text Cleaning & Stemming:** Lowercased text and reduced words to their root forms using `SnowballStemmer('english')`.
4. **Feature Extraction:** Converted cleaned text into numerical feature vectors with Scikit-learn's `TfidfVectorizer`.
5. **Train-Test Split:** Split the dataset into **80% training** (40,000 reviews) and **20% testing** (10,000 reviews) with `random_state=42`.

## Model Comparison & Results
Three classifiers were trained and evaluated on the 10,000-review test set:

| Model | Accuracy | Precision (Macro) | Recall (Macro) | F1-Score (Macro) |
| :--- | :---: | :---: | :---: | :---: |
| **Support Vector Machine (`SVC`)** | **89.73%** | **0.90** | **0.90** | **0.90** |
| **Logistic Regression** | 89.11% | 0.89 | 0.89 | 0.89 |
| **K-Nearest Neighbors (`k=7`)** | 78.78% | 0.79 | 0.79 | 0.79 |

* **Best Performer:** **Support Vector Machine (SVC)** achieved the highest test accuracy at **89.73%**, closely followed by **Logistic Regression** at **89.11%**.

## Tech Stack
* **Language:** Python 3.11
* **Data Manipulation & Visualization:** `pandas`, `matplotlib`, `seaborn`
* **NLP:** `nltk` (Tokenization, Stopwords, Snowball Stemmer)
* **Machine Learning:** `scikit-learn` (`TfidfVectorizer`, `SVC`, `LogisticRegression`, `KNeighborsClassifier`)

## Repository Structure
```text
IMDB-Sentiment-Analysis/
├── sentiment.ipynb      # Full EDA, NLP preprocessing, model training & evaluation
├── IMDB Dataset.csv     # Dataset of 50,000 labeled movie reviews
├── .gitignore           # Excludes compressed archives (*.zip)
└── README.md            # Project documentation
