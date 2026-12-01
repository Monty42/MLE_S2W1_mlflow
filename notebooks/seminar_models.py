from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline


SEED = 42
DEFAULT_DATASET = (
    Path(__file__).resolve().parents[1] / "data" / "Sarcasm_Headlines_Dataset_v2.json"
)


def load_data(dataset=DEFAULT_DATASET):
    data = pd.read_json(dataset, lines=True)
    data = data.drop_duplicates("headline")
    return train_test_split(
        data[["headline"]],
        data["is_sarcastic"],
        test_size=0.2,
        random_state=SEED,
        stratify=data["is_sarcastic"],
    )


def make_model(vectorizer, max_ngram, regularization_c):
    vectorizers = {"count": CountVectorizer, "tfidf": TfidfVectorizer}
    text = vectorizers[vectorizer](ngram_range=(1, max_ngram), min_df=2)
    features = ColumnTransformer([("text", text, "headline")])
    classifier = LogisticRegression(C=regularization_c, solver="liblinear", random_state=SEED)
    return make_pipeline(features, classifier)


def validation_scores(model, x_train, y_train):
    folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    scores = cross_val_score(model, x_train, y_train, scoring="f1", cv=folds)
    return scores.tolist()


def holdout_f1(model, x_test, y_test):
    predictions = model.predict(x_test)
    return f1_score(y_test, predictions)
