from __future__ import annotations
from pathlib import Path
from dataclasses import dataclass
from typing import Optional

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

MODELS_DIR = Path(__file__).resolve().parents[1] / 'models'
MODEL_PATH = MODELS_DIR / 'tfidf_model.pkl'


@dataclass
class TrainConfig:
    max_features: int = 7000
    ngram_range: tuple[int, int] = (1, 2)
    class_weight: str | dict | None = 'balanced'
    max_iter: int = 1000
    model_out: Path = MODEL_PATH


def build_pipeline(cfg: TrainConfig | None = None) -> Pipeline:
    cfg = cfg or TrainConfig()
    pipe = Pipeline([
        ('tfidf', TfidfVectorizer(ngram_range=cfg.ngram_range, max_features=cfg.max_features)),
        ('clf', LogisticRegression(class_weight=cfg.class_weight, max_iter=cfg.max_iter))
    ])
    return pipe


def train_model(df: pd.DataFrame, cfg: TrainConfig | None = None) -> Pipeline:
    cfg = cfg or TrainConfig()
    if 'clean' in df.columns:
        X = df['clean']
    else:
        X = df['message']
    y = df['label']
    pipe = build_pipeline(cfg)
    pipe.fit(X, y)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, cfg.model_out)
    return pipe


def load_model(path: str | Path | None = None) -> Pipeline:
    p = Path(path) if path else MODEL_PATH
    if not p.exists():
        raise FileNotFoundError(f"Model not found at {p}. Train it first.")
    return joblib.load(p)
