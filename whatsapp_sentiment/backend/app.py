from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
from pathlib import Path

from src.preprocessing import clean_text
from src.lexicon_fusion import lexicon_score
from src.sentiment_model import load_model, MODEL_PATH

app = FastAPI(title="WhatsApp Sentiment API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_model = None

def _get_model():
    global _model
    if _model is None:
        path = MODEL_PATH
        if not Path(path).exists():
            # Fallback: load if user placed a model manually
            _model = joblib.load(str(path))
        else:
            _model = load_model()
    return _model


class PredictRequest(BaseModel):
    text: str


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/predict")
async def predict_sentiment(text: str = Query(..., description="Message text")):
    model = _get_model()
    clean = clean_text(text)
    proba = float(model.predict_proba([clean])[0][1])
    s_d = 2 * proba - 1
    L_d = float(lexicon_score(clean))
    s_prime = 0.7 * s_d + 0.3 * L_d
    label = "Positive" if s_prime > 0.2 else ("Negative" if s_prime < -0.2 else "Neutral")
    return {"sentiment": label, "score": round(s_prime, 3), "proba_pos": round(proba, 3)}
