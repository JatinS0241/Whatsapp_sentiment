import math
from datetime import datetime
from typing import Iterable, Dict


def combined_sentiment(text: str, model, lexicon_score_func, alpha: float = 0.7) -> float:
    # Convert model proba to [-1, 1] assuming positive class index 1
    s_d = 2 * float(model.predict_proba([text])[0][1]) - 1
    L_d = float(lexicon_score_func(text))
    return float(alpha * s_d + (1 - alpha) * L_d)


def exp_decay_aggregate(messages: Iterable[Dict], now: datetime, lam: float = 1/7) -> float:
    num, den = 0.0, 0.0
    for msg in messages:
        ts = msg.get('timestamp')
        if isinstance(ts, datetime):
            dt_days = (now - ts).days
        else:
            dt_days = float(msg.get('dt_days', 0))
        w = math.exp(-lam * dt_days)
        num += w * float(msg.get('score', 0))
        den += w
    return num / den if den else 0.0
