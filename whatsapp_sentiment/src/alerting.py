def check_alert(score: float, prev_score: float, tau: float = -0.25, delta: float = 0.15) -> bool:
    return bool(score < tau and (prev_score - score) > delta)
