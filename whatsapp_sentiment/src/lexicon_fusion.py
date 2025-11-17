from pathlib import Path
import pandas as pd
from rapidfuzz import fuzz

_DEFAULT_LEXICON_PATH = Path(__file__).resolve().parents[1] / 'data' / 'lexicon.csv'

_lexicon_df = None

def _load_lexicon(path: str | Path | None = None) -> pd.DataFrame:
    global _lexicon_df
    if _lexicon_df is None:
        p = Path(path) if path else _DEFAULT_LEXICON_PATH
        _lexicon_df = pd.read_csv(p)
    return _lexicon_df


def lexicon_score(text: str, path: str | Path | None = None) -> float:
    if not isinstance(text, str) or not text:
        return 0.0
    lexicon = _load_lexicon(path)
    score = 0.0
    matches = 0
    for word, wscore in zip(lexicon['word'], lexicon['score']):
        try:
            if fuzz.partial_ratio(str(word), text) > 80:
                score += float(wscore)
                matches += 1
        except Exception:
            continue
    return score / matches if matches else 0.0
