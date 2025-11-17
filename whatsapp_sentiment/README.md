# WhatsApp Sentiment Analysis (Hinglish/Kannada)

Minimal MVP with FastAPI backend and Streamlit dashboard. Includes TF–IDF + Logistic Regression baseline with lexicon fusion and optional transliteration hooks.

## Quick start (Windows PowerShell)

- Create venv and install deps

```
python -m venv .venv
. .\.venv\Scripts\Activate.ps1
pip install -r backend/requirements.txt
```

- Train a quick baseline model

```
python - <<'PY'
import pandas as pd
from src.preprocessing import clean_text
from src.sentiment_model import train_model

df = pd.read_csv('data/labeled_data.csv')
df['clean'] = df['message'].apply(clean_text)
train_model(df)
print('Model saved to models/tfidf_model.pkl')
PY
```

- Run API

```
uvicorn backend.app:app --reload
```

- Run Dashboard

```
streamlit run dashboard/app.py
```

## Parse WhatsApp chat to CSV

```
python - <<'PY'
from src.utils import parse_whatsapp_chat
import pandas as pd

df = parse_whatsapp_chat('data/chats_sample.txt')
df.to_csv('data/parsed_chats.csv', index=False)
print('Wrote data/parsed_chats.csv')
PY
```

## Docker

```
docker build -t whatsapp-sentiment .
docker run -p 8000:8000 whatsapp-sentiment
```

## Notes
- Transliteration uses indic-transliteration; for roman->native you'll likely need language-specific logic.
- Lexicon fusion uses RapidFuzz partial matching; tune threshold and weights.
- For IndicBERT fine-tuning, add transformers + datasets libs and a GPU environment.
