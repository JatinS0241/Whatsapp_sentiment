import streamlit as st
import pandas as pd
import requests
from pathlib import Path
from datetime import datetime

st.set_page_config(page_title="WhatsApp Sentiment Dashboard", layout="wide")
st.title("📊 WhatsApp Sentiment Dashboard")

api_url = st.sidebar.text_input("API URL", value="http://127.0.0.1:8000")

text = st.text_area("Enter a WhatsApp message:")
if st.button("Analyze"):
    try:
        res = requests.post(f"{api_url}/predict", params={"text": text}, timeout=10)
        if res.ok:
            j = res.json()
            st.success(f"Sentiment: {j['sentiment']} | Score: {j['score']} | p_pos: {j['proba_pos']}")
        else:
            st.error(f"API error: {res.status_code}")
    except Exception as e:
        st.error(f"Request failed: {e}")

st.divider()

# Historical chart from parsed dataset if available
csv_path = Path('data/parsed_chats.csv')
if csv_path.exists():
    df = pd.read_csv(csv_path)
    if 'message' in df.columns and 'timestamp' in df.columns:
        # Lazy compute sentiment score from API (optional)
        if 'sentiment_score' not in df.columns and st.checkbox("Compute scores via API"):
            scores = []
            for msg in df['message'].head(50):  # limit for demo
                try:
                    r = requests.post(f"{api_url}/predict", params={"text": msg}, timeout=5)
                    scores.append(r.json().get('score', 0))
                except Exception:
                    scores.append(0)
            df['sentiment_score'] = scores
        if 'sentiment_score' in df.columns:
            st.line_chart(df['sentiment_score'])
        st.dataframe(df.head(100))
else:
    st.info("Upload or generate parsed_chats.csv in data/ to see charts.")
