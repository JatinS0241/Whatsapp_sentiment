import pandas as pd
import altair as alt


def line_sentiment_chart(df: pd.DataFrame):
    if 'timestamp' in df.columns:
        df = df.copy()
        df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
    chart = alt.Chart(df).mark_line(point=True).encode(
        x='timestamp:T' if 'timestamp' in df.columns else alt.value(0),
        y=alt.Y('sentiment_score:Q', scale=alt.Scale(domain=[-1, 1])),
        tooltip=list(df.columns)
    ).interactive()
    return chart
