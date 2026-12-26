# streamlit_dashboard.py
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import sqlite3
import json

DB_PATH = "agentic_analysis.db"

def load_last_run():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    try:
        c.execute("SELECT run_trace FROM agent_runs ORDER BY id DESC LIMIT 1")
        row = c.fetchone()
    except sqlite3.OperationalError:  # no run yet: the table does not exist
        row = None
    finally:
        conn.close()
    if row:
        return json.loads(row[0])
    return None

st.title("Agentic AI Stock Analysis Dashboard")

trace = load_last_run()

if not trace:
    st.write("No run data found. Run the agentic pipeline first.")
    st.stop()

# Display news articles
if 'steps' in trace:
    for step in trace['steps']:
        if step['function'] == 'fetch_news':
            st.header("News Articles")
            articles = step['result'].get('articles', [])
            for a in articles:
                st.markdown(f"**[{a['title']}]({a['url']})**")
                st.write(a['description'])
                st.write(f"Published at: {a['publishedAt']}")
            break

# Display technical analysis charts
import yfinance as yf

st.header("Stock Charts & Analysis")

for step in trace['steps']:
    if step['function'] == 'map_ticker' and step['result'].get('ok'):
        ticker = step['result']['ticker']
        df = yf.download(ticker, period="6mo", interval="1d", progress=False)
        if df.empty:
            st.write(f"No data for {ticker}")
            continue
        if isinstance(df.columns, pd.MultiIndex):  # newer yfinance adds the ticker as a second level
            df.columns = df.columns.get_level_values(0)
        fig = go.Figure(data=[go.Candlestick(
            x=df.index,
            open=df['Open'],
            high=df['High'],
            low=df['Low'],
            close=df['Close']
        )])
        st.subheader(f"Chart for {ticker}")
        st.plotly_chart(fig, use_container_width=True)

# Show fundamentals summary
st.header("Fundamentals")

for step in trace['steps']:
    if step['function'] == 'get_fundamentals' and step['result'].get('ok'):
        fundamentals = step['result']['fundamentals']
        st.write(fundamentals)
        break
