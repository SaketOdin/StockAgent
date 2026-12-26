# langchain_agentic_pipeline.py
import os
import json
import sqlite3
import requests
import yfinance as yf
import pandas as pd
import spacy

from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

# Setup spaCy for entity extraction
nlp = spacy.load("en_core_web_sm")

NEWSAPI_KEY = os.getenv("NEWSAPI_KEY")

DB_PATH = "agentic_analysis.db"

# Tool implementations:

def fetch_news(query: str):
    url = "https://newsapi.org/v2/everything"
    params = {
        "q": query,
        "pageSize": 10,
        "apiKey": NEWSAPI_KEY,
        "language": "en",
        "sortBy": "publishedAt",
    }
    res = requests.get(url, params=params)
    data = res.json()
    articles = data.get("articles", [])
    return [
        {
            "title": a["title"],
            "description": a["description"],
            "url": a["url"],
            "publishedAt": a["publishedAt"],
        }
        for a in articles
    ]

def extract_entities(text: str):
    doc = nlp(text)
    entities = list({ent.text for ent in doc.ents if ent.label_ in ["ORG", "PERSON"]})
    return entities

def map_ticker(company_name: str):
    # Simplified heuristic for NSE ticker
    ticker = company_name.upper().replace(" ", "") + ".NS"
    try:
        t = yf.Ticker(ticker)
        if t.info.get("regularMarketPrice") is not None:
            return ticker
    except Exception:
        pass
    return None

def get_ohlc(ticker: str):
    df = yf.download(ticker, period="6mo", interval="1d", progress=False)
    if df is None or df.empty:
        return None
    if isinstance(df.columns, pd.MultiIndex):  # newer yfinance adds the ticker as a second level
        df.columns = df.columns.get_level_values(0)
    return df

def compute_ta(df):
    """Add SMA 20/50, RSI 14 (Wilder) and simple 5-day demand/supply levels."""
    df = df.copy()
    df["sma20"] = df["Close"].rolling(20).mean()
    df["sma50"] = df["Close"].rolling(50).mean()
    change = df["Close"].diff()
    gain = change.clip(lower=0).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    loss = (-change.clip(upper=0)).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    df["rsi14"] = 100 * gain / (gain + loss)
    # Simplified demand/supply detection (you can enhance this)
    df["demand"] = df["Low"].rolling(window=5).min()
    df["supply"] = df["High"].rolling(window=5).max()
    return df

def last_rows(df, n=5):
    return json.loads(df.tail(n).reset_index().to_json(orient="records", date_format="iso"))

def get_fundamentals(ticker: str):
    t = yf.Ticker(ticker)
    info = t.info
    keys = ["marketCap", "trailingPE", "forwardPE", "priceToBook", "debtToEquity", "returnOnEquity"]
    fundamentals = {k: info.get(k) for k in keys}
    fundamentals["summary"] = info.get("longBusinessSummary")
    return fundamentals

# Every tool call is recorded in this shape, which "Streamlit Dashboard.py" reads back.
run_steps = []

def record(function: str, result: dict) -> str:
    run_steps.append({"function": function, "result": result})
    return json.dumps(result)

def save_run():
    conn = sqlite3.connect(DB_PATH)
    try:
        with conn:
            conn.execute("CREATE TABLE IF NOT EXISTS agent_runs ("
                         "id INTEGER PRIMARY KEY AUTOINCREMENT, run_trace TEXT NOT NULL)")
            conn.execute("INSERT INTO agent_runs (run_trace) VALUES (?)", (json.dumps({"steps": run_steps}),))
    finally:
        conn.close()

# Define LangChain tools

@tool("fetch_news")
def fetch_news_tool(query: str) -> str:
    """Fetch latest financial news about the India stock market."""
    return record("fetch_news", {"ok": True, "articles": fetch_news(query)})

@tool("extract_entities")
def extract_entities_tool(text: str) -> str:
    """Extract company or person names from text."""
    return record("extract_entities", {"ok": True, "entities": extract_entities(text)})

@tool("map_ticker")
def map_ticker_tool(company: str) -> str:
    """Map a company name to its NSE ticker symbol."""
    ticker = map_ticker(company)
    return record("map_ticker", {"ok": ticker is not None, "company": company, "ticker": ticker})

@tool("get_ohlc")
def get_ohlc_tool(ticker: str) -> str:
    """Get OHLC prices of a ticker for the last 5 trading days."""
    df = get_ohlc(ticker)
    if df is None:
        return record("get_ohlc", {"ok": False, "ticker": ticker, "error": "no price data"})
    return record("get_ohlc", {"ok": True, "ticker": ticker, "rows": last_rows(df)})

@tool("compute_ta")
def compute_ta_tool(ticker: str) -> str:
    """Compute SMA, RSI and demand/supply levels for a ticker from 6 months of prices."""
    df = get_ohlc(ticker)
    if df is None:
        return record("compute_ta", {"ok": False, "ticker": ticker, "error": "no price data"})
    return record("compute_ta", {"ok": True, "ticker": ticker, "rows": last_rows(compute_ta(df))})

@tool("get_fundamentals")
def get_fundamentals_tool(ticker: str) -> str:
    """Get the fundamentals of a company given its ticker."""
    return record("get_fundamentals", {"ok": True, "ticker": ticker, "fundamentals": get_fundamentals(ticker)})

tools = [fetch_news_tool, extract_entities_tool, map_ticker_tool, get_ohlc_tool, compute_ta_tool,
         get_fundamentals_tool]

def run(goal: str, llm=None) -> str:
    run_steps.clear()
    agent = create_agent(llm or ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o"), temperature=0), tools)
    try:
        result = agent.invoke({"messages": [{"role": "user", "content": goal}]})
    finally:
        save_run()  # keep the steps of a failed run too
    return result["messages"][-1].text

if __name__ == "__main__":
    user_goal = "Analyze latest Indian stock market news, identify companies, map tickers, perform technical and fundamental analysis."
    print(run(user_goal))
