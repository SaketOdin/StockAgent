# langchain_agentic_pipeline.py
import os
import json
import sqlite3
import requests
import yfinance as yf
import pandas as pd
import numpy as np
import talib as ta
import spacy

from langchain.agents import Tool, initialize_agent, AgentType
from langchain.chat_models import ChatOpenAI
from langchain.memory import ConversationBufferMemory
from langchain.vectorstores import FAISS
from langchain.embeddings.openai import OpenAIEmbeddings
from langchain.docstore.document import Document

# Setup spaCy for entity extraction
nlp = spacy.load("en_core_web_sm")

NEWSAPI_KEY = os.getenv("NEWSAPI_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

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
    if df.empty:
        return None
    return df

def compute_ta(df):
    df['sma20'] = ta.trend.SMAIndicator(df['Close'], window=20).sma_indicator()
    df['sma50'] = ta.trend.SMAIndicator(df['Close'], window=50).sma_indicator()
    df['rsi14'] = ta.momentum.RSIIndicator(df['Close'], window=14).rsi()
    # Simplified demand/supply detection (you can enhance this)
    demand = df["Low"].rolling(window=5).min()
    supply = df["High"].rolling(window=5).max()
    return df

def compute_ta1(df):
    df["sma20"] = ta.sma(df["Close"], length=20)
    df["sma50"] = ta.sma(df["Close"], length=50)
    df["rsi14"] = ta.rsi(df["Close"], length=14)
    # Simplified demand/supply detection (you can enhance this)
    demand = df["Low"].rolling(window=5).min()
    supply = df["High"].rolling(window=5).max()
    return df, demand, supply

def get_fundamentals(ticker: str):
    t = yf.Ticker(ticker)
    info = t.info
    keys = ["marketCap", "trailingPE", "forwardPE", "priceToBook", "debtToEquity", "returnOnEquity"]
    fundamentals = {k: info.get(k) for k in keys}
    fundamentals["summary"] = info.get("longBusinessSummary")
    return fundamentals

# Define LangChain tools

tools = [
    Tool(
        name="Fetch News",
        func=lambda q: json.dumps(fetch_news(q)),
        description="Fetch latest financial news about India stock market",
    ),
    Tool(
        name="Extract Entities",
        func=lambda text: json.dumps(extract_entities(text)),
        description="Extract company or person names from text",
    ),
    Tool(
        name="Map Ticker",
        func=lambda company: map_ticker(company),
        description="Map company name to NSE ticker symbol",
    ),
    Tool(
        name="Get OHLC",
        func=lambda ticker: json.dumps(get_ohlc(ticker).tail(5).to_dict(orient="records")),
        description="Get OHLC data for a ticker for last 5 days",
    ),
    Tool(
        name="Compute TA",
        func=lambda records_json: json.dumps(compute_ta(pd.DataFrame(json.loads(records_json)))[0].tail(5).to_dict(orient="records")),
        description="Compute simple TA indicators on OHLC data",
    ),
    Tool(
        name="Get Fundamentals",
        func=lambda ticker: json.dumps(get_fundamentals(ticker)),
        description="Get fundamentals of a company given ticker",
    ),
]

# Initialize LangChain Chat Model + memory
llm = ChatOpenAI(temperature=0)
memory = ConversationBufferMemory(memory_key="chat_history")

# Initialize agent with tools
agent = initialize_agent(
    tools,
    llm,
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    memory=memory,
    verbose=True,
)

if __name__ == "__main__":
    user_goal = "Analyze latest Indian stock market news, identify companies, map tickers, perform technical and fundamental analysis."
    response = agent.run(user_goal)
    print(response)
