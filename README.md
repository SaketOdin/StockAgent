# Stock Agent

**An AI that chooses its own steps, and a page that shows them**

You give one goal: study the Indian stock news and look at the companies in it. An AI agent decides by itself which tools to use and in what order.

## Contents

- [The problem](#the-problem)
- [The solution](#the-solution)
- [Architecture](#architecture)
- [High-level design](#high-level-design)
- [Low-level design](#low-level-design)
- [Design decisions](#design-decisions)
- [How to run](#how-to-run)
- [Configuration](#configuration)
- [Where to start reading](#where-to-start-reading)
- [Known limits](#known-limits)
- [Glossary](#glossary)

## The problem

Most programs follow a fixed list of steps. Research does not work that way: what to do next depends on what you just found. If you let an AI choose the steps, a new question comes up: **what did it actually do?** Without a record, its answer cannot be checked.

## The solution

An AI agent with six tools and a notebook:

- You give it one goal. The model decides which tool to use next, until it is done.
- **Every tool call is recorded** with its result and saved in a database, even if the run fails.
- A separate web page shows the last run: news, charts and company facts. It never calls the AI, so looking at results is free.

This is a learning project and not financial advice.

## Architecture

```mermaid
flowchart LR
    n_goal["Goal<br/>one sentence"]
    n_run["Agent<br/>plans the steps"]
    n_news["News tool<br/>recent articles"]
    n_map["Ticker tool<br/>name to code"]
    n_ta["Price tool<br/>trend and strength"]
    n_rec["Recorder<br/>every step"]
    n_db["Database<br/>one row per run"]
    n_dash["Dashboard<br/>shows the last run"]
    n_goal --> n_run
    n_run --> n_news
    n_run --> n_map
    n_run --> n_ta
    n_news --> n_rec
    n_map --> n_rec
    n_ta --> n_rec
    n_rec --> n_db
    n_db --> n_dash
```

## High-level design

### Main parts

| Part | What it is responsible for | Code |
|---|---|---|
| **Goal** | What the agent should find out. |  |
| **Agent** | Lets GPT-4o call tools until it is done. | [`run`](LangChain_Multi_Agent.py) |
| **News tool** | Asks NewsAPI. | [`fetch_news`](LangChain_Multi_Agent.py) |
| **Ticker tool** | Turns a company name into a share code. | [`map_ticker`](LangChain_Multi_Agent.py) |
| **Price tool** | Works out averages and RSI. | [`compute_ta`](LangChain_Multi_Agent.py) |
| **Recorder** | Keeps each tool call and its result. | [`record`](LangChain_Multi_Agent.py) |
| **Database** | Saves the steps of a run. | [`save_run`](LangChain_Multi_Agent.py) |
| **Dashboard** | News, charts and company facts. | [`load_last_run`](Streamlit%20Dashboard.py) |

### Layers

| Layer | Purpose | Where |
|---|---|---|
| The agent | Tools, recording and the run | [`LangChain_Multi_Agent.py`](LangChain_Multi_Agent.py) |
| The web page | Shows the last run | [`Streamlit Dashboard.py`](Streamlit%20Dashboard.py) |

### Tech stack

| Technology | Used for |
|---|---|
| LangChain | Runs the agent and its tools |
| OpenAI GPT-4o | Decides which tool comes next |
| NewsAPI | News articles |
| spaCy | Finds company and person names in text |
| yfinance | Share prices and company facts |
| SQLite and Streamlit | Save the steps and show them |

## Low-level design

### Step by step: one run

1. run() clears old steps and creates the agent with six tools. [`run`](LangChain_Multi_Agent.py)
2. The model usually starts with the news. [`fetch_news_tool`](LangChain_Multi_Agent.py)
3. It finds company names in the text. [`extract_entities_tool`](LangChain_Multi_Agent.py)
4. It turns names into share codes. [`map_ticker_tool`](LangChain_Multi_Agent.py)
5. It asks for averages and strength. [`compute_ta_tool`](LangChain_Multi_Agent.py)
6. It asks for company facts. [`get_fundamentals_tool`](LangChain_Multi_Agent.py)
7. All steps are saved, even if the run failed. [`save_run`](LangChain_Multi_Agent.py)

### Step by step: showing the result

1. The page loads the newest run. [`load_last_run`](Streamlit%20Dashboard.py)
2. If there is none, it says so and stops. [`Streamlit Dashboard.py`](Streamlit%20Dashboard.py)
3. It shows news, one chart per share, and company facts. [`Streamlit Dashboard.py`](Streamlit%20Dashboard.py)

### The six tools

| Tool | Input | Gives back |
|---|---|---|
| `fetch_news` | A search text | Up to 10 newest articles from NewsAPI |
| `extract_entities` | Text | Company and person names (spaCy) |
| `map_ticker` | A company name | The NSE code, if it has a price |
| `get_ohlc` | A code | Prices of the last 5 days |
| `compute_ta` | A code | Averages, RSI and price levels |
| `get_fundamentals` | A code | Size, P/E, P/B, debt, return on equity, summary |

### Calculations in `compute_ta`

Six months of daily prices; simple averages over 20 and 50 days; RSI over 14 days (Wilder's method); "demand" and "supply" are the lowest low and highest high of 5 days.

### What is stored

SQLite table `agent_runs(id, run_trace)`. `run_trace` is JSON: a list of steps, each with the function and its result.

```mermaid
sequenceDiagram
    participant A as Agent
    participant G as GPT-4o
    participant T as Tool
    participant D as Database
    participant P as Web page
    A->>G: goal + tool list
    loop until done
        G-->>A: use this tool
        A->>T: run it
        T-->>A: result (also recorded)
        A->>G: result
    end
    A->>D: save all steps
    P->>D: read the last run
```

## Design decisions

| Decision | Why |
|---|---|
| Plain function plus tool wrapper | The work can be tested without an AI |
| Every step is recorded | You can see what the agent did and why |
| The page reads a database | Showing results costs nothing and works later |

## How to run

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python LangChain_Multi_Agent.py             # run the agent
streamlit run "Streamlit Dashboard.py"      # show the last run
```

## Configuration

| Setting | Meaning |
|---|---|
| `OPENAI_API_KEY` | For the model |
| `NEWSAPI_KEY` | For the news, from newsapi.org |
| `OPENAI_MODEL` | Default `gpt-4o` |

## Where to start reading

| File | What you will find |
|---|---|
| [`LangChain_Multi_Agent.py`](LangChain_Multi_Agent.py) | Start with run(), then the tools |
| [`Streamlit Dashboard.py`](Streamlit%20Dashboard.py) | How saved steps are shown |

## Known limits

- The company-to-code step is a guess: it joins the name and adds ".NS". Many names will not match.
- The model chooses the steps, so two runs can differ.
- There are no automated tests.

## Glossary

| Word | Meaning |
|---|---|
| **Tool** | A function the AI may ask your code to run |
| **Entity** | A name found in text, such as a company |
| **OHLC** | The open, high, low and close price of a day |
| **RSI** | Shows how fast a price moved |
| **Demand / supply level** | Here simply the lowest low and highest high of 5 days |
