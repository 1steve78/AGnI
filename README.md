# SEO Agent

A Python-based AI assistant for SEO, research, writing, coding help, web search, and web scraping. The project includes a LangGraph-powered agent plus a Streamlit chat interface with session memory.

## Features

- Streamlit chatbot UI with saved chat sessions
- LangGraph orchestration for routing user requests
- SEO, writing, coding, and analysis helpers
- Tavily-powered web search
- Static, JavaScript, and e-commerce scraping workflows
- Output export to JSON and CSV

## Project Structure

```text
.
|-- app.py
|-- chatbot.py
|-- config.py
|-- graph.py
|-- main.py
|-- memory.py
|-- streamlit_chatbot.py
|-- scrapers/
|-- utils/
|-- output/            # generated locally, ignored by git
|-- .env.example
|-- requirements.txt
```

## Requirements

- Python 3.11+ recommended
- A Tavily API key for web search
- An NVIDIA API key for the LLM-powered tools

## Setup

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Copy the environment template and fill in your values:

```bash
copy .env.example .env
```

## Run

Start the Streamlit app:

```bash
streamlit run streamlit_chatbot.py
```

## GitHub Setup

This project is prepared to keep local-only files out of version control:

- `.env` stays local
- `venv/` stays local
- `output/` stays local
- logs, caches, and local databases stay local

Typical push flow:

```bash
git init
git add .
git commit -m "Initial commit"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO.git
git push -u origin main
```

If you prefer GitHub CLI:

```bash
gh repo create YOUR_REPO --public --source . --remote origin --push
```
