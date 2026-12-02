# Beverly Civic Assistant

> **Archived.** This was an early experiment from spring 2026, and the live demo is no longer
> running. My civic work for Beverly continues in the
> [Beverly Meeting Digest](https://jameslaurenti.com/beverly), a weekly, neutral summary of what
> the city's boards discussed and decided.

An AI-powered tool that let Beverly, MA residents chat with their city's public record.

Beverly's civic information was spread across the city's website, with meeting agendas inside
PDFs, budget data that took knowing where to look, and news that was hard to search. This tool
scraped, indexed, and surfaced that information through a conversational interface.

## What it knows

- City calendar events and meeting agendas
- City news and announcements
- Beverly city operating budgets (FY2024, FY2025)
- Beverly Public Schools budgets (FY2024, FY2025, FY2026)

## Architecture

```
scraper/          # Pulls calendar + news from beverlycityma.iod.com
indexer/          # Parses budget PDFs; embeds all content into Pinecone
data/             # Local JSON/text data between scrape and index
app/              # FastAPI chat server + static frontend
```

**RAG pipeline:** question → Pinecone embedding (multilingual-e5-large) → top-12 retrieval →
Claude Haiku generates answer with source links. Conversation history is carried forward so
follow-up questions resolve correctly.

## Stack

| Layer | Technology |
|-------|------------|
| Scraping | Python, requests, BeautifulSoup |
| PDF parsing | pdfplumber, PyMuPDF |
| Vector store | Pinecone (multilingual-e5-large embeddings) |
| API | FastAPI + uvicorn |
| LLM | Claude Haiku (Anthropic) |

## Running locally

```bash
pip install -r requirements.txt

export PINECONE_API_KEY=...
export ANTHROPIC_API_KEY=...

python app/main.py
```

Open [http://localhost:8000](http://localhost:8000).

To rebuild the index from scratch, run the scrapers first, then the indexers:

```bash
python scraper/scrape_calendar.py
python scraper/scrape_news.py
python indexer/index_content.py
python indexer/index_budgets.py
```

## Built with

Developed with [Claude Code](https://claude.ai/code).
