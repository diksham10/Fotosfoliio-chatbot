# run once for embedding later introduce cron job every day fro updated things
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import asyncio
import logging
import hashlib
import json
from dataclasses import dataclass
from typing import Optional
import httpx

import sqlalchemy as sa
from sqlmodel import Session, select
from playwright.async_api import async_playwright
from langchain_text_splitters import RecursiveCharacterTextSplitter
import tiktoken
from sentence_transformers import SentenceTransformer

from app.config import settings
from app.database import sync_engine
from app.models import DocumentChunk

# ── logging ───────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ── config ────────────────────────────────────────────────────────────────────

CHUNK_SIZE_TOKENS = 400
CHUNK_OVERLAP_TOKENS = 50
EMBED_BATCH_SIZE = 16
EMBED_CONCURRENCY = 4      # max parallel ollama calls
EMBED_TIMEOUT = 30         # seconds
EMBED_RETRY_ATTEMPTS = 3
MIN_CHUNK_CHARS = 30

tokenizer = tiktoken.get_encoding("cl100k_base")
embedding_semaphore = asyncio.Semaphore(EMBED_CONCURRENCY)


def count_tokens(text: str) -> int:
    return len(tokenizer.encode(text))


# ── data classes ──────────────────────────────────────────────────────────────

@dataclass
class RawDocument:
    source: str
    page_type: str
    content: str


@dataclass
class ChunkedDocument:
    content: str
    content_hash: str
    source: str
    page_type: str
    chunk_index: int
    total_chunks: int
    token_count: int


@dataclass
class EmbeddedDocument:
    content: str
    content_hash: str
    source: str
    page_type: str
    chunk_index: int
    total_chunks: int
    embedding: list[float]
    embedding_model: str
    embedding_dim: int


# ── scrape targets ────────────────────────────────────────────────────────────

SCRAPE_TARGETS = [
    {
        "url": "https://fotosfolio.com",
        "page_type": "landing",
        "label": "Homepage - all sections",
        "wait_for": "body",
    },
]

def get_steps_documents() -> list[RawDocument]:
    steps_path = os.path.join(os.path.dirname(__file__), "steps.txt")
    if not os.path.exists(steps_path):
        log.warning("steps.txt not found. Skipping.")
        return []
    
    with open(steps_path, "r", encoding="utf-8") as f:
        content = f.read()

    # We could split by '###' to make granular chunks logically, 
    # but the text splitter will already handle it well due to '\n\n' separators.
    # Therefore, let's treat the entire file as a singleRawDocument for chunking to process
    return [
        RawDocument(
            source="manual://dashboard/steps.txt",
            page_type="dashboard",
            content=content
        )
    ]

async def fetch_pricing_documents() -> list[RawDocument]:
    """Fetch pricing data from the backend API for embedding."""
    # Replace this URL with your actual backend API endpoint
    api_url = "https://api.yourdomain.com/v1/pricing" 
    log.info(f"fetching pricing data from {api_url}...")
    
    try:
        async with httpx.AsyncClient() as client:
            response = await client.get(api_url, timeout=15.0)
            response.raise_for_status()
            data = response.json()
            
            # Format the JSON into readable text context. 
            # You can also parse specific fields (like plan name, price, features) 
            # to make it read like natural language if you prefer.
            content = f"Fotosfolio Pricing Information:\n\n{json.dumps(data, indent=2)}"
            
            return [
                RawDocument(
                    source=f"api://pricing",
                    page_type="landing",
                    content=content
                )
            ]
    except Exception as e:
        log.error(f"failed to fetch pricing data: {e}")
        return []

# ── hash functions ────────────────────────────────────────────────────────────

def normalize_for_hash(text: str) -> str:
    """Normalize text for consistent hashing"""
    return " ".join(text.lower().strip().split())


def hash_content(text: str, source: str) -> str:
    """Create unique hash from normalized content + source"""
    normalized = normalize_for_hash(text)
    combined = f"{source}::{normalized}"
    return hashlib.sha256(combined.encode()).hexdigest()


# ── scraper ───────────────────────────────────────────────────────────────────

async def scrape_pages(targets: list[dict]) -> list[RawDocument]:
    results: list[RawDocument] = []

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        page = await browser.new_page(
            user_agent=(
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Safari/537.36"
            )
        )

        for target in targets:
            url = target["url"]
            log.info(f"scraping: {target['label']}")

            try:
                await page.goto(url, wait_until="networkidle", timeout=30000)
                await page.wait_for_selector(target["wait_for"], timeout=10000)

                log.info("scrolling to trigger lazy load...")
                prev_height = 0
                max_scrolls = 20
                scroll_count = 0

                while scroll_count < max_scrolls:
                    current_height = await page.evaluate("document.body.scrollHeight")
                    if current_height == prev_height:
                        break

                    for pos in range(0, current_height, 500):
                        await page.evaluate(f"window.scrollTo(0, {pos})")
                        await asyncio.sleep(0.15)

                    prev_height = current_height
                    scroll_count += 1
                    await asyncio.sleep(0.5)

                await page.evaluate("window.scrollTo(0, 0)")
                await asyncio.sleep(1)

                await page.evaluate("""
                    () => {
                        ['nav','footer','script','style','iframe',
                         'noscript','header','[aria-hidden="true"]']
                        .forEach(sel => {
                            document.querySelectorAll(sel)
                                    .forEach(el => el.remove());
                        });
                    }
                """)

                raw_text = await page.inner_text("body")
                lines = [
                    line.strip()
                    for line in raw_text.splitlines()
                    if line.strip() and len(line.strip()) > 3
                ]
                clean = "\n".join(lines)

                log.info(f"extracted {len(clean):,} chars from {url}")

                if clean:
                    results.append(RawDocument(
                        source=url,
                        page_type=target["page_type"],
                        content=clean,
                    ))

            except Exception as e:
                log.error(f"scrape failed for {url}: {e}")

        await browser.close()

    return results


# ── chunker ───────────────────────────────────────────────────────────────────

def build_splitter() -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name="cl100k_base",
        chunk_size=CHUNK_SIZE_TOKENS,
        chunk_overlap=CHUNK_OVERLAP_TOKENS,
        separators=["\n\n", "\n", ". ", "! ", "? ", "; ", ", ", " ", ""],
    )


def chunk_documents(raw_docs: list[RawDocument]) -> list[ChunkedDocument]:
    splitter = build_splitter()
    all_chunks: list[ChunkedDocument] = []
    seen_hashes = set()

    for doc in raw_docs:
        raw_chunks = splitter.split_text(doc.content)
        valid_chunks = [
            c.strip() for c in raw_chunks
            if len(c.strip()) >= MIN_CHUNK_CHARS
        ]

        total = len(valid_chunks)
        log.info(f"chunked {doc.source}: {total} chunks")

        for idx, chunk_text in enumerate(valid_chunks):
            content_hash = hash_content(chunk_text, doc.source)

            if content_hash in seen_hashes:
                log.debug(f"skipping duplicate: {content_hash[:12]}...")
                continue

            seen_hashes.add(content_hash)

            all_chunks.append(ChunkedDocument(
                content=chunk_text,
                content_hash=content_hash,
                source=doc.source,
                page_type=doc.page_type,
                chunk_index=idx,
                total_chunks=total,
                token_count=count_tokens(chunk_text),
            ))

    log.info(f"deduplicated: {len(all_chunks)} unique chunks")
    return all_chunks


# ── embedder ──────────────────────────────────────────────────────────────────

async def embed_batch_parallel(chunks: list[ChunkedDocument]) -> list[EmbeddedDocument]:
    embedded: list[EmbeddedDocument] = []
    total = len(chunks)

    log.info(f"embedding {total} chunks with {settings.SENTENCE_TRANSFORMER_MODEL}")

    try:
        model = SentenceTransformer(settings.SENTENCE_TRANSFORMER_MODEL)
        
        # We can just encode all chunks at once, SentenceTransformers handles batching well
        log.info(f"encoding {total} chunks...")
        embeddings = model.encode([c.content for c in chunks])
        vectors = [emb.tolist() for emb in embeddings]
        
    except Exception as e:
        log.error(f"failed to encode chunks: {e}")
        return embedded

    for chunk, vector in zip(chunks, vectors):
        embedded.append(EmbeddedDocument(
            content=chunk.content,
            content_hash=chunk.content_hash,
            source=chunk.source,
            page_type=chunk.page_type,
            chunk_index=chunk.chunk_index,
            total_chunks=chunk.total_chunks,
            embedding=vector,
            embedding_model=settings.SENTENCE_TRANSFORMER_MODEL,
            embedding_dim=len(vector),
        ))

    log.info(f"complete: {len(embedded)} succeeded")
    return embedded


# ── database ──────────────────────────────────────────────────────────────────

def clear_old_sources(sources: list[str]) -> None:
    if not sources:
        return
    with Session(sync_engine) as session:
        unique_sources = set(sources)
        for src in unique_sources:
            log.info(f"deleting old chunks for source: {src}")
            session.execute(
                sa.text("DELETE FROM document_chunks WHERE source = :src"),
                {"src": src}
            )
        session.commit()
        log.info(f"cleared old embeddings for {len(unique_sources)} sources.")

def save_to_postgres_idempotent(embedded_docs: list[EmbeddedDocument]) -> None:
    if not embedded_docs:
        log.info("no documents to save")
        return

    with Session(sync_engine) as session:

        batch_hashes = [doc.content_hash for doc in embedded_docs]

        existing_hashes = set(
            session.exec(
                select(DocumentChunk.content_hash)
                .where(DocumentChunk.content_hash.in_(batch_hashes))
            ).all()
        )

        log.info(
            f"checked {len(batch_hashes)} hashes: "
            f"{len(existing_hashes)} already exist"
        )

        new_docs = [
            doc for doc in embedded_docs
            if doc.content_hash not in existing_hashes
        ]

        if not new_docs:
            log.info("no new chunks - all exist")
            return

        log.info(f"inserting {len(new_docs)} new chunks...")

        chunks_to_insert = [
            DocumentChunk(
                source=doc.source,
                page_type=doc.page_type,
                content=doc.content,
                content_hash=doc.content_hash,
                chunk_index=doc.chunk_index,
                total_chunks=doc.total_chunks,
                embedding=doc.embedding,
                embedding_model=doc.embedding_model,
                embedding_dim=doc.embedding_dim,
            )
            for doc in new_docs
        ]

        session.add_all(chunks_to_insert)

        try:
            session.commit()
            log.info(f"inserted {len(chunks_to_insert)} chunks")
        except sa.exc.IntegrityError as e:
            session.rollback()
            log.error(f"batch insert failed: {e}")

            log.info("falling back to individual inserts...")
            inserted = 0
            for chunk in chunks_to_insert:
                try:
                    session.add(chunk)
                    session.commit()
                    inserted += 1
                except sa.exc.IntegrityError:
                    session.rollback()
            log.info(f"inserted {inserted}/{len(chunks_to_insert)} via fallback")


# ── main ──────────────────────────────────────────────────────────────────────

async def main() -> None:
    log.info("=" * 60)
    log.info("  FotosFollio Production Embedder")
    log.info("=" * 60)

    print("\nWhat do you want to update in the database?")
    print("1. Update EVERYTHING (Website, steps.txt, and Pricing API)")
    print("2. Update ONLY Pricing API")
    print("3. Update ONLY steps.txt")
    
    # Simple console prompt
    choice = input("Enter 1, 2, or 3 (default 1): ").strip()
    
    all_raw = []
    
    if choice == "2":
        log.info("Option 2 selected: Pricing API only.")
        pricing_docs = await fetch_pricing_documents()
        all_raw = pricing_docs
    elif choice == "3":
        log.info("Option 3 selected: steps.txt only.")
        steps_docs = get_steps_documents()
        all_raw = steps_docs
    else:
        log.info("Option 1 selected: Updating EVERYTHING.")
        log.info("[1/4] scraping with playwright...")
        scraped = await scrape_pages(SCRAPE_TARGETS)
        log.info("fetching local steps and pricing data...")
        steps_docs = get_steps_documents()
        pricing_docs = await fetch_pricing_documents()
        all_raw = scraped + steps_docs + pricing_docs

    if not all_raw:
        log.error("no documents collected to process!")
        return

    log.info(f"collected {len(all_raw)} total documents.")

    log.info("[2/4] chunking with tiktoken...")
    chunks = chunk_documents(all_raw)

    if not chunks:
        log.error("no chunks produced")
        return

    log.info("[3/4] embedding in parallel...")
    embedded = await embed_batch_parallel(chunks)

    if not embedded:
        log.error("no embeddings produced")
        return

    log.info("[4/4] saving to postgres...")
    
    # First, safely clear ONLY the sources we are actively replacing right now.
    sources_to_clear = [doc.source for doc in all_raw]
    clear_old_sources(sources_to_clear)

    # Insert the new embeddings
    save_to_postgres_idempotent(embedded)

    log.info("=" * 60)
    log.info("✅ done!")
    log.info("start api: uv run uvicorn app.main:app --reload")
    log.info("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())