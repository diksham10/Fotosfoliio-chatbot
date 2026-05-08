import uuid
from collections import defaultdict
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import text
from pydantic import BaseModel
from openai import AsyncOpenAI
import logging
from sentence_transformers import SentenceTransformer

from app.database import get_session
from app.config import settings

router = APIRouter(prefix="/dashboard", tags=["Dashboard"])

_histories: dict[str, list[dict]] = {}
_embedding_model = SentenceTransformer(settings.SENTENCE_TRANSFORMER_MODEL)


class ChatRequest(BaseModel):
    message: str
    session_id: str | None = None


class ChatResponse(BaseModel):
    answer: str
    session_id: str


async def get_relevant_chunks(
    query: str,
    session: AsyncSession,
    k: int = 8,
) -> str:
    import asyncio
    # Run embedding in a threadpool so it doesn't block the async event loop
    query_vector = await asyncio.to_thread(lambda: _embedding_model.encode([query])[0].tolist())

    result = await session.execute(
        text("""
            SELECT content, source, chunk_index
            FROM document_chunks
            WHERE page_type = 'dashboard'
            ORDER BY embedding <=> CAST(:vec AS vector)
            LIMIT :k
        """),
        {"vec": str(query_vector), "k": k},
    )

    chunks = result.fetchall()

    if not chunks:
        return "No relevant information found."

    grouped = defaultdict(list)
    for content, source, chunk_index in chunks:
        grouped[source].append((chunk_index, content))

    context_parts = []
    for source, chunks_list in grouped.items():
        chunks_list.sort(key=lambda x: x[0])
        merged = "\n".join([content for _, content in chunks_list])
        context_parts.append(f"From {source}:\n{merged}")

    return "\n\n---\n\n".join(context_parts)


@router.post("/chat")
async def dashboard_chat(
    req: ChatRequest,
    db: AsyncSession = Depends(get_session),
):
    if not req.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    session_id = req.session_id or str(uuid.uuid4())

    context = await get_relevant_chunks(req.message, db)
    history = _histories.get(session_id, [])

    system_prompt = f"""You are an AI assistant inside the FotosFollio dashboard.
Help photographers use the platform effectively.

You help with:
- Uploading and organizing photos
- Creating and managing galleries
- Sharing galleries with clients
- Setting up custom domains
- Using AI tools like captions, tagging, and SEO
- Watermarking and photo protection
- Analytics and tracking
- Account and billing settings

Use the help content below to give accurate, step-by-step answers.

Help content:
{context}
"""

    messages = [{"role": "system", "content": system_prompt}]
    messages += history[-6:]
    messages.append({"role": "user", "content": req.message})

    async def generator():
        full_answer = ""
        success_with_primary = False

        if settings.OPENROUTER_API_KEY:
            try:
                openrouter_client = AsyncOpenAI(
                    base_url="https://openrouter.ai/api/v1",
                    api_key=settings.OPENROUTER_API_KEY,
                )
                
                stream = await openrouter_client.chat.completions.create(
                    model=settings.OPENROUTER_MODEL,
                    messages=messages,
                    stream=True
                )
                
                async for chunk in stream:
                    token = chunk.choices[0].delta.content or ""
                    if token:
                        full_answer += token
                        yield token
                        
                success_with_primary = True
                
            except Exception as e:
                logging.warning(f"OpenRouter failed, falling back to secondary API: {e}")
                full_answer = "" 

        if not success_with_primary and settings.FALLBACK_API_KEY:
            try:
                fallback_client = AsyncOpenAI(
                    base_url=settings.FALLBACK_BASE_URL,
                    api_key=settings.FALLBACK_API_KEY,
                )
                
                stream = await fallback_client.chat.completions.create(
                    model=settings.FALLBACK_MODEL,
                    messages=messages,
                    stream=True
                )
                
                async for chunk in stream:
                    token = chunk.choices[0].delta.content or ""
                    if token:
                        full_answer += token
                        yield token
                        
            except Exception as e:
                logging.error(f"Fallback API also failed: {e}")
                yield "I'm sorry, I'm currently unable to assist. Our servers are experiencing issues."
        elif not success_with_primary:
            yield "I'm sorry, I'm currently unable to assist due to a configuration or server issue."
        
        history.append({"role": "user", "content": req.message})
        history.append({"role": "assistant", "content": full_answer})
        _histories[session_id] = history

    return StreamingResponse(generator(), media_type="text/plain")