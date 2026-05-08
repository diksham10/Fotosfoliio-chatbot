from sqlmodel import SQLModel, Field, Column
from sqlalchemy import Text, UniqueConstraint, Index
from pgvector.sqlalchemy import Vector
from typing import Optional
import uuid
from uuid import UUID


class DocumentChunk(SQLModel, table=True):
    __tablename__ = "document_chunks"

    id: Optional[UUID] = Field(default_factory=uuid.uuid4, primary_key=True, sa_column_kwargs={"autoincrement": False})
    source: str = Field(index=True)
    page_type: str = Field(index=True)
    content: str = Field(sa_column=Column(Text))
    content_hash: str = Field(index=True)
    chunk_index: int
    total_chunks: int
    embedding_model: str
    embedding_dim: int
    embedding: list = Field(sa_column=Column(Vector(384)))

    __table_args__ = (
        UniqueConstraint("content_hash", name="uq_document_chunks_content_hash"),
        Index(
            "ix_document_chunks_embedding",
            "embedding",
            postgresql_using="ivfflat",
            postgresql_with={"lists": 100},
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )