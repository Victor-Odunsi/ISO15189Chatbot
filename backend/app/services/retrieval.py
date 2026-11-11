import logging
import os
import pickle
import threading
from functools import lru_cache

import boto3
from botocore.exceptions import ClientError
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from sqlalchemy import select

from app.core.config import aws_region, s3_bucket
from app.core.tracing import log_trace, stack_dumps_while_slow, stage, start_trace
from app.db.models import Chunk
from app.db.session import SyncSessionLocal

logger = logging.getLogger(__name__)

BM25_S3_KEY = "bm25_corpus.pkl"

DENSE_K = 15
SPARSE_K = 15
RRF_K = 60
RERANK_TOP_K = 5

EMBED_MODEL = "BAAI/bge-small-en"
# ONNX export of cross-encoder/ms-marco-MiniLM-L-6-v2, the torch reranker this
# replaced -- same weights, top-5 identical on the parity eval.
RERANKER_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"

s3_client = boto3.client("s3", region_name=aws_region)


# The Docker image pre-downloads both models into HF_CACHE_DIR at build time
# (see backend/Dockerfile) and sets HF_HUB_OFFLINE=1, so a container never
# touches the network to load them. Loading them at request time from HF Hub
# into /tmp is a suspect in retrieval hanging until Lambda's 120s timeout.
# /tmp remains the default for local runs outside Docker, where the first
# call still downloads.
HF_CACHE_DIR = os.getenv("HF_CACHE_DIR", "/tmp/hf_cache")
OFFLINE = os.getenv("HF_HUB_OFFLINE") == "1"

# ONNX Runtime sizes its thread pool from os.cpu_count(), which in a container
# is the host's cores, not the CPU share actually granted. Capped at 1.2 CPUs
# while seeing 8, the default ran rerank in 5.0s vs 0.6s with 2 threads (and
# embed_query in 350ms vs 5ms) -- threads fighting over too little CPU.
MODEL_THREADS = int(os.getenv("MODEL_THREADS", "2"))


class OnnxEmbeddings:
    """bge-small-en on ONNX Runtime, behind the embed_query/embed_documents
    interface ingestion and the evals already use. No query instruction
    prefix -- matching how the stored chunk vectors were made, so the existing
    index needs no re-embedding (evals/embedding_backend_parity.py: cosine
    1.000 vs the stored vectors, identical top-15)."""

    def __init__(self, model):
        self._model = model

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self._model.embed([text]))).tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [vec.tolist() for vec in self._model.embed(texts)]


@lru_cache(maxsize=1)
def get_embeddings() -> OnnxEmbeddings:
    # Deferred so only requests that need embeddings (not chitchat or the
    # session endpoints) pay for loading the model. This used to be
    # torch + sentence-transformers, whose import alone took 100s on the first
    # Lambda container after a deploy -- reading ~1GB of library files from the
    # lazily loaded image -- and is now onnxruntime.
    with stack_dumps_while_slow("embedder load"):
        with stage("import_fastembed"):
            from fastembed import TextEmbedding

        with stage("load_embedder"):
            return OnnxEmbeddings(
                TextEmbedding(
                    EMBED_MODEL, cache_dir=HF_CACHE_DIR, local_files_only=OFFLINE, threads=MODEL_THREADS
                )
            )


def dense_search(query: str, k: int = DENSE_K) -> list[Document]:
    embeddings = get_embeddings()
    with stage("embed_query"):
        query_vector = embeddings.embed_query(query)
    with stage("dense_sql"), SyncSessionLocal() as session:
        rows = (
            session.execute(
                select(Chunk).order_by(Chunk.embedding.cosine_distance(query_vector)).limit(k)
            )
            .scalars()
            .all()
        )
    return [
        Document(
            page_content=row.content,
            metadata={"chunk_id": row.id, "source": row.source, "page": row.page},
        )
        for row in rows
    ]


@lru_cache(maxsize=1)
def get_bm25_retriever():
    if not s3_bucket:
        logger.warning("S3_BUCKET not configured; sparse retrieval disabled.")
        return None
    try:
        with stage("load_bm25_s3"):
            obj = s3_client.get_object(Bucket=s3_bucket, Key=BM25_S3_KEY)
            corpus: dict[str, Document] = pickle.loads(obj["Body"].read())
    except ClientError as e:
        if e.response.get("Error", {}).get("Code") in ("NoSuchKey", "404"):
            logger.warning(
                f"No BM25 corpus at s3://{s3_bucket}/{BM25_S3_KEY}; sparse retrieval "
                "will return nothing until ingestion has run."
            )
        else:
            logger.error(f"Error loading BM25 corpus from S3: {e}")
        return None
    with stage("build_bm25_index"):
        retriever = BM25Retriever.from_documents(list(corpus.values()))
    retriever.k = SPARSE_K
    return retriever


@lru_cache(maxsize=1)
def get_reranker():
    from fastembed.rerank.cross_encoder import TextCrossEncoder  # see get_embeddings() above

    with stack_dumps_while_slow("reranker load"), stage("load_reranker"):
        return TextCrossEncoder(
            RERANKER_MODEL, cache_dir=HF_CACHE_DIR, local_files_only=OFFLINE, threads=MODEL_THREADS
        )


_warm_started = threading.Lock()
_warm_done = threading.Event()


def _warm_models() -> None:
    # Loads both models and runs one throwaway inference each. The inference
    # matters: on Lambda, load_embedder/load_reranker returned in <7s but the
    # first embed_query/rerank then took 9s/18s -- the weights are only read
    # from the (lazily loaded) image on first use. Logged as its own trace
    # since no request owns this work.
    trace = start_trace(route="warmup", cpu_count=os.cpu_count(), model_threads=MODEL_THREADS)
    try:
        with stage("warm_embedder"):
            get_embeddings().embed_query("warm up")
        with stage("warm_reranker"):
            list(get_reranker().rerank("warm up", ["warm up"]))
    except Exception as e:
        # Requests will retry the load themselves and surface the real error.
        logger.exception("Model warm-up failed")
        trace["error"] = type(e).__name__
    finally:
        _warm_done.set()
        log_trace(trace)


def start_model_warmup() -> None:
    """Start loading the retrieval models in the background (idempotent)."""
    if _warm_started.acquire(blocking=False):
        threading.Thread(target=_warm_models, name="model-warmup", daemon=True).start()


def wait_for_models(timeout_s: float) -> bool:
    """Block until warm-up finishes or timeout_s passes; True if finished."""
    start_model_warmup()
    return _warm_done.wait(timeout_s)


def reciprocal_rank_fusion(
    ranked_lists: list[list[Document]], k: int = RRF_K
) -> list[Document]:
    """
    Merge multiple ranked document lists into one, using Reciprocal Rank
    Fusion: score(d) = sum(1 / (k + rank_in_list)). Documents are matched
    and deduped across lists by their `chunk_id` metadata (assigned at
    ingestion time), so the same chunk retrieved by both dense and sparse
    search is counted once with a combined score.
    """
    scores: dict[str, float] = {}
    doc_by_id: dict[str, Document] = {}

    for ranked_docs in ranked_lists:
        for rank, doc in enumerate(ranked_docs):
            chunk_id = doc.metadata.get("chunk_id")
            if chunk_id is None:
                continue
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank + 1)
            doc_by_id.setdefault(chunk_id, doc)

    ranked_ids = sorted(scores, key=scores.get, reverse=True)
    return [doc_by_id[chunk_id] for chunk_id in ranked_ids]


def rerank(query: str, documents: list[Document], top_k: int = RERANK_TOP_K) -> list[Document]:
    if not documents:
        return []
    reranker = get_reranker()
    with stage("rerank"):
        scores = list(reranker.rerank(query, [doc.page_content for doc in documents]))
    ranked = sorted(zip(scores, documents), key=lambda pair: pair[0], reverse=True)
    return [doc for _, doc in ranked[:top_k]]


def hybrid_retrieve(query: str, top_k: int = RERANK_TOP_K) -> list[Document]:
    """
    Dense (pgvector) + sparse (BM25) retrieval, merged with Reciprocal Rank
    Fusion, then reranked with a local cross-encoder for the final top_k.
    Blocking/CPU-bound end to end; call via asyncio.to_thread from async code.
    """
    dense_docs = dense_search(query, k=DENSE_K)

    bm25 = get_bm25_retriever()
    with stage("bm25_search"):
        sparse_docs = bm25.invoke(query) if bm25 is not None else []

    with stage("fusion"):
        fused = reciprocal_rank_fusion([dense_docs, sparse_docs])
    return rerank(query, fused, top_k=top_k)
