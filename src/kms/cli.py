"""CLI interface for KMS."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Optional

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.table import Table

app = typer.Typer(help="KMS - Knowledge Management System with RAG")
console = Console()


def _build_components(config_path: str):
    """Build all KMS components from config."""
    from kms.config import load_config
    from kms.models.embedding import create_embedding
    from kms.models.llm import create_llm
    from kms.models.reranker import create_reranker
    from kms.retrieval.hybrid import HybridRetriever
    from kms.retrieval.rerank import RerankStage
    from kms.store.bm25_index import BM25Index
    from kms.store.doc_store import DocStore
    from kms.store.vector_store import ChromaVectorStore

    config = load_config(config_path)

    embedding = create_embedding(config.embedding)
    llm = create_llm(config.llm)
    reranker_model = create_reranker(config.reranker)

    doc_store = DocStore(config.storage.doc_store_path)
    vector_store = ChromaVectorStore(
        config.storage.chroma_path, config.storage.collection_name, embedding,
    )
    bm25_index = BM25Index(config.storage.bm25_index_path)
    bm25_index.load()

    retriever = HybridRetriever(
        dense=vector_store, sparse=bm25_index,
        dense_top_k=config.retrieval.dense_top_k,
        sparse_top_k=config.retrieval.sparse_top_k,
        rrf_k=config.retrieval.rrf_k,
    )
    rerank_stage = RerankStage(reranker_model, config.retrieval.rerank_top_n)

    return {
        "config": config,
        "embedding": embedding,
        "llm": llm,
        "doc_store": doc_store,
        "vector_store": vector_store,
        "bm25_index": bm25_index,
        "retriever": retriever,
        "rerank_stage": rerank_stage,
    }


@app.command()
def ingest(
    path: Annotated[Path, typer.Argument(help="File or directory to ingest")],
    tags: Annotated[Optional[list[str]], typer.Option("--tag", "-t", help="Tags for the documents")] = None,
    config: Annotated[str, typer.Option("--config", "-c", help="Config file path")] = "config/default.yaml",
    recursive: Annotated[bool, typer.Option("--recursive/--no-recursive", "-r", help="Recurse into subdirectories")] = True,
):
    """Ingest a file or directory into the knowledge base."""
    from kms.ingestion.pipeline import IngestionPipeline

    components = _build_components(config)
    pipeline = IngestionPipeline(
        config=components["config"],
        vector_store=components["vector_store"],
        doc_store=components["doc_store"],
        bm25_index=components["bm25_index"],
    )

    path = Path(path).resolve()
    if path.is_file():
        doc_id = pipeline.ingest_file(path, tags=tags)
        # Single file: rebuild and save BM25 immediately
        components["bm25_index"].rebuild()
        components["bm25_index"].save()
        if doc_id:
            console.print(f"[green]Document ID: {doc_id}[/green]")
    elif path.is_dir():
        doc_ids = pipeline.ingest_directory(path, tags=tags, recursive=recursive)
        console.print(f"[green]Ingested {len(doc_ids)} documents.[/green]")
    else:
        console.print(f"[red]Path not found: {path}[/red]")
        raise typer.Exit(1)


@app.command()
def query(
    question: Annotated[str, typer.Argument(help="Question to ask")],
    config: Annotated[str, typer.Option("--config", "-c", help="Config file path")] = "config/default.yaml",
):
    """Ask a question against the knowledge base."""
    from kms.query.engine import QueryEngine

    components = _build_components(config)
    engine = QueryEngine(
        config=components["config"],
        llm=components["llm"],
        embedding=components["embedding"],
        retriever=components["retriever"],
        reranker=components["rerank_stage"],
        doc_store=components["doc_store"],
    )

    with console.status("[bold green]Searching and generating answer...[/bold green]"):
        result = engine.query(question)

    console.print()
    console.print(Markdown(result.answer))

    if result.sources:
        console.print()
        console.print("[dim]--- Sources ---[/dim]")
        for src in result.sources:
            title = src.section_title or "N/A"
            console.print(f"  [dim]- {title} (doc: {src.doc_id[:8]}...)[/dim]")


@app.command(name="list")
def list_docs(
    config: Annotated[str, typer.Option("--config", "-c", help="Config file path")] = "config/default.yaml",
):
    """List all ingested documents."""
    components = _build_components(config)
    docs = components["doc_store"].list_documents()

    if not docs:
        console.print("[yellow]No documents in the knowledge base.[/yellow]")
        return

    table = Table(title="Knowledge Base Documents")
    table.add_column("Doc ID", style="cyan", max_width=12)
    table.add_column("Source", style="white")
    table.add_column("Type", style="green")
    table.add_column("Chunks", justify="right", style="magenta")
    table.add_column("Tags", style="yellow")

    for doc in docs:
        table.add_row(
            doc.doc_id[:12] + "...",
            Path(doc.source).name,
            doc.file_type,
            str(doc.chunk_count),
            ", ".join(doc.tags) if doc.tags else "-",
        )

    console.print(table)


@app.command()
def remove(
    doc_id: Annotated[str, typer.Argument(help="Document ID to remove")],
    config: Annotated[str, typer.Option("--config", "-c", help="Config file path")] = "config/default.yaml",
):
    """Remove a document by its doc_id."""
    from kms.ingestion.pipeline import IngestionPipeline

    components = _build_components(config)
    pipeline = IngestionPipeline(
        config=components["config"],
        vector_store=components["vector_store"],
        doc_store=components["doc_store"],
        bm25_index=components["bm25_index"],
    )
    pipeline.remove_document(doc_id)


@app.command()
def serve(
    host: Annotated[str, typer.Option(help="Host to bind")] = "0.0.0.0",
    port: Annotated[int, typer.Option(help="Port to bind")] = 8000,
    config: Annotated[str, typer.Option("--config", "-c", help="Config file path")] = "config/default.yaml",
):
    """Start the FastAPI server."""
    import uvicorn

    # 直接运行 uvicorn，使用模块路径
    import subprocess
    subprocess.run([
        "uvicorn",
        "kms.api.app:app",
        "--host", host,
        "--port", str(port),
    ])

if __name__ == "__main__":
    app()
