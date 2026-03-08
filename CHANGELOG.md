# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Nothing yet

## [0.1.0] - 2026-03-08

### Added
- **Core Features**
  - Small-to-Big retrieval strategy with parent chunk expansion
  - Hybrid search (Dense + Sparse BM25) with RRF fusion
  - Cross-Encoder reranking for improved relevance
  - Multi-format document support (PDF, EPUB, DOCX, HTML, MD, TXT, code files)
  - Real-time progress tracking during document ingestion
  - Chinese-optimized BM25 tokenizer

- **API**
  - RESTful API with FastAPI
  - Document upload and management endpoints
  - Knowledge query endpoint
  - System diagnostic endpoint
  - Async task management with cancellation support

- **Frontend**
  - Single-page application with Tailwind CSS
  - Drag-and-drop file upload
  - Real-time progress display
  - Document management interface
  - Knowledge retrieval interface

- **Models**
  - Support for multiple LLM providers (OpenAI, Anthropic, Ollama)
  - HuggingFace embedding models with INT8 quantization support
  - Cross-Encoder reranker models

- **Storage**
  - ChromaDB for vector storage
  - SQLite for document metadata
  - BM25 index for sparse retrieval

- **Configuration**
  - YAML-based configuration
  - Environment variable support
  - Flexible model provider switching

- **Deployment**
  - Docker support
  - Docker Compose configuration

### Technical Details
- Python 3.11+ required
- Embedding dimension: 1024 (BGE-M3)
- Default chunk sizes: small=256, parent=1536 tokens
- Default retrieval: dense_top_k=30, sparse_top_k=30, rerank_top_n=7

---

## Version History Summary

| Version | Date | Description |
|---------|------|-------------|
| 0.1.0 | 2026-03-08 | Initial release with core RAG functionality |

---

## Upgrade Guide

### From Unreleased to 0.1.0

This is the initial release, no upgrade needed.

---

## Roadmap

### Planned for 0.2.0
- [ ] Web interface improvements
- [ ] Batch document upload
- [ ] Document preview feature
- [ ] Export/import knowledge base

### Planned for 0.3.0
- [ ] Multi-user support
- [ ] Access control
- [ ] API rate limiting
- [ ] Performance optimizations

### Future Considerations
- [ ] Plugin system
- [ ] Custom embedding models
- [ ] Advanced analytics
- [ ] Cloud deployment guides
