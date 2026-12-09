# Loading the documents
# Chunking it
# Converting the chunks to embedding (choosing embedding model) + storing along with metadata for citation
# Choosing the vector database and storing the embeddings
# Query transformation
# Retrival of the k-top chunks (using similarity score and bm25)
# Re-ranking the retirved chunks
# Sending chunks and query to the llm
# Streaming the response
# Short term amd long term memory implentation (Session management)
# Building the API layer on top of it (Fast API, Async, Pydantic)
# Presentation layer on top of all these
# Dockerizing the solution
# If time permits (integrating with langsmith, langfuse, Deepeval, RAGAS) -> Observibility
# Using AWS to deploy (EC2, ECR etc) CLoud
# Github Actions (CI/CD)

# ---- Additional items to consider ----
# Data and ingestion
# - Document parsing/cleaning (tables, headers/footers, OCR) and metadata extraction (source, page, section, date)
# - Chunking strategy: overlap, section-aware splitting
# - Incremental indexing: re-ingestion, deduplication, document updates
# Retrieval quality
# - Hybrid search fusion (Reciprocal Rank Fusion or weighted scores)
# - Metadata filtering (document type, specialty, date)
# - Context assembly: token budget, dedupe, ordering
# Generation
# - Prompt design: answer only from context, "I don't know" fallback, output format
# - Citations (source document + page)
# - Conversation-aware query rewriting using chat history
# Safety and compliance
# - Medical disclaimers and emergency escalation
# - Input guardrails: scope checks, prompt-injection defense
# - Output guardrails: block ungrounded dosage/diagnosis claims
# - PII/PHI handling (logging, Mem0, external LLM APIs), HIPAA/GDPR
# API and application layer
# - Session management, auth, rate limiting, CORS
# - Config and secrets management (env vars, pydantic-settings)
# - Error handling: timeouts, retries, fallbacks
# - Streaming over SSE/WebSockets, including cancellation
# - Response caching (semantic or exact)
# Evaluation (do early)
# - Golden Q&A dataset; retrieval metrics (recall@k, MRR); answer metrics (faithfulness, relevance)
# Engineering and deployment
# - Unit and integration tests
# - Structured logging, request IDs, per-stage latency/token/cost tracking
# - CI/CD: lint, type check, tests, build, deploy
# - Infrastructure: persistent vector store, backups, health checks, HTTPS, AWS Secrets Manager/SSM
# - User feedback loop (thumbs up/down)
