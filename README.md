# medical-chatbot

End-to-End Medical Chatbot
Project Details
Project details page: **[Project Link](https://www.krishnaik.in/project/end-to-end-medical-chatbot)**

Overview
Build an educational medical chatbot that uses retrieval-augmented generation (RAG) to answer questions based on a collection of medical documents. The application should retrieve relevant information from the documents and use it to generate responses through a web interface.

This is a learning project, not a medical device or a substitute for professional medical advice. Do not use real patient information or rely on the chatbot for diagnosis or treatment.

Objectives
Process a collection of approved medical PDF documents into a searchable knowledge base.
Retrieve relevant information for a user's question and use it to generate an answer.
Show the sources used, and clearly indicate when the available information is insufficient.
Provide a simple web-based chat interface.
Handle invalid input and service errors gracefully.
Document and test the application, including questions that the knowledge base cannot answer.
Suggested Technology Stack
Python 3.10
Flask for the web application
LangChain for orchestration
A Hugging Face sentence-transformer model for embeddings
Pinecone for vector storage and retrieval
An OpenAI model for response generation
Docker, GitHub Actions, and AWS EC2/ECR for deployment
Choose and justify implementation details such as document processing, chunking, retrieval, prompts, and testing. Discuss any proposed substitutions with the team.

Getting Started
Create your own project repository and a Python 3.10 environment. For example:

conda create -n medibot python=3.10 -y
conda activate medibot

Select and install the dependencies needed for your implementation. Record them in a dependency file and document how to install them.

Obtain access to the model and vector database services you choose. Check their pricing and usage limits before running the application.

Configure credentials using environment variables or a local .env file. Never commit credentials or share populated .env files.

Obtain an approved medical document collection. Confirm that you have permission to use and share it; use an openly licensed alternative if necessary.

Implement and document the steps for preparing the knowledge base and running the application locally.

Deployment
After the application works locally, containerize it with Docker and, if deployment is part of the assignment, build a GitHub Actions pipeline for AWS ECR and EC2. Use GitHub secrets for credentials and least-privilege AWS permissions. Document any infrastructure and operating costs.

Deliverables
Source code and dependency specifications in your own repository.
Setup, configuration, indexing, and local run instructions.
A working chat interface with source references and an appropriate response when evidence is unavailable.
Tests or a documented evaluation covering supported questions, unsupported questions, and error handling.
A brief explanation of architecture, design choices, limitations, and any deployment steps.
Safety and Privacy
Use only approved, non-sensitive data; do not enter real patient information.
Clearly label responses as educational and direct users to qualified professionals for medical decisions.
Avoid logging sensitive inputs, credentials, or full conversation contents by default.
Treat retrieved information as potentially incomplete or outdated and avoid presenting unsupported answers as fact.

Free resources
Embedding - https://jina.ai/
LLM - https://aistudio.google.com/prompts/new_chat?model=gemini-3.8-flash or https://console.groq.com/keys

Tech stack & Tools
------------------------------------------
Langchain
Fast API (Rest API/Websocket)
Async IO & Pydantic
Pinecone
Docker, AWS (AWS ECR, AWS EC2)
Streamlit/HTML-CSS


# Steps to follow 

Loading the documents
Chunking it
Converting the chunks to embedding (choosing embedding model) + storing along with metadata for citation
Choosing the vector database and storing the embeddings
Query transformation
Retrival of the k-top chunks (using similarity score and bm25)
Re-ranking the retirved chunks
Sending chunks and query to the llm
Streaming the response
Short term amd long term memory implentation (Session management)
Building the API layer on top of it (Fast API, Async, Pydantic)
Presentation layer on top of all these
Dockerizing the solution
If time permits (integrating with langsmith, langfuse, Deepeval, RAGAS) -> Observibility
Using AWS to deploy (EC2, ECR etc) CLoud
Github Actions (CI/CD)

# ---- Additional items to consider ----
# Data and ingestion
- Document parsing/cleaning (tables, headers/footers, OCR) and metadata extraction (source, page, section, date)
- Chunking strategy: overlap, section-aware splitting
- Incremental indexing: re-ingestion, deduplication, document updates
# Retrieval quality
- Hybrid search fusion (Reciprocal Rank Fusion or weighted scores)
- Metadata filtering (document type, specialty, date)
- Context assembly: token budget, dedupe, ordering
# Generation
- Prompt design: answer only from context, "I don't know" fallback, output format
- Citations (source document + page)
- Conversation-aware query rewriting using chat history
# Safety and compliance
- Medical disclaimers and emergency escalation
- Input guardrails: scope checks, prompt-injection defense
- Output guardrails: block ungrounded dosage/diagnosis claims
- PII/PHI handling (logging, Mem0, external LLM APIs), HIPAA/GDPR
# API and application layer
- Session management, auth, rate limiting, CORS
- Config and secrets management (env vars, pydantic-settings)
- Error handling: timeouts, retries, fallbacks
- Streaming over SSE/WebSockets, including cancellation
- Response caching (semantic or exact)
# Evaluation (do early)
- Golden Q&A dataset; retrieval metrics (recall@k, MRR); answer metrics (faithfulness, relevance)
# Engineering and deployment
- Unit and integration tests
- Structured logging, request IDs, per-stage latency/token/cost tracking
- CI/CD: lint, type check, tests, build, deploy
- Infrastructure: persistent vector store, backups, health checks, HTTPS, AWS Secrets Manager/SSM
- User feedback loop (thumbs up/down)
