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

## FastAPI Installation With uv

The current project requires Python 3.12 or newer and uses `uv` for dependency management. From the project root, install the declared dependencies with:

```bash
uv sync
```

FastAPI can be added in two ways:

| Command | What it installs |
| --- | --- |
| `uv add fastapi` | FastAPI and its required dependencies. |
| `uv add "fastapi[standard]"` | The same FastAPI framework plus optional tools, including Uvicorn, the FastAPI CLI, HTTPX, Jinja2, and form/email validation support. |

This project uses `fastapi[standard]` for the bundled tools. The `[standard]` syntax selects optional dependencies; it is not a different version of FastAPI. Uvicorn is also declared explicitly, but `uv` resolves shared dependencies without installing duplicate copies.

Once `app/main.py` defines a FastAPI instance named `app`, start the development server with:

```bash
uv run fastapi dev app/main.py
```

Alternatively, run Uvicorn directly:

```bash
uv run uvicorn app.main:app --reload
```

The application will be available at `http://127.0.0.1:8000`, with interactive API documentation at `http://127.0.0.1:8000/docs`. These commands use development reload behavior and are not production deployment commands.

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
