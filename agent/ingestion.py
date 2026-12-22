from langchain_core import __version__ as core_version
from dotenv import load_dotenv
import os
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
# from langchain_community.vectorstores import Chroma # depcricated
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
import hashlib

# print(f"langchain version: {langchain.__version__}")
# print(f"lanchain core version: {core_version}")

# if os.getenv('GROQ_API_KEY'):
#     print("GROQ_API_KEYs Key found")

# llm = ChatOpenAI(
#     base_url='https://api.siemens.com/llm/v1',
#     model='qwen-3.6-27b',
#     temperature=0
# )

# response = llm.invoke("What is langchain in 2 sentences. Tell me in a fun way")
# print(response.content)


# laod data as documents
def load_data(dir_path: str) -> list[Document]:
    all_documents = []
    if Path(dir_path).exists():
        pdf_files = list(Path(dir_path).glob("*.pdf"))
        for pdf_file in pdf_files:
            print(f"{pdf_file.name}")
            loader = PyPDFLoader(str(pdf_file))
            docs = loader.load()
            all_documents.extend(docs)
            print(f"✅ Loaded {len(docs)} pages")

    else:
        print(f"No files found at {dir_path}")

    return all_documents


def split_document(documents: list[Document]) -> list[Document]:
    chunks = []
    if documents:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=100,
            length_function=len
        )

        chunks = splitter.split_documents(documents)

        print(f"✂️ Split into {len(chunks)} chunks\n")

        # Examine first 3 chunks
        for i, chunk in enumerate(chunks[:3], 1):
            print(f"{'='*70}")
            print(f"Chunk {i} ({len(chunk.page_content)} chars):")
            print(f"{'='*70}")
            print(chunk.page_content[:300] + "..." if len(
                chunk.page_content) > 300 else chunk.page_content)
            print()
    else:
        print("No document to chunk")

    return chunks


def get_embeddings(model_name: str, base_url: str) -> OpenAIEmbeddings:
    load_dotenv()
    return OpenAIEmbeddings(
        model=model_name,
        base_url=base_url
    )


def create_vectorstroe(chunks: list[Document]):

    chunk_ids = [
        hashlib.sha256(
            f"{doc.metadata.get('source', '')}|"
            f"{doc.metadata.get('page', '')}|"
            f"{index}|{doc.page_content}".encode("utf-8")
        ).hexdigest()
        for index, doc in enumerate(chunks)
    ]

    embeddings = get_embeddings(
        'qwen3-embedding-8b', 'https://api.siemens.com/llm/v1')

    vectorstore = Chroma.from_documents(
        collection_name="my_collection",
        documents=chunks,
        embedding=embeddings,
        ids=chunk_ids,
        persist_directory=str(
            Path(__file__).resolve().parent.parent / "DB" / "vectordb")
    )

    print("✓ ChromaDB vector store created!")

    return vectorstore


def open_vector_store() -> Chroma:
    embeddings = get_embeddings(
        'qwen3-embedding-8b', 'https://api.siemens.com/llm/v1')

    vectorstore = Chroma(
        collection_name="my_collection",
        embedding_function=embeddings,
        persist_directory=str(
            Path(__file__).resolve().parent.parent / "DB" / "vectordb"
        )
    )

    return vectorstore


if __name__ == "__main__":
    # all_documents = load_data("data")
    # chunks = split_document(all_documents)
    # vector_store = create_vectorstroe(chunks)
    vector_store = open_vector_store()
    results = vector_store.similarity_search(
        query="Tell me about Cancer",
        k=10
    )
    print(results)
