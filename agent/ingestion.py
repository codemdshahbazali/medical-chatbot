from langchain_core import __version__ as core_version
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
# from langchain_community.vectorstores import Chroma # depcricated
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever
import pickle
import hashlib
import re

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

BM25_PATH = "./bm25_medical_index.pkl"
COLLECTION_NAME = "medical_knowledge"


def medical_tokenizer(text: str):
    """Preserves exact drug dosages (e.g., 500mg) and hyphenated medical terms."""
    return re.findall(r'\b\w+(?:-\w+)*\b', text.lower())

# laod data as documents


def load_data(dir_path: str) -> list[Document]:
    all_documents = []
    if Path(dir_path).exists():
        pdf_files = list(Path(dir_path).glob("*.pdf"))
        for pdf_file in pdf_files:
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
        # it is suggested to use 1000 as chunk size and 200 as overlap as this is for medical related chatbot
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""]
        )

        chunks = splitter.split_documents(documents)

        print(f"✂️ Split into {len(chunks)} chunks\n")
    else:
        print("No document to chunk")

    return chunks


def get_embeddings(model_name: str, base_url: str) -> OpenAIEmbeddings:
    load_dotenv()
    return OpenAIEmbeddings(
        model=model_name,
        base_url=base_url
    )


'''
Add clean 1-indexed page numbers to metadata for accurate citations
'''


def add_page_numbers(chunks: list[Document]) -> list[Document]:
    for chunk in chunks:
        chunk.metadata["page_number"] = chunk.metadata.get("page", 0) + 1
    return chunks


'''
Building and caching BM25 sparse keyword index...
'''


def create_bm25_index(chunks: list[Document]):
    bm25_retriever = BM25Retriever.from_documents(
        chunks,
        k=10,
        preprocess_func=medical_tokenizer
    )
    with open(BM25_PATH, "wb") as f:
        pickle.dump(bm25_retriever, f)

    print("BM25 sparse keyword index created")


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

    Chroma.from_documents(
        collection_name=COLLECTION_NAME,
        documents=chunks,
        embedding=embeddings,
        ids=chunk_ids,
        persist_directory=str(
            Path(__file__).resolve().parent.parent / "DB" / "vectordb")
    )

    print("✓ ChromaDB vector store created!")


if __name__ == "__main__":
    all_documents = load_data("data")
    chunks = split_document(all_documents)
    chunks = add_page_numbers(chunks)
    create_vectorstroe(chunks)
    create_bm25_index(chunks)
    print("✅ Ingestion complete! Ready for querying.")
