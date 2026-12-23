from docling.document_converter import DocumentConverter
from docling.chunking import HybridChunker
from langchain_google_genai.embeddings import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from chonkie import  RecursiveChunker, RecursiveRules
from pinecone import Pinecone
from langchain_ollama import OllamaEmbeddings
from chonkie.refinery import OverlapRefinery
import os
from dotenv import load_dotenv

load_dotenv()
# from .agent.prompt import *

class DataIngestionPipeline:
    def __init__(self):
        self.converter = DocumentConverter()
        self.chunker = HybridChunker()  # dockling chunker
        # ==============chonky chunking===================
        self.recursive_chunker = RecursiveChunker(
            tokenizer="character",
            chunk_size=512,
            rules=RecursiveRules()
            )
        #============================================
        self._embeddings_model= os.getenv("GOOGLE_EMBEDDING_MODLE")
        # self._embeddings = GoogleGenerativeAIEmbeddings(
        #     model=self._embeddings_model, 
        #     output_dimensionality=768,  # Keeps FAISS index compact without losing accuracy
        # )
        # inside DataIngestionPipeline.__init__:
        self._embeddings = OllamaEmbeddings(
            model="nomic-embed-text",  # or os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text")
        )
        self._pc_key = os.getenv('PINECODE_API_KEY')
        self._pc = Pinecone(api_key=self._pc_key)
    
    def _text_extract(self, file_path):
        """extracting text from the pdf file using docling """
        print("Extracting text......")
        result = self.converter.convert(file_path)
        # using export_to_markdown() method to extract text format for chunking using chonkie
        final_text = result.document.export_to_markdown()

        return final_text

    def _create_chunks(self, text):
        """ creating chunks using chonky liberary"""
        # chunking with the help of dockling hybrid chunker
        # try:
        #     print("Creating Chunks......")
        #     records = []
        #     for chunk in self.chunker.chunk(text):
        #         text_for_embedding = self.chunker.contextualize(chunk)
        #         records.append({
        #             "text":text_for_embedding
        #         })
        #     print("Successfully Created Chunks!")
        #     return records
        # except Exception as e:
        #     print(str(e))

        #  chunking with the help of chonky and recursive chunker
        try:
            chunks = self.recursive_chunker.chunk(text)

            #overlap refinery
            overlap_refiner = OverlapRefinery(
                context_size=50,
                method="prefix",
                mode="token",
                merge=True,
                inplace=False
            )

            # Step 3: Apply overlap to existing chunks
            refined_chunks = overlap_refiner(chunks)

            # Step 4: Create records
            records = []

            for index, chunk in enumerate(
                refined_chunks
            ):
                records.append({
                    "text": chunk.text,
                    "metadata": {
                        "chunk_index": index,
                        "start_index": chunk.start_index,
                        "end_index": chunk.end_index,
                        "token_count": chunk.token_count
                    }
                })

            print(f"Successfully created {len(records)} chunks!")

            return records
        except Exception as e:
            print(str(e))

    def _create_vector_store(self, records):
        """
        saving all the data into local DB
        """
        try:
            print("Creating Vector Store......")
            vector_db = FAISS.from_documents(
                documents=[Document(page_content=record['text'],metadata=record['metadata']) for record in records],
                embedding=self._embeddings,
            )
            print("Successfully saved in vector DB")
            vector_db.save_local("DB/vectordb/faiss_index")
            print("Successfully saved file in local DB")
            return vector_db
        except Exception as e:
            print(str(e))

