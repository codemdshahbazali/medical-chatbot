import os
import asyncio
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from pydantic_models.initial_pydantic_models import MedicalMultiQuery
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from agent.prompts import MULTI_QUERY_PROMPT
from langchain_community.vectorstores import FAISS
from agent.ingestion import DataIngestionPipeline


load_dotenv()


class RetrivalPipeline(DataIngestionPipeline):
    '''
    retrival pipeline -> query transform -> retrive relevant documents->
    rerank retrived documents -> response generation
    '''
    def __init__(self):
        super().__init__()
        self._chat_model = os.getenv("GOOGEL_GEMINI_MODEL")
        self._llm = ChatGoogleGenerativeAI(
            model= self._chat_model,
            temperature = 0.5
        )
        self.parser = StrOutputParser()


    def _query_transformation(self,query):
        """
        Doing the query transformation in this function.
        query transformation will be done using llm.
        """
        try:
            prompt = PromptTemplate(
                template= MULTI_QUERY_PROMPT,
                input_variables=["query"]
            )
            str_llm = self._llm.with_structured_output(MedicalMultiQuery)
            multi_query_llm =  prompt | str_llm

            multi_query_result = multi_query_llm.invoke({"query": query})
            return multi_query_result.query
        except Exception as e:
            print(str(e))


    def _ask_vector_db(self,query):
        """
        asking the vector db for the relevant documents.
        """
        try:
            vector_db = FAISS.load_local(
                folder_path="DB/vectordb/faiss_index",
                embeddings=self._embeddings,
                allow_dangerous_deserialization=True
            )
            solution = vector_db.similarity_search(query=query,k=2)
            print(solution)
        except  Exception as e:
            print(str(e))
    def _rerank_documents(self,documents):
        """
        reranking the retrieved documents.
        """
        pass
        






