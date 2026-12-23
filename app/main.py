from fastapi import FastAPI 
from fastapi import status
from agent.ingestion import DataIngestionPipeline
from agent.retrieval import RetrivalPipeline
import asyncio
from pydantic_models.initial_pydantic_models import UserQuestion

app = FastAPI()
dip = DataIngestionPipeline()
rl = RetrivalPipeline()



@app.post("/file_ingestion")
async def ingest_file_to_vector_db(file_path:str="data/Medical_book.pdf")-> None:
    text_data =  dip._text_extract(file_path)
    chunks =  dip._create_chunks(text_data)
    vector_db =  dip._create_vector_store(chunks)

    return {"data":None,"message": "File ingested successfully", "status":status.HTTP_200_OK}


@app.post("/query")
async def query_medical_chatbot(userquestion:UserQuestion)-> dict:
    try:
        multi_queries = rl._query_transformation(userquestion.query)
        solution = rl._ask_vector_db(userquestion.query)
        print(solution,"="*20)
        return {"data":multi_queries,"retrieval_chunks":solution,"message": "Query processed successfully", "status":status.HTTP_200_OK}
    except Exception as e:
        return {"data":None,"message": "Query failed", "status":status.HTTP_500_INTERNAL_SERVER_ERROR}

    
