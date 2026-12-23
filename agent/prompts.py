from langchain_core.prompts import ChatPromptTemplate

QUERY_TRANSFORM_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a medical information retrieval specialist.
Given a user's question, generate:
1. Three clinical query variations using precise medical terminology and synonyms.
2. One broader 'step-back' query to capture overarching guidelines or safety warnings."""),
    ("human", "{question}")
])
