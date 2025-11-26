from fastapi import FastAPI
from pydantic import BaseModel
from app.graph import run_agent

app = FastAPI()

class Query(BaseModel):
    query: str

@app.post("/query")
async def query_endpoint(q: Query):
    output = run_agent(q.query)
    return output
