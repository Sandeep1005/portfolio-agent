from langgraph.graph import StateGraph, END, START
from typing import TypedDict, List, Optional

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document

from langchain_openai import ChatOpenAI
from langchain_huggingface import ChatHuggingFace
from langchain_ollama import ChatOllama

from langchain_core.messages import AIMessage, HumanMessage


# ==========================================================
# STATE
# ==========================================================

class AgentState(TypedDict):
    query: str
    use_big_model: bool
    retrieved_docs: List[Document]
    answer: str
    references: List[dict]


# ==========================================================
# LOAD MODELS
# ==========================================================

# # ⚡ Small model (router)
# small_llm = ChatHuggingFace(
#     model_id="meta-llama/Llama-3.1-8B-Instruct",
#     temperature=0.1
# )

# # ⚡ Large model for RAG answering
# big_llm = ChatOpenAI(
#     model="gpt-4.1",
#     temperature=0.2
# )

# Small model using Ollama (router)
small_llm = ChatOllama(
    model='deepseek-r1:1.5b',
    temperature=0.2
)

# Large model for RAG answering using Ollama
big_llm = ChatOllama(
    model='deepseek-r1:8b',
    temperature=0.2
)


# ==========================================================
# LOAD VECTORSTORE
# ==========================================================

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")
vectorstore = FAISS.load_local(
    "rag_index/vectorstore",
    embeddings,
    allow_dangerous_deserialization=True
)

retriever = vectorstore.as_retriever(
    search_kwargs={"k": 4}
)


# ==========================================================
# NODE 1 — SMALL LLM ROUTER
# ==========================================================

router_prompt = ChatPromptTemplate.from_messages([
    ("system",
     """
You are a routing expert. 
Given a user's query, decide whether the small model can answer it alone.

Return ONLY:
- "yes" → small model can answer
- "no" → call big model with RAG

Use big model if:
- Query is about deep technical details
- Query asks for code from my projects
- Query requires referencing documents, PDFs, images
- Query requires exact project details

Be strict. Prefer "no" when unsure.
     """),
    ("human", "{query}")
])


def router_node(state: AgentState):
    query = state["query"]

    result = big_llm.invoke(router_prompt.format_messages(query=query))
    text = result.content.strip().lower()
    
    if '</think>' in text:
        text = text.split("</think>")[-1].strip()

    use_big = text == "no"

    print("rounter output")
    print(text)
    print("end of router output")

    return { "use_big_model": use_big }


# ==========================================================
# NODE 2 — RETRIEVAL
# ==========================================================

def retrieval_node(state: AgentState):
    if not state["use_big_model"]:
        return {"retrieved_docs": []}
    
    docs = retriever.invoke(state["query"])
    return {"retrieved_docs": docs}


# ==========================================================
# NODE 3 — BIG MODEL RAG ANSWER
# ==========================================================

big_prompt = ChatPromptTemplate.from_messages([
    ("system",
     """
You are an expert assistant. Use ONLY the provided documents.
If something is not contained in the documents, say “I do not have enough information.”

While answering:
- Cite references using [ref#].
- For images: include `![image](path)` using provided metadata.
- For code: include code blocks ```python ... ``` with snippets from retrieved docs.
     """),
    ("human",
     "User query: {query}\n\nRetrieved context:\n{context_str}")
])


def big_llm_node(state: AgentState):
    if not state["use_big_model"]:
        return {"answer": None, "references": []}

    docs = state["retrieved_docs"]

    context_str = ""
    references = []

    for i, d in enumerate(docs):
        ref = {
            "id": f"ref{i+1}",
            "source": d.metadata.get("source"),
            "modality": d.metadata.get("modality", "text"),
            "caption": d.metadata.get("caption")
        }

        references.append(ref)
        context_str += f"[ref{i+1}] {d.page_content}\n\n"

    response = big_llm.invoke(big_prompt.format_messages(
        query=state["query"],
        context_str=context_str
    ))

    answer = response.content

    if "</think>" in answer:
        answer = answer.split("</think>")[-1].strip()

    return {"answer": answer, "references": references}


# ==========================================================
# NODE 4 — SMALL MODEL DIRECT ANSWER
# ==========================================================


small_answer_prompt = ChatPromptTemplate.from_messages([
    ("system",
     """
You are a helpful assistant. Answer briefly and clearly.
Do NOT hallucinate project details. Only answer general personal info / simple questions. 
Here is a small brief about the person you are assisting.
{small_llm_context}
     """),
    ("human", "{query}")
])


with open('small_llm_context.txt', 'r') as f:
    small_llm_context = f.read()


def small_answer_node(state: AgentState):
    if state["use_big_model"]:
        return {}

    result = small_llm.invoke(small_answer_prompt.format_messages(query=state["query"], small_llm_context=small_llm_context))
    text = result.content
    if "</think>" in text:
        text = text.split("</think>")[-1].strip()

    return {
        "answer": text,
        "references": []
    }


# ==========================================================
# BUILD GRAPH
# ==========================================================

graph = StateGraph(AgentState)

graph.add_node("router", router_node)
graph.add_node("retrieval", retrieval_node)
graph.add_node("big_answer", big_llm_node)
graph.add_node("small_answer", small_answer_node)

graph.set_entry_point("router")

def router_condition(state: AgentState):
    # use_big_model=True → go to retrieval
    # use_big_model=False → go to small_answer
    return "big" if state["use_big_model"] else "small"

graph.add_conditional_edges(
    "router",
    router_condition,
    {
        "big": "retrieval",
        "small": "small_answer"
    }
)

graph.add_edge("retrieval", "big_answer")

graph.add_edge("big_answer", END)
graph.add_edge("small_answer", END)

compiled_graph = graph.compile()


# ==========================================================
# EXTERNAL RUN FUNCTION (for FastAPI)
# ==========================================================

def run_agent(query: str):
    result = compiled_graph.invoke({"query": query})
    return result
