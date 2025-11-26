# ping_agent_local.py

from app.graph import run_agent  # import your LangGraph graph

def ask_agent(query: str):
    response = run_agent(query=query)
    return response

if __name__ == "__main__":
    query = input("Enter your query: ")
    # query = "Explain my experience with the forecasting project."
    result = ask_agent(query)
    print("\n===Full response===")
    print(result)
    print("\n=== Agent Response ===")
    print(result["answer"])                           # main answer
    print("\n=== Used Big Model? ===")
    print(result.get("use_big_model"))
    print("\n=== References ===")
    print(result.get("references"))
