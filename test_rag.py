import argparse
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings


# -----------------------------
# CONFIG
# -----------------------------
VECTORSTORE_PATH = "rag_index/vectorstore"
EMBED_MODEL = "sentence-transformers/all-mpnet-base-v2"


def run_query(query: str, k: int):
    print("\n[INFO] Loading vectorstore...")
    embedding = HuggingFaceEmbeddings(model_name=EMBED_MODEL)

    db = FAISS.load_local(
        VECTORSTORE_PATH,
        embedding,
        allow_dangerous_deserialization=True
    )

    print("[INFO] Searching...\n")

    docs_and_scores = db.similarity_search_with_score(query, k=k)

    for i, (doc, score) in enumerate(docs_and_scores, start=1):
        print(f"================= RESULT {i} =================")
        print(f"Similarity Score: {score:.4f}")
        print(f"Source: {doc.metadata.get('source', 'N/A')}")
        print(f"Modality: {doc.metadata.get('modality', 'N/A')}")
        print(f"Caption: {doc.metadata.get('caption', '')}")
        print("\n--- Chunk Content ---")
        print(doc.page_content[:500])  # show first 500 chars
        print("============================================\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", type=str, default=None, help="Search query")
    parser.add_argument("--k", type=int, default=5, help="Top-k results to return")
    args = parser.parse_args()

    # If no query passed, ask interactively
    if args.query is None:
        args.query = input("Enter query: ")

    run_query(args.query, args.k)
