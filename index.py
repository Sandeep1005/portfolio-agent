import os
import json
import shutil
from pathlib import Path
from typing import List

import git
from langchain_community.document_loaders import (
    TextLoader,
    UnstructuredMarkdownLoader,
    PyPDFLoader
)
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    Language
)
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document


# -------------------------------------------------
# CONFIG
# -------------------------------------------------

GIT_REPOS = [
    "https://github.com/Sandeep1005/DyProxy",
    "https://github.com/Sandeep1005/portfolio",
    "https://github.com/Sandeep1005/QLearning",
    "https://github.com/Sandeep1005/minesweeper-bot"
]

PDF_DIR = "docs/pdfs"
TEXT_DIR = "docs/text"
IMAGE_DIR = "docs/images"

OUTPUT_DIR = "rag_index"

EMBED_MODEL = "sentence-transformers/all-mpnet-base-v2"


# -------------------------------------------------
# CLONE REPOS
# -------------------------------------------------

def clone_repos(repos: List[str], base_dir="repos"):
    base = Path(base_dir)
    base.mkdir(exist_ok=True)
    cloned_paths = []

    for repo in repos:
        repo_name = repo.rstrip("/").split("/")[-1].replace(".git", "")
        repo_path = base / repo_name

        if repo_path.exists():
            print(f"[INFO] Repo already exists: {repo_name}")
        else:
            print(f"[INFO] Cloning {repo} ...")
            git.Repo.clone_from(repo, repo_path)

        cloned_paths.append(repo_path)

    return cloned_paths


# -------------------------------------------------
# LOAD CODE FILES
# -------------------------------------------------

def load_code_files(repo_path: Path):
    exts = ["py", "js", "ts", "java", "cpp", "c", "go", "rs", "html", "css", "json", "sh"]
    docs = []

    for ext in exts:
        for fp in repo_path.rglob(f"*.{ext}"):
            try:
                loader = TextLoader(str(fp), encoding="utf-8")
                doc_list = loader.load()
                for d in doc_list:
                    d.metadata["modality"] = "code"
                docs.extend(doc_list)
            except Exception as e:
                print(f"[WARN] Code load failed {fp}: {e}")

    return docs



# -------------------------------------------------
# LOAD README FILES
# -------------------------------------------------

def load_readmes(repo_path: Path):
    docs = []
    for fp in repo_path.rglob("README*"):
        try:
            if fp.suffix.lower() in [".md", ".markdown"]:
                loader = UnstructuredMarkdownLoader(str(fp))
            else:
                loader = TextLoader(str(fp), encoding="utf-8")

            doc_list = loader.load()
            for d in doc_list:
                d.metadata["modality"] = "readme"

            docs.extend(doc_list)

        except Exception as e:
            print(f"[WARN] README load failed {fp}: {e}")

    return docs


# -------------------------------------------------
# LOAD PDF FILES
# -------------------------------------------------

def load_pdfs(pdf_dir: str):
    pdf_dir = Path(pdf_dir)
    docs = []

    if not pdf_dir.exists():
        return docs

    for fp in pdf_dir.glob("*.pdf"):
        try:
            loader = PyPDFLoader(str(fp))
            doc_list = loader.load()
            for d in doc_list:
                d.metadata["modality"] = "pdf"
            docs.extend(doc_list)
        except Exception as e:
            print(f"[WARN] PDF load failed {fp}: {e}")

    return docs


# -------------------------------------------------
# LOAD TEXT DOCUMENTS
# -------------------------------------------------

def load_text_docs(text_dir: str):
    text_dir = Path(text_dir)
    docs = []

    if not text_dir.exists():
        return docs

    for fp in text_dir.glob("*"):
        if fp.suffix.lower() not in [".txt", ".md", ".markdown"]:
            continue

        try:
            if fp.suffix.lower() in [".md", ".markdown"]:
                loader = UnstructuredMarkdownLoader(str(fp))
            else:
                loader = TextLoader(str(fp), encoding="utf-8")

            doc_list = loader.load()
            for d in doc_list:
                d.metadata["modality"] = "text"

            docs.extend(doc_list)

        except Exception as e:
            print(f"[WARN] Text doc load failed {fp}: {e}")

    return docs


# -------------------------------------------------
# LOAD IMAGE CAPTIONS
# -------------------------------------------------

def load_image_captions(image_dir: str):
    image_dir = Path(image_dir)
    docs = []

    # CASE A: captions.json
    captions_json = image_dir / "captions.json"
    if captions_json.exists():
        print("[INFO] Using captions.json")
        data = json.loads(captions_json.read_text())

        for img_name, caption in data.items():
            img_path = image_dir / "images" / img_name

            # embed caption but store metadata with image path
            docs.append(Document(
                page_content=caption,
                metadata={
                    "source": str(img_path),
                    "type": "image",
                    "caption": caption,
                    "modality": "image"
                }
            ))
        return docs

    # CASE B: *.jpg/*.png with matching *.txt captions
    print("[INFO] Using image.txt caption mode")

    for fp in image_dir.glob("*"):
        if fp.suffix.lower() not in [".png", ".jpg", ".jpeg", ".webp"]:
            continue

        txt_caption = fp.with_suffix(".txt")

        if not txt_caption.exists():
            print(f"[WARN] No caption found for {fp.name}, skipping.")
            continue

        caption = txt_caption.read_text(encoding="utf-8").strip()

        docs.append(Document(
            page_content=caption,
            metadata={
                "source": str(fp),
                "type": "image",
                "caption": caption,
                "modality": "image"
            }
        ))

    return docs


# -------------------------------------------------
# CHUNKING
# -------------------------------------------------

def make_chunks(docs):
    code_splitter = RecursiveCharacterTextSplitter.from_language(
        language=Language.PYTHON,
        chunk_size=800,
        chunk_overlap=120
    )

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=120
    )

    chunks = []

    for d in docs:
        modality = d.metadata.get("modality")

        if modality == "code":
            chunks.extend(code_splitter.split_documents([d]))
        else:
            chunks.extend(text_splitter.split_documents([d]))

    return chunks


# -------------------------------------------------
# MAIN PIPELINE
# -------------------------------------------------

def main():
    print("========== RAG Indexer ==========")

    if os.path.exists(OUTPUT_DIR):
        shutil.rmtree(OUTPUT_DIR)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("[INFO] Loading embed model:", EMBED_MODEL)
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)

    # Clone Git Repos
    repo_paths = clone_repos(GIT_REPOS)

    # Load all docs
    documents = []
    for repo in repo_paths:
        documents.extend(load_code_files(repo))
        documents.extend(load_readmes(repo))

    documents.extend(load_pdfs(PDF_DIR))
    documents.extend(load_text_docs(TEXT_DIR))
    documents.extend(load_image_captions(IMAGE_DIR))

    print(f"[INFO] Total raw docs: {len(documents)}")

    # Chunk all docs
    chunks = make_chunks(documents)
    print(f"[INFO] Total chunks: {len(chunks)}")

    # Save vectorstore
    store = FAISS.from_documents(chunks, embeddings)
    store.save_local(f"{OUTPUT_DIR}/vectorstore")

    print("========== Index Build Complete ==========")


if __name__ == "__main__":
    main()
