# AI/ML Interview Assistant — RAG-Based Document Q&A System

A Retrieval-Augmented Generation (RAG) pipeline that answers questions from your own study notes (ML, Deep Learning, etc.) by retrieving the most relevant chunks of text and passing them to an LLM for a grounded answer — instead of relying on the model's memory alone.

## Overview

This project ingests personal study documents (`.docx`, `.md`), splits them into overlapping text chunks, embeds them into a vector space, and stores them in a FAISS similarity index. At query time, it retrieves the top-k most relevant chunks for a question and feeds them to a language model as context, producing an answer grounded in the source material.

## Features

- **Multi-format document ingestion** — reads `.docx` (via `python-docx`) and `.md` files
- **Sliding-window chunking** — splits long documents into overlapping chunks (default: 1000 chars, 200 overlap) to preserve context across chunk boundaries
- **Semantic embeddings** — uses `sentence-transformers` (`all-MiniLM-L6-v2`) to convert text chunks into 384-dimensional vectors
- **Vector similarity search** — uses `FAISS` (`IndexFlatL2`) for fast nearest-neighbor retrieval over embedded chunks
- **Grounded generation** — retrieved chunks are passed as context to an LLM (`Qwen2.5-1.5B` via Hugging Face `transformers`) to generate an answer strictly from the retrieved material
- **Source-agnostic retrieval** — chunks from multiple documents (ML notes + DL notes) are combined into a single searchable index

## Tech Stack

| Component | Tool |
|---|---|
| Document parsing | `python-docx`, `pypdf` |
| Embeddings | `sentence-transformers` (`all-MiniLM-L6-v2`) |
| Vector store | `faiss-cpu` |
| LLM inference | Hugging Face `transformers` (`Qwen/Qwen2.5-1.5B`) |
| Runtime | Python 3.12, Google Colab |

## How It Works

1. **Load documents** — extract raw text from `.docx` / `.md` study notes
2. **Chunk text** — split into overlapping windows to avoid losing context at chunk edges
3. **Generate embeddings** — encode each chunk into a dense vector using a sentence-transformer model
4. **Build FAISS index** — store all chunk embeddings for fast similarity search
5. **Retrieve** — given a question, embed it and retrieve the top-k most similar chunks from the index
6. **Generate** — construct a prompt with the retrieved context and pass it to the LLM to produce a final, grounded answer

```
Question → Embed → FAISS Search → Top-k Chunks → Prompt + Context → LLM → Answer
```

## Example

**Query:** `"What is overfitting?"`

**Retrieved context:** relevant chunks from ML/DL notes covering overfitting, dropout, and early stopping

**Generated answer:** a response synthesized from the retrieved chunks, grounded in the source notes rather than the model's general knowledge

## Setup

```bash
pip install python-docx pypdf sentence-transformers faiss-cpu transformers accelerate
```

## Usage

```python
# 1. Load and chunk your documents
chunks = create_chunks(document_text, chunk_size=1000, overlap=200)

# 2. Generate embeddings
embeddings = embedding_model.encode(chunks)

# 3. Build the FAISS index
index = faiss.IndexFlatL2(dimension)
index.add(embeddings.astype("float32"))

# 4. Query
results = retrieve_chunks("What is overfitting?", k=3)

# 5. Generate a grounded answer
answer = generator(prompt_with_context, max_new_tokens=150, do_sample=False)
```

## Future Improvements

- Add PDF ingestion (`pypdf` is already installed but not yet wired into the pipeline)
- Persist the FAISS index to disk instead of rebuilding it each session
- Swap `IndexFlatL2` for an approximate index (e.g. `IndexIVFFlat`) for larger document sets
- Add a simple UI (Streamlit) for interactive querying
- Track and cite which source document each retrieved chunk came from

## Author

Navyasri Ginjupalli
# RAG-Based-Document-Question-Answering-System-
