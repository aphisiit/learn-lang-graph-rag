# LangGraph + LlamaIndex RAG

This folder contains a retrieval-augmented generation example that combines LangGraph for agent orchestration with LlamaIndex for document loading, chunking, embedding, and retrieval. Vectors are stored in **Qdrant**.

The example reads documents from `data/`, embeds them into a Qdrant collection, and exposes the index to a LangGraph agent through the `search_knowledge_base` tool. On restart, the agent detects the existing collection and skips re-embedding.

## Vector Embedding Visualization

The plot below shows all index chunks projected from 3072 dimensions down to 2D using UMAP (cosine distance). Each dot is one chunk, coloured by page number (purple = early pages, yellow = late pages).

![RAG Chunk Embeddings UMAP](assets/visualize.png)

Run `python visualize_embeddings.py` from the `RAG/` directory to regenerate this plot after rebuilding the index.

## Files

- `main.py` - interactive LangGraph RAG agent.
- `build_knowledge_base.py` - drops and rebuilds the Qdrant collection from scratch, then runs a smoke-test query.
- `llamaindex_config.py` - shared LlamaIndex model, embedding, chunk size, and chunk overlap configuration.
- `visualize_embeddings.py` - UMAP visualization of the vector index; saves the plot to `assets/visualize.png`.
- `qdrant_compat.py` - Pydantic v2 compatibility shim for `llama-index-vector-stores-qdrant==0.1.4` (see [Known Issues & Fixes](#known-issues--fixes)).
- `docker-compose.yml` - starts a Qdrant container with the built-in web dashboard.
- `data/` - source documents used by LlamaIndex.
- `assets/` - static assets used by this README (e.g. the UMAP plot).

## Setup

### 1. Start Qdrant

```bash
cd RAG
docker compose up -d
```

The Qdrant dashboard is available at **http://localhost:6333/dashboard**.

### 2. Install dependencies

```bash
# From the repository root
pip3 install -r requirement.txt

# Install the Qdrant–LlamaIndex bridge separately (metadata pins llama-index-core<0.11
# but the code is API-compatible with 0.14.x)
pip3 install llama-index-vector-stores-qdrant==0.1.4 --no-deps
```

### 3. Configure environment

Create `RAG/.env` with your OpenAI API key and Qdrant URL:

```bash
OPENAI_API_KEY=your_api_key_here
QDRANT_URL=http://localhost:6333
```

## Run the Interactive Agent

Run commands from inside the `RAG` folder because the scripts use relative paths such as `./data`.

```bash
cd RAG
python main.py
```

On first run the agent embeds all documents in `data/` and stores them in Qdrant. On subsequent runs it reuses the existing collection and starts immediately.

Ask a question about the documents, for example:

```text
What is our refund policy for enterprise customers?
```

Type `exit` or submit an empty prompt to stop the agent.

## Build or Rebuild the Knowledge Base

Use `build_knowledge_base.py` to drop and recreate the Qdrant collection from scratch. Run this whenever you add or replace files in `data/`.

```bash
cd RAG
python build_knowledge_base.py
```

This script always rebuilds a clean index and prints one smoke-test answer at the end.

## Model Configuration

The current defaults are:

- LangGraph chat model: `gpt-4o`
- LlamaIndex answer model: `gpt-4o-mini`
- Embedding model: `text-embedding-3-large`
- Chunk size: `512`
- Chunk overlap: `50` (in `llamaindex_config.py`)

Update `main.py` and `llamaindex_config.py` if you want different models or chunking behaviour.

## Common Issues

- `OPENAI_API_KEY` missing: confirm `RAG/.env` exists or export the variable in your shell.
- No documents found: run from the `RAG` directory and confirm files exist under `RAG/data/`.
- Cannot connect to Qdrant: make sure Docker is running and `docker compose up -d` has been executed.
- Stale answers after changing documents: run `python build_knowledge_base.py` to rebuild the collection.

---

## Known Issues & Fixes

### 1. `llama-index-vector-stores-qdrant` version not found

**Error**
```
Could not find a version that satisfies the requirement llama-index-vector-stores-qdrant==0.4.5
```

**Cause**  
Only two versions of this package exist on PyPI: `0.1.3` and `0.1.4`.

**Fix**  
Install `0.1.4` with `--no-deps` to skip the `llama-index-core<0.11` metadata constraint (the code is API-compatible with 0.14.x):

```bash
pip3 install llama-index-vector-stores-qdrant==0.1.4 --no-deps
```

---

### 2. Pydantic v2 `ValidationError` — `path` field required

**Error**
```
pydantic_core._pydantic_core.ValidationError: 1 validation error for QdrantVectorStore
path
  Field required [type=missing, ...]
```

**Cause**  
`llama-index-vector-stores-qdrant==0.1.4` was written for Pydantic v1, where `Optional[str]` model fields automatically defaulted to `None`. `llama-index-core>=0.14` uses Pydantic v2, which requires explicit defaults.

**Before** (`main.py` / `build_knowledge_base.py`):
```python
from llama_index.vector_stores.qdrant import QdrantVectorStore
```

**After** — import from the compatibility shim `qdrant_compat.py` instead:
```python
from qdrant_compat import QdrantVectorStore
```

`qdrant_compat.py` subclasses `QdrantVectorStore` and adds the missing Pydantic v2 field defaults:
```python
class QdrantVectorStore(_QdrantVectorStore):
    path: Optional[str] = None
    url: Optional[str] = None
    api_key: Optional[str] = None
    batch_size: int = 64
    parallel: int = 1
    max_retries: int = 3
    enable_hybrid: bool = False
```

---

### 3. `AttributeError: 'QdrantVectorStore' object has no attribute '_collection_initialized'`

**Error**
```
AttributeError: 'QdrantVectorStore' object has no attribute '_collection_initialized'
```

**Cause**  
The original `QdrantVectorStore.__init__` sets private attributes (`_client`, `_collection_initialized`, …) **before** calling `super().__init__()`. Pydantic v2 resets `__pydantic_private__` inside `super().__init__()`, wiping those values out.

**Fix**  
`qdrant_compat.py` overrides `__init__` to call Pydantic's init first, then set private attributes afterward:

**Before** (original package — wrong order for Pydantic v2):
```python
def __init__(self, ...):
    self._client = client              # ← set before super()
    self._collection_initialized = …  # ← set before super()
    super().__init__(...)              # ← Pydantic resets __pydantic_private__ here
```

**After** (`qdrant_compat.py` — correct order):
```python
def __init__(self, ...):
    super(_QdrantVectorStore, self).__init__(...)  # ← Pydantic init first
    self._client = client                          # ← private attrs set after
    self._collection_initialized = …
```

---

### 4. `AttributeError: 'QdrantClient' object has no attribute 'search'`

**Error**
```
AttributeError: 'QdrantClient' object has no attribute 'search'
```

**Cause**  
`qdrant-client>=1.10` deprecated and eventually removed the `search` method. `llama-index-vector-stores-qdrant==0.1.4` still calls `client.search()` internally.

**Before** (`requirement.txt`):
```
qdrant-client==1.18.0
```

**After** — pin to the last version that retains `search`:
```
qdrant-client==1.9.2
```

```bash
pip3 install qdrant-client==1.9.2
```
