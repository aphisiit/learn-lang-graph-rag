# LangGraph + LlamaIndex RAG

This folder contains a small retrieval-augmented generation example that combines LangGraph for agent orchestration with LlamaIndex for document loading, chunking, embedding, indexing, and retrieval.

The example reads documents from `data/`, builds or loads a persisted vector index from `storage/`, and exposes the index to a LangGraph agent through the `search_knowledge_base` tool.

## Vector Embedding Visualization

The plot below shows all index chunks projected from 3072 dimensions down to 2D using UMAP (cosine distance). Each dot is one chunk, coloured by page number (purple = early pages, yellow = late pages).

![RAG Chunk Embeddings UMAP](assets/visualize.png)

Run `python visualize_embeddings.py` from the `RAG/` directory to regenerate this plot after rebuilding the index.

## Files

- `main.py` - interactive LangGraph RAG agent.
- `build_knowledge_base.py` - simple LlamaIndex smoke test that loads documents and asks one sample question.
- `llamaindex_config.py` - shared LlamaIndex model, embedding, chunk size, and chunk overlap configuration.
- `visualize_embeddings.py` - UMAP visualization of the persisted vector index; saves the plot to `assets/visualize.png`.
- `data/` - source documents used by LlamaIndex.
- `storage/` - persisted LlamaIndex index created by `main.py`.
- `assets/` - static assets used by this README (e.g. the UMAP plot).

## Setup

From the repository root, install the project dependencies:

```bash
pip install -r requirement.txt
```

Create an environment file with an OpenAI API key. The simplest option is to put it in `RAG/.env`:

```bash
OPENAI_API_KEY=your_api_key_here
```

## Run the Interactive Agent

Run commands from inside the `RAG` folder because the scripts use relative paths such as `./data` and `./storage`.

```bash
cd RAG
python main.py
```

Ask a question about the documents, for example:

```text
What is our refund policy for enterprise customers?
```

Type `exit` or submit an empty prompt to stop the agent.

## Run the Knowledge Base Smoke Test

Use this script to verify that LlamaIndex can read the documents, create embeddings, and answer a sample query:

```bash
cd RAG
python build_knowledge_base.py
```

This script builds an in-memory index and prints one answer. It does not persist the index to `storage/`.

## Updating Documents

Add or replace files in `data/`, then rebuild the persisted index used by `main.py`.

Because `main.py` loads `storage/` when it already exists, remove or rename the old `storage/` directory before starting the agent again:

```bash
cd RAG
rm -rf storage
python main.py
```

On startup, `main.py` will read `data/`, create a new vector index, and persist it back to `storage/`.

## Model Configuration

The current defaults are:

- LangGraph chat model: `gpt-4o`
- LlamaIndex answer model: `gpt-4o-mini`
- Embedding model: `text-embedding-3-large`
- Chunk size: `512`
- Chunk overlap: `50` in `llamaindex_config.py`

Update `main.py` and `llamaindex_config.py` if you want different models or chunking behavior.

## Common Issues

- `OPENAI_API_KEY` missing: confirm `RAG/.env` exists or export the variable in your shell.
- No documents found: run from the `RAG` directory and confirm files exist under `RAG/data/`.
- Old answers after changing documents: rebuild `storage/` so the persisted index matches the latest files.
