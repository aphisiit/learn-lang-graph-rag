# ── build_knowledge_base.py ──────────────────────────────────
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import BaseNode
import llamaindex_config

_BOILERPLATE_SIGNAL = "FINANCIAL LEADERSHIP THROUGH PROFESSIONAL EXCELLENCE"
_MIN_CONTENT_CHARS = 80

def is_boilerplate(node: BaseNode) -> bool:
    """True when a chunk is a repeated page header with no real content."""
    cleaned = (
        node.get_content()
        .replace(_BOILERPLATE_SIGNAL, "")
        .replace("_", "")
        .strip()
    )
    return len(cleaned) < _MIN_CONTENT_CHARS

# ── LOAD: Read all files in a folder into Document objects ──
documents = SimpleDirectoryReader("./data").load_data()
print(f"Loaded {len(documents)} documents")

# ── CHUNK: split into Nodes explicitly so we can filter before embedding ──
splitter = SentenceSplitter(
    chunk_size=llamaindex_config.Settings.chunk_size,
    chunk_overlap=llamaindex_config.Settings.chunk_overlap,
)
all_nodes = splitter.get_nodes_from_documents(documents, show_progress=True)
nodes = [n for n in all_nodes if not is_boilerplate(n)]
print(f"Nodes after filtering: {len(nodes)} / {len(all_nodes)} "
      f"({len(all_nodes) - len(nodes)} boilerplate removed)")

# ── EMBED + STORE: build the index from filtered nodes only ──
# VectorStoreIndex.from_documents would chunk again — pass pre-chunked nodes instead
index = VectorStoreIndex(nodes, show_progress=True)
# ── RETRIEVE + GENERATE: ask a question ──────────────────────
query_engine = index.as_query_engine(
    similarity_top_k=3,   # Retrieve the 3 most relevant chunks for each query
)
response = query_engine.query("What is our refund policy for enterprise customers?")
print(response)