# ── build_knowledge_base.py ──────────────────────────────────
import os
from dotenv import load_dotenv
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, StorageContext
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import BaseNode
from qdrant_compat import QdrantVectorStore
from qdrant_client import QdrantClient
import llamaindex_config

load_dotenv()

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

# ── EMBED + STORE: build the index in Qdrant (always rebuilds fresh) ──
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION_NAME = "knowledge_base"

qclient = QdrantClient(url=QDRANT_URL)
# Drop existing collection so the build is always a clean slate
try:
    qclient.delete_collection(COLLECTION_NAME)
    print(f"Dropped existing collection '{COLLECTION_NAME}'")
except Exception:
    pass

vector_store = QdrantVectorStore(client=qclient, collection_name=COLLECTION_NAME)
storage_context = StorageContext.from_defaults(vector_store=vector_store)
index = VectorStoreIndex(nodes, storage_context=storage_context, show_progress=True)
print("Knowledge base built and stored in Qdrant.")

# ── RETRIEVE + GENERATE: smoke-test query ────────────────────
query_engine = index.as_query_engine(similarity_top_k=3)
response = query_engine.query("What is our refund policy for enterprise customers?")
print(response)
