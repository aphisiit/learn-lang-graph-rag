"""
UMAP visualization of the Milvus vector store.
Reads vectors directly from Milvus — no API calls needed.
Run from the RAG/ directory: python visualize_embeddings.py
"""
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from umap import UMAP
from pathlib import Path
from dotenv import load_dotenv
from pymilvus import MilvusClient

load_dotenv()

MILVUS_URI = os.getenv("MILVUS_URI", "./milvus.db")
COLLECTION_NAME = "knowledge_base"
OUT = Path("./assets/visualize.png")

# ── Load vectors from Milvus ──────────────────────────────────
mc = MilvusClient(uri=MILVUS_URI)
mc.load_collection(COLLECTION_NAME)

results = mc.query(
    collection_name=COLLECTION_NAME,
    filter='id like "%"',
    output_fields=["id", "text", "metadata", "embedding"],
    limit=10_000,
)

ids = [r["id"] for r in results]
vectors = np.array([r["embedding"] for r in results], dtype=np.float32)
texts = [r.get("text", "").strip() for r in results]
pages = [int(r.get("metadata", {}).get("page_label", 0)) for r in results]

print(f"Chunks: {len(ids)}  |  Embedding dim: {vectors.shape[1]}")

# ── UMAP projection ──────────────────────────────────────────
print("Running UMAP …")
coords = UMAP(
    n_components=2,
    n_neighbors=10,
    min_dist=0.3,
    metric="cosine",
    random_state=42,
).fit_transform(vectors)

# ── Classify chunks ───────────────────────────────────────────
# Boilerplate = chunk whose non-header, non-underline content is < 80 chars
HEADER_SIGNAL = "FINANCIAL LEADERSHIP THROUGH PROFESSIONAL EXCELLENCE"
def _is_boilerplate(text: str) -> bool:
    cleaned = text.replace(HEADER_SIGNAL, "").replace("_", "").strip()
    return len(cleaned) < 80

is_header = [_is_boilerplate(t) for t in texts]

# ── Plot ──────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(14, 10))
fig.patch.set_facecolor("#0f1117")
ax.set_facecolor("#0f1117")

page_arr = np.array(pages)
norm = plt.Normalize(page_arr.min(), page_arr.max())
cmap = cm.plasma

# Content chunks — coloured by page
content_mask = ~np.array(is_header)
sc = ax.scatter(
    coords[content_mask, 0], coords[content_mask, 1],
    c=page_arr[content_mask], cmap=cmap, norm=norm,
    s=80, alpha=0.85, edgecolors="none", zorder=3,
    label="Content chunks"
)

# Header/boilerplate chunks — greyed out
header_mask = np.array(is_header)
ax.scatter(
    coords[header_mask, 0], coords[header_mask, 1],
    c="#555566", s=60, alpha=0.55, edgecolors="none", zorder=2,
    label="Boilerplate chunks"
)

# Annotate a sample of content chunks
rng = np.random.default_rng(0)
content_indices = np.where(content_mask)[0]
sample = rng.choice(content_indices, size=min(18, len(content_indices)), replace=False)
for idx in sample:
    snippet = texts[idx][:45].replace("\n", " ").strip()
    ax.annotate(
        snippet,
        xy=(coords[idx, 0], coords[idx, 1]),
        xytext=(5, 5), textcoords="offset points",
        fontsize=6, color="#ccccdd", alpha=0.75,
        bbox=dict(boxstyle="round,pad=0.15", fc="#1a1a2e", ec="none", alpha=0.6),
    )

cbar = fig.colorbar(sc, ax=ax, pad=0.02)
cbar.set_label("Page number", color="white", fontsize=10)
cbar.ax.yaxis.set_tick_params(color="white")
plt.setp(cbar.ax.yaxis.get_ticklabels(), color="white")

ax.set_title(
    "RAG Chunk Embeddings — UMAP (cosine, 3072-dim → 2D)",
    color="white", fontsize=13, pad=14
)
ax.set_xlabel("UMAP-1", color="#aaaacc")
ax.set_ylabel("UMAP-2", color="#aaaacc")
ax.tick_params(colors="#666677")
for spine in ax.spines.values():
    spine.set_edgecolor("#333344")

legend = ax.legend(fontsize=9, facecolor="#1a1a2e", edgecolor="#444455", labelcolor="white")

stats_text = (
    f"{len(ids)} chunks  |  {vectors.shape[1]}-dim  |  "
    f"{sum(is_header)} boilerplate  |  "
    f"{sum(content_mask)} content"
)
fig.text(0.5, 0.01, stats_text, ha="center", fontsize=8, color="#888899")

plt.tight_layout()
OUT.parent.mkdir(exist_ok=True)
fig.savefig(OUT, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
print(f"Saved → {OUT.resolve()}")
plt.show()
