# ============================================================
# LANGGRAPH + LLAMAINDEX RAG AGENT — COMPLETE TEMPLATE
# Extends: Part 1 (core structure)
# ============================================================

# ── MODULE 1: IMPORTS & CONFIGURATION ───────────────────────
import os
from dotenv import load_dotenv
from typing import Literal
# LangChain / LangGraph imports (the orchestration layer)
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, BaseMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver
# LlamaIndex imports (the retrieval / data layer)
from llama_index.core import (
    Settings, SimpleDirectoryReader, VectorStoreIndex,
    StorageContext
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import BaseNode
from llama_index.llms.openai import OpenAI as LlamaOpenAI
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.vector_stores.milvus import MilvusVectorStore
from pymilvus import MilvusClient

load_dotenv()

# LangGraph's chat model - used by the agent's reasoning
llm = ChatOpenAI(model="gpt-4o", temperature=0)
# LlamaIndex's model config - used internally by the query engine
# Note: these are SEPARATE from the LangGraph llm above. Each framework
# manages its own model instances; they don't share state.
Settings.llm = LlamaOpenAI(model="gpt-4o-mini", temperature=0.1)
Settings.embed_model = OpenAIEmbedding(model="text-embedding-3-large")
Settings.chunk_size = 512

# ── MODULE 2: STATE ──────────────────────────────────────────
class State(MessagesState):
    pass  # messages field inherited; extend if your agent needs more

# ── MODULE 3: TOOLS (RAG-backed) ─────────────────────────────
_BOILERPLATE_SIGNAL = "FINANCIAL LEADERSHIP THROUGH PROFESSIONAL EXCELLENCE"

def _is_boilerplate(node: BaseNode) -> bool:
    cleaned = (
        node.get_content()
        .replace(_BOILERPLATE_SIGNAL, "")
        .replace("_", "")
        .strip()
    )
    return len(cleaned) < 80

# Build or load the LlamaIndex knowledge base ONCE, at startup
# Milvus Lite (default): no server needed, data stored in ./milvus.db
# Milvus server: set MILVUS_URI=http://localhost:19530 and run docker compose up -d
MILVUS_URI = os.getenv("MILVUS_URI", "./milvus.db")
COLLECTION_NAME = "knowledge_base"
EMBEDDING_DIM = 3072  # text-embedding-3-large

_mc = MilvusClient(uri=MILVUS_URI)
vector_store = MilvusVectorStore(uri=MILVUS_URI, collection_name=COLLECTION_NAME, dim=EMBEDDING_DIM)
storage_context = StorageContext.from_defaults(vector_store=vector_store)

has_data = (
    _mc.has_collection(COLLECTION_NAME) and
    _mc.describe_collection(COLLECTION_NAME).get("num_entities", 0) > 0
)
if has_data:
    # Collection already populated — load without re-embedding
    index = VectorStoreIndex.from_vector_store(vector_store)
else:
    # First run — chunk, filter boilerplate, embed, and store in Milvus
    documents = SimpleDirectoryReader("./data").load_data()
    splitter = SentenceSplitter(
        chunk_size=Settings.chunk_size,
        chunk_overlap=Settings.chunk_overlap,
    )
    all_nodes = splitter.get_nodes_from_documents(documents, show_progress=True)
    nodes = [n for n in all_nodes if not _is_boilerplate(n)]
    index = VectorStoreIndex(nodes, storage_context=storage_context, show_progress=True)
query_engine = index.as_query_engine(similarity_top_k=3)

@tool
def search_knowledge_base(query: str) -> str:
    """Search internal company documents for policies, product specs, 
    procedures, and other domain-specific information. Use this for any 
    question that requires knowledge specific to this organization rather 
    than general world knowledge."""
    response = query_engine.query(query)
    return str(response)

tools = [search_knowledge_base]
llm_with_tools = llm.bind_tools(tools)
tool_node = ToolNode(tools)

# ── MODULE 4: NODES ──────────────────────────────────────────
def agent_node(state: State) -> dict:
    """The reasoning node. Decides whether to answer directly or 
    search the knowledge base first."""
    system_prompt = SystemMessage(content=(
        "You are a helpful assistant with access to an internal knowledge base. "
        "Use the search_knowledge_base tool when the user asks about company-specific "
        "information. For general questions, answer directly."
    ))
    messages = [system_prompt] + state["messages"]
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}

# ── MODULE 5: ROUTING ────────────────────────────────────────
def should_continue(state: State) -> Literal["tools", "__end__"]:
    last_message = state["messages"][-1]
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"
    return "__end__"

# ── MODULE 6: GRAPH ASSEMBLY ─────────────────────────────────
graph_builder = StateGraph(State)
graph_builder.add_node("agent", agent_node)
graph_builder.add_node("tools", tool_node)
graph_builder.add_edge(START, "agent")
graph_builder.add_conditional_edges(
    "agent", should_continue,
    {"tools": "tools", "__end__": END}
)
graph_builder.add_edge("tools", "agent")
graph = graph_builder.compile(checkpointer=MemorySaver())

# ── MODULE 7: ENTRYPOINT ──────────────────────────────────────
if __name__ == "__main__":
    config = {"configurable": {"thread_id": "session-001"}}
    
    print("RAG agent ready. Ask about your documents, or anything else.\n")
    
    while True:
        user_text = input("You: ").strip()
        if not user_text or user_text.lower() == "exit":
            break
        
        response = graph.invoke(
            {"messages": [HumanMessage(content=user_text)]},
            config=config
        )
        print(f"Agent: {response['messages'][-1].content}\n")