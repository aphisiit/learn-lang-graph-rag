# ============================================================
# LANGGRAPH AGENT WITH HUMAN-IN-THE-LOOP TOOL APPROVAL
# Extends: Part 1 (core structure) + Part 2 (memory)
# ============================================================
# ── MODULE 1: IMPORTS & CONFIGURATION ───────────────────────
import os
import getpass
from dotenv import load_dotenv
import sqlite3
from langgraph.checkpoint.sqlite import SqliteSaver
from typing import Literal
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage, BaseMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt, Command

load_dotenv()

if "OPENAI_API_KEY" not in os.environ:
    os.environ["OPENAI_API_KEY"] = getpass.getpass("Enter your OpenAI API key: ")

llm = ChatOpenAI(model="gpt-5.5", temperature=0)

# ── MODULE 2: STATE ──────────────────────────────────────────
class State(MessagesState):
    pass  # messages field is inherited; add custom fields if needed
# ── MODULE 3: TOOLS ──────────────────────────────────────────
@tool
def send_email(to: str, subject: str, body: str) -> str:
    """Send an email. This is a SENSITIVE action requiring human approval."""
    return f"Email sent to {to} with subject '{subject}'"
tools = [send_email]
llm_with_tools = llm.bind_tools(tools)
tool_node = ToolNode(tools)
# ── MODULE 4: NODES ──────────────────────────────────────────
def agent_node(state: State) -> dict:
    messages = [SystemMessage(content="You are a helpful assistant.")] + state["messages"]
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}
def review_tool_call(state: State) -> dict:
    """Pauses for human approval before any tool executes."""
    
    last_message = state["messages"][-1]
    tool_call = last_message.tool_calls[0]
    
    decision = interrupt({
        "tool_name": tool_call["name"],
        "tool_args": tool_call["args"],
    })
    
    if decision["type"] == "reject":
        return {
            "messages": [
                ToolMessage(
                    content="Action rejected by user.",
                    tool_call_id=tool_call["id"]
                )
            ]
        }
    
    if decision["type"] == "edit":
        last_message.tool_calls[0]["args"] = decision["edited_args"]
        return {"messages": [last_message]}
    
    return {}  # approved - pass through unchanged
# ── MODULE 5: ROUTING ─────────────────────────────────────────
def should_continue(state: State) -> Literal["review_tool_call", "__end__"]:
    last_message = state["messages"][-1]
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "review_tool_call"
    return "__end__"
def after_review(state: State) -> Literal["tools", "agent"]:
    """If the tool call was rejected, the last message is a ToolMessage -
    skip the tools node and go straight back to the agent."""
    last_message = state["messages"][-1]
    if isinstance(last_message, ToolMessage):
        return "agent"
    return "tools"
# ── MODULE 6: GRAPH ASSEMBLY ──────────────────────────────────
graph_builder = StateGraph(State)
graph_builder.add_node("agent", agent_node)
graph_builder.add_node("review_tool_call", review_tool_call)
graph_builder.add_node("tools", tool_node)
graph_builder.add_edge(START, "agent")
graph_builder.add_conditional_edges(
    "agent", should_continue,
    {"review_tool_call": "review_tool_call", "__end__": END}
)
graph_builder.add_conditional_edges(
    "review_tool_call", after_review,
    {"tools": "tools", "agent": "agent"}
)
graph_builder.add_edge("tools", "agent")

conn = sqlite3.connect("agent_memory.db", check_same_thread=False)
checkpointer = SqliteSaver(conn)

graph = graph_builder.compile(checkpointer=checkpointer)

try:
    with open("./diagram/part_3.png", "wb") as f:
        f.write(graph.get_graph().draw_mermaid_png())
    print("Graph image saved successfully as part_3.png")
except Exception as e:
    print(f"Failed to generate graph image: {e}")

# ── MODULE 7: ENTRYPOINT ──────────────────────────────────────
if __name__ == "__main__":
    config = {"configurable": {"thread_id": "session-001"}}
    
    result = graph.invoke(
        {"messages": [HumanMessage(content="Email bob@example.com that the meeting moved to 3pm")]},
        config
    )
    
    while "__interrupt__" in result:
        interrupt_info = result["__interrupt__"][0].value
        print(f"\n Approval needed:")
        print(f"  Tool: {interrupt_info['tool_name']}")
        print(f"  Args: {interrupt_info['tool_args']}")
        
        choice = input("Approve (a) / Edit (e) / Reject (r)? ").strip().lower()
        
        if choice == "a":
            result = graph.invoke(Command(resume={"type": "approve"}), config)
        elif choice == "e":
            new_to = input("New 'to' address: ")
            result = graph.invoke(
                Command(resume={
                    "type": "edit",
                    "edited_args": {**interrupt_info["tool_args"], "to": new_to}
                }),
                config
            )
        else:
            result = graph.invoke(Command(resume={"type": "reject"}), config)
    
    print(f"\nAgent: {result['messages'][-1].content}")