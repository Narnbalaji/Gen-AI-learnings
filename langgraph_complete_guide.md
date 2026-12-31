# LangGraph: Complete Guide — Scratch to Advanced

---

## Table of Contents

1. [What is LangGraph?](#1-what-is-langgraph)
2. [Installation & Setup](#2-installation--setup)
3. [Core Concepts](#3-core-concepts)
4. [Your First Graph — Simple Chatbot](#4-your-first-graph--simple-chatbot)
5. [Adding Tools (ReAct Agent)](#5-adding-tools--react-agent)
6. [Conditional Edges — Routing Logic](#6-conditional-edges--routing-logic)
7. [Memory & Checkpointing](#7-memory--checkpointing)
8. [Human-in-the-Loop](#8-human-in-the-loop)
9. [Multi-Agent Systems](#9-multi-agent-systems)
10. [Subgraphs](#10-subgraphs)
11. [Streaming](#11-streaming)
12. [Common Patterns Cheat Sheet](#12-common-patterns-cheat-sheet)

---

## 1. What is LangGraph?

LangGraph is a library built on top of LangChain for creating **stateful, multi-step, multi-agent** LLM applications using a **graph structure**.

- **Graph** = a network of nodes connected by edges
- **Nodes** = functions that do work (call an LLM, run a tool, process data)
- **Edges** = connections that decide what runs next
- **State** = a shared data object passed through every node

**Why LangGraph over a simple chain?**

| Plain LangChain Chain | LangGraph |
|---|---|
| Linear: A → B → C | Branching: A → B or C based on logic |
| No loops | Loops allowed (agent retries, tool calls) |
| No memory between runs | Built-in checkpointing |
| No human-in-the-loop | Interrupt at any node |
| Single agent | Multi-agent coordination |

---

## 2. Installation & Setup

```bash
pip install langgraph langchain-openai langchain-core
```

```python
import os
os.environ["OPENAI_API_KEY"] = "your-key-here"
```

---

## 3. Core Concepts

### 3.1 State — The Shared Blackboard

State is a Python `TypedDict` (or Pydantic model). Every node **reads** from it and **writes** back to it.

```python
from typing import TypedDict, Annotated
from langgraph.graph.message import add_messages

class State(TypedDict):
    # 'messages' is a list that ACCUMULATES — add_messages is a reducer
    # Without add_messages, each node would OVERWRITE the previous messages
    messages: Annotated[list, add_messages]
    
    # A plain field — each node can overwrite this directly
    user_name: str
    
    # A counter — also plain, overwritten
    step_count: int
```

**What is `Annotated[list, add_messages]`?**

`add_messages` is a **reducer** — a function that says "when a node returns new messages, APPEND them to existing ones rather than replace". Without it, every node would wipe out previous messages.

You can write your own reducers:

```python
import operator

class State(TypedDict):
    # operator.add is a reducer that concatenates lists
    items: Annotated[list, operator.add]
    
    # Custom reducer: keep only the last value
    current_node: str  # no reducer = last write wins
```

---

### 3.2 Nodes — The Workers

A node is **any Python function** that takes State as input and returns a dict of updates.

```python
def my_node(state: State) -> dict:
    # Read from state
    messages = state["messages"]
    
    # Do some work
    result = "Hello!"
    
    # Return ONLY the keys you want to update
    # LangGraph merges this with the existing state
    return {"messages": [result], "step_count": state["step_count"] + 1}
```

Nodes can also be:
- Async functions (`async def my_node(state)`)
- Class instances with `__call__` method
- LangChain Runnables

---

### 3.3 Edges — The Connectors

Three types of edges:

```python
# 1. Normal edge — always goes from A to B
graph.add_edge("node_a", "node_b")

# 2. Conditional edge — decides which node to go to based on state
graph.add_conditional_edges(
    "node_a",               # source node
    decide_next_node,       # function that returns the next node name
    {                       # optional: map return values to node names
        "tool": "tool_node",
        "end": END
    }
)

# 3. Entry point — where the graph starts
graph.add_edge(START, "first_node")
# or:
graph.set_entry_point("first_node")
```

---

### 3.4 StateGraph — The Container

```python
from langgraph.graph import StateGraph, START, END

# Create the graph with your State schema
graph_builder = StateGraph(State)

# Add nodes
graph_builder.add_node("agent", agent_function)
graph_builder.add_node("tools", tool_function)

# Add edges
graph_builder.add_edge(START, "agent")
graph_builder.add_edge("tools", "agent")   # loop back

# Compile into a runnable
graph = graph_builder.compile()
```

After `compile()`, the graph behaves like a LangChain Runnable — you can call `.invoke()`, `.stream()`, `.astream()` on it.

---

## 4. Your First Graph — Simple Chatbot

Let's build a chatbot step by step.

```python
# ─── Imports ───────────────────────────────────────────────────────────────
from typing import Annotated
from typing_extensions import TypedDict

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages


# ─── Step 1: Define the State ───────────────────────────────────────────────
class ChatState(TypedDict):
    messages: Annotated[list, add_messages]
    # 'messages' accumulates — every new message is APPENDED, not overwritten
    # This is crucial for a chatbot that remembers conversation history


# ─── Step 2: Create the LLM ────────────────────────────────────────────────
llm = ChatOpenAI(
    model="gpt-4o-mini",   # model name
    temperature=0.7        # 0 = deterministic, 1 = creative
)


# ─── Step 3: Define the Node ───────────────────────────────────────────────
def chatbot_node(state: ChatState) -> dict:
    """
    This node:
    1. Reads all messages from state
    2. Sends them to the LLM
    3. Returns the LLM's reply as a new message
    """
    
    # state["messages"] contains the full conversation history
    # The LLM sees the entire context automatically
    response = llm.invoke(state["messages"])
    
    # We return a dict with only the keys we want to update
    # add_messages reducer will APPEND this to the existing list
    return {"messages": [response]}
    # Note: we return a list [response], not just response
    # Because add_messages expects a list of messages


# ─── Step 4: Build the Graph ───────────────────────────────────────────────
graph_builder = StateGraph(ChatState)
# StateGraph(ChatState) creates a new graph that uses ChatState as its data

graph_builder.add_node("chatbot", chatbot_node)
# "chatbot" is the name we give this node — can be any string

graph_builder.add_edge(START, "chatbot")
# START is a special constant — it means "this is where the graph begins"
# This edge says: when the graph starts, go to "chatbot" first

graph_builder.add_edge("chatbot", END)
# END is a special constant — it means "stop here"
# After chatbot runs, we're done

# ─── Step 5: Compile ───────────────────────────────────────────────────────
graph = graph_builder.compile()
# compile() validates the graph (checks for orphan nodes, etc.)
# and returns a Runnable object


# ─── Step 6: Run It ────────────────────────────────────────────────────────
# invoke() takes the INITIAL state — what we pass in to kick things off
result = graph.invoke({
    "messages": [HumanMessage(content="Hi! What is LangGraph?")]
    # We're initializing messages with one HumanMessage
    # The chatbot node will add its response to this list
})

print(result["messages"][-1].content)
# result is the FINAL state after all nodes have run
# result["messages"] = [HumanMessage("Hi!..."), AIMessage("LangGraph is...")]
# [-1] gets the last message = the AI's response
```

**What happens when you call `graph.invoke()`?**

```
START
  │
  ▼
chatbot_node(state) → reads messages → calls LLM → returns {"messages": [AIMessage(...)]}
  │
  ▼   (add_messages reducer appends AIMessage to state)
END  →  returns final state = {"messages": [HumanMessage, AIMessage]}
```

---

## 5. Adding Tools (ReAct Agent)

The ReAct pattern: **Reason → Act → Observe → Reason again** (loop until done).

```python
from typing import Annotated
from typing_extensions import TypedDict

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
# ToolNode and tools_condition are prebuilt utilities we'll use


# ─── Step 1: Define Tools ──────────────────────────────────────────────────
@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    # In real life, you'd call a weather API here
    # The docstring is sent to the LLM as the tool description!
    weather_data = {
        "London": "Cloudy, 15°C",
        "Paris": "Sunny, 22°C",
        "Tokyo": "Rainy, 18°C"
    }
    return weather_data.get(city, f"No data for {city}")

@tool
def calculate(expression: str) -> str:
    """Evaluate a mathematical expression. Example: '2 + 2 * 3'"""
    try:
        result = eval(expression)   # DEMO ONLY — don't use eval in production!
        return str(result)
    except Exception as e:
        return f"Error: {e}"

tools = [get_weather, calculate]
# tools is a list of all available tools


# ─── Step 2: Bind Tools to LLM ─────────────────────────────────────────────
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

llm_with_tools = llm.bind_tools(tools)
# bind_tools() tells the LLM about available tools
# Now the LLM can respond with a "tool call" instead of plain text
# A tool call looks like: AIMessage(tool_calls=[{"name":"get_weather","args":{"city":"London"}}])


# ─── Step 3: Define State ──────────────────────────────────────────────────
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]


# ─── Step 4: Define Nodes ──────────────────────────────────────────────────
def agent_node(state: AgentState) -> dict:
    """
    The agent (LLM) decides what to do next:
    - Either answer directly (text response)
    - Or call a tool (tool_call response)
    """
    response = llm_with_tools.invoke(state["messages"])
    return {"messages": [response]}


# ToolNode is PREBUILT — it:
# 1. Looks at the last message for any tool_calls
# 2. Executes each tool with the given arguments
# 3. Returns ToolMessage objects with the results
tool_node = ToolNode(tools=tools)


# ─── Step 5: Routing Function ──────────────────────────────────────────────
# tools_condition is PREBUILT — it:
# 1. Checks the last message
# 2. If it has tool_calls → return "tools" (go to tool_node)
# 3. If it's a plain text response → return END (we're done)

# You could write this yourself:
# def should_continue(state):
#     last_msg = state["messages"][-1]
#     if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
#         return "tools"
#     return END


# ─── Step 6: Build Graph ───────────────────────────────────────────────────
builder = StateGraph(AgentState)

builder.add_node("agent", agent_node)
builder.add_node("tools", tool_node)
# "tools" node runs whatever tool the LLM requested

builder.add_edge(START, "agent")
# Graph starts at agent

builder.add_conditional_edges(
    "agent",            # From this node
    tools_condition,    # Call this function to decide where to go
    # tools_condition returns either "tools" or END
    # No need for a mapping dict since return values match node names
)
# This creates a FORK: agent can either go to "tools" or to END

builder.add_edge("tools", "agent")
# After tools run, ALWAYS go back to agent
# This creates the ReAct LOOP: agent → tools → agent → tools → ... → END

graph = builder.compile()


# ─── Step 7: Run ───────────────────────────────────────────────────────────
result = graph.invoke({
    "messages": [HumanMessage("What's the weather in Paris and what's 15 * 7?")]
})

# Trace of what happens:
# 1. agent runs: LLM sees question, decides to call get_weather AND calculate
# 2. LLM returns AIMessage with 2 tool_calls
# 3. tools_condition: sees tool_calls → routes to "tools"
# 4. tool_node runs both tools, returns 2 ToolMessages
# 5. Goes back to agent
# 6. agent runs again: LLM sees weather result + calc result, writes final answer
# 7. LLM returns plain AIMessage (no tool_calls)
# 8. tools_condition: no tool_calls → routes to END

for msg in result["messages"]:
    print(f"{type(msg).__name__}: {msg.content[:80]}")
```

---

## 6. Conditional Edges — Routing Logic

Conditional edges are the **brain of routing** in LangGraph.

```python
from typing import Literal  # for type hints on routing functions

# ─── Complex Routing Example ───────────────────────────────────────────────

class RouterState(TypedDict):
    messages: Annotated[list, add_messages]
    task_type: str      # "research", "math", "creative", "unknown"
    attempts: int


def classifier_node(state: RouterState) -> dict:
    """Classify the user's request."""
    user_message = state["messages"][-1].content.lower()
    
    if any(word in user_message for word in ["research", "find", "search", "who", "what"]):
        task_type = "research"
    elif any(word in user_message for word in ["calculate", "math", "solve", "+", "-", "*"]):
        task_type = "math"
    elif any(word in user_message for word in ["write", "story", "poem", "creative"]):
        task_type = "creative"
    else:
        task_type = "unknown"
    
    return {"task_type": task_type, "attempts": 0}
    # This sets task_type in state — other nodes can read it


# ─── The Routing Function ──────────────────────────────────────────────────
def route_by_task(state: RouterState) -> Literal["research_agent", "math_agent", "creative_agent", "fallback"]:
    """
    This function is called by add_conditional_edges.
    It READS the state and RETURNS a string (node name to go to).
    
    Return type hint is Literal["...", "..."] — good practice for clarity.
    """
    task = state["task_type"]
    
    # Map task type to node name
    routing_map = {
        "research": "research_agent",
        "math": "math_agent",
        "creative": "creative_agent",
    }
    
    return routing_map.get(task, "fallback")
    # If task is unknown, go to "fallback" node


def research_agent(state: RouterState) -> dict:
    response = llm.invoke([
        SystemMessage("You are a research assistant. Be factual and cite sources."),
        *state["messages"]
    ])
    return {"messages": [response]}

def math_agent(state: RouterState) -> dict:
    response = llm.invoke([
        SystemMessage("You are a math expert. Show your work step by step."),
        *state["messages"]
    ])
    return {"messages": [response]}

def creative_agent(state: RouterState) -> dict:
    response = llm.invoke([
        SystemMessage("You are a creative writer. Be imaginative and expressive."),
        *state["messages"]
    ])
    return {"messages": [response]}

def fallback(state: RouterState) -> dict:
    response = llm.invoke(state["messages"])
    return {"messages": [response]}


# ─── Build ─────────────────────────────────────────────────────────────────
builder = StateGraph(RouterState)

# Add all nodes
builder.add_node("classifier", classifier_node)
builder.add_node("research_agent", research_agent)
builder.add_node("math_agent", math_agent)
builder.add_node("creative_agent", creative_agent)
builder.add_node("fallback", fallback)

# Entry point
builder.add_edge(START, "classifier")

# THE KEY PART: conditional routing
builder.add_conditional_edges(
    "classifier",       # After classifier runs...
    route_by_task,      # ...call route_by_task(state) to decide next node
    # route_by_task returns one of: "research_agent", "math_agent",
    # "creative_agent", "fallback"
    # LangGraph automatically maps these to the node with that name
)

# All specialist agents end at END
builder.add_edge("research_agent", END)
builder.add_edge("math_agent", END)
builder.add_edge("creative_agent", END)
builder.add_edge("fallback", END)

graph = builder.compile()
```

---

## 7. Memory & Checkpointing

By default, each `graph.invoke()` call starts fresh — no memory of previous calls. Checkpointing fixes this.

```python
from langgraph.checkpoint.memory import MemorySaver
# MemorySaver stores state in RAM (great for dev/testing)
# For production: use SqliteSaver or PostgresSaver


# ─── Setup ─────────────────────────────────────────────────────────────────
memory = MemorySaver()
# This object stores state snapshots after each node runs

graph = builder.compile(checkpointer=memory)
# Pass the checkpointer when compiling
# Now every node's output is automatically saved


# ─── The Thread ID Concept ─────────────────────────────────────────────────
# A "thread" = one conversation session
# Different thread_id = completely separate conversation history
# Same thread_id = continues from where it left off

config_alice = {"configurable": {"thread_id": "alice-chat-001"}}
config_bob = {"configurable": {"thread_id": "bob-chat-001"}}

# Alice's first message
result1 = graph.invoke(
    {"messages": [HumanMessage("My name is Alice. Remember that.")]},
    config=config_alice   # ← always pass config with thread_id
)

# Alice's second message (new invoke, BUT same thread_id)
result2 = graph.invoke(
    {"messages": [HumanMessage("What's my name?")]},
    config=config_alice   # ← same thread = LLM remembers Alice
)
# LLM will say "Your name is Alice" — because state was restored!

# Bob asking the same thing on a different thread
result3 = graph.invoke(
    {"messages": [HumanMessage("What's my name?")]},
    config=config_bob    # ← different thread = no memory of Alice
)
# LLM will say "I don't know your name" — fresh start for Bob


# ─── Inspecting State ──────────────────────────────────────────────────────
# You can peek at the saved state at any time:
current_state = graph.get_state(config_alice)
print(current_state.values)         # The actual state dict
print(current_state.next)           # What node would run next (if paused)
print(current_state.metadata)       # Step count, timestamps, etc.

# Get state history (every snapshot ever saved)
for snapshot in graph.get_state_history(config_alice):
    print(snapshot.metadata["step"], snapshot.values["messages"][-1].content[:50])

# Update state manually (inject data without running a node)
graph.update_state(
    config_alice,
    {"user_name": "Alice Smith"},   # Inject this into state
    as_node="human"                 # Pretend this came from a "human" node
)
```

---

### Persistent Memory with SQLite

```python
from langgraph.checkpoint.sqlite import SqliteSaver
import sqlite3

# SQLite — survives program restarts
conn = sqlite3.connect("checkpoints.db", check_same_thread=False)
memory = SqliteSaver(conn)

graph = builder.compile(checkpointer=memory)
# Now conversations are saved to disk and survive restarts!
```

---

## 8. Human-in-the-Loop

Sometimes you need a human to approve before continuing.

```python
from langgraph.types import interrupt
# interrupt() pauses the graph and sends a value back to the caller


# ─── Method 1: interrupt() inside a node ───────────────────────────────────
def approval_node(state: AgentState) -> dict:
    """Ask a human to approve before taking an action."""
    
    last_msg = state["messages"][-1]
    
    # Show the human what the agent wants to do
    print(f"Agent wants to: {last_msg.content}")
    
    # PAUSE HERE and return control to the caller
    human_decision = interrupt({
        "question": "Do you approve this action?",
        "proposed_action": last_msg.content
    })
    # interrupt() STOPS execution and sends {"question": ...} back to invoke()
    # The graph is FROZEN at this point
    # When the caller resumes (passes Command(resume=...)), execution continues here
    # human_decision will be whatever the caller passed in as the resume value
    
    if human_decision == "yes":
        return {"messages": [HumanMessage("Action approved. Proceed.")]}
    else:
        return {"messages": [HumanMessage("Action rejected. Stop.")]}


# ─── Running with interrupt ─────────────────────────────────────────────────
from langgraph.types import Command

memory = MemorySaver()
graph = builder.compile(checkpointer=memory, interrupt_before=["approval_node"])
# interrupt_before=["approval_node"] ALWAYS pauses BEFORE that node runs
# This is an alternative to using interrupt() inside the node

config = {"configurable": {"thread_id": "approval-demo"}}

# First call — runs until the interrupt
result = graph.invoke(
    {"messages": [HumanMessage("Delete all files in /tmp")]},
    config=config
)
# result is now the state JUST BEFORE approval_node ran
# Execution is PAUSED

# Check what's pending
state = graph.get_state(config)
print(state.next)   # → ('approval_node',) — tells you what's waiting

# Resume with human's answer
final_result = graph.invoke(
    Command(resume="yes"),   # Pass Command(resume=...) instead of normal input
    config=config            # MUST use the same config/thread_id
)
# Execution resumes inside approval_node, human_decision = "yes"
```

---

## 9. Multi-Agent Systems

Multiple agents can work together as a **supervisor** pattern.

```python
from typing import Literal


# ─── Each specialist agent is a node ───────────────────────────────────────
class MultiAgentState(TypedDict):
    messages: Annotated[list, add_messages]
    next_agent: str    # Which agent should run next
    final_answer: str  # Filled in when we're done


def researcher(state: MultiAgentState) -> dict:
    """Searches and summarizes information."""
    # In real use: would use a search tool
    sys_msg = SystemMessage("You are a researcher. Find and summarize information.")
    response = llm.invoke([sys_msg, *state["messages"]])
    return {
        "messages": [AIMessage(f"[Researcher]: {response.content}")],
        "next_agent": "writer"   # After research, hand off to writer
    }


def writer(state: MultiAgentState) -> dict:
    """Takes research and writes a polished response."""
    sys_msg = SystemMessage("You are a writer. Take the research and write a clear final answer.")
    response = llm.invoke([sys_msg, *state["messages"]])
    return {
        "messages": [AIMessage(f"[Writer]: {response.content}")],
        "next_agent": "reviewer"
    }


def reviewer(state: MultiAgentState) -> dict:
    """Reviews and either approves or sends back for revision."""
    sys_msg = SystemMessage(
        "You are a reviewer. Decide: is this answer complete? "
        "Reply with 'APPROVED' or 'NEEDS REVISION: <reason>'."
    )
    response = llm.invoke([sys_msg, *state["messages"]])
    
    if "APPROVED" in response.content:
        return {
            "messages": [response],
            "next_agent": "END",
            "final_answer": state["messages"][-1].content  # Last writer output
        }
    else:
        return {
            "messages": [response],
            "next_agent": "researcher"  # Loop back — do it again
        }


def route_by_next_agent(state: MultiAgentState) -> Literal["researcher", "writer", "reviewer", "__end__"]:
    """Route to whichever agent was set in state.next_agent"""
    agent = state.get("next_agent", "researcher")
    
    if agent == "END":
        return END   # "__end__" — LangGraph's END constant
    return agent


# ─── Build ─────────────────────────────────────────────────────────────────
builder = StateGraph(MultiAgentState)

builder.add_node("researcher", researcher)
builder.add_node("writer", writer)
builder.add_node("reviewer", reviewer)

builder.add_edge(START, "researcher")

# Each agent uses the same routing function
builder.add_conditional_edges("researcher", route_by_next_agent)
builder.add_conditional_edges("writer", route_by_next_agent)
builder.add_conditional_edges("reviewer", route_by_next_agent)

graph = builder.compile()
```

---

## 10. Subgraphs

Subgraphs let you **compose** graphs together — one graph can call another as a node.

```python
# ─── Inner Graph (Subgraph) ────────────────────────────────────────────────
class ResearchState(TypedDict):
    query: str
    research_notes: list[str]
    summary: str

def search_web(state: ResearchState) -> dict:
    # Simulate a web search
    notes = [f"Found article about: {state['query']}", "Key fact 1...", "Key fact 2..."]
    return {"research_notes": notes}

def summarize(state: ResearchState) -> dict:
    notes_text = "\n".join(state["research_notes"])
    response = llm.invoke(f"Summarize these notes:\n{notes_text}")
    return {"summary": response.content}

# Build the subgraph
research_builder = StateGraph(ResearchState)
research_builder.add_node("search", search_web)
research_builder.add_node("summarize", summarize)
research_builder.add_edge(START, "search")
research_builder.add_edge("search", "summarize")
research_builder.add_edge("summarize", END)

research_subgraph = research_builder.compile()
# This is now a compiled graph — it can be used as a node in a parent graph


# ─── Outer (Parent) Graph ──────────────────────────────────────────────────
class MainState(TypedDict):
    messages: Annotated[list, add_messages]
    research_result: str

def extract_query(state: MainState) -> dict:
    """Extract what the user wants to research."""
    return {}   # In practice: parse the user message

def format_response(state: MainState) -> dict:
    """Use the research result to write a final answer."""
    response = llm.invoke([
        SystemMessage("Use this research to answer the user:"),
        HumanMessage(f"Research: {state['research_result']}\n\nOriginal question: {state['messages'][0].content}")
    ])
    return {"messages": [response]}

# ─── IMPORTANT: State must overlap for subgraph to share data ──────────────
# The parent graph passes state to the subgraph.
# Only keys that exist in BOTH states are shared.
# In practice you often use the same State class, or map between them.

main_builder = StateGraph(MainState)
main_builder.add_node("researcher", research_subgraph)   # ← subgraph as a node!
main_builder.add_node("responder", format_response)

main_builder.add_edge(START, "researcher")
main_builder.add_edge("researcher", "responder")
main_builder.add_edge("responder", END)

main_graph = main_builder.compile()
```

---

## 11. Streaming

See what's happening **in real time** as nodes run.

```python
# ─── Stream node outputs ───────────────────────────────────────────────────
for chunk in graph.stream(
    {"messages": [HumanMessage("What's 2 + 2?")]},
    config=config,
    stream_mode="updates"   # Get updates after each node
):
    # chunk = {"node_name": {"state_updates": ...}}
    for node_name, updates in chunk.items():
        print(f"--- Node: {node_name} ---")
        if "messages" in updates:
            print(updates["messages"][-1].content)


# ─── Stream token-by-token (LLM output) ───────────────────────────────────
async def stream_tokens():
    async for event in graph.astream_events(
        {"messages": [HumanMessage("Tell me about AI")]},
        version="v2"
    ):
        # event["event"] tells you what kind of event this is
        if event["event"] == "on_chat_model_stream":
            # This fires for each token the LLM generates
            token = event["data"]["chunk"].content
            print(token, end="", flush=True)
        
        elif event["event"] == "on_chain_start":
            print(f"\n[Starting node: {event['name']}]")

# Run with: asyncio.run(stream_tokens())
```

---

## 12. Common Patterns Cheat Sheet

### Pattern 1: ReAct Agent (most common)
```
START → agent ←──────────┐
           │              │
    ┌──────┴──────┐        │
    ▼             ▼        │
  tools         END     tools runs then loops back
    │
    └────────────────────→ agent
```

### Pattern 2: Sequential Pipeline
```
START → node_a → node_b → node_c → END
```

### Pattern 3: Parallel Fan-out + Merge
```python
# LangGraph handles parallel nodes automatically when you add edges from one node to multiple
builder.add_edge("splitter", "branch_a")
builder.add_edge("splitter", "branch_b")
# Both branch_a and branch_b run in parallel!
builder.add_edge("branch_a", "merger")
builder.add_edge("branch_b", "merger")
```

### Pattern 4: Error Recovery Loop
```python
def should_retry(state) -> Literal["retry", "__end__"]:
    if state.get("error") and state["attempts"] < 3:
        return "retry"
    return END

builder.add_conditional_edges("worker", should_retry)
builder.add_edge("retry", "worker")
```

### Pattern 5: Human Approval Gate
```python
graph = builder.compile(
    checkpointer=memory,
    interrupt_before=["dangerous_action"]   # Pause BEFORE this node
)
# Caller: invoke → pauses → human reviews → invoke(Command(resume=...))
```

---

## Key Things to Remember

| Concept | Remember |
|---|---|
| `add_messages` | Appends messages — without it, messages get overwritten |
| `START` / `END` | Special constants, always import from `langgraph.graph` |
| `compile()` | Must call this — validates graph and returns runnable |
| `thread_id` | Required when using checkpointer — identifies the conversation |
| `Command(resume=...)` | How to resume after an interrupt |
| Conditional edge function | Takes `state`, returns a string (node name) |
| `ToolNode` | Prebuilt node that executes tool calls from the LLM's message |
| `tools_condition` | Prebuilt router: goes to "tools" if there are tool calls, else END |
| Return from node | A dict with ONLY the keys you want to update (not the full state) |
| Reducer | A function that merges new values into existing ones (`add_messages`, `operator.add`) |
