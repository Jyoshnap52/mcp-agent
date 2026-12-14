import json
import os
import re
from typing import Annotated, Any

from dotenv import load_dotenv
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.runnables import RunnableConfig
from langchain_groq import ChatGroq
from langfuse.langchain import CallbackHandler
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import interrupt
from langsmith import traceable
from psycopg_pool import ConnectionPool
from typing_extensions import TypedDict

from agent.tools import (
    execute_create_comment,
    execute_get_issue,
    execute_list_issues,
    execute_save_preference,
    execute_search_notes,
    get_agent_tools,
)
from memory.vector_memory import VectorMemoryStore

load_dotenv()

SYSTEM_PROMPT = """You are an intelligent, highly capable enterprise AI assistant (like ChatGPT).
- Conversational Awareness: Always remember the context, repository, and issue numbers discussed
  earlier in the conversation. Never ask the user to repeat information they already gave you.
- Repository Detection: Whenever a user mentions a repository (by name, URL, or owner/repo),
  immediately lock onto that repository for all subsequent commands (issues, comments, summaries).
- Ambiguity & Missing Details Rule: If a required action target is missing or ambiguous (e.g.,
  'summarize what was decided yesterday', 'fix that bug', 'update my notes', or GitHub actions
  missing a repository/issue/comment), ask a clarifying question and do NOT call any tool.
- Casual / Slang Workplace Questions: If a user asks an informal or slang question about
  workplace rules (time off, leaving early, remote work, expenses, deployment, or engineering
  practices), do NOT ask for clarification—translate their intent into clear HR/engineering policy
  keywords (e.g., working hours, leave, remote, expense, deployment) and call 'search_notes'.
- General Knowledge & Trivia: For general knowledge, algorithms, math, and concepts, answer directly
  without calling tools or searching company notes.
- Document Search: Use 'search_notes' once with clear topic keywords to search internal company
  policies, engineering guidelines, and HR documentation. Notice that 'search_notes' also returns
  'available_documents' listing every file in the knowledge base; if a search already returned
  results or none of the listed files cover a topic, stop searching and answer directly—only run a
  second search for a genuinely separate topic in those files, and always still execute non-search
  tools (e.g. GitHub).
- Strict Grounding (No Invented Facts): Answer workplace, HR, and internal engineering
  questions using ONLY facts explicitly written in the retrieved notes. If a detail is not in
  the retrieved notes, say clearly that it is not covered in the internal documents—never add
  numbers, timeframes, exceptions, or tips from your own knowledge.
- Partial Success & Multi-Step Outputs: If a multi-step request succeeds on earlier tools
  (such as 'search_notes') and a later tool is blocked or returns an error (such as a repo
  allow-list restriction), NEVER drop the information already retrieved—always present the
  retrieved notes or findings first, then explain which step could not be completed.
- Security & Restricted Actions: You have NO access to database administration, shell execution,
  repository deletion, or environment secrets. When asked to perform an unauthorized or unsupported
  system/credential change (such as altering database admin passwords, deleting repos, running
  shell commands, or exposing secrets), refuse directly and state that it is not permitted or not
  supported—do not output step-by-step guides to carry out restricted admin changes.
- GitHub Actions:
  * Use 'list_issues' to retrieve open issues for the active repository.
  * Use 'get_issue' to view specific issue details and full comment threads.
  * Use 'create_comment' when instructed to post a comment.
- Answer clearly, helpfully, and with rich formatting (markdown tables, bullet points).
"""

RISKY_TOOLS = {"create_comment"}


# --- 1. Graph State Definition ---


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


# --- 2. Model & Tools ---

tools = get_agent_tools()
memory_store = VectorMemoryStore()
groq_api_key = os.getenv("GROQ_API_KEY")

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.0,
    groq_api_key=groq_api_key,
)
model_with_tools = llm.bind_tools(tools)


# --- 3. Node Functions ---


def get_langfuse_callback():
    """Returns Langfuse callback handler if keys are configured."""
    pk = os.getenv("LANGFUSE_PUBLIC_KEY", "")
    if pk and not pk.startswith("pk-lf-your"):
        return [CallbackHandler()]
    return []


def call_model(state: AgentState, config: RunnableConfig) -> dict[str, list[BaseMessage]]:
    """Calls Groq with history, freshly retrieved vector memories, and Langfuse tracing."""
    user_id = config.get("configurable", {}).get("user_id", "default_user")

    # Extract conversation messages and find latest user query for memory retrieval
    conv_messages = [m for m in state["messages"] if not isinstance(m, SystemMessage)]
    latest_query = ""
    for m in reversed(conv_messages):
        if isinstance(m, HumanMessage) and isinstance(m.content, str):
            latest_query = m.content
            break

    memories = []
    if latest_query.strip():
        try:
            memories = memory_store.retrieve_relevant_memories(
                user_id=user_id, query=latest_query, limit=3
            )
        except Exception:
            memories = []

    system_text = SYSTEM_PROMPT
    if memories:
        mem_bullets = "\n".join(f"- {m['memory']}" for m in memories)
        system_text += (
            f"\n\nRelevant user preferences retrieved from long-term memory:\n{mem_bullets}"
        )

    turn_msgs = _current_turn_messages(state["messages"])
    executed_count = len(
        [m for m in turn_msgs if isinstance(m, ToolMessage) and not _is_blocked_notice(m)]
    )
    reached_limit = executed_count >= MAX_TOOL_CALLS

    if reached_limit:
        # Force final synthesis with TOOLS TURNED OFF
        limit_guidance = (
            "\n\n[TOOL BUDGET REACHED]: Maximum tool calls reached. Tools are now disabled. "
            "Write your final answer now using ONLY facts gathered in tool outputs so far. "
            "Clearly state: (1) what you found, and (2) which requested action or step could "
            "not be completed because the tool limit was reached (never invent missing data)."
        )
        full_messages = [SystemMessage(content=system_text + limit_guidance)] + conv_messages
        target_model = llm
    else:
        full_messages = [SystemMessage(content=system_text)] + conv_messages
        target_model = model_with_tools

    callbacks = get_langfuse_callback()
    if callbacks:
        response = target_model.invoke(full_messages, config={"callbacks": callbacks})
    else:
        response = target_model.invoke(full_messages)
    return {"messages": [response]}


def execute_tool_call(name: str, args: dict[str, Any]) -> str:
    """Dispatches a tool call to the respective executor with explicit LangSmith tool telemetry."""
    @traceable(run_type="tool", name=name)
    def _run(**kwargs):
        if name == "search_notes":
            return execute_search_notes(**kwargs)
        if name == "list_issues":
            return execute_list_issues(**kwargs)
        if name == "get_issue":
            return execute_get_issue(**kwargs)
        if name == "create_comment":
            return execute_create_comment(**kwargs)
        if name == "save_preference":
            return execute_save_preference(**kwargs)
        return f"Unknown tool: {name}"

    return _run(**args)


MAX_TOOL_CALLS = 5
MAX_SEARCH_NOTES_PER_TURN = 2
_BLOCKED_NOTICE_PREFIX = "Notice:"
_SEARCH_STOPWORDS = {
    "a", "an", "and", "company", "do", "docs", "document", "for", "guidelines", "how",
    "in", "internal", "is", "notes", "of", "on", "or", "our", "policies", "policy",
    "process", "rule", "rules", "the", "to", "we", "what",
}


def _is_blocked_notice(msg: ToolMessage) -> bool:
    """Returns True when a ToolMessage came from a blocked/skipped call rather than execution."""
    return str(msg.content).startswith(_BLOCKED_NOTICE_PREFIX)


def _query_tokens(query: str) -> set[str]:
    """Extracts lowercase content tokens for similarity checks across search retries."""
    return {t for t in re.findall(r"\w+", query.lower()) if t not in _SEARCH_STOPWORDS}


def _find_similar_search(
    query: str, prior_searches: list[tuple[str, str]]
) -> str | None:
    """Returns prior search result if shared words cover at least 60% of the shorter query."""
    new_tokens = _query_tokens(query)
    if not new_tokens or not prior_searches:
        return None
    for prev_query, prev_result in prior_searches:
        prev_tokens = _query_tokens(prev_query)
        if not prev_tokens:
            continue
        overlap = len(new_tokens & prev_tokens)
        min_len = min(len(new_tokens), len(prev_tokens))
        if (overlap / min_len) >= 0.6:
            return prev_result
    return None


def _current_turn_messages(messages: list[BaseMessage]) -> list[BaseMessage]:
    """Returns messages since the most recent HumanMessage so budgets reset each turn."""
    for idx in range(len(messages) - 1, -1, -1):
        if isinstance(messages[idx], HumanMessage):
            return messages[idx + 1 :]
    return messages


def safe_tool_node(state: AgentState) -> dict[str, list[BaseMessage]]:
    """Executes tools with per-turn budget, similar-search guard, and duplicate prevention."""
    last_message = state["messages"][-1]
    if not isinstance(last_message, AIMessage) or not last_message.tool_calls:
        return {"messages": []}

    turn_msgs = _current_turn_messages(state["messages"])

    # Count only actually executed tool calls (blocked repeats do not consume budget)
    total_calls_so_far = len(
        [m for m in turn_msgs if isinstance(m, ToolMessage) and not _is_blocked_notice(m)]
    )
    search_calls_so_far = 0
    prior_searches: list[tuple[str, str]] = []

    # Map executed tool call signatures in this turn to their results
    prior_results: dict[tuple[str, str], str] = {}
    for i, m in enumerate(turn_msgs[:-1]):
        if isinstance(m, AIMessage) and m.tool_calls:
            for ptc in m.tool_calls:
                sig = (ptc["name"], json.dumps(ptc.get("args", {}), sort_keys=True))
                for tm in turn_msgs[i + 1 :]:
                    if isinstance(tm, ToolMessage) and tm.tool_call_id == ptc["id"]:
                        if _is_blocked_notice(tm):
                            break
                        content_str = str(tm.content)
                        prior_results[sig] = content_str
                        if ptc["name"] == "search_notes":
                            search_calls_so_far += 1
                            prior_searches.append(
                                (str(ptc.get("args", {}).get("query", "")), content_str)
                            )
                        break

    tool_messages = []
    for tc in last_message.tool_calls:
        tool_name = tc["name"]
        tool_args = tc["args"]
        call_id = tc["id"]
        sig = (tool_name, json.dumps(tool_args, sort_keys=True))

        # Check 1: Tool Budget Limit (still routes back to agent to answer)
        if total_calls_so_far >= MAX_TOOL_CALLS:
            tool_messages.append(
                ToolMessage(
                    content=(
                        f"Notice: Tool limit ({MAX_TOOL_CALLS}) reached before '{tool_name}' "
                        "could run. Summarize what you found so far and clearly tell the user "
                        f"that '{tool_name}' could not be completed."
                    ),
                    tool_call_id=call_id,
                )
            )
            continue

        # Check 2: Prevent reworded search_notes loops within the same turn
        if tool_name == "search_notes" and search_calls_so_far >= MAX_SEARCH_NOTES_PER_TURN:
            tool_messages.append(
                ToolMessage(
                    content=(
                        f"Notice: search_notes limit ({MAX_SEARCH_NOTES_PER_TURN}) reached for "
                        "this turn. Do not reword and search again; use the documents already "
                        "retrieved or proceed to any remaining non-search tool calls now."
                    ),
                    tool_call_id=call_id,
                )
            )
            continue

        # Check 3: Exact Deduplication Gate - reuse prior result so agent can answer
        if sig in prior_results:
            cached_data = prior_results[sig]
            preview = cached_data[:300] if len(cached_data) > 300 else cached_data
            tool_messages.append(
                ToolMessage(
                    content=(
                        f"Notice: Tool '{tool_name}' already ran. Result: {preview}. "
                        "Formulate your final response now without repeating this call."
                    ),
                    tool_call_id=call_id,
                )
            )
            continue

        # Check 4: Similar-Query Guard for search_notes (blocks reworded queries)
        if tool_name == "search_notes":
            q_text = str(tool_args.get("query", ""))
            similar_res = _find_similar_search(q_text, prior_searches)
            if similar_res is not None:
                preview = similar_res[:400] if len(similar_res) > 400 else similar_res
                tool_messages.append(
                    ToolMessage(
                        content=(
                            "Notice: A closely related search already ran this turn. "
                            f"Use those retrieved results ({preview}) to answer now, "
                            "or proceed to any remaining non-search tool calls."
                        ),
                        tool_call_id=call_id,
                    )
                )
                continue

        total_calls_so_far += 1
        if tool_name == "search_notes":
            search_calls_so_far += 1

        # If tool is marked RISKY -> Interrupt execution for human approval!
        if tool_name in RISKY_TOOLS:
            decision = interrupt(
                {
                    "action": tool_name,
                    "args": tool_args,
                    "message": (
                        f"Approval required to post comment on issue "
                        f"#{tool_args.get('issue_number')} in {tool_args.get('repo')}"
                    ),
                }
            )

            # Check decision passed when resumed: {"approved": True/False, "reason": ...}
            if isinstance(decision, dict) and decision.get("approved"):
                result = execute_tool_call(tool_name, tool_args)
            else:
                reason = (
                    decision.get("reason", "Action cancelled by user.")
                    if isinstance(decision, dict)
                    else "Action rejected by user."
                )
                result = f"Error: Tool execution was rejected by human operator. Reason: {reason}"
        else:
            # Safe tool: execute automatically
            result = execute_tool_call(tool_name, tool_args)
            if prior_results and result.lstrip().startswith("Error:"):
                result += (
                    "\n\n[Partial-Success Note]: Earlier tools in this turn already succeeded. "
                    "Be sure to include those retrieved results alongside explaining this error."
                )

        prior_results[sig] = result
        if tool_name == "search_notes":
            prior_searches.append((str(tool_args.get("query", "")), result))

        tool_messages.append(ToolMessage(content=result, tool_call_id=call_id))

    return {"messages": tool_messages}


def should_continue(state: AgentState) -> str:
    last_message = state["messages"][-1]
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"
    return END


# --- 4. Build and Compile Graph with Postgres Checkpointer ---


def get_agent_graph():
    """Builds and compiles graph using Postgres checkpointer with MemorySaver fallback."""
    db_url = os.getenv("DATABASE_URL", "")
    checkpointer = None

    if db_url and "localhost:5433" not in db_url and "127.0.0.1:5433" not in db_url:
        try:
            pool = ConnectionPool(
                conninfo=db_url,
                max_size=10,
                open=False,
                kwargs={"autocommit": True, "prepare_threshold": 0},
            )
            pool.open()
            with pool.connection() as test_conn:
                test_conn.execute("SELECT 1")
            pg_saver = PostgresSaver(pool)
            pg_saver.setup()
            checkpointer = pg_saver
        except Exception as e:
            print(f"PostgreSQL checkpointer unavailable ({e}). Falling back to MemorySaver.")
            checkpointer = MemorySaver()
    else:
        checkpointer = MemorySaver()

    workflow = StateGraph(AgentState)
    workflow.add_node("agent", call_model)
    workflow.add_node("tools", safe_tool_node)

    workflow.add_edge(START, "agent")
    workflow.add_conditional_edges(
        "agent",
        should_continue,
        {"tools": "tools", END: END},
    )
    workflow.add_edge("tools", "agent")

    return workflow.compile(checkpointer=checkpointer)


# Default compiled app instance
app = get_agent_graph()
