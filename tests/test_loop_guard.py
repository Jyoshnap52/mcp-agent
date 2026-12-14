from unittest.mock import patch

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agent.graph import _find_similar_search, safe_tool_node


def test_similar_search_blocks_overlapping_reworded_query():
    prior = [("remote work policy", '{"matches": [{"filename": "work_from_home.md"}]}')]
    assert _find_similar_search("remote work guidelines", prior) is not None
    assert _find_similar_search("remote", prior) is not None


def test_similar_search_allows_genuinely_different_topic():
    prior = [("vacation leave", '{"matches": [{"filename": "annual_leave.md"}]}')]
    assert _find_similar_search("expense claims", prior) is None


def test_safe_tool_node_blocks_reworded_search_in_turn():
    state = {
        "messages": [
            HumanMessage(content="Tell me our remote work rule"),
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "call_1", "name": "search_notes", "args": {"query": "remote work"}}
                ],
            ),
            ToolMessage(
                content='{"matches": [{"filename": "work_from_home.md", "text": "3 days"}]}',
                tool_call_id="call_1",
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_2",
                        "name": "search_notes",
                        "args": {"query": "remote work guidelines"},
                    }
                ],
            ),
        ]
    }
    with patch("agent.graph.execute_tool_call") as mock_exec:
        out = safe_tool_node(state)
    mock_exec.assert_not_called()
    assert "closely related search already ran" in out["messages"][0].content.lower()


def test_cap_limit_blocks_execution_and_disables_tools_for_final_answer():
    from agent.graph import MAX_TOOL_CALLS, call_model

    msgs = [HumanMessage(content="Search workflow and fetch issue #4")]
    for idx in range(MAX_TOOL_CALLS):
        cid = f"c_{idx}"
        tc = {"id": cid, "name": "search_notes", "args": {"query": f"q{idx}"}}
        msgs.append(AIMessage(content="", tool_calls=[tc]))
        msgs.append(ToolMessage(content="workflow rule", tool_call_id=cid))

    # 1. safe_tool_node blocks tool call past budget and names the unfinished tool
    over_tc = {"id": "c_over", "name": "get_issue", "args": {"repo": "o/r", "issue_number": 4}}
    over_cap_state = {"messages": msgs + [AIMessage(content="", tool_calls=[over_tc])]}
    with patch("agent.graph.execute_tool_call") as mock_exec:
        node_out = safe_tool_node(over_cap_state)
    mock_exec.assert_not_called()
    assert "get_issue" in node_out["messages"][0].content
    assert "could not be completed" in node_out["messages"][0].content.lower()

    # 2. call_model switches to unbound llm (tools off) with synthesis guidance
    with patch("agent.graph.llm") as mock_llm, patch("agent.graph.model_with_tools") as mock_tools:
        mock_llm.invoke.return_value = AIMessage(
            content="I found X, but couldn't complete get_issue."
        )
        out = call_model({"messages": msgs}, config={"configurable": {"user_id": "u1"}})
    mock_tools.invoke.assert_not_called()
    mock_llm.invoke.assert_called_once()
    assert "found X" in out["messages"][0].content


def test_annual_leave_does_not_block_sick_leave():
    prior = [("annual leave policy", '{"matches": [{"filename": "annual_leave.md"}]}')]
    assert _find_similar_search("sick leave policy", prior) is None
    assert _find_similar_search("how do we do annual leave rules", prior) is not None


def test_sixty_percent_shorter_query_blocks_repeat_paternity_search():
    prior = [("paternity leave paid days", "No matching notes found")]
    assert _find_similar_search("paternity leave policy", prior) is not None
    assert _find_similar_search("paternity leave duration", prior) is not None
    assert _find_similar_search("pet bereavement leave", prior) is None


def test_blocked_repeats_do_not_consume_5_call_budget():
    from agent.graph import MAX_TOOL_CALLS

    # 1 real search + 5 blocked repeat notices -> total executed is still only 1 (< 5)
    msgs = [HumanMessage(content="Find policy and fetch issue #4")]
    msgs.append(
        AIMessage(
            content="",
            tool_calls=[{"id": "real_1", "name": "search_notes", "args": {"query": "workflow"}}],
        )
    )
    msgs.append(
        ToolMessage(
            content='{"matches": [{"filename": "github_workflow.md"}]}', tool_call_id="real_1"
        )
    )

    for idx in range(MAX_TOOL_CALLS):
        bid = f"blk_{idx}"
        tc_blk = {"id": bid, "name": "search_notes", "args": {"query": "workflow policy"}}
        msgs.append(AIMessage(content="", tool_calls=[tc_blk]))
        msgs.append(
            ToolMessage(content="Notice: A closely related search already ran.", tool_call_id=bid)
        )

    tc_real = {"id": "real_2", "name": "get_issue", "args": {"repo": "o/r", "issue_number": 4}}
    msgs.append(AIMessage(content="", tool_calls=[tc_real]))
    with patch("agent.graph.execute_tool_call", return_value="Issue #4 details") as mock_exec:
        out = safe_tool_node({"messages": msgs})
    mock_exec.assert_called_once_with("get_issue", {"repo": "o/r", "issue_number": 4})
    assert out["messages"][0].content == "Issue #4 details"
