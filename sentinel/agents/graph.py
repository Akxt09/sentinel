"""LangGraph investigation state machine.

    planner -> evidence -> policy_rag -> narrative -> critic
                                             ^           |
                                             +-- retry --+   (self-correction)
                                                         |
                                                  [INTERRUPT]
                                                         |
                                                  human_review -> END

The graph is compiled with a checkpointer and an interrupt *before* the
``human_review`` node: no investigation can reach a terminal disposition
(SAR filed / closed) without an explicit human decision — the
human-in-the-loop control regulators expect. Each investigation runs on
its own thread_id, so paused investigations are resumable and the full
state history is auditable.
"""

from __future__ import annotations

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph

from sentinel.agents.llm import get_llm
from sentinel.agents.nodes import InvestigationNodes
from sentinel.agents.state import InvestigationState
from sentinel.agents.tools import InvestigationTools
from sentinel.config import settings
from sentinel.detection.pipeline import DetectionResult
from sentinel.rag.retriever import PolicyRetriever


def _route_after_critic(state: InvestigationState) -> str:
    if state.get("critic_passed"):
        return "human_review"
    # One extra attempt beyond max_critic_retries: the deterministic
    # fallback engine (see nodes.narrative). Beyond that, surface as-is.
    if state.get("narrative_attempts", 0) <= settings.max_critic_retries:
        return "narrative"
    return "human_review"


class InvestigationEngine:
    """Facade the API layer talks to: run, pause, resume, serialize."""

    def __init__(
        self,
        detection: DetectionResult,
        retriever: PolicyRetriever | None = None,
        llm=None,
    ):
        self.detection = detection
        self.tools = InvestigationTools(detection)
        self.retriever = retriever or PolicyRetriever()
        self.llm = llm if llm is not None else get_llm()
        nodes = InvestigationNodes(self.tools, self.retriever, self.llm)

        g = StateGraph(InvestigationState)
        g.add_node("planner", nodes.planner)
        g.add_node("evidence", nodes.evidence)
        g.add_node("policy_rag", nodes.policy_rag)
        g.add_node("narrative", nodes.narrative)
        g.add_node("critic", nodes.critic)
        g.add_node("human_review", nodes.human_review)

        g.set_entry_point("planner")
        g.add_edge("planner", "evidence")
        g.add_edge("evidence", "policy_rag")
        g.add_edge("policy_rag", "narrative")
        g.add_edge("narrative", "critic")
        g.add_conditional_edges(
            "critic",
            _route_after_critic,
            {"narrative": "narrative", "human_review": "human_review"},
        )
        g.add_edge("human_review", END)

        self.checkpointer = MemorySaver()
        self.graph = g.compile(
            checkpointer=self.checkpointer,
            interrupt_before=["human_review"],
        )

    # ----------------------------------------------------------------- run
    def investigate(self, alert: dict) -> dict:
        """Run an investigation until the human-review interrupt."""
        investigation_id = f"INV-{alert['alert_id']}"
        config = {"configurable": {"thread_id": investigation_id}}
        initial: InvestigationState = {
            "investigation_id": investigation_id,
            "alert": alert,
            "narrative_attempts": 0,
            "status": "investigating",
            "audit_log": [],
        }
        state = self.graph.invoke(initial, config)
        return self._record(investigation_id, state)

    # -------------------------------------------------------------- resume
    def decide(
        self, investigation_id: str, action: str, note: str = "", analyst: str = "analyst"
    ) -> dict | None:
        """Apply a human decision and resume the paused graph.

        Returns the final record, or ``None`` if no paused thread exists
        (e.g. after a process restart — caller falls back to stored JSON).
        """
        config = {"configurable": {"thread_id": investigation_id}}
        try:
            snapshot = self.graph.get_state(config)
        except Exception:
            return None
        if not snapshot or not snapshot.next:
            return None
        self.graph.update_state(
            config,
            {"human_decision": {"action": action, "note": note, "analyst": analyst}},
        )
        state = self.graph.invoke(None, config)
        return self._record(investigation_id, state)

    # ----------------------------------------------------------- serialize
    def _record(self, investigation_id: str, state: dict) -> dict:
        return {
            "investigation_id": investigation_id,
            "alert_id": state["alert"]["alert_id"],
            "alert": state["alert"],
            "status": state.get("status", "pending_review"),
            "plan": state.get("plan", []),
            "evidence": state.get("evidence", {}),
            "retrieved_chunks": state.get("retrieved_chunks", []),
            "narrative": state.get("narrative", ""),
            "narrative_engine": state.get("narrative_engine", ""),
            "narrative_attempts": state.get("narrative_attempts", 0),
            "critic_report": state.get("critic_report", {}),
            "human_decision": state.get("human_decision", {}),
            "llm_usage": state.get("llm_usage", {}),
            "audit_log": state.get("audit_log", []),
        }
