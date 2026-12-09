# backend/agents.py - specialist agents and the router that picks one
"""
An agent is a topic specialist: its own set of documents and its own
instructions to the LLM. Agents are configured in agents.json (AGENTS_FILE
to change it):

    {"id", "name", "description", "instructions", "documents": [filename globs]}

A document belongs to an agent when its filename matches one of the agent's
globs, or when an admin assigned it explicitly (meta "agent"). The built-in
"general" agent searches every document.

Routing a question (no extra LLM call, so it is fast and deterministic):
  1. Retrieve over ALL documents (hybrid search + rerank).
  2. Each agent gets votes from the top hits that belong to it, weighted by rank.
  3. The agent's description is compared to the question with the embedding
     model; this breaks ties and decides when nothing was retrieved.
  4. The best agent wins if it is clearly ahead; otherwise "general".
Every number is recorded in the trace, so routing is never a black box.
"""
import fnmatch
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

GENERAL = "general"
MIN_DESCRIPTION_SIMILARITY = 0.30   # below this, the description alone does not pick an agent
# Votes are 1.0/rank over the top-5 hits, so a single rank-1 keyword hit is 1.0
# and a rank-2 hit is 0.5. Require real agreement: at least a full vote AND a
# majority of the total, otherwise route to GENERAL.
MIN_ROUTE_VOTES = 1.0


@dataclass
class Agent:
    id: str
    name: str
    description: str = ""
    instructions: str = ""
    documents: list[str] = field(default_factory=list)

    def owns(self, meta: dict) -> bool:
        if self.id == GENERAL:
            return True
        assigned = meta.get("agent") or (meta.get("custom_metadata") or {}).get("agent")
        if assigned:
            return assigned == self.id
        name = str(meta.get("filename") or meta.get("file") or "").lower()
        return any(fnmatch.fnmatch(name, pattern.lower()) for pattern in self.documents)


GENERAL_AGENT = Agent(
    id=GENERAL, name="General",
    description="Any question; searches every uploaded document.",
    instructions="You are a retrieval-augmented assistant.",
)


def load_agents(path: str | None = None) -> dict[str, Agent]:
    path = path or os.getenv("AGENTS_FILE", "agents.json")
    agents = {GENERAL: GENERAL_AGENT}
    file = Path(path)
    if not file.is_absolute() and not file.exists():
        file = Path(__file__).resolve().parent.parent / path   # repo root, when run from elsewhere
    if file.exists():
        for item in json.loads(file.read_text(encoding="utf-8")):
            agent = Agent(**{k: item[k] for k in Agent.__dataclass_fields__ if k in item})
            agents[agent.id] = agent
    return agents


def documents_of(agent: Agent, documents: dict[str, dict]) -> set[str]:
    """IDs of the uploaded documents this agent may search."""
    return {doc_id for doc_id, meta in documents.items() if agent.owns(meta)}


def agent_of_document(meta: dict, agents: dict[str, Agent]) -> str:
    for agent in agents.values():
        if agent.id != GENERAL and agent.owns(meta):
            return agent.id
    return GENERAL


def route(hits: list[dict], description_similarity: dict[str, float],
          agents: dict[str, Agent], documents: dict[str, dict]) -> tuple[str, dict]:
    """Pick an agent from retrieval hits (best first) and description similarity.
    Returns (agent_id, scores) where scores explains the decision."""
    votes = {a: 0.0 for a in agents if a != GENERAL}
    for rank, h in enumerate(hits[:5], 1):
        meta = documents.get(h["meta"].get("doc_id"), h["meta"])
        owner = agent_of_document(meta, agents)
        if owner != GENERAL:
            votes[owner] += 1.0 / rank
    scores = {a: {"votes": round(votes[a], 3), "similarity": round(description_similarity.get(a, 0.0), 3)}
              for a in votes}
    if not votes:
        return GENERAL, scores

    ranked = sorted(votes, key=lambda a: (votes[a], description_similarity.get(a, 0.0)), reverse=True)
    best = ranked[0]
    if votes[best] > 0:
        runner_up = votes[ranked[1]] if len(ranked) > 1 else 0.0
        # Clearly ahead: at least a full vote, more than half of the total vote
        # weight, and ahead of the runner-up. A single weak keyword hit
        # (e.g. one chunk sharing one word) is not enough to pick a specialist.
        if (votes[best] >= MIN_ROUTE_VOTES and votes[best] > runner_up
                and votes[best] >= 0.5 * sum(votes.values())):
            return best, scores
        return GENERAL, scores
    best_sim = max(votes, key=lambda a: description_similarity.get(a, 0.0))
    if description_similarity.get(best_sim, 0.0) >= MIN_DESCRIPTION_SIMILARITY:
        return best_sim, scores
    return GENERAL, scores
