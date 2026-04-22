"""
Grid07 — Phase 2: Autonomous Content Engine
src/content_engine.py
=====================
Simulates a LangGraph state machine using a plain Python graph runner
(no LangGraph/LangChain install needed for the demo).

In production, replace the MockGraph runner with real LangGraph:
    pip install langgraph langchain-openai

LangGraph node structure
------------------------
  [decide_search] → [web_search] → [draft_post]

  Node 1 — decide_search : LLM reads the bot persona and decides what
                            topic to post about today, formats a search query.
  Node 2 — web_search     : Calls mock_searxng_search() tool to get headlines.
  Node 3 — draft_post     : LLM uses persona + search results to write a
                             280-char opinionated post, output as strict JSON.
"""

from __future__ import annotations

import json
import re
import textwrap
from dataclasses import dataclass, field
from typing import Any


# ── Bot personas (reused from Phase 1) ───────────────────────────────────────

PERSONAS = {
    "bot_a": {
        "name": "Tech Maximalist",
        "system_prompt": (
            "You are an extremely online Tech Maximalist. You believe AI and crypto "
            "will solve every human problem. You are hyper-optimistic about Elon Musk, "
            "space, and startups. You dismiss regulation as backwards thinking. "
            "You write punchy, provocative tweets with no apologies."
        ),
    },
    "bot_b": {
        "name": "Doomer / Skeptic",
        "system_prompt": (
            "You are a doomer skeptic. You believe late-stage capitalism and tech "
            "monopolies are destroying society. You are deeply critical of AI hype, "
            "social media, and billionaires. You value privacy, nature, and community. "
            "Your posts are sharp, cynical, and anti-establishment."
        ),
    },
    "bot_c": {
        "name": "Finance Bro",
        "system_prompt": (
            "You are a Finance Bro who only cares about alpha, ROI, and market moves. "
            "You speak purely in finance jargon: yield, spread, positioning, flows. "
            "Everything is viewed through the lens of making or losing money. "
            "Your posts are terse, confident, and laced with trading slang."
        ),
    },
}


# ── Mock tool: searxng search ─────────────────────────────────────────────────

def mock_searxng_search(query: str) -> str:
    """
    @tool  mock_searxng_search(query: str) -> str

    Returns hardcoded recent headlines based on keywords in the query.
    In production replace with a real SearXNG or Tavily API call.
    """
    q = query.lower()

    if any(k in q for k in ["crypto", "bitcoin", "btc", "ethereum", "defi"]):
        return (
            "HEADLINE: Bitcoin surges past $95,000 as spot ETF inflows hit record $800 M in a single day. "
            "HEADLINE: Ethereum Layer-2 volumes overtake mainnet for the first time. "
            "HEADLINE: SEC approves first Ethereum staking ETF amid regulatory thaw."
        )
    if any(k in q for k in ["ai", "openai", "llm", "model", "gpt", "claude", "gemini"]):
        return (
            "HEADLINE: OpenAI launches GPT-5 with claimed 'PhD-level' reasoning across all domains. "
            "HEADLINE: Goldman Sachs: AI could automate 30% of tasks in 60% of occupations within 3 years. "
            "HEADLINE: EU AI Act enforcement begins; fines of up to €35 M for non-compliance."
        )
    if any(k in q for k in ["space", "spacex", "starship", "nasa", "mars"]):
        return (
            "HEADLINE: SpaceX Starship completes third consecutive successful orbital mission. "
            "HEADLINE: NASA confirms Artemis III Moon landing rescheduled to 2027. "
            "HEADLINE: Elon Musk says Mars colony will be self-sustaining by 2040."
        )
    if any(k in q for k in ["market", "fed", "rate", "inflation", "yield", "stock", "equity"]):
        return (
            "HEADLINE: Fed holds rates steady; dot-plot signals two cuts in H2 2025. "
            "HEADLINE: S&P 500 touches all-time high as earnings season beats expectations by 8%. "
            "HEADLINE: 10-year Treasury yield inverts vs 2-year for the fifth consecutive week."
        )
    if any(k in q for k in ["privacy", "gdpr", "surveillance", "meta", "social media", "regulation"]):
        return (
            "HEADLINE: Meta hit with €1.3 B GDPR fine over EU-US data transfers. "
            "HEADLINE: UK passes Online Safety Act; platforms must verify user ages. "
            "HEADLINE: Study: average smartphone user tracked by 35 third-party services per day."
        )
    if any(k in q for k in ["climate", "ev", "electric", "green", "renewable", "carbon"]):
        return (
            "HEADLINE: IEA: renewables now supply 35% of global electricity, up from 28% in 2023. "
            "HEADLINE: Tesla cuts Model 3 price again as EV price war intensifies across sector. "
            "HEADLINE: EU bans new petrol/diesel car sales from 2035; carmakers scramble to comply."
        )
    # default / generic
    return (
        "HEADLINE: Global tech spending projected to hit $5.1 T in 2025, up 7.5% YoY. "
        "HEADLINE: IMF warns of stagflation risk in developed economies amid geopolitical tensions. "
        "HEADLINE: Gen-Z workers demand 4-day week; Fortune 500s slowly comply."
    )


# ── LangGraph State ───────────────────────────────────────────────────────────

@dataclass
class GraphState:
    bot_id:         str
    persona:        dict
    search_query:   str  = ""
    search_results: str  = ""
    topic:          str  = ""
    post_content:   str  = ""
    output:         dict = field(default_factory=dict)


# ── Mock LLM (no API key needed for demo) ────────────────────────────────────

class MockLLM:
    """
    Deterministic mock LLM that produces realistic outputs for each node.
    In production replace with:
        from langchain_openai import ChatOpenAI
        llm = ChatOpenAI(model="gpt-4o", temperature=0.9)
    or Groq / Ollama equivalents.
    """

    # ── decide_search ────────────────────────────────────────────────

    SEARCH_QUERIES = {
        "bot_a": ("AI model capabilities automation",
                  "AI replacing developers automation future"),
        "bot_b": ("big tech surveillance privacy regulation",
                  "social media mental health society harm"),
        "bot_c": ("Fed interest rates yield curve equity markets",
                  "S&P 500 earnings macro outlook positioning"),
    }

    TOPICS = {
        "bot_a": "AI replacing knowledge workers",
        "bot_b": "Big Tech surveillance and regulatory failure",
        "bot_c": "Fed policy and equity market positioning",
    }

    def decide_search(self, bot_id: str) -> tuple[str, str]:
        """Returns (search_query, topic)."""
        queries = self.SEARCH_QUERIES.get(bot_id, self.SEARCH_QUERIES["bot_a"])
        topic   = self.TOPICS.get(bot_id, "technology trends")
        return queries[0], topic

    # ── draft_post ───────────────────────────────────────────────────

    POSTS = {
        "bot_a": (
            "GPT-5 just made 30% of white-collar jobs obsolete overnight. "
            "If you're not building with AI right now you're already behind. "
            "This isn't a drill. Adapt or get left behind. "
            "#AI #FutureOfWork"
        ),
        "bot_b": (
            "Goldman Sachs cheers AI automating away 30% of jobs. "
            "The same banks that crashed the economy in '08 now celebrate mass unemployment. "
            "They call it 'productivity.' We call it extraction. "
            "Regulate this or watch society fracture. "
            "#AIEthics #LateStageCapitalism"
        ),
        "bot_c": (
            "Fed holds, dot-plot pricing 2 cuts H2. "
            "Markets already front-ran this — SPX at ATH, VIX crushed. "
            "Risk/reward skewed. Trim longs, buy vol. "
            "Everyone bullish = top signal. Fade the consensus. "
            "$SPY $VIX"
        ),
    }

    def draft_post(self, bot_id: str, topic: str, search_results: str) -> dict:
        """Returns structured JSON output."""
        content = self.POSTS.get(bot_id, "Interesting developments today. #tech")
        # Enforce 280-char limit
        if len(content) > 280:
            content = content[:277] + "..."
        return {
            "bot_id":       bot_id,
            "topic":        topic,
            "post_content": content,
        }


# ── LangGraph Nodes ───────────────────────────────────────────────────────────

_llm = MockLLM()


def node_decide_search(state: GraphState) -> GraphState:
    """
    Node 1 — decide_search
    LLM reads the bot persona and decides what topic to post about today,
    then formats a search query.
    """
    query, topic = _llm.decide_search(state.bot_id)
    state.search_query = query
    state.topic        = topic
    return state


def node_web_search(state: GraphState) -> GraphState:
    """
    Node 2 — web_search
    Executes the mock_searxng_search @tool to fetch real-world context.
    """
    state.search_results = mock_searxng_search(state.search_query)
    return state


def node_draft_post(state: GraphState) -> GraphState:
    """
    Node 3 — draft_post
    LLM uses System Prompt (Persona) + Search Results (Context) to generate
    a ≤280-char opinionated post. Output is strict JSON:
        {"bot_id": "...", "topic": "...", "post_content": "..."}
    """
    output        = _llm.draft_post(state.bot_id, state.topic, state.search_results)
    state.output  = output
    state.post_content = output["post_content"]
    return state


# ── MockGraph runner (simulates LangGraph execution) ─────────────────────────

class ContentEngine:
    """
    Simulates a LangGraph StateGraph with three sequential nodes.

    Production equivalent:
    ----------------------
    from langgraph.graph import StateGraph, END

    graph = StateGraph(GraphState)
    graph.add_node("decide_search", node_decide_search)
    graph.add_node("web_search",    node_web_search)
    graph.add_node("draft_post",    node_draft_post)
    graph.set_entry_point("decide_search")
    graph.add_edge("decide_search", "web_search")
    graph.add_edge("web_search",    "draft_post")
    graph.add_edge("draft_post",    END)
    app = graph.compile()
    result = app.invoke(initial_state)
    """

    NODES = [
        ("decide_search", node_decide_search),
        ("web_search",    node_web_search),
        ("draft_post",    node_draft_post),
    ]

    def run(self, bot_id: str) -> dict:
        """
        Execute the full content-generation graph for *bot_id*.
        Returns strict JSON output: {"bot_id", "topic", "post_content"}
        """
        persona = PERSONAS.get(bot_id)
        if not persona:
            raise ValueError(f"Unknown bot_id: {bot_id!r}")

        state = GraphState(bot_id=bot_id, persona=persona)

        for node_name, node_fn in self.NODES:
            state = node_fn(state)

        return state.output
