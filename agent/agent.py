"""Insight Engine — Claude-powered data analyst agent."""
import json
import os
import uuid
from dataclasses import dataclass, field
from typing import Generator

import anthropic
from loguru import logger

from agent.tools import TOOL_SCHEMAS, dispatch_tool
from warehouse.db import get_connection

SYSTEM_PROMPT = """You are Insight Engine, an expert AI data analyst with direct access to a
financial & social media intelligence warehouse. You can query live stock prices,
news sentiment, Reddit activity, anomaly events, and price forecasts.

Guidelines:
- Always ground your answers in data — call tools before drawing conclusions.
- When showing numbers, be precise. Include time ranges in your answers.
- For trend questions, fetch the data and generate a chart.
- When anomalies are detected, explain the likely cause using news/Reddit sentiment.
- Be concise but thorough. Lead with the key insight, then support with data.
- Available tickers: AAPL, MSFT, GOOGL, AMZN, NVDA, TSLA, META (and any others ingested).
"""

MODEL = "claude-opus-4-6"
MAX_TOKENS = 4096


@dataclass
class Message:
    role: str
    content: str | list


@dataclass
class ConversationSession:
    session_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    history: list[dict] = field(default_factory=list)


def _persist_message(session_id: str, role: str, content: str, tool_calls: list | None = None):
    with get_connection() as con:
        con.execute("""
            INSERT INTO agent_conversations (id, session_id, role, content, tool_calls)
            VALUES (?, ?, ?, ?, ?)
        """, [
            str(uuid.uuid4()), session_id, role,
            content if isinstance(content, str) else json.dumps(content),
            json.dumps(tool_calls) if tool_calls else None,
        ])
        con.commit()


def chat(
    user_message: str,
    session: ConversationSession,
    stream: bool = False,
) -> Generator[str, None, None] | str:
    """Send a user message, execute any tool calls, and return the assistant reply."""
    client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

    session.history.append({"role": "user", "content": user_message})
    _persist_message(session.session_id, "user", user_message)

    charts = []  # collect chart JSON for the UI

    while True:
        response = client.messages.create(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            system=SYSTEM_PROMPT,
            tools=TOOL_SCHEMAS,
            messages=session.history,
        )

        # Collect text & tool_use blocks
        tool_uses = []
        text_parts = []

        for block in response.content:
            if block.type == "text":
                text_parts.append(block.text)
            elif block.type == "tool_use":
                tool_uses.append(block)

        # Add assistant turn to history
        session.history.append({"role": "assistant", "content": response.content})

        if response.stop_reason == "end_turn" or not tool_uses:
            # Final text response
            final_text = " ".join(text_parts)
            _persist_message(session.session_id, "assistant", final_text)
            return final_text, charts

        # Execute tools and feed results back
        tool_results = []
        for tool_use in tool_uses:
            logger.info(f"Tool call: {tool_use.name}({tool_use.input})")
            result_str = dispatch_tool(tool_use.name, tool_use.input)

            # Capture chart JSON separately so UI can render it
            try:
                result_obj = json.loads(result_str)
                if "chart_json" in result_obj:
                    charts.append(result_obj["chart_json"])
            except Exception:
                pass

            tool_results.append({
                "type": "tool_result",
                "tool_use_id": tool_use.id,
                "content": result_str,
            })

        session.history.append({"role": "user", "content": tool_results})


def run_cli():
    """Simple terminal chat loop for testing the agent without the dashboard."""
    from dotenv import load_dotenv
    load_dotenv()

    session = ConversationSession()
    print("Insight Engine Agent  (type 'exit' to quit)\n")

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in ("exit", "quit"):
            break
        if not user_input:
            continue

        reply, charts = chat(user_input, session)
        print(f"\nInsight Engine: {reply}\n")
        if charts:
            print(f"[{len(charts)} chart(s) generated — visible in the dashboard]\n")


if __name__ == "__main__":
    run_cli()
