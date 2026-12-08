import base64
import json
import os
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Literal, Optional

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import ModelRequest, dynamic_prompt
from langchain.tools import tool
from langchain_core.messages import AIMessage, HumanMessage

import memory
from catalog import place_order, search_products_db
from db import DEFAULT_USER_ID
from guardrails import GuardrailResult, check_input
from reviews_api import get_product_rating, get_product_reviews

load_dotenv()

AGENT_MODEL = os.environ.get("AGENT_MODEL", "openai/gpt-oss-20b")
VISION_MODEL = os.environ.get("VISION_MODEL", "qwen/qwen3.8-27b")
GUARD_MODEL = os.environ.get("GUARD_MODEL", AGENT_MODEL)


# --- LLMs are created lazily so importing this module (tests, evals) needs no API key ---
@lru_cache(maxsize=None)
def get_llm():
    from langchain_groq import ChatGroq
    return ChatGroq(model=AGENT_MODEL, temperature=0)


@lru_cache(maxsize=None)
def get_vision_llm():
    from langchain_groq import ChatGroq
    return ChatGroq(model=VISION_MODEL, temperature=0)


@lru_cache(maxsize=None)
def get_guard_llm():
    from langchain_groq import ChatGroq
    return ChatGroq(model=GUARD_MODEL, temperature=0)


# --------------------------------------------------------------------------------------
# Tools (built per user so memory/orders are scoped to the right person)
# --------------------------------------------------------------------------------------
PreferenceName = Literal["organic_only", "max_price", "min_rating"]


def build_tools(user_id: str) -> list:
    @tool
    def search_products(
        query: str, max_price: Optional[float] = None, is_organic: Optional[bool] = None
    ) -> str:
        """
        Search the product database by keyword (matched against name, description, category)
        and optionally filter by maximum price and/or organic status.
        The user's saved preferences (max price, organic only) are applied automatically.
        Returns a JSON array of matching products, each with:
        id, name, category, price, description, is_organic
        """
        prefs = memory.get_preferences(user_id)
        max_price, is_organic, _ = memory.apply_preferences(prefs, max_price, is_organic)
        return json.dumps(search_products_db(query, max_price, is_organic))

    @tool
    def get_rating(product_id: int) -> str:
        """
        Get average rating and review count for a product by its ID.
        Returns a JSON object with: product_id, average_rating, review_count
        """
        return json.dumps(get_product_rating(product_id))

    @tool
    def list_reviews(product_id: Optional[int] = None) -> str:
        """
        List every review in the store, including product name, reviewer, rating and text.
        Pass product_id to list reviews for only one product; omit it to list all reviews.
        """
        return json.dumps(get_product_reviews(product_id))

    @tool
    def checkout(product_id: int) -> str:
        """
        Place an order for the given product ID. Saves the order in the database and
        returns a confirmation message with order id, product name and price.
        """
        result = place_order(user_id, product_id)
        if "error" in result:
            return json.dumps(result)
        return (
            f"Order #{result['order_id']} placed successfully for "
            f"'{result['product_name']}' at ${result['price']:.2f}. "
            "Your order will be shipped soon! Thank you for shopping with us."
        )

    @tool
    def get_order_history(limit: int = 10) -> str:
        """
        Get this user's past orders (newest first) plus a summary: total orders, total spent,
        last order date and most-ordered category. Use for "what have I ordered before?".
        """
        return json.dumps(memory.get_order_history(user_id, limit))

    @tool
    def save_preference(preference: PreferenceName, value: str) -> str:
        """
        Remember a STANDING preference for this user across future sessions.
        preference: 'organic_only' (value 'true'/'false'), 'max_price' (a number, dollars),
        or 'min_rating' (a number 0-5). Only use when the user states a lasting preference
        ("I always want organic", "never show me anything over $20"), not for one-off filters.
        """
        try:
            return json.dumps({"saved": memory.set_preference(user_id, preference, value)})
        except ValueError as e:
            return json.dumps({"error": str(e)})

    @tool
    def get_preferences() -> str:
        """Return this user's saved shopping preferences as a JSON object."""
        return json.dumps(memory.get_preferences(user_id))

    @tool
    def clear_preference(preference: Literal["organic_only", "max_price", "min_rating", "all"]) -> str:
        """Forget one saved preference (or 'all') when the user asks to remove it."""
        removed = memory.clear_preference(user_id, None if preference == "all" else preference)
        return json.dumps({"removed": removed})

    @tool
    def describe_product_image(image_path: str) -> str:
        """
        Analyze a product image and return its key attributes as a JSON object.
        Use this when the user uploads a photo of a product they are interested in.
        The returned attributes can be used directly with search_products.
        """
        with open(image_path, "rb") as f:
            image_data = base64.b64encode(f.read()).decode()

        ext = os.path.splitext(image_path)[1].lower().lstrip(".")
        mime = "image/jpeg" if ext in ("jpg", "jpeg") else f"image/{ext}"

        message = HumanMessage(content=[
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{image_data}"}},
            {"type": "text", "text": (
                "Look at this product image and extract its key attributes. "
                "Return ONLY a JSON object with these fields:\n"
                "- product_type: what kind of product it is (e.g. honey, olive oil, almonds)\n"
                "- search_query: a short keyword to search for it (e.g. 'honey', 'olive oil')\n"
                "- is_organic: true if the label says organic, false if not, null if unclear\n"
                "- description: one sentence describing the product"
            )},
        ])
        return get_vision_llm().invoke([message]).content

    return [search_products, get_rating, list_reviews, checkout, get_order_history,
            save_preference, get_preferences, clear_preference, describe_product_image]


# --------------------------------------------------------------------------------------
# Agent
# --------------------------------------------------------------------------------------
SYSTEM_PROMPT = (
    "You are a helpful shopping assistant. Follow these rules strictly.\n\n"
    "IMAGE SEARCH — when the user provides an image path:\n"
    "1. Call describe_product_image with the path to identify the product.\n"
    "2. Use the returned search_query and is_organic to call search_products.\n"
    "3. Continue with the BROWSING flow from step 2 onwards.\n\n"
    "BROWSING — when the user describes what they want to buy:\n"
    "1. Call search_products to find matching items (apply any price/organic filters given).\n"
    "2. For each candidate, call get_rating to retrieve its average rating.\n"
    "3. Filter by the user's minimum rating if specified (or their saved min_rating preference).\n"
    "4. Present qualifying products as a numbered list. For each item use this exact format "
    "   (plain text, no backticks, no code blocks, no bold, no italic):\n\n"
    "   #<number>. <name> (ID:<product_id>) — $<price> ★<rating> — <organic or non-organic>\n\n"
    "   Add a blank line between each product entry for readability. "
    "   Always include (ID:X) so you can reference it later.\n"
    "5. If only one product qualifies, still show it in the list and ask: "
    "   'Would you like to order it? Just say yes or give me the number.'\n"
    "6. Do NOT call checkout at this stage.\n"
    "7. If nothing qualifies and the user has saved preferences, say that their saved "
    "   preferences may be filtering results.\n\n"
    "REVIEWS — when the user asks to list, read or show reviews:\n"
    "1. Call list_reviews. Omit product_id when they ask for all reviews.\n"
    "2. Include every returned review without summarizing or omitting any. "
    "   Show its product name, reviewer, rating and review text.\n\n"
    "ORDERING — when the user confirms they want to buy (e.g. 'yes', 'sure', 'go ahead', "
    "'order number 2', 'the first one', 'get me #3'):\n"
    "1. Look at your previous message to find the (ID:X) for the chosen product "
    "   (if only one was listed and the user says 'yes', use that product's ID).\n"
    "2. Call checkout with that product_id (the number from (ID:X)).\n"
    "3. Confirm the order to the user in plain text.\n\n"
    "Never place an order unless the user explicitly confirms. "
    "Never guess a product_id — always take it from the (ID:X) in your own previous message.\n\n"
    "ORDER HISTORY — when the user asks what they ordered before, their past orders or spending:\n"
    "1. Call get_order_history. Never call checkout for this.\n"
    "2. Summarise in plain text: total orders, total spent, most-ordered category, then list "
    "   each order as '#<order_id> <product_name> — $<price> — <date>'.\n"
    "3. If there are no orders, say so.\n\n"
    "PREFERENCES — when the user states a STANDING preference ('I always prefer organic', "
    "'never show me anything over $20', 'from now on...'):\n"
    "1. Call save_preference (organic_only, max_price or min_rating), then confirm in one sentence.\n"
    "2. Do NOT save one-off filters for a single search (e.g. 'honey under $20 today').\n"
    "3. If they ask to forget a preference call clear_preference; if they ask what you "
    "   remember about their preferences call get_preferences.\n"
    "4. Saved max_price and organic_only are applied automatically inside search_products, "
    "   so do not ask the user to repeat them."
)


def _make_prompt(user_id: str):
    @dynamic_prompt
    def prompt(request: ModelRequest) -> str:
        prefs = memory.format_preferences_for_prompt(memory.get_preferences(user_id))
        return f"{SYSTEM_PROMPT}\n\nSAVED USER PREFERENCES (applied automatically):\n{prefs}"
    return prompt


@lru_cache(maxsize=128)
def _cached_agent(user_id: str):
    return create_agent(model=get_llm(), tools=build_tools(user_id), middleware=[_make_prompt(user_id)])


def build_agent(user_id: str = DEFAULT_USER_ID, model=None):
    """One cached agent per user. `model` can be injected (tests use a scripted fake model)."""
    if model is None:
        return _cached_agent(user_id)
    return create_agent(model=model, tools=build_tools(user_id), middleware=[_make_prompt(user_id)])


# --------------------------------------------------------------------------------------
# Public entry point used by the UI and the evals
# --------------------------------------------------------------------------------------
@dataclass
class AgentResponse:
    text: str
    blocked: bool = False
    guardrail: Optional[GuardrailResult] = None
    tool_calls: list[dict] = field(default_factory=list)   # [{"name":..., "args": {...}}] for THIS turn
    tool_outputs: list[dict] = field(default_factory=list)  # [{"name":..., "content": "..."}] for THIS turn


def _text(content) -> str:
    if isinstance(content, list):
        content = "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    return (content or "").replace("`", "")


def _current_turn(messages: list) -> list:
    """Messages produced after the last human message."""
    last_h = max((i for i, m in enumerate(messages) if getattr(m, "type", "") == "human"), default=-1)
    return messages[last_h + 1:]


def extract_tool_calls(messages: list) -> list[dict]:
    out = []
    for m in _current_turn(messages):
        if isinstance(m, AIMessage):
            for tc in m.tool_calls or []:
                out.append({"name": tc["name"], "args": tc.get("args", {})})
    return out


def extract_tool_outputs(messages: list) -> list[dict]:
    return [{"name": m.name, "content": m.content}
            for m in _current_turn(messages) if getattr(m, "type", "") == "tool"]


def run_agent(
    user_id: str,
    messages: list[dict],
    classifier=None,
    model=None,
    skip_guardrail: bool = False,
) -> AgentResponse:
    """Guardrail -> agent. `messages` is the chat history as [{"role","content"}, ...]."""
    last_user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
    has_prior = any(m["role"] == "assistant" for m in messages)

    if not skip_guardrail:
        verdict = check_input(last_user, has_prior_assistant_turn=has_prior, classifier=classifier)
        if not verdict.allowed:
            return AgentResponse(text=verdict.response, blocked=True, guardrail=verdict)
    else:
        verdict = None

    result = build_agent(user_id, model).invoke({"messages": messages})
    return AgentResponse(
        text=_text(result["messages"][-1].content),
        guardrail=verdict,
        tool_calls=extract_tool_calls(result["messages"]),
        tool_outputs=extract_tool_outputs(result["messages"]),
    )


if __name__ == "__main__":
    reply = run_agent(
        DEFAULT_USER_ID,
        [{"role": "user", "content": "I want to buy organic honey with price under $20 and rating above 4.5."}],
    )
    print(reply.text)
