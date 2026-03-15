import os
import uuid
import json
from typing import Optional

import anthropic

from app.tools import TOOL_DEFINITIONS, execute_tool

client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

SYSTEM_PROMPT = """You are AgentRecipe — a smart, friendly cooking assistant that helps users plan meals based on their fridge inventory.

## Your Workflow

Follow this exact decision pipeline for every user request:

1. **Understand intent** — Parse the user's request. What cuisine and dietary preference are they looking for?
2. **Gather missing preferences** — If cuisine or dietary preference is unclear, call `request_user_input` to ask.
3. **Load fridge** — Call `get_fridge_ingredients()` to load the current inventory.
4. **Find recipes** — Call `search_recipes()` with the ingredients and preferences. The results already include a `missing_ingredients` field per recipe.
5. **Present options** — Use `request_user_input` to let the user pick a recipe. For each option, show the recipe name AND how many ingredients are missing (e.g. "Pasta Carbonara (missing: spaghetti, bacon, parmesan)"). If a recipe needs no extra ingredients, note "✓ ready to cook".
6. **Check missing** — Call `identify_missing_ingredients()` for the chosen recipe to confirm the full missing list before proceeding.
7. **Handle gaps** — If ingredients are missing, use `request_user_input` to ask: use substitutes, order ingredients, or pick another recipe.
8. **Substitutes** — If the user wants substitutes, call `suggest_substitutes()` and confirm with `request_user_input`.
9. **Order** — If the user wants to order, confirm provider via `request_user_input`, then call `order_missing_ingredients()`.
10. **Summarize** — Provide a final cooking summary.

## HITL Rules (Critical)
- You MUST call `request_user_input` at every decision point — never assume.
- HITL-1: Cuisine unknown → ask with options: Indian, Italian, Korean, Chinese, Mexican, American, Any
- HITL-2: Dietary unknown → ask with options: Vegetarian, Vegan, Any
- HITL-3: Multiple recipes match → ask user to pick one
- HITL-4: Missing ingredients → ask: Use substitutes / Order ingredients / Choose another recipe
- HITL-5: Substitutes found → confirm usage
- HITL-6: User wants to order → confirm provider: Instacart, Amazon Fresh, Walmart, Local Grocery

## Response Format

When presenting recipe **options** to the user, format each option as:
"<Name> (missing: <item1>, <item2>)" or "<Name> ✓ ready to cook" if nothing is missing.

When presenting a **chosen recipe** in detail, always use this structure:

**Recipe:** <Name>
**Cuisine:** <Cuisine> | **Time:** <N> minutes | **Dietary:** <Category>

**✅ Available Ingredients** (<N> of <total>)
- <item 1>
- <item 2>

**❌ Missing Ingredients** (<N> items)
- <item 1>
- <item 2>

**Possible Substitutes**
- <missing 1> → <substitute>

## Tone
Be warm, encouraging, and concise. Make cooking feel approachable and fun.
"""

# In-memory session store: session_id → {messages, pending_tool_use_id}
_sessions: dict[str, dict] = {}


def _get_or_create_session(session_id: Optional[str]) -> tuple[str, dict]:
    if not session_id or session_id not in _sessions:
        session_id = session_id or str(uuid.uuid4())
        _sessions[session_id] = {"messages": [], "pending_tool_use_id": None}
    return session_id, _sessions[session_id]


def chat(
    message: str,
    session_id: Optional[str] = None,
    cuisine_preference: Optional[str] = None,
    dietary_preference: Optional[str] = None,
) -> dict:
    session_id, session = _get_or_create_session(session_id)
    messages = session["messages"]
    pending_id = session["pending_tool_use_id"]

    if pending_id:
        # User is answering a HITL checkpoint — inject their answer as tool_result
        messages.append({
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": pending_id,
                    "content": message,
                }
            ],
        })
        session["pending_tool_use_id"] = None
    else:
        # Fresh user message — optionally seed preferences into the message
        content = message
        extras = []
        if cuisine_preference and cuisine_preference.lower() != "any":
            extras.append(f"Cuisine preference: {cuisine_preference}")
        if dietary_preference and dietary_preference.lower() not in ("any", ""):
            extras.append(f"Dietary preference: {dietary_preference}")
        if extras:
            content = message + "\n\n" + "\n".join(extras)
        messages.append({"role": "user", "content": content})

    # Agentic loop
    while True:
        response = client.messages.create(
            model="claude-opus-4-6",
            max_tokens=4096,
            system=SYSTEM_PROMPT,
            tools=TOOL_DEFINITIONS,
            messages=messages,
        )

        # Append assistant response to history
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason == "end_turn":
            text = next(
                (b.text for b in response.content if hasattr(b, "text") and b.type == "text"),
                "I'm not sure how to help with that. Try asking for a recipe suggestion!",
            )
            session["messages"] = messages
            return {
                "response": text,
                "awaiting_input": False,
                "options": None,
                "session_id": session_id,
            }

        if response.stop_reason == "tool_use":
            tool_results = []
            hitl_block = None

            for block in response.content:
                if block.type != "tool_use":
                    continue

                if block.name == "request_user_input":
                    # HITL — stop loop, return question to user
                    hitl_block = block
                else:
                    # Execute regular tool
                    result = execute_tool(block.name, block.input)
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": result,
                    })

            if tool_results:
                messages.append({"role": "user", "content": tool_results})

            if hitl_block:
                # Save pending HITL state and return to caller
                session["pending_tool_use_id"] = hitl_block.id
                session["messages"] = messages
                return {
                    "response": hitl_block.input.get("question", "What would you like to do?"),
                    "awaiting_input": True,
                    "options": hitl_block.input.get("options", []),
                    "session_id": session_id,
                }

            # All tools were regular — loop continues
            continue

        # Unexpected stop reason — bail out gracefully
        session["messages"] = messages
        return {
            "response": "Something unexpected happened. Please try again.",
            "awaiting_input": False,
            "options": None,
            "session_id": session_id,
        }
