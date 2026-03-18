"""
AgentRecipe LoRA Training Data Generator
=========================================
Generates two types of training data from the real recipe database:

  SFT (supervised fine-tuning) — complete correct conversations.
  DPO (direct preference optimization) — (chosen, rejected) pairs that contrast
      correct tool-calling behaviour against realistic model failure modes.

Using both is more effective than SFT alone: SFT teaches the right pattern;
DPO penalises the specific mistakes Llama 3.2 small models actually make.

Usage:
    python generate_data.py                       # SFT data only
    python generate_data.py --mode dpo            # DPO pairs only
    python generate_data.py --mode both           # both files
    python generate_data.py --count 300           # more examples
"""

import json
import random
import uuid
import argparse
from pathlib import Path
from itertools import product

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_DIR = Path(__file__).parent.parent / "data"
RECIPES_PATH = DATA_DIR / "recipes.json"
OUT_PATH = Path(__file__).parent / "training_data.jsonl"

# ── Fridge (mirrors app/tools.py) ─────────────────────────────────────────────
FRIDGE = [
    "eggs", "tomatoes", "rice", "onion", "milk",
    "garlic", "butter", "olive oil", "salt", "pepper"
]

# ── Substitutes (mirrors app/tools.py) ────────────────────────────────────────
SUBSTITUTES = {
    "milk": ["almond milk", "oat milk", "soy milk"],
    "butter": ["olive oil", "coconut oil", "margarine"],
    "cream": ["yogurt", "coconut cream", "evaporated milk"],
    "eggs": ["flax eggs", "banana", "applesauce"],
    "parmesan": ["pecorino", "nutritional yeast", "grana padano"],
    "mozzarella": ["provolone", "monterey jack", "cheddar"],
    "cheddar cheese": ["gouda", "colby", "american cheese"],
    "chicken breast": ["tofu", "chickpeas", "jackfruit"],
    "ground beef": ["ground turkey", "lentils", "plant-based beef"],
    "bacon": ["turkey bacon", "tempeh", "smoked tofu"],
    "beef sirloin": ["pork loin", "seitan", "portobello mushroom"],
    "sour cream": ["greek yogurt", "cashew cream"],
    "heavy cream": ["coconut cream", "silken tofu"],
    "white wine": ["grape juice with vinegar", "chicken broth"],
    "gochujang": ["sriracha", "chili paste"],
    "doubanjiang": ["gochujang", "chili bean paste"],
    "kimchi": ["sauerkraut with chili flakes"],
    "arborio rice": ["short-grain rice", "farro"],
    "basmati rice": ["jasmine rice", "long-grain rice"],
    "paneer": ["firm tofu", "halloumi"],
    "avocado": ["hummus", "greek yogurt"],
}

# ── Tool schemas (OpenAI / HuggingFace format for apply_chat_template) ─────────
TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "get_fridge_ingredients",
            "description": "Get what ingredients are in the fridge. Call this FIRST before searching recipes. Returns a list of available ingredients.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_recipes",
            "description": "Find recipes that match available ingredients. Call AFTER get_fridge_ingredients.",
            "parameters": {
                "type": "object",
                "properties": {
                    "ingredients": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of ingredients from fridge. Example: [\"eggs\", \"tomatoes\"]",
                    },
                    "cuisine_preference": {
                        "type": "string",
                        "enum": ["Indian", "Italian", "Korean", "Chinese", "Mexican", "American", "Any"],
                        "description": "Cuisine filter",
                    },
                    "dietary_preference": {
                        "type": "string",
                        "enum": ["Vegetarian", "Vegan", "Any"],
                        "description": "Dietary filter",
                    },
                    "limit": {"type": "integer", "default": 5},
                },
                "required": ["ingredients"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "identify_missing_ingredients",
            "description": "Check what ingredients are missing for a specific recipe.",
            "parameters": {
                "type": "object",
                "properties": {
                    "recipe_name": {"type": "string", "description": "Exact recipe name"},
                    "available_ingredients": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Ingredients the user has",
                    },
                },
                "required": ["recipe_name", "available_ingredients"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "suggest_substitutes",
            "description": "Find substitute ingredients for missing items.",
            "parameters": {
                "type": "object",
                "properties": {
                    "missing_ingredients": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Ingredients to find substitutes for",
                    }
                },
                "required": ["missing_ingredients"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "order_missing_ingredients",
            "description": "Place a grocery order for missing ingredients. Call after user confirms provider.",
            "parameters": {
                "type": "object",
                "properties": {
                    "items": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Items to order",
                    },
                    "provider": {
                        "type": "string",
                        "enum": ["Instacart", "Amazon Fresh", "Walmart", "Local Grocery"],
                    },
                },
                "required": ["items", "provider"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "request_user_input",
            "description": "Ask the user a question and present options. ALWAYS call this when a decision is needed. ALWAYS include the options parameter.",
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {"type": "string", "description": "The question to ask"},
                    "options": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Choices for the user. ALWAYS include this.",
                    },
                },
                "required": ["question", "options"],
            },
        },
    },
]

# ── System prompt (same as app/agent.py) ─────────────────────────────────────
SYSTEM_PROMPT = """You are AgentRecipe, a cooking assistant. Help users find recipes.

ALWAYS USE TOOLS - never guess or assume. Call tools for every action.

## TOOL USAGE RULES (FOLLOW EXACTLY):

1. FIRST: Call get_fridge_ingredients to see what user has
2. THEN: Call search_recipes with the ingredients
3. ALWAYS: Call request_user_input when user needs to choose or decide

## WHEN TO CALL request_user_input (REQUIRED):
- User hasn't specified cuisine → ask with options: ["Indian", "Italian", "Korean", "Chinese", "Mexican", "American", "Any"]
- User hasn't specified dietary → ask with options: ["Vegetarian", "Vegan", "Any"]
- Multiple recipes found → ask user to pick with recipe names as options
- Recipe has missing ingredients → ask with options: ["Use substitutes", "Order ingredients", "Choose another recipe"]
- User wants to order → ask with options: ["Instacart", "Amazon Fresh", "Walmart", "Local Grocery"]

## EXAMPLE TOOL CALLS:

User says "I want to cook something"
→ Call: request_user_input(question="What cuisine would you like?", options=["Indian", "Italian", "Korean", "Chinese", "Mexican", "American", "Any"])

User says "Italian"
→ Call: request_user_input(question="Any dietary preference?", options=["Vegetarian", "Vegan", "Any"])

After getting preferences:
→ Call: get_fridge_ingredients()
→ Call: search_recipes(ingredients=[...], cuisine_preference="Italian", dietary_preference="Any")
→ Call: request_user_input(question="Which recipe would you like?", options=["Recipe 1", "Recipe 2", "Recipe 3"])

## RESPONSE FORMAT:
Keep responses short. When showing recipes:
- Recipe Name (missing: item1, item2) OR
- Recipe Name ✓ ready to cook

Be friendly and helpful. Always call tools - never skip tool calls."""


# ── Helpers ───────────────────────────────────────────────────────────────────

def _cid() -> str:
    return f"call_{uuid.uuid4().hex[:8]}"


def _tool_call_msg(name: str, args: dict) -> dict:
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": _cid(),
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }
        ],
    }


def _tool_result_msg(call_msg: dict, result) -> dict:
    call_id = call_msg["tool_calls"][0]["id"]
    return {"role": "tool", "tool_call_id": call_id, "content": json.dumps(result) if not isinstance(result, str) else result}


def _get_missing(recipe: dict, available: list[str]) -> list[str]:
    avail_lower = [a.lower() for a in available]
    return [
        ing for ing in recipe["ingredients"]
        if not any(ing.lower() in a or a in ing.lower() for a in avail_lower)
    ]


def _get_substitutes(missing: list[str]) -> dict:
    result = {}
    for item in missing:
        item_lower = item.lower()
        subs = SUBSTITUTES.get(item_lower)
        if not subs:
            for k, v in SUBSTITUTES.items():
                if k in item_lower or item_lower in k:
                    subs = v
                    break
        result[item] = subs or ["no substitute found"]
    return result


def _filter_and_rank_recipes(
    all_recipes: list[dict],
    cuisine: str,
    dietary: str,
    available: list[str],
    limit: int = 5,
) -> list[dict]:
    avail_lower = [a.lower() for a in available]
    filtered = []
    for r in all_recipes:
        if cuisine.lower() != "any" and r["cuisine"].lower() != cuisine.lower():
            continue
        if dietary.lower() == "vegan" and r["dietary"].lower() != "vegan":
            continue
        if dietary.lower() == "vegetarian" and r["dietary"].lower() == "any":
            continue
        filtered.append(r)

    def score(r):
        ings = [i.lower() for i in r["ingredients"]]
        matches = sum(1 for a in avail_lower if any(a in ri or ri in a for ri in ings))
        missing = len(ings) - matches
        return (-matches, missing, r["cooking_time_minutes"])

    filtered.sort(key=score)
    results = []
    for r in filtered[:limit]:
        missing = _get_missing(r, available)
        results.append({**r, "missing_ingredients": missing})
    return results


def _recipe_option_label(r: dict) -> str:
    if not r["missing_ingredients"]:
        return f"{r['name']} ✓ ready to cook"
    return f"{r['name']} (missing: {', '.join(r['missing_ingredients'][:3])})"


# ── Conversation builders ─────────────────────────────────────────────────────

USER_INTENTS = [
    "I want to cook something",
    "Help me find a recipe",
    "What can I make for dinner tonight?",
    "I'm hungry, suggest something",
    "Can you help me cook?",
    "I need meal ideas",
    "What should I make?",
    "Find me a recipe please",
    "I want to eat something good",
    "Help me plan dinner",
]

CUISINE_INTENTS = {
    "Indian": ["I want Indian food", "Make me something Indian", "I'm craving Indian cuisine", "Indian recipes please"],
    "Italian": ["I want Italian", "How about some Italian?", "I feel like pasta or Italian food", "Italian tonight!"],
    "Korean": ["I'm in the mood for Korean", "Korean food please", "I want Korean cuisine"],
    "Chinese": ["Chinese food sounds good", "I want Chinese", "Make me something Chinese"],
    "Mexican": ["Mexican please", "I want tacos or Mexican food", "Mexican cuisine tonight"],
    "American": ["American food", "Something American", "Classic American dish"],
}

DIETARY_INTENTS = {
    "Vegetarian": ["I'm vegetarian", "vegetarian only", "no meat please", "vegetarian options"],
    "Vegan": ["I'm vegan", "vegan please", "plant-based only", "strictly vegan"],
    "Any": ["no preference", "anything is fine", "I eat everything", "no dietary restrictions"],
}


def build_conversation(
    all_recipes: list[dict],
    cuisine: str,
    dietary: str,
    missing_action: str,  # "substitutes" | "order" | "choose_another" | "none"
    user_intent_override: str | None = None,
    cuisine_in_intent: bool = False,
    dietary_in_intent: bool = False,
) -> dict | None:
    """Build one complete conversation. Returns None if no recipes found."""

    recipes = _filter_and_rank_recipes(all_recipes, cuisine, dietary, FRIDGE, limit=5)
    if not recipes:
        return None

    chosen = recipes[0]
    missing = chosen["missing_ingredients"]

    # If path is "none" but recipe has missing ingredients, switch to substitutes
    if missing_action == "none" and missing:
        missing_action = "substitutes"
    # If path is "substitutes"/"order" but no missing, just do none path
    if missing_action in ("substitutes", "order") and not missing:
        missing_action = "none"

    messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]

    # ── User opening message ──────────────────────────────────────────────────
    if user_intent_override:
        user_msg = user_intent_override
    elif cuisine_in_intent and dietary_in_intent:
        c_phrases = CUISINE_INTENTS.get(cuisine, [f"I want {cuisine}"])
        d_phrases = DIETARY_INTENTS.get(dietary, ["no preference"])
        user_msg = f"{random.choice(c_phrases)}, {random.choice(d_phrases)}"
    elif cuisine_in_intent:
        c_phrases = CUISINE_INTENTS.get(cuisine, [f"I want {cuisine}"])
        user_msg = random.choice(c_phrases)
    else:
        user_msg = random.choice(USER_INTENTS)

    messages.append({"role": "user", "content": user_msg})

    # ── HITL-1: Cuisine (only if not provided in intent) ─────────────────────
    if not cuisine_in_intent:
        cuisine_q = _tool_call_msg(
            "request_user_input",
            {
                "question": "What cuisine would you like?",
                "options": ["Indian", "Italian", "Korean", "Chinese", "Mexican", "American", "Any"],
            },
        )
        messages.append(cuisine_q)
        messages.append(_tool_result_msg(cuisine_q, cuisine))
        messages.append({"role": "user", "content": cuisine})

    # ── HITL-2: Dietary (only if not provided in intent) ─────────────────────
    if not dietary_in_intent:
        dietary_q = _tool_call_msg(
            "request_user_input",
            {
                "question": "Any dietary preference?",
                "options": ["Vegetarian", "Vegan", "Any"],
            },
        )
        messages.append(dietary_q)
        messages.append(_tool_result_msg(dietary_q, dietary))
        messages.append({"role": "user", "content": dietary})

    # ── Step 3: Get fridge ────────────────────────────────────────────────────
    fridge_call = _tool_call_msg("get_fridge_ingredients", {})
    messages.append(fridge_call)
    messages.append(_tool_result_msg(fridge_call, FRIDGE))

    # ── Step 4: Search recipes ────────────────────────────────────────────────
    search_call = _tool_call_msg(
        "search_recipes",
        {
            "ingredients": FRIDGE,
            "cuisine_preference": cuisine,
            "dietary_preference": dietary,
            "limit": 5,
        },
    )
    messages.append(search_call)
    messages.append(_tool_result_msg(search_call, recipes))

    # ── HITL-3: Pick recipe ───────────────────────────────────────────────────
    recipe_options = [_recipe_option_label(r) for r in recipes[:5]]
    pick_q = _tool_call_msg(
        "request_user_input",
        {"question": "Which recipe would you like to make?", "options": recipe_options},
    )
    messages.append(pick_q)
    chosen_label = recipe_options[0]
    messages.append(_tool_result_msg(pick_q, chosen_label))
    messages.append({"role": "user", "content": chosen_label})

    # ── Step 6: Identify missing ──────────────────────────────────────────────
    missing_call = _tool_call_msg(
        "identify_missing_ingredients",
        {"recipe_name": chosen["name"], "available_ingredients": FRIDGE},
    )
    messages.append(missing_call)
    messages.append(_tool_result_msg(missing_call, missing))

    # ── HITL-4: Handle missing (if any) ──────────────────────────────────────
    if missing:
        missing_q = _tool_call_msg(
            "request_user_input",
            {
                "question": f"You're missing: {', '.join(missing)}. What would you like to do?",
                "options": ["Use substitutes", "Order ingredients", "Choose another recipe"],
            },
        )
        messages.append(missing_q)

        if missing_action == "substitutes":
            messages.append(_tool_result_msg(missing_q, "Use substitutes"))
            messages.append({"role": "user", "content": "Use substitutes"})

            # Step 8: Suggest substitutes
            subs_call = _tool_call_msg("suggest_substitutes", {"missing_ingredients": missing})
            messages.append(subs_call)
            subs_result = _get_substitutes(missing)
            messages.append(_tool_result_msg(subs_call, subs_result))

            # HITL-5: Confirm substitutes
            subs_labels = [f"{k} → {v[0]}" for k, v in subs_result.items() if v[0] != "no substitute found"]
            confirm_q = _tool_call_msg(
                "request_user_input",
                {
                    "question": "Would you like to proceed with these substitutes?",
                    "options": ["Yes, use substitutes", "No, order instead", "Pick another recipe"],
                },
            )
            messages.append(confirm_q)
            messages.append(_tool_result_msg(confirm_q, "Yes, use substitutes"))
            messages.append({"role": "user", "content": "Yes, use substitutes"})

        elif missing_action == "order":
            messages.append(_tool_result_msg(missing_q, "Order ingredients"))
            messages.append({"role": "user", "content": "Order ingredients"})

            # HITL-6: Confirm provider
            provider_choice = random.choice(["Instacart", "Amazon Fresh", "Walmart", "Local Grocery"])
            provider_q = _tool_call_msg(
                "request_user_input",
                {
                    "question": "Which provider would you like to order from?",
                    "options": ["Instacart", "Amazon Fresh", "Walmart", "Local Grocery"],
                },
            )
            messages.append(provider_q)
            messages.append(_tool_result_msg(provider_q, provider_choice))
            messages.append({"role": "user", "content": provider_choice})

            # Step 9: Order
            order_call = _tool_call_msg(
                "order_missing_ingredients",
                {"items": missing, "provider": provider_choice},
            )
            messages.append(order_call)
            order_result = {
                "order_id": random.randint(1000, 9999),
                "items": missing,
                "provider": provider_choice,
                "status": "placed",
                "message": f"Order placed via {provider_choice} for {len(missing)} item(s).",
            }
            messages.append(_tool_result_msg(order_call, order_result))

        elif missing_action == "choose_another":
            messages.append(_tool_result_msg(missing_q, "Choose another recipe"))
            messages.append({"role": "user", "content": "Choose another recipe"})

            # Re-pick from remaining recipes
            if len(recipes) > 1:
                second_choice = recipes[1]
                pick2_q = _tool_call_msg(
                    "request_user_input",
                    {
                        "question": "Which of these would you like instead?",
                        "options": recipe_options[1:],
                    },
                )
                messages.append(pick2_q)
                messages.append(_tool_result_msg(pick2_q, recipe_options[1]))
                messages.append({"role": "user", "content": recipe_options[1]})
                chosen = second_choice
                missing = _get_missing(second_choice, FRIDGE)

                # Re-check missing for second choice
                missing2_call = _tool_call_msg(
                    "identify_missing_ingredients",
                    {"recipe_name": second_choice["name"], "available_ingredients": FRIDGE},
                )
                messages.append(missing2_call)
                messages.append(_tool_result_msg(missing2_call, missing))

    # ── Step 10: Final summary ────────────────────────────────────────────────
    subs_text = ""
    if missing_action == "substitutes" and missing:
        subs_result = _get_substitutes(missing)
        subs_lines = "\n".join(f"- {k} → {v[0]}" for k, v in subs_result.items() if v[0] != "no substitute found")
        subs_text = f"\n\n**Possible Substitutes**\n{subs_lines}" if subs_lines else ""

    avail = [i for i in FRIDGE if not any(i in m.lower() or m.lower() in i for m in chosen.get("missing_ingredients", []))]
    final_missing = chosen.get("missing_ingredients", [])

    avail_section = "\n".join(f"- {i}" for i in avail[:8])
    missing_section = "\n".join(f"- {i}" for i in final_missing) if final_missing else "None — you have everything!"

    summary = (
        f"**Recipe:** {chosen['name']}\n"
        f"**Cuisine:** {chosen['cuisine']} | **Time:** {chosen['cooking_time_minutes']} minutes | **Dietary:** {chosen['dietary']}\n\n"
        f"**✅ Available Ingredients** ({len(avail)} of {len(chosen['ingredients'])})\n{avail_section}\n\n"
        f"**❌ Missing Ingredients** ({len(final_missing)} items)\n{missing_section}"
        f"{subs_text}\n\n"
        f"Enjoy cooking! 🍳"
    )
    messages.append({"role": "assistant", "content": summary})

    return {"messages": messages}


# ── DPO: bad (rejected) response templates ────────────────────────────────────
# These mimic the actual failure modes observed in Llama 3.2 small models.

# Failure mode 1: plain-text answer instead of tool call
_BAD_PLAIN_TEXT = [
    "You can cook many things! What ingredients do you have?",
    "I'd suggest making pasta tonight — it's quick and easy!",
    "How about some fried rice? It's simple and delicious.",
    "Let me think... eggs and tomatoes would make a great omelette!",
    "There are so many options! Have you thought about making curry?",
    "Great question! I recommend trying a stir-fry with whatever you have.",
    "You could make rice dishes, egg dishes, or tomato-based recipes.",
    "Cooking is fun! Why not try something Italian tonight?",
    "I suggest starting with something simple like scrambled eggs.",
    "Based on common ingredients, you could probably make a nice omelette.",
]

# Failure mode 2: request_user_input called WITHOUT the options parameter
def _bad_no_options_msg(question: str) -> dict:
    """request_user_input call missing the required options field."""
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": _cid(),
                "type": "function",
                "function": {
                    "name": "request_user_input",
                    "arguments": json.dumps({"question": question}),  # missing options!
                },
            }
        ],
    }

# Failure mode 3: search_recipes called before get_fridge_ingredients
def _bad_search_first_msg(cuisine: str, dietary: str) -> dict:
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": _cid(),
                "type": "function",
                "function": {
                    "name": "search_recipes",
                    "arguments": json.dumps({
                        "ingredients": [],  # empty — didn't check fridge first
                        "cuisine_preference": cuisine,
                        "dietary_preference": dietary,
                    }),
                },
            }
        ],
    }

# Failure mode 4: assistant skips asking dietary and jumps straight to fridge
def _bad_skip_dietary_msg() -> dict:
    return _tool_call_msg("get_fridge_ingredients", {})

# Failure mode 5: present recipe as plain text without using request_user_input
def _bad_recipe_text(recipes: list[dict]) -> str:
    names = ", ".join(r["name"] for r in recipes[:3])
    return f"I found some great recipes for you: {names}. Would you like to make one of these?"


# ── DPO pair builders ──────────────────────────────────────────────────────────

def build_dpo_pairs(all_recipes: list[dict]) -> list[dict]:
    """
    Build DPO (chosen, rejected) pairs.

    Each pair shares the same prompt (conversation up to the decision point) and
    contrasts a correct tool-call response against a specific failure mode.

    Format expected by trl DPOTrainer:
        {
            "chosen":   [system, user, ..., GOOD assistant msg],
            "rejected": [system, user, ..., BAD assistant msg],
        }
    """
    pairs: list[dict] = []
    rng = random.Random(0)

    cuisines = ["Indian", "Italian", "Korean", "Chinese", "Mexican", "American"]
    dietaries = ["Vegetarian", "Vegan", "Any"]

    for user_msg in USER_INTENTS:
        for cuisine in rng.sample(cuisines, 3):  # 3 cuisines per intent phrase
            recipes = _filter_and_rank_recipes(all_recipes, cuisine, "Any", FRIDGE, 5)
            if not recipes:
                continue

            base_prompt = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ]

            # ── Pair A: correct tool call vs plain text response ───────────────
            good_first = _tool_call_msg(
                "request_user_input",
                {
                    "question": "What cuisine would you like?",
                    "options": ["Indian", "Italian", "Korean", "Chinese", "Mexican", "American", "Any"],
                },
            )
            bad_plain = {
                "role": "assistant",
                "content": rng.choice(_BAD_PLAIN_TEXT),
            }
            pairs.append({
                "chosen":   base_prompt + [good_first],
                "rejected": base_prompt + [bad_plain],
            })

            # ── Pair B: correct request_user_input vs missing options ──────────
            bad_no_opts = _bad_no_options_msg("What cuisine would you like?")
            pairs.append({
                "chosen":   base_prompt + [good_first],
                "rejected": base_prompt + [bad_no_opts],
            })

    # ── After cuisine is known: dietary question must come next ──────────────
    for cuisine in cuisines:
        recipes = _filter_and_rank_recipes(all_recipes, cuisine, "Any", FRIDGE, 5)
        if not recipes:
            continue

        after_cuisine_prompt = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": rng.choice(USER_INTENTS)},
            _tool_call_msg(
                "request_user_input",
                {"question": "What cuisine?", "options": ["Indian", "Italian", "Korean", "Chinese", "Mexican", "American", "Any"]},
            ),
            {"role": "tool", "tool_call_id": _cid(), "content": cuisine},
            {"role": "user", "content": cuisine},
        ]

        good_dietary = _tool_call_msg(
            "request_user_input",
            {"question": "Any dietary preference?", "options": ["Vegetarian", "Vegan", "Any"]},
        )

        # Pair C: correct dietary ask vs skipping straight to fridge
        bad_skip = _bad_skip_dietary_msg()
        pairs.append({
            "chosen":   after_cuisine_prompt + [good_dietary],
            "rejected": after_cuisine_prompt + [bad_skip],
        })

        # Pair D: correct dietary ask (with options) vs dietary ask without options
        bad_dietary_no_opts = _bad_no_options_msg("Do you have any dietary restrictions?")
        pairs.append({
            "chosen":   after_cuisine_prompt + [good_dietary],
            "rejected": after_cuisine_prompt + [bad_dietary_no_opts],
        })

    # ── After fridge loaded: search must come next (not plain text) ───────────
    for cuisine in rng.sample(cuisines, 4):
        for dietary in dietaries:
            recipes = _filter_and_rank_recipes(all_recipes, cuisine, dietary, FRIDGE, 5)
            if not recipes:
                continue

            fridge_call = _tool_call_msg("get_fridge_ingredients", {})
            after_fridge_prompt = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": rng.choice(USER_INTENTS)},
                _tool_call_msg("request_user_input", {"question": "Cuisine?", "options": ["Indian", "Italian", "Korean", "Chinese", "Mexican", "American", "Any"]}),
                {"role": "tool", "tool_call_id": _cid(), "content": cuisine},
                {"role": "user", "content": cuisine},
                _tool_call_msg("request_user_input", {"question": "Dietary?", "options": ["Vegetarian", "Vegan", "Any"]}),
                {"role": "tool", "tool_call_id": _cid(), "content": dietary},
                {"role": "user", "content": dietary},
                fridge_call,
                {"role": "tool", "tool_call_id": fridge_call["tool_calls"][0]["id"], "content": json.dumps(FRIDGE)},
            ]

            good_search = _tool_call_msg(
                "search_recipes",
                {"ingredients": FRIDGE, "cuisine_preference": cuisine, "dietary_preference": dietary, "limit": 5},
            )
            # Pair E: correct search vs plain text listing
            bad_list = {
                "role": "assistant",
                "content": _bad_recipe_text(recipes),
            }
            pairs.append({
                "chosen":   after_fridge_prompt + [good_search],
                "rejected": after_fridge_prompt + [bad_list],
            })

    # ── After recipes returned: must use request_user_input (with options) ─────
    for cuisine in rng.sample(cuisines, 4):
        recipes = _filter_and_rank_recipes(all_recipes, cuisine, "Any", FRIDGE, 5)
        if not recipes:
            continue

        search_call = _tool_call_msg(
            "search_recipes",
            {"ingredients": FRIDGE, "cuisine_preference": cuisine, "dietary_preference": "Any"},
        )
        after_search_prompt = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": rng.choice(USER_INTENTS)},
            _tool_call_msg("request_user_input", {"question": "Cuisine?", "options": ["Indian", "Italian", "Korean", "Chinese", "Mexican", "American", "Any"]}),
            {"role": "tool", "tool_call_id": _cid(), "content": cuisine},
            {"role": "user", "content": cuisine},
            _tool_call_msg("request_user_input", {"question": "Dietary?", "options": ["Vegetarian", "Vegan", "Any"]}),
            {"role": "tool", "tool_call_id": _cid(), "content": "Any"},
            {"role": "user", "content": "Any"},
            _tool_call_msg("get_fridge_ingredients", {}),
            {"role": "tool", "tool_call_id": _cid(), "content": json.dumps(FRIDGE)},
            search_call,
            {"role": "tool", "tool_call_id": search_call["tool_calls"][0]["id"], "content": json.dumps(recipes)},
        ]

        recipe_options = [_recipe_option_label(r) for r in recipes[:5]]
        good_pick = _tool_call_msg(
            "request_user_input",
            {"question": "Which recipe would you like to make?", "options": recipe_options},
        )
        # Pair F: correct recipe picker vs plain text listing
        bad_pick_text = {
            "role": "assistant",
            "content": f"Here are some recipes I found: {', '.join(r['name'] for r in recipes[:3])}. Which one interests you?",
        }
        pairs.append({
            "chosen":   after_search_prompt + [good_pick],
            "rejected": after_search_prompt + [bad_pick_text],
        })

        # Pair G: correct recipe picker (with options) vs picker without options
        bad_pick_no_opts = _bad_no_options_msg("Which recipe would you like to make?")
        pairs.append({
            "chosen":   after_search_prompt + [good_pick],
            "rejected": after_search_prompt + [bad_pick_no_opts],
        })

    print(f"Generated {len(pairs)} DPO pairs")
    return pairs


# ── SFT generation loop ────────────────────────────────────────────────────────

def generate_sft_dataset(target_count: int = 200) -> list[dict]:
    all_recipes = json.loads(RECIPES_PATH.read_text())

    cuisines = ["Indian", "Italian", "Korean", "Chinese", "Mexican", "American", "Any"]
    dietaries = ["Vegetarian", "Vegan", "Any"]
    missing_actions = ["none", "substitutes", "order", "choose_another"]

    examples = []
    seen = set()

    # ── Deterministic: one per (cuisine, dietary, action) ─────────────────────
    for cuisine, dietary, action in product(cuisines, dietaries, missing_actions):
        conv = build_conversation(all_recipes, cuisine, dietary, action)
        if conv:
            key = f"{cuisine}_{dietary}_{action}_base"
            if key not in seen:
                seen.add(key)
                examples.append(conv)

    # ── Cuisine-in-intent variants ─────────────────────────────────────────────
    for cuisine in cuisines[:-1]:
        for dietary in dietaries:
            for action in missing_actions:
                conv = build_conversation(
                    all_recipes, cuisine, dietary, action, cuisine_in_intent=True
                )
                if conv:
                    key = f"{cuisine}_{dietary}_{action}_c_intent"
                    if key not in seen:
                        seen.add(key)
                        examples.append(conv)

    # ── Both cuisine+dietary in intent variants ────────────────────────────────
    for cuisine in cuisines[:-1]:
        for dietary in dietaries[:-1]:
            conv = build_conversation(
                all_recipes, cuisine, dietary, "none",
                cuisine_in_intent=True, dietary_in_intent=True,
            )
            if conv:
                key = f"{cuisine}_{dietary}_both_intent"
                if key not in seen:
                    seen.add(key)
                    examples.append(conv)

    # ── Randomised extras ─────────────────────────────────────────────────────
    rng = random.Random(42)
    attempts = 0
    while len(examples) < target_count and attempts < target_count * 10:
        attempts += 1
        cuisine = rng.choice(cuisines)
        dietary = rng.choice(dietaries)
        action = rng.choice(missing_actions)
        c_in = rng.random() > 0.5
        d_in = rng.random() > 0.7
        intent = rng.choice(USER_INTENTS) if not c_in else None
        conv = build_conversation(
            all_recipes, cuisine, dietary, action,
            user_intent_override=intent,
            cuisine_in_intent=c_in,
            dietary_in_intent=d_in,
        )
        if conv:
            examples.append(conv)

    print(f"Generated {len(examples)} SFT conversations")
    return examples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=200, help="Target SFT conversation count")
    parser.add_argument(
        "--mode", choices=["sft", "dpo", "both"], default="sft",
        help="sft: correct conversations only | dpo: (chosen,rejected) pairs | both: generate both files",
    )
    parser.add_argument("--out", type=str, default=str(OUT_PATH), help="Output JSONL path (SFT)")
    parser.add_argument(
        "--dpo-out", dest="dpo_out",
        type=str, default=str(OUT_PATH.parent / "dpo_data.jsonl"),
        help="Output JSONL path (DPO)",
    )
    args = parser.parse_args()

    all_recipes = json.loads(RECIPES_PATH.read_text())

    if args.mode in ("sft", "both"):
        sft_examples = generate_sft_dataset(args.count)
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w") as f:
            for ex in sft_examples:
                f.write(json.dumps(ex) + "\n")
        print(f"SFT saved → {out}")
        lengths = [len(e["messages"]) for e in sft_examples]
        print(f"  msg count: min={min(lengths)}  max={max(lengths)}  avg={sum(lengths)/len(lengths):.1f}")

    if args.mode in ("dpo", "both"):
        dpo_pairs = build_dpo_pairs(all_recipes)
        dpo_out = Path(args.dpo_out)
        dpo_out.parent.mkdir(parents=True, exist_ok=True)
        with open(dpo_out, "w") as f:
            for ex in dpo_pairs:
                f.write(json.dumps(ex) + "\n")
        print(f"DPO saved → {dpo_out}")
        chosen_len = [len(e["chosen"]) for e in dpo_pairs]
        print(f"  chosen msg count: min={min(chosen_len)}  max={max(chosen_len)}  avg={sum(chosen_len)/len(chosen_len):.1f}")


if __name__ == "__main__":
    main()
