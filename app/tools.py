import json
from pathlib import Path

from langchain_core.tools import tool

from app.db import save_order

RECIPES_PATH = Path(__file__).parent.parent / "data" / "recipes.json"

FRIDGE_INVENTORY = [
    "eggs", "tomatoes", "rice", "onion", "milk",
    "garlic", "butter", "olive oil", "salt", "pepper"
]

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


@tool
def get_fridge_ingredients() -> str:
    """Returns the current fridge inventory as a JSON list of ingredient strings."""
    return json.dumps(FRIDGE_INVENTORY)


@tool
def search_recipes(
    ingredients: list[str],
    cuisine_preference: str = "Any",
    dietary_preference: str = "Any",
    limit: int = 5,
) -> str:
    """Searches the recipe dataset and returns ranked recipes based on available ingredients.

    Args:
        ingredients: Available ingredients from the fridge.
        cuisine_preference: Cuisine filter: Indian, Italian, Korean, Chinese, Mexican, American, or Any.
        dietary_preference: Dietary filter: Vegetarian, Vegan, or Any.
        limit: Maximum number of results to return (default: 5).
    """
    with open(RECIPES_PATH) as f:
        all_recipes = json.load(f)

    ingredients_lower = [i.lower() for i in ingredients]

    filtered = []
    for recipe in all_recipes:
        if cuisine_preference and cuisine_preference.lower() != "any":
            if recipe["cuisine"].lower() != cuisine_preference.lower():
                continue
        if dietary_preference and dietary_preference.lower() not in ("any", ""):
            if dietary_preference.lower() == "vegan" and recipe["dietary"].lower() != "vegan":
                continue
            if dietary_preference.lower() == "vegetarian" and recipe["dietary"].lower() == "any":
                continue
        filtered.append(recipe)

    def score(recipe):
        recipe_ings = [i.lower() for i in recipe["ingredients"]]
        matches = sum(1 for i in ingredients_lower if any(i in ri or ri in i for ri in recipe_ings))
        missing = len(recipe_ings) - matches
        return (-matches, missing, recipe["cooking_time_minutes"])

    filtered.sort(key=score)
    results = []
    for recipe in filtered[:limit]:
        recipe_ings = [i.lower() for i in recipe["ingredients"]]
        missing_ings = [
            ing for ing in recipe["ingredients"]
            if not any(ing.lower() in a or a in ing.lower() for a in ingredients_lower)
        ]
        results.append({**recipe, "missing_ingredients": missing_ings})
    return json.dumps(results)


@tool
def identify_missing_ingredients(recipe_name: str, available_ingredients: list[str]) -> str:
    """Compares required ingredients for a recipe against available ones and returns the missing list.

    Args:
        recipe_name: Name of the recipe to check.
        available_ingredients: Ingredients currently available.
    """
    with open(RECIPES_PATH) as f:
        all_recipes = json.load(f)

    recipe = next((r for r in all_recipes if r["name"].lower() == recipe_name.lower()), None)
    if not recipe:
        return json.dumps([])

    available_lower = [a.lower() for a in available_ingredients]
    missing = []
    for ing in recipe["ingredients"]:
        ing_lower = ing.lower()
        if not any(ing_lower in a or a in ing_lower for a in available_lower):
            missing.append(ing)
    return json.dumps(missing)


@tool
def suggest_substitutes(missing_ingredients: list[str]) -> str:
    """Returns possible substitutes for a list of missing ingredients.

    Args:
        missing_ingredients: List of missing ingredient names.
    """
    result = {}
    for item in missing_ingredients:
        item_lower = item.lower()
        subs = SUBSTITUTES.get(item_lower)
        if not subs:
            for key, val in SUBSTITUTES.items():
                if key in item_lower or item_lower in key:
                    subs = val
                    break
        result[item] = subs if subs else ["no substitute found"]
    return json.dumps(result)


@tool
def order_missing_ingredients(items: list[str], provider: str) -> str:
    """Simulates placing a grocery order for missing ingredients. Persists to database.

    Args:
        items: List of items to order.
        provider: Grocery provider: Instacart, Amazon Fresh, Walmart, or Local Grocery.
    """
    valid_providers = ["Instacart", "Amazon Fresh", "Walmart", "Local Grocery"]
    if provider not in valid_providers:
        provider = "Local Grocery"

    order_id = save_order(items, provider)
    result = {
        "order_id": order_id,
        "items": items,
        "provider": provider,
        "status": "placed",
        "message": f"Order #{order_id} placed via {provider} for {len(items)} item(s).",
    }
    return json.dumps(result)


@tool
def request_user_input(question: str, options: list[str] = []) -> str:
    """HITL checkpoint: pauses agent execution and asks the user a question. Use this whenever
    you need the user to make a choice before proceeding. The tool returns the user's reply as a string.

    Args:
        question: The question to present to the user.
        options: List of answer options to present to the user (optional).
    """
    # Handled by the agent loop; this body is never executed directly.
    return ""


TOOLS = [
    get_fridge_ingredients,
    search_recipes,
    identify_missing_ingredients,
    suggest_substitutes,
    order_missing_ingredients,
    request_user_input,
]

TOOL_MAP = {t.name: t for t in TOOLS}
