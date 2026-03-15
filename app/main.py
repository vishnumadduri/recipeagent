from dotenv import load_dotenv
load_dotenv()

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pathlib import Path

from app.db import init_db, get_all_orders
from app.models import ChatRequest, ChatResponse
from app.tools import get_fridge_ingredients, search_recipes
from app.agent import chat


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(title="AgentRecipe", lifespan=lifespan)

STATIC_DIR = Path(__file__).parent.parent / "static"
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/fridge")
def fridge():
    return get_fridge_ingredients()


@app.get("/recipes")
def recipes(cuisine: str = "Any", dietary: str = "Any", limit: int = 5):
    ingredients = get_fridge_ingredients()
    return search_recipes(ingredients, cuisine, dietary, limit)


@app.get("/orders")
def orders():
    return get_all_orders()


@app.post("/chat", response_model=ChatResponse)
def chat_endpoint(req: ChatRequest):
    result = chat(
        message=req.message,
        session_id=req.session_id,
        cuisine_preference=req.cuisine_preference,
        dietary_preference=req.dietary_preference,
    )
    return ChatResponse(**result)
