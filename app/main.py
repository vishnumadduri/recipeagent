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
from app.sio import init_sio, set_loop
import asyncio
import socketio


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    set_loop(asyncio.get_running_loop())
    yield


app = FastAPI(title="AgentRecipe", lifespan=lifespan)

STATIC_DIR = Path(__file__).parent.parent / "static"
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/dashboard")
def dashboard():
    return FileResponse(STATIC_DIR / "dashboard.html")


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


# --- Socket.IO setup -------------------------------------------------
# Create an Async Socket.IO server and mount it together with the FastAPI app.
sio_server = socketio.AsyncServer(async_mode="asgi", cors_allowed_origins="*")
init_sio(sio_server)


@sio_server.event
async def connect(sid, environ):
    print(f"[dashboard] client connected: {sid}")


@sio_server.event
async def disconnect(sid):
    print(f"[dashboard] client disconnected: {sid}")


# Wrap the FastAPI app so the socket.io server handles its websocket/socket.io route
asgi_app = socketio.ASGIApp(sio_server, other_asgi_app=app)

# Export the ASGI app as the top-level `app` for Uvicorn/ASGI
app = asgi_app
