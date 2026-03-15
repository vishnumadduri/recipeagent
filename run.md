cp .env.example .env
# Add your ANTHROPIC_API_KEY to .env
source .env   # or export ANTHROPIC_API_KEY=...
uvicorn app.main:app --reload
# Open http://localhost:8000