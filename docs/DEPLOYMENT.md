# Deploying Sentinel

Sentinel is one self-contained service: FastAPI + static dashboard, no
external database, no API keys required. First boot generates all
artifacts automatically (~1 minute). Any platform that runs a Python web
service or a Docker container works.

## Option A — Render (recommended, free tier, ~3 clicks)

The repo ships a `render.yaml` blueprint.

1. Push the repo to GitHub.
2. Go to [render.com](https://render.com) → **New → Blueprint** → connect
   the repo. Render reads `render.yaml` and configures everything.
3. Deploy. The build step runs `scripts/bootstrap.py`, so the app starts
   with artifacts already built.

Notes:
- Free-tier instances sleep after inactivity; the first request after a
  sleep takes ~30-60 s. Mention this next to your demo link.
- To enable LLM narratives, add `SENTINEL_LLM_API_KEY` (and optionally
  `SENTINEL_LLM_BASE_URL`, `SENTINEL_LLM_MODEL`) under **Environment**.

## Option B — Hugging Face Spaces (Docker)

1. Create a new Space → **Docker** template.
2. Push this repo to the Space (`git remote add space ...` and push).
3. Add to the **top** of the Space's `README.md` front-matter:

   ```yaml
   ---
   title: Sentinel
   emoji: 🛡️
   colorFrom: blue
   colorTo: green
   sdk: docker
   app_port: 7860
   ---
   ```

4. In Space settings, set env var `PORT=7860` (the Dockerfile respects it).

## Option C — Docker anywhere

```bash
docker build -t sentinel .
docker run -p 8000:8000 sentinel
# open http://localhost:8000
```

Artifacts are baked at image build time, so containers start instantly.

## Option D — any VPS / bare metal

```bash
pip install -r requirements.txt
python scripts/bootstrap.py
uvicorn sentinel.api.main:app --host 0.0.0.0 --port 8000
```

## Environment variables (all optional)

| Variable | Default | Purpose |
|---|---|---|
| `SENTINEL_LLM_API_KEY` | _(empty)_ | Enables LLM narrative engine |
| `SENTINEL_LLM_MODEL` | `gpt-4o-mini` | Chat model name |
| `SENTINEL_LLM_BASE_URL` | _(empty)_ | OpenAI-compatible endpoint (Groq, OpenRouter…) |
| `SENTINEL_SEED` | `42` | Simulation seed |
| `SENTINEL_ALERT_SCORE_THRESHOLD` | `0.75` | Alerting threshold |
| `LANGCHAIN_TRACING_V2` / `LANGCHAIN_API_KEY` | _(empty)_ | LangSmith tracing |
| `PORT` | `8000` | Server port (Docker CMD) |

## Publishing to GitHub

```bash
git init
git add .
git commit -m "Sentinel: agentic financial-crime investigation copilot"
git branch -M main
git remote add origin https://github.com/Akxt09/sentinel.git
git push -u origin main
```

The CI badge URL in `README.md` already points at this repo. The GitHub
Actions workflow (lint + 26 tests + pipeline smoke test) runs
automatically on every push.
