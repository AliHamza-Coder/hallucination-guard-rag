# Demo Assets Plan

**Goal:** Give the public repository a real screenshot of the running UI and a documented path to a hosted demo without pretending one is already live.

**Architecture:** Capture the actual local UI with headless Chrome after seeding a small corpus and asking a grounded question. Commit the PNG under `docs/assets/` and embed it in the README. Add a `render.yaml` blueprint for a one-click Render deployment and document required env vars. A live hosted URL is only added once an operator deploys it.

**Tech Stack:** Headless Chrome, curl, FastAPI app, Render blueprint.

**Spec:** User-requested improvement list (2026-12-14).

## Files

- Create: `docs/assets/ui-grounded-answer.png` — real screenshot.
- Create: `render.yaml` — web service, Docker, disk, env vars.
- Modify: `README.md` — screenshot near the top, "Demo" section with local + deploy instructions.

## Tasks

- [ ] **Task 1: Seed and run** — start the app on a throwaway SQLite DB, ingest a small handbook, ask "How long do refunds take?" and confirm a grounded answer with a citation.
- [ ] **Task 2: Capture** — headless Chrome screenshot at 1440×900, signed-in UI, answer visible.
- [ ] **Task 3: Commit asset + README embed.**
- [ ] **Task 4: Render blueprint** — Docker service, `/health` check, persistent disk at `/app/data`, `GROQ_API_KEY`/`APP_API_KEY` marked `sync: false`.

## Acceptance

- Screenshot shows the real UI, a grounded badge, and a citation card.
- `render.yaml` references the existing Dockerfile and does not contain secrets.
- README says "run locally" and does not claim a live hosted URL.
