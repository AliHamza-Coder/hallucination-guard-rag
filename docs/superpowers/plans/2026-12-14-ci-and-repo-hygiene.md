# CI and Repository Hygiene Implementation Plan

**Goal:** Remove the Node.js 20 deprecation warning from CI and add standard open-source contribution and security documents.

**Architecture:** Two-line workflow bump plus two root-level Markdown files that link to the existing README, API, and private vulnerability reporting.

**Tech Stack:** GitHub Actions, Markdown.

## Tasks

- [ ] **Task 1: Bump CI actions**
  - Modify `.github/workflows/ci.yml`:
    - `actions/checkout@v4` → `actions/checkout@v7.0.1`
    - `astral-sh/setup-uv@v5` → `astral-sh/setup-uv@v10.4.2`
  - Acceptance: workflow YAML parses, CI job still runs lint, mypy, pytest.

- [ ] **Task 2: Add `CONTRIBUTING.md`**
  - Create `CONTRIBUTING.md` with setup, test commands, grounding-invariant rule, commit style, and PR checklist.
  - Link it from the README Contributing section.

- [ ] **Task 3: Add `SECURITY.md`**
  - Create `SECURITY.md` with supported versions, how to report privately (GitHub Security Advisories), scope, and the known security posture (single workspace key, CSRF note).
  - Link it from the README Security section.

## Global Constraints

- Do not add secrets or real keys to any file.
- Keep the project's "refuse rather than guess" bias in contribution rules.
