# Security Policy

## Supported versions

Only the latest commit on `main` is supported. The project is pre-1.0; security fixes are released as normal commits.

## Reporting a vulnerability

Please report vulnerabilities privately using GitHub's **Security → Report a vulnerability** (Security Advisories) on this repository. Do not open a public issue with exploit details.

Include:

- affected endpoint or module,
- reproduction steps or a proof of concept,
- impact (for example: cross-document disclosure, auth bypass, prompt injection that produces an uncited answer),
- any suggested fix.

You can expect an acknowledgement within a few days. Please allow time for a fix before public disclosure.

## Scope

In scope:

- authentication and session handling (`X-API-Key`, `cai_session` cookie),
- upload validation and file handling,
- citation/refusal bypasses that return an unsupported answer marked `grounded: true`,
- prompt injection through ingested documents that escapes the grounding gate,
- secret leakage in logs or API responses.

Out of scope:

- issues that require access to the host or the `.env` file,
- model-provider outages or rate limits,
- prompt injection that is safely refused (the system is designed to fail closed).

## Security posture

- **Secrets** — `GROQ_API_KEY` and `APP_API_KEY` have no defaults; the app refuses to boot without them. Secrets live only in the environment.
- **Authentication** — constant-time comparison for the API key and login form; signed HttpOnly `SameSite=Strict` session cookie (`Secure` when `UI_COOKIE_SECURE=true`).
- **Uploads** — extension, MIME, magic-byte, size, and non-empty checks; files are stored under `UPLOADS_DIR`.
- **Prompt injection** — retrieved text is labelled untrusted data and the answer prompt forbids following instructions found inside it. This is a mitigation, not a proof; the grounding gate still checks every returned sentence.
- **Output rendering** — the UI uses `textContent`, never `innerHTML`, for model and document text.
- **Known limitations** — single workspace key (no per-user accounts), no CSRF token (`SameSite=Strict` is the control), single replica. See the README's Known limitations section.
- **OCR** (optional) — when enabled, Scanned PDFs are rendered and processed locally with Tesseract; no document content is sent to a third party beyond the configured chat model context.
