def test_ingest_requires_key(client):
    r = client.post("/ingest", files={"file": ("a.pdf", b"%PDF-1.4", "application/pdf")})
    assert r.status_code == 401


def test_dedupe(client, pdf_bytes):
    headers = {"X-API-Key": "test-key"}
    r1 = client.post(
        "/ingest", files={"file": ("a.pdf", pdf_bytes, "application/pdf")}, headers=headers
    )
    r2 = client.post(
        "/ingest", files={"file": ("a.pdf", pdf_bytes, "application/pdf")}, headers=headers
    )
    assert r1.status_code == 202, r1.text
    assert r2.status_code == 200, r2.text
    assert r1.json()["document_id"] == r2.json()["document_id"]
    assert r1.json()["job_id"]
    assert r2.json()["job_id"] is None

    job = client.get(f"/jobs/{r1.json()['job_id']}", headers=headers)
    assert job.status_code == 200
    assert job.json()["status"] == "queued"

    docs = client.get("/documents", headers=headers)
    assert len(docs.json()) == 1


def test_rejects_non_pdf(client):
    r = client.post(
        "/ingest",
        files={"file": ("a.pdf", b"not a pdf", "application/pdf")},
        headers={"X-API-Key": "test-key"},
    )
    assert r.status_code == 400
    assert r.json()["code"] == "invalid_file_type"
