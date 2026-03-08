from __future__ import annotations

from pathlib import Path

from kms.api.ingest_tasks import IngestJobStore


def test_job_store_state_transitions(tmp_path: Path):
    db_path = tmp_path / "doc_store.db"
    store = IngestJobStore(str(db_path))

    queued = store.create_job(filename="book.pdf", upload_path=str(tmp_path / "upload.pdf"), tags=["ml"])
    assert queued["status"] == "queued"
    assert queued["progress_percent"] == 0

    store.mark_running(queued["job_id"])
    running = store.get_job(queued["job_id"])
    assert running is not None
    assert running["status"] == "running"

    store.update_progress(
        queued["job_id"],
        stage="embedding",
        message="Embedding 16/32 chunks.",
        current=16,
        total=32,
    )
    progress = store.get_job(queued["job_id"])
    assert progress is not None
    assert progress["stage"] == "embedding"
    assert progress["progress_percent"] == 50.0

    store.mark_succeeded(queued["job_id"], doc_id="doc-1")
    done = store.get_job(queued["job_id"])
    assert done is not None
    assert done["status"] == "succeeded"
    assert done["doc_id"] == "doc-1"
    assert done["progress_percent"] == 100.0


def test_mark_unfinished_failed(tmp_path: Path):
    db_path = tmp_path / "doc_store.db"
    store = IngestJobStore(str(db_path))
    queued = store.create_job(filename="a.pdf", upload_path=str(tmp_path / "a.pdf"), tags=[])
    running = store.create_job(filename="b.pdf", upload_path=str(tmp_path / "b.pdf"), tags=[])
    store.mark_running(running["job_id"])

    store.mark_unfinished_failed("restart")
    q = store.get_job(queued["job_id"])
    r = store.get_job(running["job_id"])
    assert q is not None and q["status"] == "failed"
    assert r is not None and r["status"] == "failed"
