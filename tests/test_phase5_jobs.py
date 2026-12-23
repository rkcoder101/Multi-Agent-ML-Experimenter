"""Phase 5B background jobs (jobs.py): no duplicate jobs on reruns or concurrent submits,
one active slot, stale-worker handling and recovery of a killed worker without retraining
completed trials. Service-level tests; the dashboard calls the same functions."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time

import pytest

from experimentlab import jobs
from experimentlab.orchestration.service import create_run, open_store, run_status
from orch_support import write_task


def _wait(cfg, job_id, timeout=120.0):
    end = time.time() + timeout
    while time.time() < end:
        j = jobs.get_job(cfg, job_id)
        if j["status"] not in jobs.ACTIVE:
            return j
        time.sleep(0.2)
    raise AssertionError(f"job {job_id} still active after {timeout}s")


def _created(tmp_path, config, fixture_csv, run_id="r1"):
    csv, spec = fixture_csv
    return create_run(csv, write_task(tmp_path, spec, f"{run_id}.json"), config, run_id=run_id)


def _completed_keys(cfg, run_id):
    return [t["trial_key"] for t in open_store(cfg, run_id).trials() if t["status"] == "completed"]


# ----------------------------------------------------------------------------- duplicates


def test_create_run_does_not_execute(tmp_path, config, fixture_csv):
    rid = _created(tmp_path, config, fixture_csv)
    st = run_status(config, rid)
    assert st["status"] == "CREATED" and st["trials"]["completed"] == 0


def test_same_request_id_is_one_job(tmp_path, config, fixture_csv):
    rid = _created(tmp_path, config, fixture_csv)
    a = jobs.submit(config, "run", rid, "click-1", spawn=False)
    b = jobs.submit(config, "run", rid, "click-1", spawn=False)  # a Streamlit rerun
    assert a["created"] and not b["created"] and a["job_id"] == b["job_id"]
    assert len(jobs.list_jobs(config)) == 1


def test_second_job_for_an_active_run_or_over_the_slot_limit_is_refused(
    tmp_path, config, fixture_csv
):
    r1 = _created(tmp_path, config, fixture_csv, "r1")
    r2 = _created(tmp_path, config, fixture_csv, "r2")
    jobs.submit(config, "run", r1, "a", spawn=False)
    with pytest.raises(jobs.JobConflict, match="already queued for this run"):
        jobs.submit(config, "finalize", r1, "b", spawn=False)
    with pytest.raises(jobs.JobConflict, match="limit 1"):
        jobs.submit(config, "run", r2, "c", spawn=False)


def test_concurrent_submits_create_exactly_one_job(tmp_path, config, fixture_csv):
    rid = _created(tmp_path, config, fixture_csv)
    results, errors = [], []
    barrier = threading.Barrier(8)

    def go(i):
        barrier.wait()
        try:
            results.append(jobs.submit(config, "run", rid, f"tab-{i}", spawn=False))
        except jobs.JobConflict as exc:
            errors.append(exc)

    threads = [threading.Thread(target=go, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(results) == 1 and len(errors) == 7
    assert len(jobs.list_jobs(config)) == 1


def test_a_run_driven_by_another_live_process_is_refused(tmp_path, config, fixture_csv):
    rid = _created(tmp_path, config, fixture_csv)
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        store = open_store(config, rid)
        with store.tx():
            store.set_owner(proc.pid)
        with pytest.raises(jobs.JobConflict, match="another process"):
            jobs.submit(config, "run", rid, "x", spawn=False)
    finally:
        proc.kill()
        proc.wait()


def test_a_job_is_executed_by_one_worker_only(tmp_path, config, fixture_csv):
    rid = _created(tmp_path, config, fixture_csv)
    job = jobs.submit(config, "run", rid, "once", spawn=False)
    assert jobs.run_job(config, job["job_id"]) == 0
    first = jobs.get_job(config, job["job_id"])
    assert first["status"] == "succeeded" and "COMPLETED" in first["result"]
    keys = _completed_keys(config, rid)
    assert jobs.run_job(config, job["job_id"]) == 0  # a second worker for the same job
    assert jobs.get_job(config, job["job_id"]) == first  # did nothing
    assert _completed_keys(config, rid) == keys


def test_worker_errors_are_recorded_for_the_dashboard(tmp_path, config, fixture_csv):
    rid = _created(tmp_path, config, fixture_csv)
    job = jobs.submit(config, "finalize", rid, "too-early", spawn=False)
    assert jobs.run_job(config, job["job_id"]) == 1
    j = jobs.get_job(config, job["job_id"])
    assert j["status"] == "failed" and "finalize only after it has stopped" in j["error"]


# ----------------------------------------------------------------------------- stale workers


def test_dead_running_and_never_started_jobs_are_abandoned(tmp_path, config, fixture_csv):
    rid = _created(tmp_path, config, fixture_csv)
    job = jobs.submit(config, "run", rid, "dies", spawn=False)
    conn = jobs._connect(config)
    with jobs._tx(conn):  # as if a worker started and was then killed
        conn.execute(
            "UPDATE jobs SET status='running', owner_token='999999:1', pid=999999 WHERE job_id=?",
            (job["job_id"],),
        )
    conn.close()
    assert jobs.active_jobs(config) == []
    assert jobs.get_job(config, job["job_id"])["status"] == "abandoned"

    q = jobs.submit(config, "run", rid, "queued-forever", spawn=False)
    conn = jobs._connect(config)
    with jobs._tx(conn):
        conn.execute(
            "UPDATE jobs SET created_ts = created_ts - 3600 WHERE job_id=?", (q["job_id"],)
        )
    conn.close()
    stale = jobs.get_job(config, q["job_id"])  # any lookup reaps stale jobs
    assert stale["status"] == "abandoned" and stale["error"] == "worker never started"
    assert jobs.submit(config, "run", rid, "retry", spawn=False)["created"]


def test_real_worker_killed_mid_run_then_recovered_without_retraining(
    tmp_path, config, fixture_csv
):
    """A detached worker is SIGKILLed as soon as it has trained something; a new job
    resumes the run from its checkpoint. Completed trials are never trained twice."""
    rid = _created(tmp_path, config, fixture_csv)
    job = jobs.submit(config, "run", rid, "first")
    end = time.time() + 60
    while time.time() < end and not _completed_keys(config, rid):
        time.sleep(0.05)
    pid = jobs.get_job(config, job["job_id"])["pid"]
    os.kill(pid, signal.SIGKILL)
    time.sleep(0.3)
    jobs._reap_children()
    j = _wait(config, job["job_id"], timeout=10)
    if j["status"] == "succeeded":  # finished before the kill landed: nothing to recover
        pytest.skip("worker finished before it could be killed")
    assert j["status"] == "abandoned"
    before = {
        t["trial_id"]: t["result_json"]
        for t in open_store(config, rid).trials()
        if t["status"] == "completed"
    }
    again = jobs.submit(config, "run", rid, "recover")
    assert _wait(config, again["job_id"])["status"] == "succeeded"
    after = _completed_keys(config, rid)
    assert run_status(config, rid)["status"] == "COMPLETED"
    assert len(after) == len(set(after))  # no trial trained twice
    rows = {t["trial_id"]: t for t in open_store(config, rid).trials()}
    for tid, result in before.items():  # completed before the kill: kept, not retrained
        assert rows[tid]["result_json"] == result


def test_finalize_job_runs_in_a_worker(tmp_path, config, fixture_csv):
    rid = _created(tmp_path, config, fixture_csv)
    run_job = jobs.submit(config, "run", rid, "run")
    assert _wait(config, run_job["job_id"])["status"] == "succeeded"
    fin = jobs.submit(config, "finalize", rid, "fin")
    done = _wait(config, fin["job_id"])
    assert done["status"] == "succeeded" and done["result"] == "finalization finalized"
    assert open_store(config, rid).finalization()["status"] == "finalized"
    assert "done: finalization finalized" in jobs.log_tail(config, rid)
