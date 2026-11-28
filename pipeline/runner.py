import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from tqdm.auto import tqdm
from pipeline import client, log
from pipeline.config import MODELS

CALL_KEYS = ("model", "prompt", "temperature")


def run_jobs(jobs: list[dict], log_path: Path, workers: int = 4) -> None:
    """ Run each job and log its response (jobs already in the log are skipped) """
    done = set(log.load_log(log_path)["job_id"]) if Path(log_path).exists() else set()
    todo = [job for job in jobs if job["job_id"] not in done]
    log_lock, pace_lock = threading.Lock(), threading.Lock()
    last_call = {}

    def pace(model: str) -> None:
        """ Space out requests for GPT-6 Luna rate limit errors """
        rpm = MODELS[model].get("rpm")
        if not rpm:
            return
        with pace_lock:
            wait = last_call.get(model, 0) + 60 / rpm - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            last_call[model] = time.monotonic()

    def run(job: dict) -> None:
        pace(job["model"])
        resp = client.generate(job["model"], job["prompt"], job["temperature"])
        with log_lock:
            log.log_response(log_path, resp, **{k: v for k, v in job.items() if k not in CALL_KEYS})

    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        futures = {pool.submit(run, job): job for job in todo}
        failed = 0
        for future in tqdm(as_completed(futures), total=len(todo), desc=f"{len(jobs) - len(todo)} already done"):
            try:
                future.result()
            except Exception as e:
                failed += 1
                tqdm.write(f"{futures[future]['model']}: {str(e)[:200]}")
        if failed:
            print(f"{failed} jobs failed")
    finally:
        pool.shutdown(cancel_futures=True)
