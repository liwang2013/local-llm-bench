"""Read-only fictional job records shared by the demonstration and agents."""

OFFICE_DAYS = {"J101": 2, "J205": 0, "J206": 5}


def lookup_job(job_id: str, records=OFFICE_DAYS) -> dict:
    if job_id not in records:
        raise ValueError(f"Unknown fictional job ID: {job_id}")
    return {"job_id": job_id, "office_days_per_week": records[job_id]}


def compare_jobs(job_ids: list[str], records=OFFICE_DAYS) -> dict:
    if len(job_ids) != 2 or job_ids[0] == job_ids[1]:
        raise ValueError("Comparison requires two distinct fictional jobs")
    jobs = [lookup_job(job_id, records) for job_id in job_ids]
    return {"jobs": jobs, "office_days_difference": abs(records[job_ids[0]] - records[job_ids[1]])}
