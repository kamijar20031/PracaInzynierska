from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4
from threading import Lock
from utils.messages import *
import time
from typing import Callable

@dataclass
class Job:
    id: str
    inputPath: Path
    outputPath: Path
    origFilename: str
    fileName : str = "NoTitle.epub"
    status: str = "queued"
    step: MessageTypes = MessageTypes.NotStarted
    progress: float = 0
    error: str | None = None

class JobManager:
    def __init__(self):
        self.jobs: dict[str, Job] = {}
        self.lock = Lock()

    def create(self, inputPath: Path, outputPath: Path, origFilename: str) -> Job:
        job = Job(id=str(uuid4()), inputPath=inputPath, outputPath=outputPath, origFilename=origFilename)
        with self.lock:
            self.jobs[job.id] = job
        return job

    def get(self, job_id: str) -> Job | None:
        with self.lock:
            return self.jobs.get(job_id)

    def update(self, job_id: str, **kwargs):
        job = self.jobs.get(job_id)
        if job:
            for key, value in kwargs.items():
                setattr(job, key, value)

@dataclass
class TimedJob:
    deadline: float
    cmd: Callable[[...], None]