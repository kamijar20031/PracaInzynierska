from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4
from threading import Lock
from utils.messages import MessageTypes
from typing import Callable, Any


@dataclass
class Job:
    """
        A dataclass used specifically for the conversion jobs.
    """
    id: str
    inputPath: Path
    outputPath: Path
    origFilename: str
    fileName: str = "NoTitle.epub"
    status: str = "queued"
    step: MessageTypes = MessageTypes.NotStarted
    progress: float = 0
    error: str | None = None


class JobManager:
    """
        A simple class that manages conversion related jobs
    """
    def __init__(self) -> None:
        self.jobs: dict[str, Job] = {}
        self.lock = Lock()

    def create(
            self,
            inputPath: Path,
            outputPath: Path,
            origFilename: str) -> Job:
        """
            Create a job and add it to the dict
        """
        job = Job(
            id=str(uuid4()),
            inputPath=inputPath,
            outputPath=outputPath,
            origFilename=origFilename)
        with self.lock:
            self.jobs[job.id] = job
        return job

    def get(self, job_id: str) -> Job | None:
        """
            Get a job from its dict
        """
        with self.lock:
            return self.jobs.get(job_id)

    def update(self, job_id: str, **kwargs) -> None:
        """
            Update the job status and attributes
        """
        job = self.jobs.get(job_id)
        if job:
            for key, value in kwargs.items():
                setattr(job, key, value)


@dataclass
class TimedJob:
    """
        Dataclass specific to timed jobs
    """
    deadline: float
    cmd: Callable[[], Any]
