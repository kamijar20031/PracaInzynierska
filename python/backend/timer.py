from backend.jobs import TimedJob
from threading import Lock, Thread
from typing import Callable, Any
from time import sleep


class Timer:
    """
        A timer class used for timed jobs.
    """
    def __init__(self) -> None:
        self.jobs: list[TimedJob] = []
        self.lock = Lock()
        self.time: int = 0
        self.worker = Thread(target=self.workAndSleep, daemon=True)
        self.worker.start()

    def getDeadlineTime(self, timeout: int) -> float:
        """
            Get current time increased by a timeout amount,
            suited for scheduling a command
        """
        return self.time + timeout

    def submit(self, timeout: int, command: Callable[[], Any]) -> None:
        """
            Create a scheduled job with a specific timeout expressed in minutes
        """
        if timeout != 0:
            with self.lock:
                deadline = self.getDeadlineTime(timeout)
                job = TimedJob(deadline, command)
                self.jobs.append(job)
        else:
            command()

    def workAndSleep(self) -> None:
        """
            Main worker function that just sleeps
            and calls commands when their deadline is due
        """
        while True:
            with self.lock:
                self.time += 1
                for job in self.jobs:
                    if self.time >= job.deadline:
                        job.cmd()
                        self.jobs.remove(job)
            sleep(60)
