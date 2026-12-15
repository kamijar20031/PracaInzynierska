from concurrent.futures import ThreadPoolExecutor
from pipeline.inference import OCRPipeline
from backend.jobs import JobManager
import traceback
import os
from utils.consts import RESULT_FOLDER, UPLOAD_FOLDER
from backend.timer import Timer
from pathlib import Path


def removeFile(path: Path) -> None:
    """
        Simple helper that removes files
    """
    if os.path.exists(path):
        os.remove(path)


class ConversionWorker:
    """
        Main backend worker that manages the conversion process.
        By default it uses 4 workers (4 conversion pipelines can work together)
    """
    def __init__(self, jobs: JobManager) -> None:
        self.jobs = jobs
        self.pipeline = OCRPipeline()
        self.fileCleanerExecutor = Timer()
        self.executor = ThreadPoolExecutor(max_workers=4)
        self.cleanupWorkFile()

    def cleanupWorkFile(self) -> None:
        """
            Simple entry point that removes files
            that might not have been deleted
        """
        filesUpload: list[Path] = [
            UPLOAD_FOLDER / file
            for file
            in os.listdir(UPLOAD_FOLDER)]
        filesResults: list[Path] = [
                RESULT_FOLDER / file
                for file
                in os.listdir(RESULT_FOLDER)]
        for file in [*filesUpload, *filesResults]:
            self.submitCleanup(file, 0)

    def submitCleanup(
            self,
            path: Path,
            timeout: int = 0) -> None:
        """
            Schedule a cleanup job to the Timer class,
            with the timeout being specified in minutes
        """
        self.fileCleanerExecutor.submit(timeout, lambda: removeFile(path))

    def submit(self, job_id: str) -> None:
        """
            Submit a non-timed job to the main
            manager related to conversion jobs
        """
        self.executor.submit(self.run, job_id)

    def run(self, job_id: str) -> None:
        """
            Run the main process and pass results
        """
        job = self.jobs.get(job_id)
        if job is None:
            return
        self.jobs.update(job_id, status="processing")
        try:
            filename = self.pipeline.process(
                job.inputPath,
                job.outputPath,
                callback=lambda msg: (self.jobs.update(
                    job_id,
                    progress=msg.progress,
                    step=msg.messageType)))
            self.jobs.update(
                job_id,
                status="completed",
                filename=filename,
                progress=1)
        except Exception as exc:
            traceback.print_exc()
            self.jobs.update(job_id, status="failed", error=str(exc))
        finally:
            self.submitCleanup(job.inputPath)
            self.submitCleanup(job.outputPath, 60)
