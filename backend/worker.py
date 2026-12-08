from concurrent.futures import ThreadPoolExecutor
from pipeline.inference import OCRPipeline
from backend.jobs import JobManager
import traceback
import time
import os
from utils.consts import *
from threading import Timer

def removeFile(path):
    if os.path.exists(path):
        os.remove(path)

class OCRWorker:
    def __init__(self, jobs: JobManager):
        self.jobs = jobs
        self.pipeline = OCRPipeline()
        self.fileCleanerExecutor = ThreadPoolExecutor(max_workers=1)
        self.executor = ThreadPoolExecutor(max_workers=4)
        self.cleanupWorkFile()

    def cleanupWorkFile(self):
        filesUpload = [UPLOAD_FOLDER / file for file in os.listdir(UPLOAD_FOLDER)]
        filesResults = [RESULT_FOLDER / file for file in os.listdir(RESULT_FOLDER)]
        for file in [*filesUpload, *filesResults]:
            self.submitCleanup(file, 0)

    def submitCleanup(self, path, timeout=None):
        self.fileCleanerExecutor.submit(self.cleanUpFile, path, timeout)


    def cleanUpFile(self, path, timeout):
        if timeout:
            timer = threading.Timer(timeout, lambda: removeFile(path))
            timer.start()
        else:
            removeFile(path)

    def submit(self, job_id: str):
        self.executor.submit(self._run, job_id)

    def _run(self, job_id: str):
        job = self.jobs.get(job_id)
        if job is None:
            return
        self.jobs.update(job_id, status="processing")
        try:
            filename = self.pipeline.process(job.inputPath, job.outputPath, callback=lambda msg: (self.jobs.update(job_id, progress=msg.progress, step=msg.messageType)))
            self.jobs.update(job_id, status="completed", filename=filename, progress=1)
        except Exception as exc:
            traceback.print_exc()
            self.jobs.update(job_id, status="failed", error=str(exc))
        finally:
            self.submitCleanup(job.inputPath)
            self.submitCleanup(job.outputPath, 60*60)
