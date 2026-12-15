from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from backend.jobs import JobManager
from backend.worker import ConversionWorker
from utils.consts import UPLOAD_FOLDER, RESULT_FOLDER
from uuid import uuid4
import os

if not os.path.exists(UPLOAD_FOLDER):
    os.mkdir(UPLOAD_FOLDER)
if not os.path.exists(RESULT_FOLDER):
    os.mkdir(RESULT_FOLDER)


@asynccontextmanager
async def lifespan(app: FastAPI):
    jobs = JobManager()
    worker = ConversionWorker(jobs)
    app.state.jobs = jobs
    app.state.worker = worker
    yield
    worker.executor.shutdown(wait=True)

app = FastAPI(lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    """
        A messsage to people who might've stumbled onto the backend port,
        instead of the frontend one
    """
    return {"message": "Zły port, frontend jest gdzie indziej"}


@app.post("/jobs", status_code=202)
def create_job(file: UploadFile = File(...)):
    """
        Endpoint for creating new jobs and receing the .pdf file
    """
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Wymagany jest plik PDF")
    jobs = app.state.jobs
    worker = app.state.worker
    job_id = str(uuid4())
    inputPath = UPLOAD_FOLDER / f"{job_id}.pdf"
    outputPath = RESULT_FOLDER / f"{job_id}.epub"
    with inputPath.open("wb") as destination:
        while chunk := file.file.read(1024 * 1024):
            destination.write(chunk)
    job = jobs.create(inputPath, outputPath, file.filename)
    worker.submit(job.id)
    return {"job_id": job.id, "status": job.status}


@app.get("/jobs/{job_id}")
def get_job(job_id: str):
    """
        Endpoint for getting old jobs by ID
    """
    job = app.state.jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Nie znaleziono zadania")
    return {
        "job_id": job.id,
        "status": job.status,
        "progress": job.progress,
        "error": job.error,
        "step": job.step.value}


@app.get("/jobs/{job_id}/download")
def download_result(job_id: str):
    """
        Backend for sending out the .epub file
    """
    job = app.state.jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Nie znaleziono zadania")
    if job.status != "completed":
        raise HTTPException(
            status_code=409,
            detail="Konwersja nie została jeszcze zakończona")
    if not job.outputPath or not job.outputPath.exists():
        raise HTTPException(
            status_code=404,
            detail="Plik wynikowy nie istnieje")
    if job.filename != "NoTitle.epub":
        filename = job.filename
    else:
        filename = f"{job.origFilename[:-3]}.epub"
    return FileResponse(
            path=job.outputPath,
            media_type="application/epub+zip",
            filename=filename)
