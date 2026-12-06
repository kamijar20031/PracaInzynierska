const API = "http://localhost:8000";

const form = document.querySelector("#upload");
const fileInput = document.querySelector("#pdf");
const submitButton = document.querySelector("#submit");
const statusElement = document.querySelector("#status");

form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const file = fileInput.files[0];
    statusElement.innerHTML = "Wysyłanie pliku…";
    try
    {
        const formData = new FormData();
        formData.append("file", file);
        const response = await fetch(`${API}/jobs`, {method: "POST", body: formData});
        const data = await response.json();
        if (!response.ok) 
            throw new Error(data.detail);
        pollJob(data.job_id);
    }
    catch (error) 
    {
        statusElement.innerHTML = error.message;
        submitButton.disabled = false;
    }
});

async function pollJob(jobId)
{
    try
    {
        const response = await fetch(`${API}/jobs/${jobId}`);
        const job = await response.json();
        if (!response.ok)
            throw new Error(job.detail);
        statusElement.innerHTML = `Test ${job.job_id}: ${job.status}` + (job.progress != null ? ` (${job.progress}%)` : "aaaa");
        if (job.status == "completed") 
        {
            const link = document.createElement("a");
            link.href = `${API}/jobs/${job.job_id}/download`;
            link.innerHTML = "Pobierz";
            statusElement.append(document.createElement("br"), link);
            return;
        }

        if (job.status === "failed") 
        {
            statusElement.innerHTML = job.error;
            return;
        }

        setTimeout(() => pollJob(jobId), 2000);
    }
    catch (error)
    {
        statusElement.innerHTML = error.message;
    }
}