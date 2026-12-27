const API = "https://epub.rogalrogalrogalrogal.online";

const form = document.querySelector("#upload");
const fileInput = document.querySelector("#pdf");
const submitButton = document.querySelector("#submit");
const statusElement = document.querySelector("#status");
const statusImg = document.querySelector("#statusImg");
const statusMsgs = ["Jeszcze nie zaczęto procesowania", "Ładowanie pliku PDF", "Procesowanie stron", "Łączenie elementów", "Zapisywanie książki"];
let startTime;
let endTime;
form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const file = fileInput.files[0];
    statusElement.innerHTML = "Wysyłanie pliku…";
    startTime = Date.now();
    try
    {
        const formData = new FormData();
        formData.append("file", file);
        const response = await fetch(`${API}/jobs`, {method: "POST", body: formData});
        const data = await response.json();
        if (!response.ok) 
            throw new Error(data.detail);
        console.log(data)
        processJob(data.jobId);
        statusImg.innerHTML = `<img src='kitte.gif'></img>`
    }
    catch (error) 
    {
        statusElement.innerHTML = error.message;
        submitButton.disabled = false;
    }
});

async function processJob(jobId)
{
    try
    {
        const response = await fetch(`${API}/jobs/${jobId}`);
        const job = await response.json();
        if (!response.ok)
            throw new Error(job.detail);
        let progress = job.progress != null ? Math.floor(job.progress*100) : 0
        statusElement.innerHTML = `Etap ${job.step} z ${statusMsgs.length-1} ${statusMsgs[job.step]}...<div id="statusBar"><div id="barFill" style='width:${progress}%;'></div></div>`
        if (job.status == "completed") 
        {
            statusElement.innerHTML = "Zakończono!" + `<div id="statusBar"><div id="barFill" style='width:100%%;'></div></div>`
            const link = document.createElement("a");
            link.href = `${API}/jobs/${job.jobId}/download`;
            link.innerHTML = "<button>Pobierz</button>";
            statusElement.append(document.createElement("br"), link);
            statusImg.innerHTML = "";
            endTime = Date.now();
            console.log(endTime-startTime);
            return;
        }

        if (job.status === "failed") 
        {
            statusElement.innerHTML = job.error;
            statusImg.innerHTML = "";
            return;
        }

        setTimeout(() => processJob(jobId), 2000);
    }
    catch (error)
    {
        statusElement.innerHTML = error.message;
    }
}