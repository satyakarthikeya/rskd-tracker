// Upload a clip, ask for its progress every second, then show the result.
const $ = (id) => document.getElementById(id);
const NO_ANSWER = "The tracking service is not answering. Please try again in a moment.";
let clip = null;
let tracks = [];

function choose(file) {
  if (!file) return;
  clip = file;
  $("chosen").textContent = file.name;
  $("send").disabled = false;
  $("error").hidden = true;
}

function showError(message) {
  $("error").textContent = message;
  $("error").hidden = false;
}

function showProgress(text, percent) {
  $("step").textContent = text;
  if (percent === null) $("bar").removeAttribute("value"); // moving bar: length unknown
  else $("bar").value = percent;
}

// XMLHttpRequest, because fetch cannot report upload progress.
function upload(file) {
  return new Promise((resolve, reject) => {
    const request = new XMLHttpRequest();
    const form = new FormData();
    form.append("file", file);
    request.upload.onprogress = (e) => {
      const percent = Math.floor((100 * e.loaded) / e.total);
      if (percent < 100) showProgress(`Uploading: ${percent}%`, percent);
      else showProgress("Checking the clip", null);
    };
    request.onerror = () => reject(new Error(NO_ANSWER));
    request.onload = () => {
      let answer = {};
      try { answer = JSON.parse(request.responseText); } catch { /* handled below */ }
      if (request.status === 202) resolve(answer);
      else reject(new Error(answer.detail || NO_ANSWER));
    };
    request.open("POST", "/track");
    request.send(form);
  });
}

async function waitFor(url) {
  let failures = 0;
  for (;;) {
    let job = null;
    try {
      const response = await fetch(url);
      job = await response.json();
      if (response.status === 404) throw Object.assign(new Error(job.detail), { final: true });
      if (!response.ok) throw new Error(job.detail);
      failures = 0;
    } catch (problem) {
      // One lost answer is no reason to give up; five in a row is.
      if (problem.final) throw problem;
      if (++failures >= 5) throw new Error(NO_ANSWER);
      job = null;
    }
    if (job?.status === "done") return job;
    if (job?.status === "failed") throw new Error(job.error);
    if (job?.status === "queued") showProgress("Waiting for another clip to finish", null);
    if (job?.status === "processing") showProgress(`Tracking people: ${job.progress}%`, job.progress);
    await new Promise((resolve) => setTimeout(resolve, 1000));
  }
}

const seconds = (value) => `${value.toFixed(1)} s`;

function showResult(job) {
  tracks = job.tracks;
  $("video").src = job.video_url;
  $("download").href = job.video_url;
  $("count").textContent =
    tracks.length === 0 ? "No people found" : `${tracks.length} ID${tracks.length > 1 ? "s" : ""}`;
  $("tracks").replaceChildren(
    ...tracks.map((track) => {
      const row = document.createElement("tr");
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = track.id;
      button.style.background = `hsl(${((track.id * 67) % 180) * 2} 100% 57%)`; // same as on the clip
      row.insertCell().append(button);
      row.insertCell().textContent = seconds(track.first_seen);
      row.insertCell().textContent = seconds(track.last_seen);
      row.onclick = () => { $("video").currentTime = track.first_seen; };
      return row;
    }),
  );
  $("result").hidden = false;
}

function markVisible() {
  const now = $("video").currentTime;
  tracks.forEach((track, i) => {
    const visible = track.first_seen <= now + 0.05 && now <= track.last_seen + 0.05;
    $("tracks").rows[i].classList.toggle("now", visible);
  });
}

$("form").onsubmit = async (event) => {
  event.preventDefault();
  $("send").disabled = true;
  $("file").disabled = true;
  $("error").hidden = true;
  $("result").hidden = true;
  $("video").pause();
  $("working").hidden = false;
  showProgress("Uploading: 0%", 0);
  try {
    const { status_url } = await upload(clip);
    showResult(await waitFor(status_url));
  } catch (problem) {
    showError(problem.message);
  } finally {
    $("working").hidden = true;
    $("send").disabled = false;
    $("file").disabled = false;
  }
};

$("file").onchange = (event) => choose(event.target.files[0]);
$("video").ontimeupdate = markVisible;
$("drop").ondragover = (event) => { event.preventDefault(); $("drop").classList.add("over"); };
$("drop").ondragleave = () => $("drop").classList.remove("over");
$("drop").ondrop = (event) => {
  event.preventDefault();
  $("drop").classList.remove("over");
  if (!$("file").disabled) choose(event.dataTransfer.files[0]);
};
