const els = {
  goalInput: document.getElementById("goalInput"),
  startTaskBtn: document.getElementById("startTaskBtn"),
  refreshBtn: document.getElementById("refreshBtn"),
  taskStatus: document.getElementById("taskStatus"),
  cameraStatus: document.getElementById("cameraStatus"),
  cameraVideo: document.getElementById("cameraVideo"),
  cameraCanvas: document.getElementById("cameraCanvas"),
  imagePreview: document.getElementById("imagePreview"),
  fileInput: document.getElementById("fileInput"),
  enableCameraBtn: document.getElementById("enableCameraBtn"),
  captureBtn: document.getElementById("captureBtn"),
  beliefCard: document.getElementById("beliefCard"),
  beliefState: document.getElementById("beliefState"),
  beliefCount: document.getElementById("beliefCount"),
  stepNumber: document.getElementById("stepNumber"),
  backendState: document.getElementById("backendState"),
  actionName: document.getElementById("actionName"),
  infoQuestionBox: document.getElementById("infoQuestionBox"),
  infoQuestion: document.getElementById("infoQuestion"),
  groundTruthBox: document.getElementById("groundTruthBox"),
  groundTruthSelect: document.getElementById("groundTruthSelect"),
  actionHistoryPanel: document.getElementById("actionHistoryPanel"),
  actionHistoryList: document.getElementById("actionHistoryList"),
  actionHistoryCount: document.getElementById("actionHistoryCount"),
  observeBtn: document.getElementById("observeBtn"),
  planBtn: document.getElementById("planBtn"),
  rejectReason: document.getElementById("rejectReason"),
  replanBtn: document.getElementById("replanBtn"),
  taskCompleteBtn: document.getElementById("taskCompleteBtn"),
  messageLog: document.getElementById("messageLog"),
  toastContainer: document.getElementById("toastContainer"),
};

let cameraStream = null;
let currentImageFile = null;
let latestStatus = null;
let pendingInfoQuestion = null;

function logMessage(message, type = "info") {
  const row = document.createElement("div");
  row.className = `message ${type}`;
  row.textContent = `[${new Date().toLocaleTimeString()}] ${message}`;
  els.messageLog.prepend(row);
}

function showToast(message, type = "info", durationMs = 2000) {
  const toast = document.createElement("div");
  toast.className = `toast ${type}`;
  toast.textContent = message;
  els.toastContainer.appendChild(toast);
  window.setTimeout(() => {
    toast.remove();
  }, durationMs);
}

async function withButtonBusy(button, busyText, asyncFn) {
  const originalText = button.textContent;
  const wasDisabled = button.disabled;
  button.disabled = true;
  button.textContent = busyText;
  try {
    return await asyncFn();
  } finally {
    button.textContent = originalText;
    button.disabled = wasDisabled;
    if (latestStatus) {
      setButtonsForState(latestStatus.state);
    }
  }
}

async function apiFetch(url, options = {}) {
  const response = await fetch(url, options);
  const data = await response.json();
  if (!data.ok) {
    const error = new Error(data.message || "Request failed");
    error.payload = data;
    throw error;
  }
  return data;
}

async function recoverStatusAfterRequestError(context) {
  try {
    const data = await apiFetch("/api/status");
    renderStatus(data.status);
    showToast("Backend status synced after request issue.", "success");
    logMessage(`${context} Synced backend status successfully.`, "success");
    return data.status;
  } catch (syncError) {
    showToast(syncError.message, "error");
    logMessage(`Could not sync backend status after request issue: ${syncError.message}`, "error");
    return null;
  }
}

function setButtonsForState(state) {
  els.observeBtn.disabled = !["need_initial_observe", "action_proposed"].includes(state);
  els.planBtn.disabled = state !== "ready_to_plan";
  els.replanBtn.disabled = state !== "action_proposed";
}

function renderBeliefState(status) {
  if (status.is_baseline) {
    els.beliefCard.classList.add("hidden");
    return;
  }
  els.beliefCard.classList.remove("hidden");
  const belief = status.belief_state || {};
  const entries = Object.entries(belief);
  els.beliefCount.textContent = `${entries.length} predicates`;
  if (entries.length === 0) {
    els.beliefState.className = "belief-list empty";
    els.beliefState.textContent = "Belief state will appear after initial observation.";
    return;
  }
  els.beliefState.className = "belief-list";
  els.beliefState.innerHTML = "";
  for (const [predicate, value] of entries) {
    const normalized = String(value).toLowerCase();
    const row = document.createElement("div");
    row.className = "belief-item";

    const predicateEl = document.createElement("span");
    predicateEl.className = "belief-predicate";
    predicateEl.textContent = predicate;
    row.appendChild(predicateEl);

    const controls = document.createElement("div");
    controls.className = "belief-controls";
    for (const option of ["true", "false", "unknown"]) {
      const button = document.createElement("button");
      button.type = "button";
      button.className = `belief-option ${option}${normalized === option ? " selected" : ""}`;
      button.textContent = option;
      button.addEventListener("click", () => updateBeliefState(predicate, option));
      controls.appendChild(button);
    }
    row.appendChild(controls);
    els.beliefState.appendChild(row);
  }
}

function renderAction(action) {
  const actionName = action?.action_name || "No action proposed yet.";
  els.actionName.textContent = actionName;
  if (action?.is_info_gathering && action?.info_question) {
    pendingInfoQuestion = action.info_question;
    els.infoQuestion.textContent = action.info_question;
    els.infoQuestionBox.classList.remove("hidden");
    els.groundTruthBox.classList.remove("hidden");
  } else {
    pendingInfoQuestion = null;
    els.infoQuestion.textContent = "";
    els.infoQuestionBox.classList.add("hidden");
    els.groundTruthBox.classList.add("hidden");
    els.groundTruthSelect.value = "";
  }
}

function renderActionHistory(status) {
  els.actionHistoryPanel.classList.remove("hidden");
  const history = status.action_history || [];
  const usageLabel = status.use_action_history ? "used as input" : "not used as input";
  els.actionHistoryCount.textContent = `${history.length} actions · ${usageLabel}`;
  if (history.length === 0) {
    els.actionHistoryList.className = "action-history-list empty";
    els.actionHistoryList.textContent = "No executed actions yet.";
    return;
  }

  els.actionHistoryList.className = "action-history-list";
  els.actionHistoryList.innerHTML = history.map((item, idx) => {
    const step = item.step_index ?? idx;
    const name = item.action_name || "(missing action name)";
    return `
      <div class="action-history-item">
        <span class="history-step">#${escapeHtml(step)}</span>
        <span class="history-action">${escapeHtml(name)}</span>
      </div>`;
  }).join("");
}

function renderStatus(status) {
  latestStatus = status;
  els.backendState.textContent = status.state || "unknown";
  const planIndex = Number.isInteger(status.plan_index) ? status.plan_index : 0;
  els.stepNumber.textContent = `Step ${planIndex}`;
  els.taskStatus.textContent = status.language_goal
    ? `Current goal: ${status.language_goal}`
    : "Enter a task goal to begin.";
  renderBeliefState(status);
  renderAction(status.current_action);
  renderActionHistory(status);
  setButtonsForState(status.state);
}

function escapeHtml(text) {
  return String(text)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

async function refreshStatus() {
  showToast("Syncing backend status...", "loading");
  logMessage("Sync Backend Status clicked. Reloading backend state...", "info");
  return withButtonBusy(els.refreshBtn, "Syncing...", async () => {
    try {
      const data = await apiFetch("/api/status");
      renderStatus(data.status);
      showToast("Backend status synced.", "success");
      logMessage("Backend status synced.", "success");
    } catch (error) {
      showToast(error.message, "error");
      logMessage(error.message, "error");
    }
  });
}

async function startTask() {
  const goal = els.goalInput.value.trim();
  if (!goal) {
    showToast("Please enter a task goal first.", "error");
    logMessage("Please enter a task goal first.", "error");
    return;
  }
  const formData = new FormData();
  formData.append("language_goal", goal);
  showToast("Starting new planning task...", "loading");
  logMessage("Start / Reset Task clicked. Backend is resetting the planner state...", "info");
  return withButtonBusy(els.startTaskBtn, "Starting...", async () => {
    try {
      const data = await apiFetch("/api/task/start", { method: "POST", body: formData });
      pendingInfoQuestion = null;
      els.groundTruthSelect.value = "";
      renderStatus(data.status);
      showToast("New planning task started.", "success");
      logMessage("New planning task started. Capture the initial observation.", "success");
    } catch (error) {
      await recoverStatusAfterRequestError(`Start / Reset Task reported: ${error.message}.`);
    }
  });
}

async function enableCamera() {
  showToast("Opening camera...", "loading");
  logMessage("Enable Camera clicked. Requesting camera permission...", "info");
  try {
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error("Camera API is unavailable. Use HTTPS or file upload.");
    }
    cameraStream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: "environment" } },
      audio: false,
    });
    els.cameraVideo.srcObject = cameraStream;
    els.cameraStatus.textContent = "camera ready";
    showToast("Camera enabled.", "success");
    logMessage("Camera enabled.", "success");
  } catch (error) {
    showToast(error.message, "error");
    logMessage(`Camera error: ${error.message}`, "error");
  }
}

function captureImage() {
  showToast("Capture Image clicked.", "info");
  const video = els.cameraVideo;
  if (!video.videoWidth || !video.videoHeight) {
    showToast("Camera is not ready yet.", "error");
    logMessage("Camera is not ready yet. Use file upload or enable camera first.", "error");
    return;
  }
  const canvas = els.cameraCanvas;
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
  canvas.toBlob((blob) => {
    if (!blob) {
      showToast("Failed to capture image.", "error");
      logMessage("Failed to capture image.", "error");
      return;
    }
    currentImageFile = new File([blob], `observation-${Date.now()}.jpg`, { type: "image/jpeg" });
    els.imagePreview.src = URL.createObjectURL(currentImageFile);
    els.imagePreview.style.display = "block";
    els.cameraStatus.textContent = "image captured";
    showToast("Image captured.", "success");
    logMessage("Image captured.", "success");
  }, "image/jpeg", 0.92);
}

function handleFileUpload(event) {
  const file = event.target.files?.[0];
  if (!file) return;
  currentImageFile = file;
  els.imagePreview.src = URL.createObjectURL(file);
  els.imagePreview.style.display = "block";
  els.cameraStatus.textContent = "file selected";
  showToast("Image selected.", "success");
  logMessage("Image selected from file input.", "success");
}

function requireImage() {
  if (!currentImageFile) {
    throw new Error("Please capture or upload an image first.");
  }
  return currentImageFile;
}

async function submitObservation() {
  return withButtonBusy(els.observeBtn, "Processing...", async () => {
    try {
      const image = requireImage();
      const formData = new FormData();
      formData.append("image", image);
      if (pendingInfoQuestion) {
        const gt = els.groundTruthSelect.value;
        if (!gt) {
          throw new Error("Please answer yes/no for the information-gathering question.");
        }
        formData.append("info_ground_truth", gt);
      }
      showToast("Observation uploaded. Backend is processing it...", "loading");
      logMessage("Submit Observation clicked. Observation uploaded; backend is processing it...", "info");
      const data = await apiFetch("/api/observe", { method: "POST", body: formData });
      pendingInfoQuestion = null;
      els.groundTruthSelect.value = "";
      renderStatus(data.status);
      showToast("Observation accepted.", "success");
      logMessage("Observation accepted. You can now request a plan.", "success");
    } catch (error) {
      const syncedStatus = await recoverStatusAfterRequestError(
        `Observation request reported: ${error.message}.`
      );
      if (syncedStatus && syncedStatus.state === "ready_to_plan") {
        pendingInfoQuestion = null;
        els.groundTruthSelect.value = "";
        showToast("Observation appears processed. You can plan next.", "success");
        logMessage(
          "Observation appears to have been processed by the backend despite the request error. You can now request a plan.",
          "success"
        );
      } else {
        showToast(error.message, "error");
        logMessage(error.message, "error");
      }
    }
  });
}

async function updateBeliefState(predicate, value) {
  const formData = new FormData();
  formData.append("predicate", predicate);
  formData.append("value", value);
  try {
    showToast(`Updating belief to ${value}...`, "loading");
    logMessage(`Belief value clicked. Updating "${predicate}" to ${value}...`, "info");
    const data = await apiFetch("/api/belief/update", { method: "POST", body: formData });
    renderStatus(data.status);
    showToast("Belief updated.", "success");
    logMessage(`Updated belief: ${predicate} -> ${value}`, "success");
  } catch (error) {
    await recoverStatusAfterRequestError(`Belief update reported: ${error.message}.`);
  }
}

async function planNextAction() {
  showToast("Planning next action...", "loading");
  logMessage("Plan Next Action clicked. Backend planner is generating an action...", "info");
  return withButtonBusy(els.planBtn, "Planning...", async () => {
    try {
      const data = await apiFetch("/api/plan", { method: "POST", body: new FormData() });
      renderStatus(data.status);
      renderAction(data.action);
      if (data.action?.action_name) {
        showToast("Planner proposed a new action.", "success");
        logMessage("Planner proposed a new action.", "success");
      } else {
        showToast("Planner did not return an action.", "error");
        logMessage("Planner did not return an action. You may plan again.", "error");
      }
    } catch (error) {
      await recoverStatusAfterRequestError(`Plan request reported: ${error.message}.`);
    }
  });
}

async function replanWithFeedback() {
  return withButtonBusy(els.replanBtn, "Replanning...", async () => {
    try {
      const image = requireImage();
      const reason = els.rejectReason.value.trim();
      if (!reason) {
        throw new Error("Please enter a reason before replanning.");
      }
      const formData = new FormData();
      formData.append("image", image);
      formData.append("intervention_msg", reason);
      showToast("Replan feedback submitted. Backend is replanning...", "loading");
      logMessage("Replan With Feedback clicked. Backend is replanning with your feedback...", "info");
      const data = await apiFetch("/api/replan", { method: "POST", body: formData });
      els.rejectReason.value = "";
      renderStatus(data.status);
      renderAction(data.action);
      showToast("Replanning completed.", "success");
      logMessage("Replanning completed.", "success");
    } catch (error) {
      await recoverStatusAfterRequestError(`Replan request reported: ${error.message}.`);
    }
  });
}

function taskComplete() {
  showToast("Task complete. Enter a new goal to reset.", "info");
  els.goalInput.focus();
  logMessage("Enter a new task goal and press Start / Reset Task.", "info");
}

els.startTaskBtn.addEventListener("click", startTask);
els.refreshBtn.addEventListener("click", refreshStatus);
els.enableCameraBtn.addEventListener("click", enableCamera);
els.captureBtn.addEventListener("click", captureImage);
els.fileInput.addEventListener("change", handleFileUpload);
els.observeBtn.addEventListener("click", submitObservation);
els.planBtn.addEventListener("click", planNextAction);
els.replanBtn.addEventListener("click", replanWithFeedback);
els.taskCompleteBtn.addEventListener("click", taskComplete);

refreshStatus();
