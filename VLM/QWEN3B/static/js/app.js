const imageInput = document.getElementById("imageInput");
const imagePreview = document.getElementById("imagePreview");
const previewHint = document.getElementById("previewHint");
const dropzone = document.getElementById("dropzone");
const chatForm = document.getElementById("chatForm");
const promptInput = document.getElementById("promptInput");
const sendBtn = document.getElementById("sendBtn");
const statusText = document.getElementById("statusText");
const chatHistory = document.getElementById("chatHistory");
const messageTemplate = document.getElementById("messageTemplate");
const themeToggle = document.getElementById("themeToggle");
const modeHint = document.getElementById("modeHint");

let selectedFile = null;

const MODE_HINTS = {
  qa: "Hỏi đáp: model trả lời bằng văn bản, không bắt buộc bbox.",
  detection:
    "Detect: có thể chỉ gõ tên đối tượng (tiếng Việt hoặc Anh). Hệ thống tự bọc prompt cho model; kết quả: ảnh có bbox + JSON.",
};

function syncModeHint() {
  const selected = document.querySelector('input[name="task_mode"]:checked');
  if (selected && modeHint) {
    modeHint.textContent = MODE_HINTS[selected.value] || "";
  }
}

document.querySelectorAll('input[name="task_mode"]').forEach((el) => {
  el.addEventListener("change", syncModeHint);
});
syncModeHint();

function setStatus(msg) {
  statusText.textContent = msg;
}

function previewFile(file) {
  selectedFile = file;
  const url = URL.createObjectURL(file);
  imagePreview.src = url;
  imagePreview.style.display = "block";
  previewHint.style.display = "none";
}

imageInput.addEventListener("change", (e) => {
  const file = e.target.files?.[0];
  if (file) {
    previewFile(file);
  }
});

["dragenter", "dragover"].forEach((evt) => {
  dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    dropzone.classList.add("active");
  });
});

["dragleave", "drop"].forEach((evt) => {
  dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    dropzone.classList.remove("active");
  });
});

dropzone.addEventListener("drop", (e) => {
  const file = e.dataTransfer?.files?.[0];
  if (file && file.type.startsWith("image/")) {
    previewFile(file);
  }
});

dropzone.addEventListener("click", () => imageInput.click());

function renderMessage(payload) {
  const node = messageTemplate.content.cloneNode(true);
  const taskLabel =
    payload.task_mode === "detection"
      ? "Detect (bbox)"
      : "Hỏi đáp ảnh";
  node.querySelector(".prompt").textContent = `Chế độ: ${taskLabel} — Prompt: ${payload.prompt}`;
  let answerLine = `Trả lời: ${payload.answer}`;
  if (payload.mode === "detection" && payload.parse_ok === false) {
    const n = Array.isArray(payload.bbox_json?.objects) ? payload.bbox_json.objects.length : 0;
    if (n === 0) {
      answerLine +=
        " — Chưa có bbox hợp lệ. Thử đổi ảnh / tên đối tượng, hoặc xem raw output của model.";
    }
  } else if (payload.mode === "detection" && payload.parse_ok === true) {
    const n = Array.isArray(payload.bbox_json?.objects) ? payload.bbox_json.objects.length : 0;
    if (n > 0) {
      answerLine += ` — Đã có ${n} bbox (JSON + ảnh bên dưới).`;
    }
  }
  node.querySelector(".answer").textContent = answerLine;

  const latencyEl = node.querySelector(".latency");
  if (payload.latency_s != null) {
    const total = Number(payload.latency_s).toFixed(2);
    const eng =
      payload.engine_latency_s != null
        ? ` · engine ${Number(payload.engine_latency_s).toFixed(2)}s`
        : "";
    latencyEl.textContent = `⏱ Thời gian xử lý: ${total}s${eng}`;
  } else {
    latencyEl.textContent = "";
  }

  const resultBlock = node.querySelector(".result-block");
  const resultImage = node.querySelector(".result-image");
  const jsonBlock = node.querySelector(".json-block");
  if (payload.mode === "detection") {
    const url = payload.result_image_url || payload.uploaded_image_url;
    resultImage.src = `${url}${url.includes("?") ? "&" : "?"}t=${Date.now()}`;
  } else {
    resultBlock.style.display = "none";
    jsonBlock.style.display = "none";
  }

  node.querySelector("pre").textContent = payload.bbox_json_pretty;
  chatHistory.prepend(node);
}

chatForm.addEventListener("submit", async (e) => {
  e.preventDefault();

  const prompt = promptInput.value.trim();
  if (!prompt) {
    setStatus("Vui lòng nhập prompt");
    return;
  }
  if (!selectedFile) {
    setStatus("Vui lòng chọn ảnh trước khi gửi");
    return;
  }

  const formData = new FormData();
  formData.append("image", selectedFile);
  formData.append("prompt", prompt);
  const taskMode = document.querySelector('input[name="task_mode"]:checked')?.value || "qa";
  formData.append("task_mode", taskMode);

  sendBtn.disabled = true;
  setStatus("Đang suy luận với Qwen2-VL-2B...");

  try {
    const resp = await fetch("/api/chat", {
      method: "POST",
      body: formData,
    });
    const data = await resp.json();

    if (!resp.ok) {
      throw new Error(data.error || "Có lỗi xảy ra");
    }

    renderMessage(data);
    promptInput.value = "";
    const lat =
      data.latency_s != null ? ` · ${Number(data.latency_s).toFixed(2)}s` : "";
    setStatus(`Hoàn tất (${data.mode})${lat}`);
  } catch (err) {
    setStatus(`Lỗi: ${err.message}`);
  } finally {
    sendBtn.disabled = false;
  }
});

themeToggle.addEventListener("click", () => {
  const html = document.documentElement;
  html.dataset.theme = html.dataset.theme === "dark" ? "light" : "dark";
});

const qaicBox = document.getElementById("qaicUtil");
const qaicNsp = document.getElementById("qaicNsp");
const qaicDram = document.getElementById("qaicDram");
const qaicNspBar = document.getElementById("qaicNspBar");
const qaicDramBar = document.getElementById("qaicDramBar");

async function refreshQaicUtil() {
  if (!qaicBox) return;
  try {
    const resp = await fetch("/api/qaic-util", { cache: "no-store" });
    const data = await resp.json();
    if (!resp.ok || !data.ok) {
      throw new Error(data.error || "util lỗi");
    }
    qaicBox.classList.remove("is-error");
    qaicNsp.textContent = `${data.nsp.used}/${data.nsp.total}`;
    qaicDram.textContent = `${data.dram.used_gb}/${data.dram.total_gb} GB`;
    qaicNspBar.style.width = `${Math.min(100, data.nsp.pct)}%`;
    qaicDramBar.style.width = `${Math.min(100, data.dram.pct)}%`;
  } catch (err) {
    qaicBox.classList.add("is-error");
    qaicNsp.textContent = "n/a";
    qaicDram.textContent = "n/a";
    qaicNspBar.style.width = "0%";
    qaicDramBar.style.width = "0%";
  }
}

refreshQaicUtil();
setInterval(refreshQaicUtil, 3000);
