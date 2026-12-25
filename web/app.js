// dferrite demo page: wakes the API (cold start), uploads one image to /demo/predict and
// shows the result. No framework, no build step. Untrusted text is set with textContent.
"use strict";

(() => {
  const API = String(window.DFERRITE_API || "").replace(/\/+$/, "");
  const MAX_BYTES = 5 * 1024 * 1024;
  const COLD_START_HINT_MS = 1500;
  const WAKE_TIMEOUT_MS = 120000;
  const TYPES = { png: "image/png", tif: "image/tiff", tiff: "image/tiff", jpg: "image/jpeg", jpeg: "image/jpeg" };

  const $ = (id) => document.getElementById(id);
  const statusText = $("status-text");
  const statusDot = $("status-dot");
  const submit = $("submit");
  const errorBox = $("error");
  let exampleSelected = false;   // the file input holds an example, not the user's own file
  let exampleSubmitted = false;  // the last submitted file was an example

  function setStatus(text, state) {
    statusText.textContent = text;
    statusDot.className = "dot " + state;
  }

  function showError(text) {
    errorBox.textContent = text;
    errorBox.hidden = !text;
  }

  const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

  async function fetchWithTimeout(url, options, ms) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), ms);
    try {
      return await fetch(url, { ...options, signal: controller.signal, mode: "cors", credentials: "omit" });
    } finally {
      clearTimeout(timer);
    }
  }

  // Poll /health until the model is loaded. A slow first answer means a cold start.
  async function wakeUp() {
    const started = Date.now();
    const hint = setTimeout(() => setStatus(
      "Waking up the service (cold start). The demo sleeps when nobody uses it; " +
      "this can take up to a minute…", "waking"), COLD_START_HINT_MS);
    try {
      while (Date.now() - started < WAKE_TIMEOUT_MS) {
        try {
          const response = await fetchWithTimeout(API + "/health", {}, 60000);
          if (response.ok) {
            const body = await response.json();
            clearTimeout(hint);
            setStatus("Ready.", "ready");
            $("model-id").textContent = "Model " + body.model.version +
              " (ONNX SHA-256 " + body.model.onnx_sha256.slice(0, 12) + "…)";
            submit.disabled = false;
            return;
          }
          if (response.status === 503) {
            setStatus("Waking up the service: loading the model…", "waking");
          }
        } catch (err) {
          // network error or timeout while the container starts: keep trying
        }
        await sleep(3000);
      }
      clearTimeout(hint);
      setStatus("The service did not respond. Please try again later.", "down");
    } catch (err) {
      clearTimeout(hint);
      setStatus("The service is unavailable right now.", "down");
    }
  }

  function mediaType(file) {
    if (Object.values(TYPES).includes(file.type)) return file.type;
    const ext = (file.name.split(".").pop() || "").toLowerCase();
    return TYPES[ext] || "";
  }

  function render(body) {
    $("predicted").textContent = body.predicted_class;
    $("confidence").textContent = "(confidence " + body.confidence.toFixed(2) + ")";
    $("low-confidence").hidden = !body.low_confidence;
    $("training-note").hidden = !exampleSubmitted;

    const list = $("probabilities");
    list.replaceChildren();
    Object.entries(body.probabilities)
      .sort((a, b) => b[1] - a[1])
      .forEach(([name, p]) => {
        const item = document.createElement("li");
        const label = document.createElement("span");
        label.className = "label";
        label.textContent = name;
        const track = document.createElement("span");
        track.className = "track";
        const fill = document.createElement("span");
        fill.className = "fill";
        fill.style.width = (100 * p).toFixed(1) + "%";
        track.appendChild(fill);
        const value = document.createElement("span");
        value.className = "value";
        value.textContent = p.toFixed(3);
        item.append(label, track, value);
        list.appendChild(item);
      });

    const warnings = $("warnings");
    warnings.replaceChildren();
    const shown = body.warnings.filter((w) => w.code !== "low_confidence");
    shown.forEach((w) => {
      const item = document.createElement("li");
      item.textContent = w.message;
      warnings.appendChild(item);
    });
    $("warnings-wrap").hidden = shown.length === 0;
    $("result").hidden = false;
  }

  async function explain(response) {
    let detail = "";
    try {
      detail = (await response.json()).detail || "";
    } catch (err) {
      detail = "";
    }
    const retry = response.headers.get("Retry-After");
    switch (response.status) {
      case 429:
        return "Too many requests to the demo. Please wait" +
          (retry ? " " + retry + " s" : " a moment") + " and try again.";
      case 413: return "The file is too large (the demo accepts up to 5 MB).";
      case 415: return "Unsupported file type: use PNG, TIFF or JPEG.";
      case 503: return "The service is busy or still starting. Please try again in a few seconds.";
      case 504: return "The prediction took too long. Please try again.";
      default: return detail || "Request failed (HTTP " + response.status + ").";
    }
  }

  $("file").addEventListener("change", () => {
    const file = $("file").files[0];
    const wrap = $("preview-wrap");
    wrap.hidden = true;
    if (file && (file.type === "image/png" || file.type === "image/jpeg")) {
      $("preview").src = URL.createObjectURL(file);
      wrap.hidden = false;  // browsers generally cannot display TIFF, so no preview for it
    }
  });

  $("form").addEventListener("submit", async (event) => {
    event.preventDefault();
    showError("");
    const file = $("file").files[0];
    if (!file) return;
    const type = mediaType(file);
    if (!type) return showError("Unsupported file type: use PNG, TIFF or JPEG.");
    if (file.size > MAX_BYTES) return showError("The file is too large (the demo accepts up to 5 MB).");

    const params = new URLSearchParams();
    const magnification = $("magnification").value.trim();
    if (magnification) params.set("magnification", magnification);
    const url = API + "/demo/predict" + (params.toString() ? "?" + params : "");

    submit.disabled = true;
    submit.textContent = "Classifying…";
    const slow = setTimeout(() => setStatus(
      "Still working: if the service was asleep, the first prediction takes longer…", "waking"), 3000);
    try {
      const response = await fetchWithTimeout(url, {
        method: "POST", headers: { "Content-Type": type }, body: file,
      }, 120000);
      if (response.ok) {
        render(await response.json());
        setStatus("Ready.", "ready");
      } else {
        showError(await explain(response));
        setStatus("Ready.", "ready");
      }
    } catch (err) {
      showError("Could not reach the service. Please try again later.");
      setStatus("The service is unavailable right now.", "down");
    } finally {
      clearTimeout(slow);
      submit.disabled = false;
      submit.textContent = "Classify";
    }
  });

  // Example micrographs: put the original file into the file input, as if the user had picked
  // it, fill its magnification and submit through the same path as an upload. While the service
  // is still waking up, the file is only selected; "Classify" sends it once the service is ready.
  async function useExample(button) {
    if (submit.textContent !== "Classify") return;  // a prediction is in flight
    showError("");
    try {
      const response = await fetch(button.dataset.src, { credentials: "omit" });
      if (!response.ok) throw new Error("HTTP " + response.status);
      const blob = await response.blob();
      const transfer = new DataTransfer();
      transfer.items.add(new File([blob], button.dataset.name, { type: "image/png" }));
      $("file").files = transfer.files;
      $("file").dispatchEvent(new Event("change"));
      exampleSelected = true;  // after the change event, which resets it
    } catch (err) {
      return showError("Could not load the example. Please try again.");
    }
    $("magnification").value = button.dataset.magnification || "";
    const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    $("form").scrollIntoView({ behavior: reduced ? "auto" : "smooth", block: "start" });
    if (!submit.disabled) submit.click();
  }

  // A file the user picks is their own; remember what each submission was for the result.
  $("file").addEventListener("change", () => { exampleSelected = false; });
  $("form").addEventListener("submit", () => { exampleSubmitted = exampleSelected; });

  document.querySelectorAll("[data-example]").forEach((button) => {
    button.addEventListener("click", () => useExample(button));
  });

  if (!API) {
    setStatus("The demo is not configured (missing API URL).", "down");
  } else {
    wakeUp();
  }
})();
