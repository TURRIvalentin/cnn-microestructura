// Capture harness, injected only into a temporary copy of web/ by capture.sh; never deployed.
// With ?capture=result it waits until the page reports the service ready, selects sample.png
// (as a user would with the file picker), fills the magnification and submits the form, so
// a headless screenshot can show a result. The page itself is unchanged.
"use strict";
(async () => {
  const params = new URLSearchParams(location.search);
  if (params.get("capture") !== "result") return;
  const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
  const submit = document.getElementById("submit");
  for (let i = 0; i < 300 && submit.disabled; i++) await wait(100);
  const blob = await (await fetch("sample.png")).blob();
  const transfer = new DataTransfer();
  transfer.items.add(new File([blob], params.get("name") || "sample.png", { type: "image/png" }));
  const input = document.getElementById("file");
  input.files = transfer.files;
  input.dispatchEvent(new Event("change"));
  document.getElementById("magnification").value = params.get("magnification") || "";
  document.getElementById("form").requestSubmit();
})();
