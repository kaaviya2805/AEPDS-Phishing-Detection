function render(result, url) {
  const content = document.getElementById("content");
  document.getElementById("url").textContent = url || "";

  if (!result) {
    content.innerHTML = `<div class="error">No result yet. Click "Re-check this page".</div>`;
    return;
  }
  if (result.error) {
    content.innerHTML = `<div class="error">${result.error}</div>`;
    return;
  }

  const label = result.label || "unknown";
  const pct = Math.round((result.confidence || 0) * 100);
  const reasonsHtml = (result.reasons || [])
    .map((r) => `<li>${r}</li>`)
    .join("");

  content.innerHTML = `
    <span class="badge ${label}">${label === "phishing" ? "⚠️ Phishing" : label === "legitimate" ? "✅ Safe" : "Unknown"}</span>
    <div class="confidence">Confidence: ${pct}%</div>
    <div class="reasons">
      <h2>Top reasons</h2>
      <ul>${reasonsHtml}</ul>
    </div>
  `;
}

function getActiveTab(cb) {
  chrome.tabs.query({ active: true, currentWindow: true }, (tabs) => cb(tabs[0]));
}

getActiveTab((tab) => {
  if (!tab) return;
  chrome.runtime.sendMessage({ type: "GET_RESULT", tabId: tab.id }, (result) => {
    render(result, tab.url);
  });

  document.getElementById("recheck").addEventListener("click", () => {
    document.getElementById("content").textContent = "Checking…";
    chrome.runtime.sendMessage(
      { type: "RECHECK", tabId: tab.id, url: tab.url },
      (result) => render(result, tab.url)
    );
  });
});
