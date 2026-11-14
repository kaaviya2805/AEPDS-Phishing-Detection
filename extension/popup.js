function render(result, url) {
  const content = document.getElementById("content");
  document.getElementById("url").textContent = url || "";

  if (!result) {
    content.textContent = "No result yet. Click Re-check this page.";
    return;
  }

  if (result.error) {
    content.textContent = result.error;
    return;
  }

  const label = result.label || "unknown";
  const pct = ((result.confidence || 0) * 100).toFixed(2);

  const badge = document.createElement("span");
  badge.className = `badge ${label}`;
  badge.textContent =
    label === "phishing" ? "⚠️ Phishing" :
    label === "legitimate" ? "✅ Safe" : "Unknown";

  const confidence = document.createElement("div");
  confidence.className = "confidence";
  confidence.textContent = `Confidence: ${pct}%`;

  const probabilities = document.createElement("div");
  probabilities.className = "confidence";
  probabilities.textContent =
    `Phishing: ${(result.phishing_probability * 100).toFixed(2)}% | ` +
    `Legitimate: ${(result.legitimate_probability * 100).toFixed(2)}%`;

  content.replaceChildren(badge, confidence, probabilities);

  if (result.explanation_status === "available" &&
      Array.isArray(result.reasons)) {

    const section = document.createElement("div");
    section.className = "reasons";

    const heading = document.createElement("h2");
    heading.textContent = "LIME Explanation";

    const list = document.createElement("ul");

    result.reasons.forEach(reason => {
      const item = document.createElement("li");

      const condition = document.createElement("strong");
      condition.textContent = reason.condition;

      const contribution = document.createElement("div");
      contribution.className =
        reason.weight >= 0 ? "supports" : "opposes";

      contribution.textContent =
        `${reason.direction} (${reason.weight > 0 ? "+" : ""}${reason.weight})`;

      item.append(condition, contribution);
      list.appendChild(item);
    });

    section.append(heading, list);
    content.appendChild(section);

  } else {
    const message = document.createElement("div");
    message.className = "confidence";
    message.textContent = "Explanation currently unavailable.";
    content.appendChild(message);
  }
}

function getActiveTab(cb) {
  chrome.tabs.query(
    { active: true, currentWindow: true },
    tabs => cb(tabs[0])
  );
}

document.addEventListener("DOMContentLoaded", () => {
  getActiveTab(tab => {
    if (!tab) return;

    chrome.runtime.sendMessage(
      { type: "GET_RESULT", tabId: tab.id },
      result => render(result, tab.url)
    );

    document.getElementById("recheck").addEventListener("click", () => {
      document.getElementById("content").textContent = "Checking...";

      chrome.runtime.sendMessage(
        { type: "RECHECK", tabId: tab.id, url: tab.url },
        result => render(result, tab.url)
      );
    });
  });
});
