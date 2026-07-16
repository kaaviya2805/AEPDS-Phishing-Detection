// AMMDS background service worker (MV3).
// Watches navigation, calls the local Flask API, caches the result per-tab,
// and sets a colored badge (✓ green = legitimate, ! red = phishing).

const API_URL = "http://localhost:5000/predict";

// tabId -> last prediction result, read by popup.js
const resultsByTab = {};

async function checkUrl(tabId, url) {
  if (!url || !url.startsWith("http")) return;

  try {
    const resp = await fetch(API_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url }),
    });
    const data = await resp.json();
    resultsByTab[tabId] = data;

    if (data.label === "phishing") {
      chrome.action.setBadgeBackgroundColor({ color: "#D93025", tabId });
      chrome.action.setBadgeText({ text: "!", tabId });
    } else if (data.label === "legitimate") {
      chrome.action.setBadgeBackgroundColor({ color: "#1E8E3E", tabId });
      chrome.action.setBadgeText({ text: "OK", tabId });
    } else {
      chrome.action.setBadgeText({ text: "", tabId });
    }
  } catch (err) {
    // API likely not running -- fail silently, badge stays blank.
    resultsByTab[tabId] = { error: "AMMDS API unreachable. Is `python -m api.app` running?" };
    chrome.action.setBadgeText({ text: "", tabId });
  }
}

chrome.tabs.onUpdated.addListener((tabId, changeInfo, tab) => {
  if (changeInfo.status === "complete" && tab.url) {
    checkUrl(tabId, tab.url);
  }
});

chrome.tabs.onActivated.addListener(({ tabId }) => {
  chrome.tabs.get(tabId, (tab) => {
    if (tab && tab.url && !resultsByTab[tabId]) {
      checkUrl(tabId, tab.url);
    }
  });
});

chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  if (message.type === "GET_RESULT") {
    sendResponse(resultsByTab[message.tabId] || null);
  }
  if (message.type === "RECHECK") {
    checkUrl(message.tabId, message.url).then(() => {
      sendResponse(resultsByTab[message.tabId] || null);
    });
    return true; // keep the message channel open for the async response
  }
});
