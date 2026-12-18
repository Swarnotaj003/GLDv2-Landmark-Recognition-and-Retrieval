"use strict";

const elements = {
  statusDot: document.querySelector("#status-dot"),
  serviceStatus: document.querySelector("#service-status"),
  testImageId: document.querySelector("#test-image-id"),
  previewButton: document.querySelector("#preview-button"),
  topK: document.querySelector("#top-k"),
  searchButton: document.querySelector("#search-button"),
  previewPanel: document.querySelector("#query-preview-panel"),
  queryPreview: document.querySelector("#query-preview"),
  queryLabel: document.querySelector("#query-label"),
  datasetHint: document.querySelector("#dataset-hint"),
  parameterCount: document.querySelector("#parameter-count"),
  galleryCount: document.querySelector("#gallery-count"),
  testCount: document.querySelector("#test-count"),
  landmarkClassCount: document.querySelector("#landmark-class-count"),
  message: document.querySelector("#page-message"),
  results: document.querySelector("#results-section"),
  resultsContext: document.querySelector("#results-context"),
  topKAccuracy: document.querySelector("#top-k-accuracy"),
  retrievalPrecision: document.querySelector("#retrieval-precision"),
  resultsTitle: document.querySelector("#results-title"),
  resultGrid: document.querySelector("#result-grid"),
};

let testImages = new Map();
let selectedTestImage = null;
let previewSequence = 0;

async function requestJson(path, options) {
  const response = await fetch(path, options);
  if (!response.ok) {
    let detail = `Request failed (${response.status})`;
    try {
      const body = await response.json();
      if (body.detail) detail = body.detail;
    } catch {
      // Fall back to the HTTP status when the server does not return JSON.
    }
    throw new Error(detail);
  }
  return response.json();
}

function showMessage(message) {
  elements.message.textContent = message;
  elements.message.hidden = false;
}

function setServiceState(message, state) {
  elements.serviceStatus.textContent = message;
  elements.statusDot.className = `status-dot ${state}`;
}

function makeImageUrl(path) {
  const url = new URL(path, window.location.origin);
  if (url.origin !== window.location.origin) {
    throw new Error("The API returned an image URL from an unexpected origin.");
  }
  return url.href;
}

function previewSelectedImage(event) {
  event.preventDefault();
  const sequence = ++previewSequence;
  elements.message.hidden = true;
  elements.results.hidden = true;
  elements.searchButton.disabled = true;

  const imageId = Number(elements.testImageId.value);
  const image = testImages.get(imageId);
  if (!Number.isInteger(imageId) || !image) {
    showMessage(
      `Enter a test image ID from 0 to ${Math.max(testImages.size - 1, 0)}.`,
    );
    elements.previewPanel.hidden = true;
    selectedTestImage = null;
    return;
  }

  selectedTestImage = null;
  elements.previewButton.disabled = true;
  elements.previewButton.textContent = "Loading…";
  elements.queryPreview.onload = () => {
    if (sequence !== previewSequence) return;
    selectedTestImage = image;
    elements.previewPanel.hidden = false;
    elements.queryLabel.textContent =
      `ID ${image.image_id} · ${image.landmark_name} (${image.landmark_id})`;
    elements.searchButton.disabled = false;
    elements.previewButton.disabled = false;
    elements.previewButton.textContent = "Preview";
  };
  elements.queryPreview.onerror = () => {
    if (sequence !== previewSequence) return;
    selectedTestImage = null;
    elements.previewPanel.hidden = true;
    elements.searchButton.disabled = true;
    elements.previewButton.disabled = false;
    elements.previewButton.textContent = "Preview";
    showMessage("The selected test image could not be loaded.");
  };
  elements.queryPreview.alt = `Test image ${image.image_id}: ${image.landmark_name}`;
  elements.queryPreview.src = makeImageUrl(image.image_url);
}

function formatPercent(value) {
  return `${(value * 100).toFixed(0)}%`;
}

function createResultCard(result, rank) {
  const card = document.createElement("article");
  card.className = "result-card";

  const imageWrap = document.createElement("div");
  imageWrap.className = "result-image-wrap";
  const image = document.createElement("img");
  image.src = makeImageUrl(result.image_url);
  image.alt = `Rank ${rank}: ${result.landmark_name}`;
  image.loading = "lazy";
  imageWrap.append(image);

  const rankBadge = document.createElement("span");
  rankBadge.className = "rank-badge";
  rankBadge.textContent = String(rank).padStart(2, "0");
  imageWrap.append(rankBadge);

  const body = document.createElement("div");
  body.className = "result-card-body";
  const title = document.createElement("h3");
  title.textContent = result.landmark_name;
  title.title = result.landmark_name;
  if (result.relevant) title.classList.add("relevant-label");
  const imageId = document.createElement("p");
  imageId.textContent = `ID ${result.image_id} · Landmark ${result.landmark_id}`;
  const score = document.createElement("div");
  score.className = "result-score";
  const scoreLabel = document.createElement("span");
  scoreLabel.textContent = "SIMILARITY";
  const scoreValue = document.createElement("strong");
  scoreValue.textContent = Number(result.similarity).toFixed(3);
  score.append(scoreLabel, scoreValue);
  body.append(title, imageId, score);
  card.append(imageWrap, body);
  return card;
}

function renderResults(data) {
  elements.topKAccuracy.textContent = formatPercent(
    data.recognition.top_k_accuracy,
  );
  elements.retrievalPrecision.textContent = formatPercent(
    data.retrieval.precision_at_k,
  );
  elements.resultsContext.textContent =
    `Test image ID ${data.test_image.image_id} · True label: ` +
    `${data.true_label.landmark_name} · Top ${data.top_k}`;
  elements.resultsTitle.textContent =
    `Test image ${data.test_image.image_id} · ${data.true_label.landmark_name}`;
  elements.resultGrid.replaceChildren(
    ...data.results.map((result, index) =>
      createResultCard(result, index + 1),
    ),
  );
  elements.results.hidden = false;
}

async function runSearch() {
  if (!selectedTestImage) return;

  const queryImageId = selectedTestImage.image_id;
  const topK = Number(elements.topK.value);
  if (!Number.isInteger(topK) || topK < 1 || topK > 10) {
    showMessage("Top K must be an integer from 1 to 10.");
    return;
  }
  elements.searchButton.disabled = true;
  elements.searchButton.textContent = "Searching…";
  elements.message.hidden = true;
  try {
    const result = await requestJson("/api/v1/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        test_image_id: queryImageId,
        top_k: topK,
      }),
    });
    if (selectedTestImage?.image_id !== queryImageId) return;
    renderResults(result);
  } catch (error) {
    showMessage(error.message);
  } finally {
    elements.searchButton.disabled = !selectedTestImage;
    elements.searchButton.textContent = "Search";
  }
}

async function initialize() {
  try {
    const [health, info, testData] = await Promise.all([
      requestJson("/health"),
      requestJson("/api/v1/info"),
      requestJson("/api/v1/test-images"),
    ]);

    testImages = new Map(
      testData.images.map((image) => [image.image_id, image]),
    );
    elements.testImageId.max = String(Math.max(testImages.size - 1, 0));
    elements.testImageId.disabled = testImages.size === 0;
    elements.previewButton.disabled = testImages.size === 0;
    elements.datasetHint.textContent =
      `Choose an ID from 0 to ${Math.max(testImages.size - 1, 0)} ` +
      `(${testData.total.toLocaleString()} test images).`;
    elements.parameterCount.textContent =
      Number(info.parameter_count).toLocaleString();
    elements.galleryCount.textContent =
      Number(info.training_images ?? info.gallery_images).toLocaleString();
    elements.testCount.textContent =
      Number(info.test_images ?? testData.total).toLocaleString();
    elements.landmarkClassCount.textContent =
      Number(info.landmark_classes).toLocaleString();
    setServiceState(`${health.status} · ${info.device}`, "ready");
  } catch (error) {
    setServiceState("Backend unavailable", "error");
    showMessage(`${error.message}. Check that the backend is running.`);
  }
}

elements.testImageId.addEventListener("input", () => {
  previewSequence += 1;
  selectedTestImage = null;
  elements.previewButton.disabled = false;
  elements.previewButton.textContent = "Preview";
  elements.previewPanel.hidden = true;
  elements.results.hidden = true;
  elements.searchButton.disabled = true;
});
document
  .querySelector("#query-image-form")
  .addEventListener("submit", previewSelectedImage);
elements.searchButton.addEventListener("click", runSearch);
initialize();
