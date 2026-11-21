const state = {
  payload: null,
  caseMap: new Map(),
  currentState: "normal",
};

const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => Array.from(document.querySelectorAll(selector));

function escapeText(value) {
  return String(value ?? "").replace(/[&<>"']/g, (character) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
  })[character]);
}

function safeExternalUrl(value) {
  const fallback = "https://github.com/amlfarhad/blackbox-hackathon-ocb-labs";
  try {
    const url = new URL(value, window.location.href);
    return url.protocol === "https:" && url.hostname === "github.com" ? url.href : fallback;
  } catch {
    return fallback;
  }
}

function validatePayload(payload) {
  const hasHeldoutMetrics = payload?.metrics?.heldout?.hybrid && payload?.metrics?.heldout?.baseline;
  const hasCollections = [payload?.profiles, payload?.questions, payload?.cases, payload?.guards].every(Array.isArray);
  const casesHaveIds = Array.isArray(payload?.cases) && payload.cases.every((item) => typeof item.case_id === "string");
  if (!payload?.schema_version || !hasCollections || !hasHeldoutMetrics || !casesHaveIds) {
    throw new Error("schema check failed");
  }
}

function formatPercent(value) {
  return value == null ? "—" : `${(Number(value) * 100).toFixed(1)}%`;
}

function formatDecimal(value, digits = 2) {
  return value == null ? "—" : Number(value).toFixed(digits);
}

function formatValue(value, type) {
  if (value == null) return "—";
  return type === "numeric" ? `${Math.round(value)}` : `${Number(value).toFixed(1)}`;
}

function getQuestion(questionId) {
  return state.payload.questions.find((question) => question.question_id === questionId);
}

function getPerson(personId) {
  return state.payload.profiles.find((profile) => profile.person_id === personId);
}

function renderMetrics() {
  const heldout = state.payload.metrics.heldout;
  const hybrid = heldout.hybrid;
  const baseline = heldout.baseline;
  const items = [
    {
      label: "Held-out accuracy",
      main: formatPercent(hybrid.accuracy),
      sub: `vs ${formatPercent(baseline.accuracy)}`,
      foot: `Δ <strong>${formatPercent(heldout.delta)}</strong> accuracy delta`,
    },
    {
      label: "Mean question correlation",
      main: formatDecimal(hybrid.mean_correlation, 4),
      sub: `vs ${formatDecimal(baseline.mean_correlation, 4)}`,
      foot: `${hybrid.per_question.length} held-out questions scored`,
    },
    {
      label: "Prediction spread ratio",
      main: formatDecimal(hybrid.mean_spread_ratio, 2),
      sub: "× observed spread",
      foot: `Baseline: <strong>${formatDecimal(baseline.mean_spread_ratio, 2)}×</strong>`,
    },
  ];
  $("#overviewMetrics").innerHTML = items.map((item, index) => `
    <div class="metric-item">
      <div class="metric-label">${item.label}</div>
      <div class="metric-values"><span class="metric-main ${index === 0 ? "is-lime" : ""}">${item.main}</span><span class="metric-sub">${item.sub}</span></div>
      <div class="metric-foot">${item.foot}</div>
    </div>`).join("");
}

function renderDecisionLine() {
  const heldout = state.payload.metrics.heldout;
  const hybrid = heldout.hybrid;
  const deltaPoints = `${Math.abs(Number(heldout.delta) * 100).toFixed(1)} percentage points`;
  const accuracyClause = heldout.delta < 0
    ? `trails the average by ${deltaPoints} on closeness`
    : `beats the average by ${deltaPoints} on closeness`;
  $("#decisionLine").innerHTML = `<span class="decision-label">DECISION IN ONE LINE</span><strong>The hybrid ${escapeText(accuracyClause)}.</strong><span>It still recovers respondent ordering at mean r ${formatDecimal(hybrid.mean_correlation, 4)}. Read the tradeoff in Compare, then trace one case before treating the result as deployment evidence.</span>`;
}

function renderSplit() {
  const split = state.payload.split;
  const blocks = [
    ["TRAIN", split.train_question_ids.length, "fit + calibration", ""],
    ["VALIDATION", split.validation_question_ids.length, "held aside", "is-validation"],
    ["HELD-OUT", split.heldout_question_ids.length, "never fit", "is-heldout"],
  ];
  $("#splitMap").innerHTML = blocks.map(([name, count, note, className]) => `
    <div class="split-block ${className}"><span class="split-title">${name}</span><span class="split-count">${count}</span><span class="split-note">questions / ${note}</span></div>`).join("");
}

function renderArchive() {
  const archive = state.payload.archive;
  $("#archiveMetrics").innerHTML = `
    <div><strong>${formatDecimal(archive.reported_correlation, 4)}</strong><span>reported correlation</span></div>
    <div><strong>${formatPercent(archive.reported_accuracy)}</strong><span>reported accuracy</span></div>`;
  $("#archiveCaveat").textContent = archive.caveat;
}

function renderCompare() {
  const heldout = state.payload.metrics.heldout;
  const baseline = heldout.baseline;
  const hybrid = heldout.hybrid;
  $("#modelDelta").textContent = formatPercent(heldout.delta);
  const barItems = [
    ["Baseline", baseline.accuracy, baseline.mean_correlation, ""],
    ["Hybrid", hybrid.accuracy, hybrid.mean_correlation, "is-hybrid"],
  ];
  $("#modelBars").innerHTML = barItems.map(([label, accuracy, correlation, className]) => `
    <div class="model-bar-row">
      <span class="model-bar-label">${label}</span>
      <div class="model-bar-track"><div class="model-bar-fill ${className}" style="width:${Math.max(0, Math.min(100, accuracy * 100))}%"></div></div>
      <span class="model-bar-value">${formatPercent(accuracy)}</span>
      <span class="model-bar-detail">mean r ${formatDecimal(correlation, 4)} · nMAE ${formatDecimal(label === "Hybrid" ? hybrid.mean_normalized_error : baseline.mean_normalized_error, 3)}</span>
    </div>`).join("");
  $("#familyTable").innerHTML = state.payload.slices.question_families.map((family) => `
    <tr><td><span class="family-label">${escapeText(family.label)}</span></td><td>${formatPercent(family.accuracy)}</td><td>${formatDecimal(family.normalized_error, 3)}</td><td>${formatDecimal(family.mean_correlation, 3)}</td></tr>`).join("");
  const strongest = [...state.payload.slices.question_families].sort((a, b) => b.mean_correlation - a.mean_correlation)[0];
  const weakest = [...state.payload.slices.question_families].sort((a, b) => a.mean_correlation - b.mean_correlation)[0];
  const deltaPoints = `${Math.abs(Number(heldout.delta) * 100).toFixed(1)} percentage points`;
  const accuracyReadout = heldout.delta < 0
    ? `On closeness, the hybrid trails the average by ${deltaPoints} on held-out accuracy.`
    : `On closeness, the hybrid beats the average by ${deltaPoints} on held-out accuracy.`;
  const orderingReadout = hybrid.mean_correlation > baseline.mean_correlation
    ? `On respondent ordering, it recovers a mean r of ${formatDecimal(hybrid.mean_correlation, 4)}.`
    : `On respondent ordering, it reaches a mean r of ${formatDecimal(hybrid.mean_correlation, 4)}.`;
  $("#comparisonNote").textContent = `${accuracyReadout} ${orderingReadout} The strongest family is ${strongest.label.toLowerCase()} (r ${formatDecimal(strongest.mean_correlation, 3)}); ${weakest.label.toLowerCase()} remains the weakest slice, so the verdict stays conditional.`;
}

function populateSelectors() {
  const questions = state.payload.questions.filter((question) => question.split === "heldout");
  const profiles = state.payload.profiles;
  $("#questionSelect").innerHTML = `<option value="">Choose a question…</option>${questions.map((question) => `<option value="${escapeText(question.question_id)}">${escapeText(question.question_id)} · ${escapeText(question.family_label)}</option>`).join("")}`;
  $("#personSelect").innerHTML = `<option value="">Choose a respondent…</option>${profiles.map((profile) => `<option value="${escapeText(profile.person_id)}">${escapeText(profile.label)}</option>`).join("")}`;
  $("#questionSelect").value = questions[0]?.question_id ?? "";
  $("#personSelect").value = profiles[0]?.person_id ?? "";
}

function formatOptionLabel(value) {
  return String(value).split(" - ")[0];
}

function renderCaseState(message, detail, icon = "!") {
  const panel = $("#caseState");
  panel.hidden = false;
  panel.innerHTML = `<span class="state-icon" aria-hidden="true">${escapeText(icon)}</span><div><p class="eyebrow">${escapeText(message)}</p><p>${escapeText(detail)}</p></div>`;
  $("#caseWorkspace").hidden = true;
  $("#caseStateBadge").textContent = message;
}

function renderEmptyCase() {
  const panel = $("#caseState");
  panel.hidden = false;
  panel.innerHTML = `<span class="state-icon" aria-hidden="true">↘</span><div><p class="eyebrow">NO CASE SELECTED</p><p>Choose one held-out question and one synthetic respondent to inspect the prediction trace.</p></div>`;
  $("#caseWorkspace").hidden = true;
  $("#caseStateBadge").textContent = "WAITING";
}

function renderNormalCase(question, person, row) {
  $("#caseState").hidden = true;
  $("#caseWorkspace").hidden = false;
  $("#caseStateBadge").textContent = "READY";
  $("#caseQuestionId").textContent = question.question_id;
  $("#caseFamily").textContent = question.family_label;
  $("#caseQuestionText").textContent = question.question_text;
  $("#caseOptions").innerHTML = question.options.map((option) => `<div class="option-item"><strong>${escapeText(formatOptionLabel(option))}</strong><span>${escapeText(option.includes(" - ") ? option.split(" - ").slice(1).join(" - ") : "scale point")}</span></div>`).join("");
  const models = [["Baseline", row.baseline, ""], ["Hybrid", row.hybrid, "is-hybrid"]];
  $("#predictionCompare").innerHTML = models.map(([label, prediction, className]) => {
    const normalized = ((prediction.value - row.low) / Math.max(row.high - row.low, 1)) * 100;
    return `<div class="prediction-row"><span class="prediction-model">${label}</span><span></span><span class="prediction-value">${formatValue(prediction.value, row.response_type)}</span><div class="prediction-track"><div class="prediction-fill ${className}" style="width:${Math.max(0, Math.min(100, normalized))}%"></div></div><span class="prediction-confidence">confidence ${Math.round(prediction.confidence * 100)}% <span class="confidence-bar"><span style="width:${prediction.confidence * 100}%"></span></span></span></div>`;
  }).join("");
  const evidence = row.hybrid.explanation;
  $("#evidenceFit").textContent = evidence.fit_scope;
  $("#evidenceChain").innerHTML = `<div class="evidence-row"><strong>${escapeText(evidence.family)}</strong><span>question family</span></div>${evidence.top_signals.map((signal) => `<div class="evidence-row"><strong>${escapeText(signal.label)}</strong><span class="evidence-direction-${signal.direction === "upward" ? "up" : "down"}">${escapeText(signal.direction)} · ${signal.value.toFixed(2)}</span></div>`).join("")}<p class="panel-note">${escapeText(evidence.short_reason)} The trace explains direction, not certainty.</p>`;
  $("#profileTraits").innerHTML = Object.entries(person.traits).map(([trait, value]) => `<div class="trait-row"><span>${escapeText(trait.replaceAll("_", " "))}</span><div class="trait-meter"><span style="width:${value * 100}%"></span></div></div>`).join("");
}

function renderCase() {
  if (!state.payload) return;
  const questionId = $("#questionSelect").value;
  const personId = $("#personSelect").value;
  if (state.currentState === "empty" || !questionId || !personId) {
    renderEmptyCase();
    return;
  }
  const question = getQuestion(questionId);
  const person = getPerson(personId);
  const row = state.caseMap.get(`${questionId}::${personId}`);
  if (!question || !person || !row) {
    renderEmptyCase();
    return;
  }
  if (state.currentState === "insufficient") {
    renderCaseState("INSUFFICIENT EVIDENCE", "This synthetic profile has its latent traits masked. The workspace withholds a rationale instead of inventing one.");
    return;
  }
  if (state.currentState === "invalid") {
    renderCaseState("INVALID DATA", "A required field is missing from the demo payload. Restore the normal workspace or rerun the artifact checks before trusting the output.");
    return;
  }
  if (state.currentState === "failure") {
    $("#caseState").hidden = true;
    $("#caseWorkspace").hidden = false;
    $("#caseStateBadge").textContent = "HYBRID UNAVAILABLE";
    $("#caseQuestionId").textContent = question.question_id;
    $("#caseFamily").textContent = question.family_label;
    $("#caseQuestionText").textContent = question.question_text;
    $("#caseOptions").innerHTML = question.options.map((option) => `<div class="option-item"><strong>${escapeText(formatOptionLabel(option))}</strong><span>${escapeText(option.includes(" - ") ? option.split(" - ").slice(1).join(" - ") : "scale point")}</span></div>`).join("");
    $("#predictionCompare").innerHTML = `<div class="state-panel"><span class="state-icon" aria-hidden="true">!</span><div><p class="eyebrow">MODEL UNAVAILABLE</p><p>The hybrid inference path failed for this case. The baseline remains visible as a fallback.</p></div></div><div class="prediction-row"><span class="prediction-model">Baseline</span><span></span><span class="prediction-value">${formatValue(row.baseline.value, row.response_type)}</span><div class="prediction-track"><div class="prediction-fill" style="width:50%"></div></div><span class="prediction-confidence">fallback confidence 36%</span></div>`;
    $("#evidenceChain").innerHTML = `<div class="evidence-row"><strong>Train mean</strong><span>fallback only</span></div><p class="panel-note">No hybrid rationale is shown because the model did not return a result.</p>`;
    $("#profileTraits").innerHTML = "";
    return;
  }
  renderNormalCase(question, person, row);
}

function renderSlices() {
  $("#subgroupTable").innerHTML = state.payload.slices.subgroups.map((slice) => `<tr><td><strong>${escapeText(slice.label)}</strong><br /><span class="table-caption">${escapeText(slice.basis)}</span></td><td>${slice.n_people}</td><td>${slice.n_predictions}</td><td>${formatDecimal(slice.normalized_error, 3)}</td></tr>`).join("");
  $("#worstQuestions").innerHTML = state.payload.slices.worst_questions.map((question) => `<li><div class="worst-question-name">${escapeText(question.question_id)}<span class="worst-question-family">${escapeText(question.label)}</span></div><span></span><span class="worst-question-mae">${formatDecimal(question.normalized_error, 3)} nMAE</span></li>`).join("");
  $("#robustnessGrid").innerHTML = state.payload.robustness.map((check) => `<div class="robustness-item ${check.status === "pass" ? "is-pass" : ""}"><span class="status-mini">${escapeText(check.status.toUpperCase())}</span><h4>${escapeText(check.label)}</h4><p>${escapeText(check.result)}</p></div>`).join("");
}

function renderMethod() {
  $("#guardTable").innerHTML = state.payload.guards.map((guard) => `<div class="guard-item"><span class="guard-status" aria-label="${escapeText(guard.status)}">${guard.status === "pass" ? "✓" : "!"}</span><strong>${escapeText(guard.label)}</strong><span>${escapeText(guard.detail)}</span></div>`).join("");
}

function setState(nextState) {
  state.currentState = nextState;
  renderCase();
}

function attachInteractions() {
  $("#questionSelect").addEventListener("change", renderCase);
  $("#personSelect").addEventListener("change", renderCase);
  $("#stateSelect").addEventListener("change", (event) => setState(event.target.value));
  $("#clearCaseButton").addEventListener("click", () => {
    $("#questionSelect").value = "";
    $("#personSelect").value = "";
    $("#stateSelect").value = "empty";
    setState("empty");
  });
  $$(".nav-button").forEach((button) => button.addEventListener("click", () => {
    document.getElementById(button.dataset.target)?.scrollIntoView({ behavior: "smooth", block: "start" });
  }));
  const sections = $$('[data-section]');
  const observer = new IntersectionObserver((entries) => {
    const visible = entries.filter((entry) => entry.isIntersecting).sort((a, b) => b.intersectionRatio - a.intersectionRatio)[0];
    if (!visible) return;
    $$(".nav-button").forEach((button) => button.classList.toggle("is-active", button.dataset.target === visible.target.id));
  }, { rootMargin: "-18% 0px -65% 0px", threshold: [0.1, 0.3, 0.6] });
  sections.forEach((section) => observer.observe(section));
}

async function loadPayload() {
  try {
    const response = await fetch("data/demo_payload.json", { cache: "no-store" });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const payload = await response.json();
    validatePayload(payload);
    state.payload = payload;
    state.caseMap.clear();
    payload.cases.forEach((item) => state.caseMap.set(item.case_id, item));
    $("#loadingState").hidden = true;
    $("#workspace").hidden = false;
    $("#footerSeed").textContent = `FIXED SEED — ${payload.seed}`;
    const githubUrl = safeExternalUrl(payload.github_url);
    $("#githubLink").href = githubUrl;
    $("#footerGithubLink").href = githubUrl;
    renderMetrics();
    renderDecisionLine();
    renderSplit();
    renderArchive();
    renderCompare();
    populateSelectors();
    renderSlices();
    renderMethod();
    attachInteractions();
    renderCase();
  } catch (error) {
    $("#loadingState").hidden = true;
    $("#fatalState").hidden = false;
    $("#fatalMessage").textContent = `The evidence layer could not be loaded (${error.message}).`;
  }
}

$("#retryButton")?.addEventListener("click", () => window.location.reload());
loadPayload();
