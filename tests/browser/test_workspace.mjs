#!/usr/bin/env node
import assert from "node:assert/strict";
import fs from "node:fs/promises";
import path from "node:path";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const moduleDir = process.env.PLAYWRIGHT_MODULE_DIR;
const playwright = moduleDir ? require(path.join(moduleDir, "playwright")) : require("playwright");
const { chromium } = playwright;

const baseUrl = process.env.BASE_URL ?? "http://127.0.0.1:4173";
const evidenceDir = process.env.EVIDENCE_DIR ?? "/tmp/blackbox-browser-evidence";
await fs.mkdir(evidenceDir, { recursive: true });

const browser = await chromium.launch({
  headless: true,
  executablePath: process.env.CHROME_EXECUTABLE_PATH || undefined,
});
const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
const consoleErrors = [];
const failedRequests = [];
page.on("console", (message) => {
  if (message.type() === "error") consoleErrors.push(message.text());
});
page.on("requestfailed", (request) => {
  failedRequests.push(`${request.method()} ${request.url()} — ${request.failure()?.errorText ?? "failed"}`);
});

await page.goto(`${baseUrl}/`, { waitUntil: "networkidle" });
await page.locator("#workspace").waitFor({ state: "visible" });
assert.equal(await page.locator("#loadingState").isHidden(), true, "loading state should clear after the payload is ready");
await page.locator(".skip-link").focus();
assert.equal(await page.locator(".skip-link").innerText(), "Skip to analysis");
await page.locator(".skip-link").press("Enter");
assert.equal(await page.locator("#mainContent").evaluate((node) => node.id), "mainContent");
const renderedPayload = await page.evaluate(async () => {
  const response = await fetch("data/demo_payload.json", { cache: "no-store" });
  return response.json();
});
assert.match(await page.locator("h1").innerText(), /Does the person model/);
const metricText = await page.locator("#overviewMetrics").innerText();
assert.match(metricText, /HELD-OUT ACCURACY/);
assert.ok(metricText.includes(`${(renderedPayload.metrics.heldout.hybrid.accuracy * 100).toFixed(1)}%`));
assert.ok(metricText.includes(renderedPayload.metrics.heldout.hybrid.mean_correlation.toFixed(4)));
assert.ok(metricText.includes(`${renderedPayload.metrics.heldout.hybrid.mean_spread_ratio.toFixed(2)}`));
assert.ok((await page.locator("#modelDelta").innerText()).includes(`${(renderedPayload.metrics.heldout.delta * 100).toFixed(1)}%`));
assert.match(await page.locator("#comparisonNote").innerText(), /trails the average|beats the average/);
assert.match(await page.locator("#comparisonNote").innerText(), /percentage points/);
assert.match(await page.locator("#githubLink").getAttribute("href"), /github\.com\/amlfarhad\/blackbox-hackathon-ocb-labs/);

for (const target of ["compare", "inspect", "slices", "method", "readiness"]) {
  await page.locator(`[data-target="${target}"]`).click();
  await page.locator(`#${target}`).scrollIntoViewIfNeeded();
  await page.waitForTimeout(120);
}
const familyText = await page.locator("#familyTable").innerText();
assert.match(familyText, /Social energy/);
for (const family of renderedPayload.slices.question_families) {
  assert.ok(familyText.includes(`${(family.accuracy * 100).toFixed(1)}%`), `missing accuracy for ${family.label}`);
  assert.ok(familyText.includes(family.normalized_error.toFixed(3)), `missing normalized error for ${family.label}`);
}
const subgroupText = await page.locator("#subgroupTable").innerText();
for (const subgroup of renderedPayload.slices.subgroups) {
  assert.ok(subgroupText.includes(subgroup.normalized_error.toFixed(3)), `missing slice error for ${subgroup.label}`);
}
const worstText = await page.locator("#worstQuestions").innerText();
for (const question of renderedPayload.slices.worst_questions) {
  assert.ok(worstText.includes(question.normalized_error.toFixed(3)), `missing worst-question error for ${question.question_id}`);
}
assert.match(await page.locator("#caseQuestionText").innerText(), /.+/);
assert.match(await page.locator("#guardTable").innerText(), /Target exclusion/);

await page.locator("#stateSelect").selectOption("empty");
assert.match(await page.locator("#caseState").innerText(), /NO CASE SELECTED/);
await page.locator("#stateSelect").selectOption("insufficient");
assert.match(await page.locator("#caseState").innerText(), /INSUFFICIENT EVIDENCE/);
await page.locator("#stateSelect").selectOption("invalid");
assert.match(await page.locator("#caseState").innerText(), /INVALID DATA/);
await page.locator("#stateSelect").selectOption("failure");
assert.match(await page.locator("#caseStateBadge").innerText(), /HYBRID UNAVAILABLE/);
await page.locator("#stateSelect").selectOption("normal");
assert.match(await page.locator("#caseStateBadge").innerText(), /READY/);
assert.match(await page.locator("#evidenceChain").innerText(), /question family/);
await page.locator("#clearCaseButton").click();
assert.match(await page.locator("#caseState").innerText(), /NO CASE SELECTED/);
await page.locator("#questionSelect").selectOption({ index: 1 });
await page.locator("#personSelect").selectOption({ index: 1 });
await page.locator("#stateSelect").selectOption("normal");
assert.match(await page.locator("#caseStateBadge").innerText(), /READY/);

await page.screenshot({ path: path.join(evidenceDir, "workspace-desktop.png"), fullPage: true });
await page.setViewportSize({ width: 390, height: 844 });
await page.reload({ waitUntil: "networkidle" });
await page.locator("#workspace").waitFor({ state: "visible" });
assert.equal(await page.locator("body").evaluate((node) => node.scrollWidth <= window.innerWidth + 1), true, "mobile layout overflows horizontally");
await page.screenshot({ path: path.join(evidenceDir, "workspace-mobile.png"), fullPage: true });

await browser.close();
if (consoleErrors.length || failedRequests.length) {
  console.error(JSON.stringify({ consoleErrors, failedRequests }, null, 2));
  process.exitCode = 1;
}
console.log(JSON.stringify({
  status: "PASS",
  journey: "readout -> compare -> inspect -> slices -> method -> readiness",
  states: ["empty", "insufficient", "invalid", "failure"],
  consoleErrors: consoleErrors.length,
  failedRequests: failedRequests.length,
  evidenceDir,
}, null, 2));
