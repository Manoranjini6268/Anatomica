import { expect, test } from "@playwright/test";
import { MODEL, fillPatching, open, runSweep } from "./helpers";

test.describe.configure({ mode: "serial" });

test("workspace lists allowlisted models and loads the fixture", async ({ page }) => {
  await open(page);
  const table = page.locator("table").first();
  for (const id of ["gpt2-small", "pythia-70m-deduped", MODEL]) {
    await expect(table.getByText(id, { exact: true })).toBeVisible();
  }
  const row = table.locator("tr", { hasText: MODEL });
  await row.getByRole("button", { name: "Load" }).click();
  await expect(page.getByText(/loaded fixture-tiny in/)).toBeVisible();
  await expect(row.getByText("loaded", { exact: true })).toBeVisible();
  // Weights hash is recorded once loaded.
  await expect(row.locator("td.mono.muted")).not.toHaveText("not loaded yet");
  await expect(page.locator("nav .status")).toContainText(`model: ${MODEL}`);
});

test("token lens final row agrees with the model output", async ({ page }) => {
  await open(page, "lens");
  await page.getByLabel("Prompt").fill("the capital of France is");
  await page.getByRole("button", { name: /Run forward pass/ }).click();
  await expect(page.getByRole("grid", { name: /Logit lens/ })).toBeVisible();
  // 6 tokens incl. BOS, each shown with position:id.
  await expect(page.locator(".tokens .token")).toHaveCount(6);
  const output = page.locator(".panel", { hasText: "Model output at position 5" }).locator("tbody tr").first();
  const lens = page.locator(".panel", { hasText: "resid_post (final) · position 5" }).locator("tbody tr").first();
  await expect(lens).toBeVisible();
  await expect(lens).toHaveText((await output.textContent())!);
});

test("attention shows causal mask as n/a and reuses the layer cache", async ({ page }) => {
  await open(page, "attention");
  await page.getByLabel("Prompt").fill("the capital of France is");
  await page.getByRole("button", { name: "Inspect" }).click();
  const grid = page.getByRole("grid", { name: /Attention pattern layer 0 head 0/ });
  await expect(grid).toBeVisible();
  // Hover above the diagonal (query 0, key 5): must read as not computed, never as zero.
  const box = (await grid.boundingBox())!;
  await page.mouse.move(box.x + 150 + 5 * 40 + 10, box.y + 64 + 8);
  await expect(page.locator(".heatmap-info")).toContainText("n/a");
  await page.getByRole("button", { name: "L0H2" }).click();
  await expect(page.getByRole("heading", { name: /L0H2/ })).toContainText("(from cache)");
});

test("misaligned prompts are flagged before running", async ({ page }) => {
  await open(page, "lab");
  await fillPatching(page, { corrupt: "the capital city of Italy is" });
  await page.getByRole("button", { name: "Check token alignment" }).click();
  await expect(page.getByText(/Clean has 6 tokens, corrupted has 7/)).toBeVisible();
});

test("multi-token target fails with a clear error and no run", async ({ page }) => {
  await open(page, "lab");
  await fillPatching(page, { name: "e2e bad target", target: "New York" });
  await page.getByRole("button", { name: "Run sweep" }).click();
  await expect(page.locator(".badge.failed").first()).toBeVisible();
  await expect(page.getByRole("alert").first()).toContainText("invalid_input");
  await expect(page.getByRole("alert").first()).toContainText("single token");
  await expect(page.getByRole("grid", { name: /Change in target minus alternative/ })).toHaveCount(0);
});

test("flagship workflow: patch, inspect a cell, export", async ({ page }) => {
  await open(page, "lab");
  await fillPatching(page, { name: "e2e flagship" });
  await page.getByRole("button", { name: "Check token alignment" }).click();
  await expect(page.locator(".token.diff")).toHaveCount(2); // France / Italy in both strips
  await runSweep(page);

  // Clean − corrupted gap equals max delta (layer-0 resid_pre patch at the differing token).
  const metric = (label: string) =>
    page.getByText(label, { exact: true }).locator("xpath=following-sibling::div[1]");
  const gap = await metric("clean − corrupted gap").innerText();
  await expect(metric("max Δ")).toHaveText(gap);

  // Keyboard: focus the heatmap, move to L0 · position 4 and select it.
  const grid = page.getByRole("grid", { name: /Change in target minus alternative/ });
  await grid.focus();
  for (let i = 0; i < 4; i++) await page.keyboard.press("ArrowRight");
  await page.keyboard.press("Enter");
  const detail = page.locator(".panel", { hasText: "Selected intervention" });
  await expect(detail).toContainText("blocks.0.hook_resid_pre");
  // The patched run is the corrupted one; the clean token being patched in is shown after the arrow.
  await expect(detail).toContainText("4 (Italy ← France)");
  await expect(detail.locator("tr", { hasText: "metric" }).locator("td.num").last()).toHaveText(gap);
  const provenance = page.getByRole("heading", { name: "Provenance" }).locator("xpath=following-sibling::div[1]");
  await expect(provenance).toContainText("model_hash");
  await expect(provenance).toContainText("env.metric_definition");

  const download = page.waitForEvent("download");
  await page.getByRole("button", { name: /Export bundle/ }).click();
  expect((await download).suggestedFilename()).toMatch(/^exp_.*_run_.*\.zip$/);
});

test("cancelling a sweep never records a run", async ({ page, request }) => {
  // Slow the sweep down as far as the fixture allows: one cell per forward pass.
  await request.put("/settings", { data: { patch_batch_size: 1 } });
  await open(page, "lab");
  await fillPatching(page, { name: "e2e cancelled" });
  await page.getByLabel("Hook").selectOption("attn_out");
  await page.getByRole("button", { name: "Run sweep" }).click();
  // The fixture sweep is fast; the button may disappear before it can be clicked.
  await page.getByRole("button", { name: "Cancel" }).click({ timeout: 5_000 }).catch(() => undefined);
  const status = page.locator(".badge.cancelled, .badge.completed").first();
  await expect(status).toBeVisible();
  const experimentId = new URL(page.url().replace("#/", "")).searchParams.get("experiment")!;
  const exp = await (await request.get(`/experiments/${experimentId}`)).json();
  if ((await status.innerText()) === "cancelled") {
    expect(exp.status).toBe("cancelled");
    expect(exp.runs).toHaveLength(0);
  } else {
    // The fixture model is fast; if the sweep beat the click it must be a complete run.
    expect(exp.runs).toHaveLength(1);
  }
  await request.put("/settings", { data: { patch_batch_size: 16 } });
});

test("compare marks two identical runs as reproduced", async ({ page, request }) => {
  const list = await (await request.get("/experiments")).json();
  const runs: string[] = list.experiments
    .filter((e: { name: string; latest_run_id: string | null }) => e.latest_run_id && e.name === "e2e flagship")
    .map((e: { latest_run_id: string }) => e.latest_run_id);
  expect(runs.length).toBeGreaterThanOrEqual(1);
  // Re-run the flagship from the Workspace's recent list to get a second run.
  await open(page);
  await page.locator("tr.clickable", { hasText: "e2e flagship" }).first().click();
  await expect(page.getByLabel("Name")).toHaveValue("e2e flagship");
  await runSweep(page);
  const after = await (await request.get("/experiments")).json();
  const second = after.experiments.find(
    (e: { name: string; latest_run_id: string | null }) => e.name === "e2e flagship" && !runs.includes(e.latest_run_id!),
  );
  expect(second).toBeTruthy();

  await open(page, "compare");
  await page.getByLabel("Run A").selectOption(runs[0]);
  await page.getByLabel("Run B").selectOption(second.latest_run_id);
  await page.getByRole("button", { name: "Compare" }).click();
  await expect(page.locator(".badge.reproduced")).toBeVisible();
  await expect(page.locator("tr", { hasText: "delta" }).locator(".badge")).toHaveText(/within_tolerance|equal/);
});

test("settings: budgets are enforced and cleanup works", async ({ page, request }) => {
  await open(page, "settings");
  await page.getByLabel("Max sequence length (tokens)").fill("4");
  await page.getByRole("button", { name: "Save settings" }).click();
  await expect(page.getByText("Saved.")).toBeVisible();
  const tooLong = await request.post("/tokenize", { data: { model: MODEL, prompt: "the capital of France is" } });
  expect(tooLong.status()).toBe(413);
  expect((await tooLong.json()).error.code).toBe("resource_limit");

  await page.getByLabel("Max sequence length (tokens)").fill("128");
  await page.getByRole("button", { name: "Save settings" }).click();
  await page.getByRole("button", { name: /Clear cache/ }).click();
  await expect(page.locator(".notice")).toContainText("artifact_bytes");
});

test("circuits: candidates, joint intervention, paths and annotations", async ({ page }) => {
  await open(page, "circuits");
  await page.getByLabel("Name").fill("e2e circuit");
  await page.getByLabel("Clean prompt").fill("the capital of France is");
  await page.getByLabel("Corrupted prompt").fill("the capital of Italy is");
  await page.getByLabel("Target token").fill("Paris");
  await page.getByLabel("Alternative token").fill("Rome");
  await page.getByLabel("Top heads").fill("3");
  await page.getByLabel("Max paths").fill("4");
  await page.getByRole("button", { name: "Find candidates" }).click();

  await expect(page.getByRole("note")).toContainText("None of this establishes a circuit");
  await expect(page.getByText(/Heads \(top 3 by \|head patching delta\|\)/)).toBeVisible();
  await expect(page.getByText("Selected (3):")).toBeVisible();
  await expect(page.getByRole("img", { name: /Candidate paths among 3 heads/ })).toBeVisible();

  // Switch the head map to descriptive DLA and back.
  await page.getByLabel(/Direct logit attribution, clean run/).check();
  await expect(page.getByRole("grid", { name: /Direct logit attribution, clean run/ })).toBeVisible();

  // Toggle a head off via the keyboard, then test the reduced set as a new run.
  const grid = page.getByRole("grid", { name: /Direct logit attribution, clean run/ });
  const selectedBefore = await page.getByText("Selected (3):").locator("xpath=following-sibling::span[1]").innerText();
  const [first] = selectedBefore.split(", ");
  const [, layer, head] = first.match(/L(\d+)H(\d+)/)!.map(Number);
  await grid.focus();
  for (let i = 0; i < layer; i++) await page.keyboard.press("ArrowDown");
  for (let i = 0; i < head; i++) await page.keyboard.press("ArrowRight");
  await page.keyboard.press("Enter");
  await expect(page.getByText("Selected (2):")).toBeVisible();
  await page.getByRole("button", { name: "Test these heads" }).click();
  await expect(page.getByText("Heads (user):")).toBeVisible();
  await expect(page.locator("tbody tr", { hasText: first })).toHaveCount(0);

  // Annotate the experiment.
  await page.getByLabel("Note about experiment").fill("hypothesis: the remaining heads carry most of the effect");
  await page.getByRole("button", { name: "Add note" }).click();
  await expect(page.getByLabel("Annotations").getByText("the remaining heads carry most of the effect")).toBeVisible();
  await expect(page.getByLabel("Annotations").locator(".badge.note-hypothesis")).toBeVisible();
});

test("suites: validate, run, aggregate and open a case run", async ({ page }) => {
  await open(page, "suites");
  const editor = page.getByLabel(/Suite definition/);
  await expect(editor).toHaveValue(/fixture-sanity/); // example preloaded
  const suite = {
    name: "e2e suite",
    defaults: { kind: "patching", model: "fixture-tiny", hook: "resid_pre", seed: 0 },
    cases: [
      { name: "France", clean_prompt: "the capital of France is", corrupt_prompt: "the capital of Italy is",
        target: "Paris", alternative: "Rome", expect: { clean_gt_corrupt: true } },
      { name: "Japan", clean_prompt: "the capital of Japan is", corrupt_prompt: "the capital of Egypt is",
        target: "Tokyo", alternative: "Cairo" },
      { name: "two-token target", clean_prompt: "the capital of France is", corrupt_prompt: "the capital of Italy is",
        target: "New York", alternative: "Rome" },
    ],
  };

  // Broken JSON and invalid cases are rejected before anything runs.
  await editor.fill("{ not json");
  await page.getByRole("button", { name: "Run suite" }).click();
  await expect(page.getByText(/does not parse/)).toBeVisible();
  await editor.fill(JSON.stringify({ ...suite, cases: [...suite.cases, { kind: "bogus" }] }));
  await page.getByRole("button", { name: "Run suite" }).click();
  await expect(page.getByText(/Case 4/)).toBeVisible();

  await editor.fill(JSON.stringify(suite));
  await page.getByRole("button", { name: "Run suite" }).click();
  await expect(page.getByRole("heading", { name: /e2e suite/ }).locator(".badge.completed")).toBeVisible({ timeout: 60_000 });
  await expect(page.locator(".tile", { hasText: "cases completed" })).toContainText("2 / 3");
  await expect(page.locator(".tile", { hasText: "cases completed" })).toContainText("1 error");
  await expect(page.getByRole("img", { name: /gap for 2 cases/ })).toBeVisible();
  const cases = page.getByRole("table", { name: "Suite cases" });
  await expect(cases.locator("tbody tr", { hasText: "two-token target" })).toContainText(/single token|invalid_input/);
  await expect(page.getByRole("row", { name: /e2e suite/ })).toBeVisible(); // saved list

  await page.getByRole("button", { name: "Open run for France" }).click();
  await expect(page).toHaveURL(/#\/lab\?experiment=exp_/);
  await expect(page.getByLabel("Clean prompt")).toHaveValue("the capital of France is");
});
