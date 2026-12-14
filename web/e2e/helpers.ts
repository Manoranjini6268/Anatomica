import { expect, type Page } from "@playwright/test";

export const MODEL = "fixture-tiny";

/** Open a route with the fixture model preselected (the app remembers it in localStorage). */
export async function open(page: Page, route = "workspace") {
  await page.addInitScript((model) => localStorage.setItem("anatomica.model", model), MODEL);
  await page.goto(`/#/${route}`);
  await expect(page.getByText("API offline")).toHaveCount(0);
}

/** Fill the Intervention lab form with a fixture-vocabulary patching experiment. */
export async function fillPatching(
  page: Page,
  opts: { name?: string; clean?: string; corrupt?: string; target?: string; alternative?: string } = {},
) {
  await page.getByLabel("Name").fill(opts.name ?? "e2e patching");
  await page.getByLabel("Clean prompt").fill(opts.clean ?? "the capital of France is");
  await page.getByLabel("Corrupted prompt").fill(opts.corrupt ?? "the capital of Italy is");
  await page.getByLabel("Target token").fill(opts.target ?? "Paris");
  await page.getByLabel("Alternative token").fill(opts.alternative ?? "Rome");
}

export async function runSweep(page: Page) {
  await page.getByRole("button", { name: "Run sweep" }).click();
  await expect(page.locator(".badge.completed").first()).toBeVisible({ timeout: 60_000 });
  await expect(page.getByRole("grid", { name: /Change in target minus alternative/ })).toBeVisible();
}
