// @reproflow-generated v1 sha256=401138ea255ff1513b6c25ae5362478fcffcc2958a0b5fb19a1bda6ce1f9a0b8 failure=aHR0cHM6Ly93ZWJsbG0ubWxjLmFpLw
import { expect, test } from '@playwright/test';

test("ReproFlow: recorded bug on https://webllm.mlc.ai/", async ({ page }) => {
  const reproflowConsoleErrors: string[] = [];
  const reproflowHttpFailures: string[] = [];

  page.on('console', (message) => {
    if (message.type() === 'error') reproflowConsoleErrors.push(message.text());
  });
  page.on('pageerror', (error) => {
    reproflowConsoleErrors.push(error.message);
  });
  page.on('requestfailed', (request) => {
    reproflowHttpFailures.push(`${request.method()} 0 ${request.url()}`);
  });
  page.on('response', (response) => {
    if (response.status() >= 400) reproflowHttpFailures.push(`${response.request().method()} ${response.status()} ${response.url()}`);
  });

  await page.goto("https://webllm.mlc.ai/");

  await page.getByRole("link", { name: "Models" }).click();
  await page.getByRole("link", { name: "Home" }).click();
  await page.getByText("Get Started").click();
  await page.getByRole("link", { name: "demo site" }).click();

  // The recorded failure was the URL the app ended up on.
  await expect(page).not.toHaveURL("https://webllm.mlc.ai/");
});
