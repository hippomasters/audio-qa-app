import { expect, type Page, test } from "@playwright/test";
import { existsSync, renameSync } from "node:fs";
import { dirname, join } from "node:path";

/** A WAV file with a tone. Another frequency gives another recording. */
function tone(seconds: number, frequency: number): Buffer {
  const rate = 16000;
  const samples = seconds * rate;
  const file = Buffer.alloc(44 + samples * 2);
  file.write("RIFF", 0);
  file.writeUInt32LE(36 + samples * 2, 4);
  file.write("WAVEfmt ", 8);
  file.writeUInt32LE(16, 16);
  file.writeUInt16LE(1, 20);
  file.writeUInt16LE(1, 22);
  file.writeUInt32LE(rate, 24);
  file.writeUInt32LE(rate * 2, 28);
  file.writeUInt16LE(2, 32);
  file.writeUInt16LE(16, 34);
  file.write("data", 36);
  file.writeUInt32LE(samples * 2, 40);
  for (let i = 0; i < samples; i++) file.writeInt16LE(Math.round(6000 * Math.sin((2 * Math.PI * frequency * i) / rate)), 44 + i * 2);
  return file;
}

const add = (page: Page, name: string, frequency: number, seconds = 60) =>
  page.getByLabel("Recording files").setInputFiles({ name, mimeType: "audio/wav", buffer: tone(seconds, frequency) });

const audioTime = (page: Page) => page.getByRole("slider").first().getAttribute("aria-valuenow").then(Number);

async function ask(page: Page, question: string) {
  await page.getByLabel("Question", { exact: true }).fill(question);
  await page.keyboard.press("Enter");
  return page.getByRole("article", { name: question });
}

test.describe.configure({ mode: "serial" });

test("add a recording, ask, check the source and play it", async ({ page }) => {
  const errors: string[] = [];
  page.on("console", (m) => m.type() === "error" && errors.push(m.text()));
  page.on("pageerror", (e) => errors.push(e.message));

  await page.goto("/");
  await expect(page.getByRole("heading", { name: "Ask questions about a recording" })).toBeVisible();
  await add(page, "Budget meeting.wav", 300);
  await expect(page.getByRole("button", { name: "Choose a recording" })).toContainText("Budget meeting.wav");

  const answer = await ask(page, "How did the team get back under budget?");
  await expect(answer.getByText("They changed it to plastic")).toBeVisible();
  await expect(answer.locator("blockquote").first()).toContainText("plastic");

  await answer.getByRole("button", { name: "Play from 0:30" }).click();
  await expect(answer.getByRole("button", { name: "Pause" })).toBeVisible();
  await expect.poll(() => audioTime(page)).toBeGreaterThanOrEqual(32);
  await answer.getByRole("button", { name: "Pause" }).click();

  await answer.getByRole("button", { name: "Show in transcript" }).click();
  const transcript = page.getByRole("complementary", { name: "Transcript" });
  await expect(transcript.locator("mark").first()).toBeVisible();
  expect(errors).toEqual([]);
});

test("say clearly that the answer is not in the recording", async ({ page }) => {
  await page.goto("/");
  const answer = await ask(page, "Which TV company is the buyer?");
  await expect(answer.getByText("The recording does not contain the answer to this question.")).toBeVisible();
  await expect(answer.getByRole("button", { name: /Play/ })).toHaveCount(0);
});

test("open at the newest answer", async ({ page }) => {
  await page.setViewportSize({ width: 1000, height: 500 });
  await page.goto("/");
  await expect(page.locator(".evidence blockquote").first()).toBeAttached();
  await expect(page.getByRole("article").last()).toBeInViewport({ ratio: 1 });
  await page.mouse.move(500, 200);
  await page.mouse.wheel(0, -2000);
  await expect(page.getByRole("article").first().getByRole("heading")).toBeInViewport();
});

test("rename a speaker everywhere", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("button", { name: "Transcript", exact: true }).click();
  await page.getByRole("button", { name: "Rename Speaker 1" }).click();
  await page.getByLabel("Name of Speaker 1").fill("Sarah");
  await page.keyboard.press("Enter");
  await expect(page.getByRole("button", { name: "Rename Sarah" })).toBeVisible();
  await expect(page.locator(".evidence .speaker").first()).toHaveText("Sarah");
  await page.reload();
  await expect(page.locator(".evidence .speaker").first()).toHaveText("Sarah");
});

test("play from a line of the transcript", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("button", { name: "Transcript", exact: true }).click();
  const transcript = page.getByRole("complementary", { name: "Transcript" });
  await transcript.getByRole("button", { name: "Play from 0:40" }).click();
  await expect(transcript.locator("mark.now")).toBeVisible();
  await transcript.getByRole("button", { name: "Pause the recording" }).click();
  await transcript.getByRole("slider").focus();
  await page.keyboard.press("ArrowLeft");
  await expect(transcript.getByRole("slider")).toHaveAttribute("aria-valuetext", /^0:3\d of 1:00$/);
});

test("ask about several recordings", async ({ page }) => {
  await page.goto("/");
  await add(page, "Second meeting.wav", 500);
  await expect(page.getByRole("button", { name: "Recordings in progress" })).toHaveCount(0);
  await page.getByRole("button", { name: "Recordings to search" }).click();
  await page.getByLabel("All recordings").check();
  await page.keyboard.press("Escape");
  const answer = await ask(page, "What about the budget in both?");
  await expect(answer.getByText("Searched in: All recordings")).toBeVisible();
  await expect(answer.locator("blockquote").first()).toBeVisible();
});

test("cancel a recording and a question", async ({ page }) => {
  await page.goto("/");
  await add(page, "slow.wav", 700);
  const status = page.getByRole("button", { name: "Recordings in progress" });
  await expect(status).toContainText("Writing the transcript");
  const waiting = await ask(page, "a slow question");
  await expect(waiting.getByText("Waiting until slow.wav is ready")).toBeVisible();
  await status.click();
  await page.getByRole("button", { name: "Cancel slow.wav" }).click();
  await expect(status).toHaveCount(0);
  await expect(waiting.getByText("Writing the answer")).toBeVisible();
  await waiting.getByRole("button", { name: "Cancel this question" }).click();
  await expect(waiting).toHaveCount(0);
});

test("explain a file that cannot be used", async ({ page }) => {
  await page.goto("/");
  await page.getByLabel("Recording files").setInputFiles({ name: "notes.pdf", mimeType: "application/pdf", buffer: Buffer.from("x") });
  await expect(page.getByRole("alert")).toContainText("cannot read this type of file");
});

test("fit on a small screen", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 780 });
  await page.goto("/");
  await page.getByRole("button", { name: "Choose a recording" }).click();
  await page.getByRole("dialog").getByRole("button", { name: "Budget meeting.wav" }).click();
  await expect(page.locator(".evidence").first()).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
});

test("show a recording again when it cannot be deleted", async ({ page }) => {
  await page.route("**/api/recordings/*", (route) =>
    route.request().method() === "DELETE" ? route.fulfill({ status: 500, body: "" }) : route.continue(),
  );
  await page.goto("/");
  const picker = page.getByRole("button", { name: "Choose a recording" });
  const name = (await picker.locator(".name").textContent()) ?? "";
  await page.getByRole("button", { name: "More" }).click();
  await page.getByRole("button", { name: "Delete this recording" }).click();
  await page.getByRole("dialog").getByRole("button", { name: "Delete" }).click();
  await expect(page.getByRole("alert")).toContainText("Try again");
  await picker.click();
  await expect(page.getByRole("dialog").getByRole("button", { name })).toBeVisible();
});

test("say when the library cannot be used, and continue by itself", async ({ page, request }) => {
  const { logs } = (await (await request.get("/api/state")).json()) as { logs: string };
  const library = join(dirname(logs), "app.sqlite");
  const picker = page.getByRole("button", { name: "Choose a recording" });
  const fresh = await page.context().newPage();
  await page.goto("/");
  await expect(picker).toBeVisible();
  await expect.poll(() => existsSync(`${library}-wal`)).toBe(false); // no open connection
  renameSync(library, `${library}.away`);
  try {
    await expect(page.getByRole("alert").filter({ hasText: "cannot use its library" })).toBeVisible({ timeout: 15_000 });
    await fresh.goto("/");
    await expect(fresh.getByRole("heading", { name: "Audio Q&A cannot open your library" })).toBeVisible();
  } finally {
    renameSync(`${library}.away`, library);
  }
  await expect(page.getByRole("alert").filter({ hasText: "cannot use its library" })).toHaveCount(0, { timeout: 15_000 });
  await expect(picker).toBeVisible();
  await expect(fresh.getByRole("button", { name: "Choose a recording" })).toBeVisible();
  await fresh.close();
});

test("delete a recording and quit", async ({ page }) => {
  await page.goto("/");
  for (const left of [1, 0]) {
    await page.getByRole("button", { name: "More" }).click();
    await page.getByRole("button", { name: "Delete this recording" }).click();
    await page.getByRole("dialog").getByRole("button", { name: "Delete" }).click();
    if (left) await expect(page.getByRole("dialog", { name: /^Delete/ })).toHaveCount(0);
    else await expect(page.getByRole("heading", { name: "Ask questions about a recording" })).toBeVisible();
  }
  await page.getByRole("button", { name: "More" }).click();
  await page.getByRole("button", { name: "Quit Audio Q&A" }).click();
  await page.getByRole("dialog").getByRole("button", { name: "Quit" }).click();
  await expect(page.getByRole("heading", { name: "Audio Q&A is closed" })).toBeVisible();
});

test("download the models at first start", async ({ page }) => {
  await page.goto("http://127.0.0.1:47902/");
  await page.getByRole("button", { name: /^Download/ }).click();
  await expect(page.getByRole("heading", { name: "Ask questions about a recording" })).toBeVisible();
});
