import { expect, type Page, test } from "@playwright/test";
import { existsSync, renameSync } from "node:fs";
import { dirname, join } from "node:path";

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

async function ask(page: Page, question: string) {
  await page.getByLabel("Question", { exact: true }).fill(question);
  await page.keyboard.press("Enter");
  return page.getByRole("article", { name: question });
}

test.describe.configure({ mode: "serial" });

const playing = (page: Page) => page.locator(".w.on");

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
  await answer.getByRole("button", { name: /^Play Speaker 1 at 0:[23]/ }).first().click();
  await expect(playing(page)).toHaveCount(1);
  await expect(page.locator(".seat.talking")).toHaveCount(1);
  await answer.getByRole("button", { name: "Stop" }).first().click();
  await expect(playing(page)).toHaveCount(0);
  expect(errors).toEqual([]);
});

test("a phrase of the answer leads to the words behind it", async ({ page }) => {
  await page.goto("/");
  const answer = page.getByRole("article").first();
  const phrase = answer.locator(".answer .said").last();
  await phrase.hover();
  await expect(answer.locator(".proof-line path")).toHaveAttribute("d", /^M\d/);
  await expect(answer.locator("blockquote .hit").first()).toBeVisible();
  await page.mouse.move(1, 1);
  await expect(answer.locator(".proof-line")).toHaveCount(0);
  await phrase.focus();
  await page.keyboard.press("Enter");
  await expect(playing(page)).toHaveCount(1);
  await expect(playing(page)).toHaveCount(0, { timeout: 20_000 });
  await answer.getByRole("button", { name: /^Hear the proof/ }).click();
  await expect(playing(page)).toHaveCount(1);
  await answer.getByRole("button", { name: "Stop" }).first().click();
});

test("say clearly that no answer was found", async ({ page }) => {
  await page.goto("/");
  const answer = await ask(page, "Which TV company pays for the prototype?");
  await expect(answer.getByText("No answer was found in this recording.")).toBeVisible();
  await expect(answer.getByText("These are the closest things that were said.")).toBeVisible();
  await expect(answer.locator("blockquote").first()).toContainText("prototype");
  await expect(answer.getByRole("button", { name: /^Hear the proof/ })).toHaveCount(0);
});

test("open at the newest answer", async ({ page }) => {
  await page.setViewportSize({ width: 1000, height: 600 });
  await page.goto("/");
  await expect(page.locator(".quote blockquote").first()).toBeAttached();
  await expect(page.getByRole("article").last().getByRole("heading")).toBeInViewport();
  await page.mouse.move(700, 300);
  await page.mouse.wheel(0, -3000);
  await expect(page.getByRole("article").first().getByRole("heading")).toBeInViewport();
});

test("the notes button covers no text", async ({ page }) => {
  for (const width of [390, 700, 800, 1000, 1200, 1270, 1300, 1440]) {
    await page.setViewportSize({ width, height: 800 });
    await page.goto("/");
    await expect(page.locator(".quote blockquote").first()).toBeAttached();
    const covered = await page.evaluate(() => {
      document.querySelector("article")?.scrollIntoView({ block: "start" });
      const b = document.querySelector(".notes-button")?.getBoundingClientRect();
      if (!b) return -1;
      return [...document.querySelectorAll("article h2, article button, article p")].filter((e) => {
        const r = e.getBoundingClientRect();
        return r.width > 0 && r.left < b.right && r.right > b.left && r.top < b.bottom && r.bottom > b.top;
      }).length;
    });
    expect(covered, `width ${width}`).toBe(0);
  }
});

test("what came before and after a quote", async ({ page }) => {
  await page.goto("/");
  const quote = page.locator(".quote").first();
  const lines = await quote.locator("[data-line]").count();
  await quote.getByRole("button", { name: "What came before" }).click();
  await expect.poll(() => quote.locator("[data-line]").count()).toBeGreaterThan(lines);
  await expect(quote.locator(".context").first()).toBeVisible();
});

test("name a voice at the table", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("button", { name: /^Speaker 1, \d+% of the talking/ }).click();
  await page.getByRole("button", { name: "Hear this voice" }).click();
  await expect(page.locator(".seat.talking")).toHaveCount(1);
  await page.getByLabel("Name of Speaker 1").fill("Sarah");
  await page.keyboard.press("Enter");
  await expect(page.getByRole("button", { name: /^Sarah, \d+%/ })).toBeVisible();
  await expect(page.locator(".quote .speaker").first()).toContainText("Sarah");
  await page.reload();
  await expect(page.locator(".quote .speaker").first()).toContainText("Sarah");
});

test("find every time a word was said", async ({ page }) => {
  await page.goto("/");
  await page.locator(".quote .w", { hasText: "design" }).first().click();
  const side = page.getByRole("complementary", { name: "Word trail" });
  await expect(side.getByText("Said 2 times")).toBeVisible();
  await side.getByLabel("Word", { exact: true }).fill("budget");
  await page.keyboard.press("Enter");
  await expect(side.getByText("Said 1 time")).toBeVisible();
  await side.getByRole("button", { name: /^Play every mention/ }).click();
  await expect(page.locator(".seat.talking")).toHaveCount(1);
  await side.getByRole("button", { name: "Close" }).click();
  await expect(side).toHaveCount(0);
});

test("keep notes, cut a clip and save both", async ({ page }) => {
  await page.goto("/");
  const answer = page.getByRole("article").first();
  await answer.getByRole("button", { name: "Keep in notes" }).click();
  const notes = page.getByRole("complementary", { name: "Notes" });
  await expect(notes.getByRole("listitem")).toHaveCount(1);
  expect((await notes.getByRole("button", { name: /^Remove/ }).boundingBox())?.height).toBeLessThan(30);

  const words = answer.locator("blockquote").first().locator(".w");
  const from = await words.nth(0).boundingBox();
  const to = await words.nth(3).boundingBox();
  if (!from || !to) throw new Error("the words are not on the page");
  await page.mouse.move(from.x + 1, from.y + from.height / 2);
  await page.mouse.down();
  await page.mouse.move(to.x + to.width - 1, to.y + to.height / 2, { steps: 6 });
  await page.mouse.up();
  const cutter = page.getByRole("toolbar", { name: "Selected words" });
  const sound = page.waitForEvent("download");
  await cutter.getByRole("link", { name: "Save the sound" }).click();
  expect((await sound).suggestedFilename()).toMatch(/^Budget meeting .*\.wav$/);
  await cutter.getByRole("button", { name: "Keep this clip" }).click();
  await expect(notes.getByRole("listitem")).toHaveCount(2);
  await expect(cutter).toHaveCount(0);

  const file = page.waitForEvent("download");
  await notes.getByRole("link", { name: "Save as Markdown" }).click();
  expect((await file).suggestedFilename()).toBe("Budget meeting.md");
  await page.evaluate(() => (window.print = () => document.body.setAttribute("data-printed", "yes")));
  await notes.getByRole("button", { name: "Save as PDF" }).click();
  await expect(page.locator("body")).toHaveAttribute("data-printed", "yes");
  await page.emulateMedia({ media: "print" });
  await expect(notes.getByText("Budget meeting.wav")).toBeVisible();
  await expect(notes.getByText("They changed it to plastic")).toBeVisible();
  await expect(page.locator(".main")).toBeHidden();
  await page.emulateMedia({ media: null });
  await notes.getByRole("button", { name: /^Remove/ }).last().click();
  await expect(notes.getByRole("listitem")).toHaveCount(1);
});

test("read, search and play the full transcript", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("button", { name: "Full transcript" }).click();
  const transcript = page.getByRole("region", { name: "Full transcript" });
  await expect(transcript.locator(".line.cited").first()).toBeVisible();
  await transcript.getByLabel("Search what was said").fill("comfortable");
  await expect(transcript.getByText("1 of 1")).toBeVisible();
  await transcript.locator(".line.current").click();
  await expect(transcript.locator(".w.on")).toHaveCount(1);
  await transcript.getByRole("button", { name: "Pause the recording" }).click();
  await transcript.getByRole("slider").focus();
  await page.keyboard.press("ArrowLeft");
  await expect(transcript.getByRole("slider")).toHaveAttribute("aria-valuetext", /^0:3\d of 1:00$/);
  await page.keyboard.press("Escape");
  await expect(transcript).toHaveCount(0);
});

test("show a quote in the transcript", async ({ page }) => {
  await page.goto("/");
  await page.locator(".quote").first().getByRole("button", { name: "Show in transcript" }).click();
  await expect(page.locator(".line.cited").first()).toBeInViewport();
});

test("correct a line that was misheard", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("button", { name: "Full transcript" }).click();
  await page.getByRole("button", { name: "Correct" }).click();
  await page.locator(".line", { hasText: "ergonomics" }).click();
  await page.getByLabel("Corrected line").fill("The prototype showed us the economics of the design.");
  await page.keyboard.press("Enter");
  await expect(page.locator(".line", { hasText: "economics" })).toBeVisible();
  await page.keyboard.press("Control+k");
  await page.getByLabel("Search in all recordings").fill("economics of the");
  await expect(page.locator(".result em")).toHaveText("economics of the");
  await page.getByRole("button", { name: /economics of the design/ }).click();
  await expect(page.locator(".line", { hasText: "economics" })).toBeInViewport();
});

test("rename a recording, and use the keyboard", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("button", { name: "More" }).click();
  await page.getByRole("button", { name: "Rename this recording" }).click();
  await page.getByLabel("Name of the recording").fill("Budget");
  await page.keyboard.press("Enter");
  const picker = page.getByRole("button", { name: "Choose a recording" });
  await expect(picker).toHaveText("Budget");
  await picker.focus();
  await page.keyboard.press("n");
  await expect(page.getByRole("complementary", { name: "Notes" })).toBeVisible();
  await page.keyboard.press("t");
  await expect(page.getByRole("region", { name: "Full transcript" })).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(page.getByRole("region", { name: "Full transcript" })).toHaveCount(0);
  await page.keyboard.press("t");
  await expect(page.getByRole("region", { name: "Full transcript" })).toBeVisible();
  const focused = await page.evaluate(() => {
    document.body.dispatchEvent(new KeyboardEvent("keydown", { key: "/", bubbles: true, cancelable: true }));
    return document.activeElement?.hasAttribute("data-question");
  });
  expect(focused).toBe(true);
  await page.keyboard.type("n t /");
  await expect(page.getByLabel("Question", { exact: true })).toHaveValue("n t /");
  await expect(page.getByRole("region", { name: "Full transcript" })).toHaveCount(0);
});

test("choose the colours and keep them", async ({ page }) => {
  await page.emulateMedia({ colorScheme: "light" });
  await page.goto("/");
  await page.getByRole("button", { name: "More" }).click();
  await page.getByRole("button", { name: "Settings" }).click();
  await page.getByText("Dark", { exact: true }).click();
  await page.getByRole("button", { name: "Done" }).click();
  await page.reload();
  await expect(page.locator("body")).toHaveCSS("background-color", "rgb(23, 24, 28)");
});

test("start with the computer can be switched off", async ({ page }) => {
  const open = async () => {
    await page.goto("/");
    await page.getByRole("button", { name: "More" }).click();
    await page.getByRole("button", { name: "Settings" }).click();
    return page.getByRole("checkbox", { name: /^Start with the computer/ });
  };
  const box = await open();
  await expect(box).toBeChecked();
  await box.click();
  await expect(box).not.toBeChecked();
  await expect(await open()).not.toBeChecked();
});

test("the installed page explains when the application does not run", async ({ page, request }) => {
  const manifest = (await (await request.get("/manifest.webmanifest")).json()) as { icons: { src: string }[] };
  for (const icon of manifest.icons) expect((await request.get(icon.src)).ok()).toBe(true);
  await page.goto("/");
  await page.evaluate(() => navigator.serviceWorker.ready);
  await page.reload();
  await page.context().setOffline(true);
  await page.goto("/");
  await expect(page.getByRole("heading", { name: "Audio Q&A does not run" })).toBeVisible();
  await page.context().setOffline(false);
  await expect(page.getByRole("button", { name: "Choose a recording" })).toBeVisible({ timeout: 15_000 });
});

test("an incomplete file keeps its warning", async ({ page }) => {
  await page.goto("/");
  const whole = tone(60, 900);
  await page.getByLabel("Recording files").setInputFiles({ name: "cut.wav", mimeType: "audio/wav", buffer: whole.subarray(0, whole.length / 2) });
  await page.getByRole("button", { name: "Choose a recording" }).click();
  await page.getByRole("dialog").getByRole("button", { name: "cut.wav" }).click();
  await expect(page.getByRole("note")).toContainText("This file is incomplete or damaged.");
  await page.reload();
  await expect(page.getByRole("note")).toBeVisible();
  await page.getByRole("button", { name: "More" }).click();
  await page.getByRole("button", { name: "Delete this recording" }).click();
  await page.getByRole("dialog").getByRole("button", { name: "Delete" }).click();
  await expect(page.getByRole("note")).toHaveCount(0);
});

test("sources that cannot load say so", async ({ page }) => {
  await page.route(/\/api\/recordings\/[0-9a-f]{16}$/, (route) => route.fulfill({ status: 500, body: "" }));
  await page.goto("/");
  const answer = page.getByRole("article").first();
  await expect(answer.getByText("The sources of this answer could not be loaded.")).toBeVisible({ timeout: 10_000 });
  await page.unrouteAll();
  await answer.getByRole("button", { name: "Try again" }).click();
  await expect(answer.locator("blockquote").first()).toBeVisible();
});

test("a failed retry keeps the question", async ({ page }) => {
  await page.goto("/");
  const question = await ask(page, "unusable reply");
  await expect(question.getByRole("button", { name: "Try again" })).toBeVisible();
  await page.route(/\/retry$/, (route) => route.fulfill({ status: 500, body: "" }));
  await question.getByRole("button", { name: "Try again" }).click();
  await expect(page.getByRole("alert")).toBeVisible();
  await page.unrouteAll();
  await page.reload();
  await expect(question).toHaveCount(1);
  await question.getByRole("button", { name: "Delete this question" }).click();
  await expect(question).toHaveCount(0);
});

test("ask about several recordings", async ({ page }) => {
  await page.goto("/");
  await add(page, "Second meeting.wav", 500);
  await expect(page.getByRole("button", { name: "Recordings in progress" })).toHaveCount(0);
  await page.getByRole("button", { name: "Recordings to search" }).click();
  await page.getByRole("checkbox", { name: "All recordings" }).check();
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

test("ask before an answer is deleted", async ({ page }) => {
  await page.goto("/");
  const answer = await ask(page, "Is this answer kept?");
  await expect(answer.locator("blockquote").first()).toBeVisible();
  const dialog = page.getByRole("dialog", { name: "Delete this answer?" });
  await answer.getByRole("button", { name: "Delete this question" }).click();
  await dialog.getByRole("button", { name: "Cancel" }).click();
  await expect(dialog).toHaveCount(0);
  await expect(answer).toHaveCount(1);
  await answer.getByRole("button", { name: "Delete this question" }).click();
  await dialog.getByRole("button", { name: "Delete" }).click();
  await expect(answer).toHaveCount(0);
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
  await page.getByRole("dialog").getByRole("button", { name: "Budget", exact: false }).first().click();
  await expect(page.locator(".quote").first()).toBeVisible();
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
  await expect.poll(() => existsSync(`${library}-wal`)).toBe(false);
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
