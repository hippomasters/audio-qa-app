import { defineConfig } from "@playwright/test";

const python = process.env.PYTHON ?? "python";
const server = (port: number, mode = "") => ({
  command: `${python} ../../../tests/app/serve_fake.py ${port} ${mode}`,
  url: `http://127.0.0.1:${port}/api/health`,
  reuseExistingServer: false,
});

export default defineConfig({
  testDir: "e2e",
  workers: 1,
  timeout: 45_000,
  forbidOnly: Boolean(process.env.CI),
  reporter: process.env.CI ? [["list"], ["html", { open: "never" }]] : "list",
  use: {
    baseURL: "http://127.0.0.1:47901",
    trace: "retain-on-failure",
    launchOptions: { args: ["--autoplay-policy=no-user-gesture-required"] },
  },
  webServer: [server(47901), server(47902, "setup")],
});
