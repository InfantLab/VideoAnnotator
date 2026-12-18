import { defineConfig, devices } from '@playwright/test'

// The journeys (spec 032) drive the viewer as the server serves it, against a real server
// with fake models: tests/e2e/serve.py. Point E2E_URL at one you started yourself to skip it.
const port = 18999
const url = process.env.E2E_URL ?? `http://127.0.0.1:${port}`

export default defineConfig({
    testDir: './e2e',
    timeout: 60_000,
    expect: { timeout: 15_000 },
    retries: process.env.CI ? 1 : 0,
    // One server, one database: journeys keep apart by their own videos, not by workers.
    workers: 1,
    outputDir: 'test-results',
    reporter: process.env.CI ? [['list'], ['html', { open: 'never' }]] : 'list',
    use: {
        baseURL: url,
        // A missing button fails its step in 15 s, not at the test's minute.
        actionTimeout: 15_000,
        trace: 'retain-on-failure',
        screenshot: 'only-on-failure',
        video: 'retain-on-failure',
    },
    projects: process.env.E2E_ALL_BROWSERS
        ? [
              { name: 'Chromium', use: { ...devices['Desktop Chrome'] } },
              { name: 'Firefox', use: { ...devices['Desktop Firefox'] } },
              { name: 'WebKit', use: { ...devices['Desktop Safari'] } },
          ]
        : [{ name: 'Chromium', use: { ...devices['Desktop Chrome'] } }],
    webServer: process.env.E2E_URL
        ? undefined
        : {
              command: `uv run python tests/e2e/serve.py --port ${port}`,
              cwd: '..',
              url: `${url}/health`,
              reuseExistingServer: !process.env.CI,
              timeout: 120_000,
              stdout: 'pipe',
              stderr: 'pipe',
          },
})
