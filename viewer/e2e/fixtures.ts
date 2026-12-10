import { test as base, expect, type APIRequestContext, type Page } from '@playwright/test'
import { readFileSync } from 'node:fs'

import { watchResearcherWords } from './words'

/** What tests/e2e/serve.py says about itself (GET /__e2e__/info). */
export interface ServerInfo {
    data: string
    shared: string
    log: string
    admin_key: string
    hosted: string
}

export interface FakeSettings {
    hold_run_call?: number | null
    delay_s?: number
    answers?: string[]
}

interface Fixtures {
    server: ServerInfo
    /** Sets the fake model for this journey (and resets its log). */
    fake: (settings?: FakeSettings) => Promise<void>
    /** User content the word watch should ignore (file names, typed questions). */
    allowWords: string[]
}

async function info(request: APIRequestContext): Promise<ServerInfo> {
    const r = await request.get('/__e2e__/info')
    expect(r.ok(), 'the journey server (tests/e2e/serve.py) answers').toBeTruthy()
    return (await r.json()) as ServerInfo
}

export const test = base.extend<Fixtures>({
    allowWords: [[], { option: true }],

    server: async ({ request }, use) => {
        await use(await info(request))
    },

    fake: async ({ request }, use) => {
        await use(async (settings = {}) => {
            const r = await request.post('/__e2e__/fake-vlm', { data: settings })
            expect(r.ok()).toBeTruthy()
        })
    },

    page: async ({ page, request, server, allowWords, baseURL }, use, testInfo) => {
        await request.post('/__e2e__/egress/reset')
        const origin = new URL(baseURL ?? 'http://127.0.0.1:18999').host
        const outside: string[] = []
        // Nothing the page loads may come from anywhere but this server (FR-009).
        await page.route('**/*', (route) => {
            const url = new URL(route.request().url())
            if (url.protocol.startsWith('http') && url.host !== origin) {
                outside.push(url.href)
                return route.abort('blockedbyclient')
            }
            return route.continue()
        })
        const words = await watchResearcherWords(page, allowWords)

        await use(page)

        const r = await request.get('/__e2e__/egress')
        const { refused } = (await r.json()) as { refused: { address: string; port: number; stack: string }[] }
        const problems: [string, string[]][] = [
            [
                "the viewer showed a word researchers don't use (job, batch, dataset, preset)",
                words.map((w) => `${w.url} (${w.where}): "${w.text}"`),
            ],
            ['the browser asked for something outside this server', outside],
            ['the server tried to reach outside the machine', refused.map((x) => `${x.address}:${x.port}\n${x.stack}`)],
        ]
        const failed = testInfo.status !== testInfo.expectedStatus || problems.some(([, found]) => found.length)
        if (failed) {
            try {
                await testInfo.attach('server.log', { body: readFileSync(server.log), contentType: 'text/plain' })
            } catch {
                // No log yet: the server failed before writing one.
            }
        }
        for (const [message, found] of problems) expect(found, message).toEqual([])
    },
})

export { expect }

/** Open a page of the viewer (it is served at /viewer). */
export async function open(page: Page, path: string): Promise<void> {
    await page.goto(`/viewer${path}`)
}
