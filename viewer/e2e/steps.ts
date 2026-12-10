import { expect, type Page } from '@playwright/test'

import { open, type ServerInfo } from './fixtures'

/** The steps journeys share, named as the tutorial names them. */

export const CLIP = 'clip.webm'

/** New run: upload the clip from "your computer" and use it. */
export async function uploadTheClip(page: Page, server: ServerInfo): Promise<void> {
    await open(page, '/run')
    await page.getByRole('tab', { name: 'Upload from your computer' }).click()
    await page.getByTestId('upload-input').setInputFiles(`${server.shared}/${CLIP}`)
    await page.getByRole('button', { name: 'Use 1 video' }).click()
}

/** What to find: Ask AI only, with its settings left as they are. */
export async function findWithAskAI(page: Page): Promise<void> {
    const ask = page.getByRole('checkbox', { name: /^Ask AI/ })
    await ask.check()
    await expect(ask).toBeChecked()
}

/** Start, and land on the run's page. */
export async function startTheRun(page: Page, name: string): Promise<void> {
    await page.getByRole('textbox', { name: 'Run name' }).fill(name)
    await page.getByRole('button', { name: /^Start run on 1 video/ }).click()
    await expect(page).toHaveURL(/\/viewer\/runs\//)
    await expect(page.getByRole('heading', { level: 1 })).toContainText(name)
}

/** Wait on the run's page until its one video is done; says how many answers it has. */
export async function waitUntilDone(page: Page): Promise<number> {
    const cell = page.getByRole('cell', { name: /^Ask AI: \d+ answers?$/ })
    await expect(cell).toBeVisible({ timeout: 45_000 })
    return Number((await cell.textContent())?.match(/\d+/)?.[0])
}

/** A finished Ask AI run on the clip, uploaded: the starting point of J4–J6. */
export async function finishARun(page: Page, server: ServerInfo, name: string): Promise<number> {
    await uploadTheClip(page, server)
    await findWithAskAI(page)
    await startTheRun(page, name)
    return waitUntilDone(page)
}
