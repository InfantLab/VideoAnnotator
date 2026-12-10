/** J1 (spec 032, owner 029): a researcher adds a video and watches it. */
import { expect, open, test } from './fixtures'
import { CLIP, findWithAskAI, startTheRun, uploadTheClip, waitUntilDone } from './steps'

test('add a video from your computer, find it on Videos, and play it', async ({ page, server, fake }) => {
    await fake()

    await test.step('Upload the video with a run', async () => {
        await uploadTheClip(page, server)
        await findWithAskAI(page)
        await startTheRun(page, 'J1 add a video')
        await waitUntilDone(page)
    })

    await test.step('Find it on Videos', async () => {
        await open(page, '/videos')
        await expect(page.getByRole('link', { name: CLIP }).first()).toBeVisible()
    })

    await test.step('Open it and play it', async () => {
        await page.getByRole('link', { name: CLIP }).first().click()
        await expect(page.getByRole('heading', { level: 1, name: CLIP })).toBeVisible()
        const video = page.locator('video').first()
        await page.getByRole('button', { name: 'Play' }).click()
        await expect
            .poll(() => video.evaluate((v: HTMLVideoElement) => v.currentTime), { message: 'the video plays' })
            .toBeGreaterThan(0.5)
    })
})
