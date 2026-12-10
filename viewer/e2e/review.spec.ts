/** J4 (spec 032, owner 028): review a run's answers on the video's timeline. */
import { expect, test } from './fixtures'
import { finishARun } from './steps'

const ANSWER = 'An adult holds the infant.'

test("each answer is a marker on the Ask AI lane, and clicking one goes to it", async ({ page, server, fake }) => {
    await fake({ answers: [ANSWER] })
    const answers = await finishARun(page, server, 'J4 review')
    expect(answers, 'every 5 s over 10 s').toBe(3)

    await test.step('Open the video from the run', async () => {
        await page.getByRole('link', { name: 'Open' }).first().click()
        await expect(page.getByRole('group', { name: 'Ask AI' })).toBeVisible()
        const skip = page.getByRole('button', { name: 'Skip tips' })
        if (await skip.isVisible()) await skip.click()
    })

    const video = page.locator('video').first()
    const lane = page.getByRole('group', { name: 'Ask AI' }).locator('[data-testid^="lane-body-"]')
    const duration = await video.evaluate((v: HTMLVideoElement) => v.duration)

    // Away from 0 first: the video starts there.
    for (const t of [5, 10, 0]) {
        await test.step(`The answer at ${t} s is on the lane; clicking it goes there`, async () => {
            const box = (await lane.boundingBox())!
            // A little beside the marker: the click must find it, not just the time under the pointer.
            const at = Math.min(box.width - 1, Math.max(1, (t / duration) * box.width + (t < 10 ? 2 : -2)))
            await lane.hover({ position: { x: at, y: box.height / 2 } })
            await expect(page.getByTestId('lane-hover')).toContainText(ANSWER)
            await lane.click({ position: { x: at, y: box.height / 2 } })
            await expect
                .poll(() => video.evaluate((v: HTMLVideoElement) => v.currentTime), { message: `the video is at ${t} s` })
                .toBeCloseTo(Math.min(t, duration), 1)
        })
    }
})
