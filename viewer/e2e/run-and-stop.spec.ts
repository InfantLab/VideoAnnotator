/** J3 (spec 032, owner 027): run a question on the whole video, watch it, stop it. */
import { expect, open, test } from './fixtures'
import { CLIP } from './steps'

const QUESTION = 'Is the infant looking at the adult?'
const ANSWER = 'The infant looks at the adult.'

test.use({ allowWords: [QUESTION] })

test('answers arrive one by one, and stopping keeps the ones so far', async ({ page, server, fake }) => {
    // Apart enough to watch the count rise, short enough to stop part way.
    await fake({ delay_s: 1.5, answers: [ANSWER] })

    await test.step('Choose the video and write a question', async () => {
        await open(page, '/ask')
        const [chooser] = await Promise.all([
            page.waitForEvent('filechooser'),
            page.getByRole('button', { name: 'Choose a video' }).click(),
        ])
        await chooser.setFiles(`${server.shared}/${CLIP}`)
        await page.getByRole('textbox', { name: 'Question' }).fill(QUESTION)
        await page.getByRole('spinbutton', { name: 'Every (s)' }).fill('1')
    })

    const seen = new Set<number>()
    await test.step('Run on the whole video and watch the answers arrive', async () => {
        await page.getByRole('button', { name: 'Run on whole video' }).click()
        const progress = page.getByText(/^\d+ of 11$/)
        await expect
            .poll(
                async () => {
                    const text = (await progress.textContent().catch(() => null)) ?? ''
                    const n = Number(text.split(' ')[0])
                    if (n > 0) seen.add(n)
                    return seen.size
                },
                { message: 'the answer count rises in steps', timeout: 45_000, intervals: [250] },
            )
            .toBeGreaterThanOrEqual(2)
    })

    let kept = 0
    await test.step('Stop the run', async () => {
        await page.getByRole('button', { name: 'Stop', exact: true }).click()
        const stopped = page.getByText(/^Stopped after \d+ of 11$/)
        await expect(stopped).toBeVisible()
        kept = Number((await stopped.textContent())!.match(/after (\d+)/)![1])
        expect(kept).toBeGreaterThanOrEqual(Math.max(...seen))
        expect(kept).toBeLessThan(11)
    })

    await test.step('Come back later: the answers so far are still there', async () => {
        await page.reload()
        const entry = page.getByRole('button', { name: `${QUESTION} run`, exact: false }).filter({ hasText: 'stopped' })
        const run = page.getByRole('listitem').filter({ has: entry })
        await run.getByRole('button', { name: 'Show its answers' }).click()
        await expect(page.getByRole('cell', { name: ANSWER, exact: true })).toHaveCount(kept)
    })
})
