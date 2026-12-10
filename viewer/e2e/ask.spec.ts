/** J2 (spec 032, owner 027): ask a question about moments of a video. */
import { expect, open, test } from './fixtures'
import { CLIP } from './steps'

const QUESTION = 'Is anyone smiling?'

test.use({ allowWords: [QUESTION] })

test('try a question on 10 moments and get one answer for each', async ({ page, server, fake }, testInfo) => {
    await fake({ answers: ['Yes, the adult is smiling.'] })

    await test.step('Choose the video from your computer', async () => {
        await open(page, '/ask')
        const [chooser] = await Promise.all([
            page.waitForEvent('filechooser'),
            page.getByRole('button', { name: 'Choose a video' }).click(),
        ])
        await chooser.setFiles(`${server.shared}/${CLIP}`)
        await expect(page.getByRole('button', { name: 'Choose another video' })).toBeVisible()
    })

    await test.step('Write a question', async () => {
        await page.getByRole('textbox', { name: 'Question' }).fill(QUESTION)
        await page.getByRole('spinbutton', { name: 'Every (s)' }).fill('1')
    })

    let firstAnswer = 0
    await test.step('Try on 10 moments', async () => {
        const answers = page.getByRole('cell', { name: 'Yes, the adult is smiling.', exact: true })
        const started = Date.now()
        await page.getByRole('button', { name: 'Try on 10 moments' }).click()
        await expect(answers.first()).toBeVisible({ timeout: 60_000 })
        firstAnswer = (Date.now() - started) / 1000
        await expect(answers).toHaveCount(10)
    })

    // SC-002: the first answer within a minute of asking, reported with each run.
    testInfo.annotations.push({ type: 'first-answer-seconds', description: firstAnswer.toFixed(1) })
    console.log(`J2: first answer after ${firstAnswer.toFixed(1)} s`)
    expect(firstAnswer, 'seconds to the first answer').toBeLessThan(60)
})
