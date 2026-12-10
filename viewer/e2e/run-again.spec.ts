/** J6 (spec 032, owner 029): run the same video again with one setting changed. */
import { expect, open, test } from './fixtures'
import { finishARun, waitUntilDone } from './steps'

test('run again with another interval: both runs are kept, told apart, and open', async ({ page, server, fake }) => {
    await fake({ answers: ['A quiet room.'] })
    expect(await finishARun(page, server, 'J6 every 5 s')).toBe(3)

    await test.step('Run again… sampling every 2 s, under a name of your own', async () => {
        await page.getByRole('button', { name: 'Run again…' }).click()
        await expect(page.getByTestId('settings-source')).toContainText('J6 every 5 s')
        await page.getByRole('button', { name: /^Ask AI settings:/ }).click()
        await page.getByRole('spinbutton', { name: 'Sample every' }).fill('2')
        await expect(page.getByRole('button', { name: /^Ask AI settings:/ })).toContainText('every 2 s')
        await page.getByRole('textbox', { name: 'Run name' }).fill('J6 every 2 s')
        await page.getByRole('button', { name: /^Start run on 1 video/ }).click()
        await expect(page.getByRole('heading', { level: 1 })).toContainText('J6 every 2 s')
        expect(await waitUntilDone(page), '0, 2, 4, 6, 8, 10 s').toBe(6)
    })

    await test.step('Runs lists both, and each opens', async () => {
        for (const name of ['J6 every 5 s', 'J6 every 2 s']) {
            await open(page, '/runs')
            await page.getByRole('link', { name, exact: true }).click()
            await expect(page.getByRole('heading', { level: 1 })).toContainText(name)
        }
    })

    await test.step("On the video, its Runs say how they differ", async () => {
        await page.getByRole('link', { name: 'Open' }).first().click()
        await page.getByRole('tab', { name: 'Runs' }).click()
        const runs = page.getByRole('tabpanel', { name: 'Runs' }).getByRole('listitem').filter({ has: page.getByRole('button', { name: 'Run again…' }) })
        // Other journeys ran the same clip: only this one's two runs matter here.
        const run = (name: string) => runs.filter({ has: page.getByRole('link', { name, exact: true }) })
        await expect(run('J6 every 5 s')).toHaveCount(1)
        const again = run('J6 every 2 s')
        await expect(again).toHaveCount(1)
        await again.getByText('Settings').click()
        await expect(again.getByRole('group')).toContainText(/Ask AI .*\b2\b/)
        // The first run used the defaults: nothing to say.
        await expect(run('J6 every 5 s').getByRole('group')).toHaveCount(0)
    })
})
