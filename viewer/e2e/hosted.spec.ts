/** H (spec 032 FR-010, owner 033): a remote model server is asked only after a warning and a yes. */
import { expect, open, test } from './fixtures'
import { CLIP } from './steps'

const QUESTION = 'Is anyone touching the infant?'

test.use({ allowWords: [QUESTION] })

interface Hosted {
    requests: { method: string; path: string; authorized: boolean }[]
}

test('frames go to a remote server only once someone has agreed', async ({ page, server, request }) => {
    const chats = async () =>
        ((await (await request.get('/__e2e__/hosted')).json()) as Hosted).requests.filter((r) => r.path.endsWith('/chat/completions'))

    await test.step('Connect as the administrator, with the link the server prints', async () => {
        await page.goto(`/viewer-connect?token=${server.admin_key}`)
        await expect(page).toHaveURL(/\/viewer\/?$/)
    })

    await test.step('Switch on remote model servers, after the warning', async () => {
        await open(page, '/settings')
        await page.getByRole('tab', { name: 'Ask AI' }).click()
        await page.getByRole('switch', { name: 'Remote model servers' }).click()
        const warning = page.getByRole('alertdialog', { name: 'Switch on remote model servers?' })
        await expect(warning).toContainText('ethics approval')
        await warning.getByRole('button', { name: 'Switch on' }).click()
        await expect(page.getByRole('switch', { name: 'Remote model servers' })).toBeChecked()
    })

    await test.step('Add the lab’s hosted server', async () => {
        await page.getByRole('button', { name: 'Add a model server' }).click()
        await page.getByRole('textbox', { name: 'Name' }).fill('hosted')
        await page.getByRole('textbox', { name: 'Address' }).fill(`${server.hosted}/v1`)
        await page.getByRole('radio', { name: 'A key' }).click()
        await page.getByRole('tabpanel').getByRole('textbox', { name: 'Key' }).fill('sk-journey-key')
        await page.getByRole('button', { name: 'Check' }).click()
        await expect(page.getByRole('status')).toContainText('Reachable')
        await page.getByRole('button', { name: 'Add', exact: true }).click()
        await expect(page.getByRole('listitem').filter({ hasText: 'hosted.example' })).toContainText('Remote')
    })

    await test.step('Ask AI with it: a warning first, and nothing sent', async () => {
        await open(page, '/ask')
        const [chooser] = await Promise.all([
            page.waitForEvent('filechooser'),
            page.getByRole('button', { name: 'Choose a video' }).click(),
        ])
        await chooser.setFiles(`${server.shared}/${CLIP}`)
        await page.getByRole('combobox', { name: 'Model server' }).click()
        await page.getByRole('option', { name: /hosted/ }).click()
        await page.getByRole('textbox', { name: 'Question' }).fill(QUESTION)
        await page.getByRole('button', { name: 'Try on this frame' }).click()
        const ask = page.getByRole('alertdialog', { name: 'Send frames to hosted.example?' })
        await expect(ask).toContainText('Frames from your video will leave this computer')
        expect(await chats(), 'nothing is sent before the yes').toEqual([])
    })

    await test.step('Agree: the frame is sent, with the key, and answered', async () => {
        await page.getByRole('button', { name: 'Send to hosted.example' }).click()
        await expect(page.getByRole('cell', { name: 'TOUCH', exact: true }).first()).toBeVisible()
        const sent = await chats()
        expect(sent).toHaveLength(1)
        expect(sent[0].authorized).toBe(true)
    })

    await test.step('Switch remote model servers off again', async () => {
        await open(page, '/settings')
        await page.getByRole('tab', { name: 'Ask AI' }).click()
        await page.getByRole('listitem').filter({ hasText: 'hosted.example' }).getByRole('button', { name: 'Remove' }).click()
        await page.getByRole('switch', { name: 'Remote model servers' }).click()
        await expect(page.getByRole('switch', { name: 'Remote model servers' })).not.toBeChecked()
    })
})
