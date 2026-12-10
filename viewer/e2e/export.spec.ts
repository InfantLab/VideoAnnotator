/** J5 (spec 032, owner 029): take a run's results as a table. */
import { readFileSync } from 'node:fs'

import { expect, test } from './fixtures'
import { finishARun } from './steps'

const ANSWER = 'Two people, both seated.'

/** RFC 4180, enough for this table: quoted fields may hold commas and doubled quotes. */
function parseCsv(text: string): Record<string, string>[] {
    const rows: string[][] = []
    let row: string[] = []
    let field = ''
    let quoted = false
    const endField = () => {
        row.push(field)
        field = ''
    }
    for (let i = 0; i < text.length; i++) {
        const c = text[i]
        if (quoted) {
            if (c === '"' && text[i + 1] === '"') {
                field += '"'
                i++
            } else if (c === '"') quoted = false
            else field += c
        } else if (c === '"') quoted = true
        else if (c === ',') endField()
        else if (c === '\n') {
            field = field.replace(/\r$/, '')
            endField()
            rows.push(row)
            row = []
        } else field += c
    }
    if (field || row.length) {
        endField()
        rows.push(row)
    }
    const [header, ...body] = rows
    return body.map((cells) => Object.fromEntries(header.map((name, i) => [name, cells[i] ?? ''])))
}

test('the results table has one row per answer and says how it was made', async ({ page, server, fake }) => {
    await fake({ answers: [ANSWER] })
    const answers = await finishARun(page, server, 'J5 export')

    const download = await test.step('Download the table from the run', async () => {
        const [file] = await Promise.all([
            page.waitForEvent('download'),
            page.getByRole('button', { name: 'Download table' }).click(),
        ])
        return file
    })

    await test.step('One row per answer, each saying which model and which version', async () => {
        expect(download.suggestedFilename()).toMatch(/^J5 export \(\d{4}-\d{2}-\d{2}\)\.csv$/)
        const rows = parseCsv(readFileSync((await download.path())!, 'utf8'))
        const asked = rows.filter((r) => r.pipeline === 'vlm_annotation')
        expect(asked).toHaveLength(answers)
        expect(asked.map((r) => Number(r.start))).toEqual([0, 5, 10])
        for (const r of asked) {
            expect(r.label).toBe(ANSWER)
            expect(r.model).toBe('qwen3.5:9b')
            expect(r.videoannotator_version, 'the version that made it').not.toBe('')
            expect(r.run).toContain('J5 export')
        }
    })
})
