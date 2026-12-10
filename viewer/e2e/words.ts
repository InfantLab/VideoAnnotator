import { expect, type Page } from '@playwright/test'

/**
 * The viewer never says job, batch, dataset or preset (spec 032 FR-011). Scans what the
 * user sees: the page's text, its title, and tooltips, labels and placeholders. `allow`
 * holds user content only (a file name, a question the journey typed).
 */
const WORDS = /\b(job|batch|dataset|preset)s?\b/i

export async function expectResearcherWords(page: Page, allow: string[] = []): Promise<void> {
    const texts = await page.evaluate(() => {
        const out = [document.title, document.body?.innerText ?? '']
        for (const el of Array.from(document.querySelectorAll('[title],[aria-label],[placeholder]'))) {
            for (const name of ['title', 'aria-label', 'placeholder']) {
                const value = el.getAttribute(name)
                if (value) out.push(value)
            }
        }
        return out
    })
    const found: string[] = []
    for (const text of texts) {
        let rest = text
        for (const a of allow) rest = rest.split(a).join(' ')
        for (const line of rest.split('\n')) {
            if (WORDS.test(line)) found.push(line.trim())
        }
    }
    expect(found, `"${page.url()}" shows a word researchers don't use`).toEqual([])
}
