import type { Page } from '@playwright/test'

/**
 * The viewer never says job, batch, dataset or preset (spec 032 FR-011). A watcher in
 * the page checks every text, title, label and placeholder as it appears, so a word
 * shown for a moment, or on a page the journey leaves at once, is still caught.
 * `allow` holds user content only (a file name, a question the journey typed).
 */
export const WORDS = /\b(job|batch|dataset|preset)s?\b/i

export interface WordHit {
    url: string
    where: string
    text: string
}

function watch(): void {
    const words = /\b(job|batch|dataset|preset)s?\b/i
    const skip = /^(SCRIPT|STYLE|NOSCRIPT|svg|path)$/i
    const report = (text: string, where: string) => {
        if (text && words.test(text)) {
            void (window as unknown as { __researcherWord: (t: string, w: string) => void }).__researcherWord(
                text.trim().slice(0, 300),
                where,
            )
        }
    }
    const attributes = (el: Element) => {
        for (const name of ['title', 'aria-label', 'placeholder']) {
            const value = el.getAttribute(name)
            if (value) report(value, name)
        }
    }
    const walk = (node: Node) => {
        if (node.nodeType === Node.TEXT_NODE) {
            const parent = node.parentElement
            if (!parent || !skip.test(parent.tagName)) report((node as Text).data, 'text')
            return
        }
        if (node.nodeType !== Node.ELEMENT_NODE || skip.test((node as Element).tagName)) return
        attributes(node as Element)
        node.childNodes.forEach(walk)
    }
    const start = () => {
        walk(document.documentElement)
        new MutationObserver((changes) => {
            for (const change of changes) {
                if (change.type === 'childList') change.addedNodes.forEach(walk)
                else if (change.type === 'characterData') walk(change.target)
                else attributes(change.target as Element)
            }
        }).observe(document.documentElement, {
            subtree: true,
            childList: true,
            characterData: true,
            attributes: true,
            attributeFilter: ['title', 'aria-label', 'placeholder'],
        })
    }
    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', start)
    else start()
}

/** Start watching `page`; the returned list fills with what researchers shouldn't read. */
export async function watchResearcherWords(page: Page, allow: string[] = []): Promise<WordHit[]> {
    const hits: WordHit[] = []
    await page.exposeBinding('__researcherWord', ({ frame }, text: string, where: string) => {
        let rest = text
        for (const a of allow) rest = rest.split(a).join(' ')
        if (WORDS.test(rest)) hits.push({ url: frame.url(), where, text })
    })
    await page.addInitScript(watch)
    return hits
}
