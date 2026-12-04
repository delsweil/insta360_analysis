// Bulk invites: turn pasted text (one person per line) into a clean list.
export type InviteEntry = { email: string; name: string }
export type ParsedInviteList = { entries: InviteEntry[]; invalid: string[]; duplicates: string[] }

const EMAIL = /[^\s,;<>"'()]+@[^\s,;<>"'()]+\.[^\s,;<>"'()]+/g
export const MAX_BULK = 100

/**
 * Accepts, per line: "anna@club.de", "Anna Muster <anna@club.de>", "anna@club.de, Anna Muster",
 * "Anna Muster; anna@club.de" or tab-separated spreadsheet rows. Several addresses on one line
 * (separated by comma, semicolon or space) become one entry each, without names.
 */
export function parseInviteList(text: string): ParsedInviteList {
  const entries: InviteEntry[] = []
  const invalid: string[] = []
  const duplicates: string[] = []
  const seen = new Set<string>()
  for (const raw of text.split(/\r?\n/)) {
    const line = raw.trim()
    if (!line) continue
    const found = line.match(EMAIL)
    if (!found) { invalid.push(line); continue }
    const add = (email: string, name: string) => {
      const e = email.toLowerCase().replace(/[.]+$/, '')
      if (seen.has(e)) { duplicates.push(e); return }
      seen.add(e); entries.push({ email: e, name })
    }
    if (found.length > 1) { for (const e of found) add(e, ''); continue }
    const name = line.replace(found[0], ' ').replace(/[<>"';,\t]+/g, ' ').replace(/\s+/g, ' ').trim()
    add(found[0], name)
  }
  return { entries, invalid, duplicates }
}

export type BulkResult = { email: string; name: string; status: 'invited' | 'exists' | 'error'; message?: string }

/** Chunks of at most `n`, so one request never runs into the server's time limit. */
export function chunk<T>(list: T[], n: number): T[][] {
  const out: T[][] = []
  for (let i = 0; i < list.length; i += n) out.push(list.slice(i, i + n))
  return out
}
