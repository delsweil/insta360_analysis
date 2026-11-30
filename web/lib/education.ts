// Ausbildung: modules with videos (YouTube), slides, links and text for coaches.

// kind 'map': the clickable concept map of a game-model phase; `url` holds the phase id (ballbesitz, ohneball).
export type ItemKind = 'video' | 'slides' | 'link' | 'text' | 'map'
export const ITEM_KIND_LABELS: Record<ItemKind, string> = { video: 'Video', slides: 'Folien', link: 'Link', text: 'Text', map: 'Konzeptkarte' }

export type EduModule = { id: string; title: string; summary: string; position: number; published: boolean; created_at?: string; updated_at?: string }
export type EduItem = { id: string; module_id: string; position: number; kind: ItemKind; title: string; url: string; body: string; created_at?: string; updated_at?: string }

const ID = /^[A-Za-z0-9_-]{11}$/

/** Seconds from "90", "1m30s", "2m", "45s". */
export function parseStart(v: string | null | undefined): number {
  if (!v) return 0
  if (/^\d+$/.test(v)) return parseInt(v, 10)
  const m = /^(?:(\d+)h)?(?:(\d+)m)?(?:(\d+)s)?$/.exec(v)
  return m && (m[1] || m[2] || m[3]) ? (+(m[1] ?? 0)) * 3600 + (+(m[2] ?? 0)) * 60 + +(m[3] ?? 0) : 0
}

/** The video id of a YouTube link (watch, youtu.be, embed, shorts, live), plus a start time if the link has one. */
export function parseYouTube(input: string): { id: string; start: number } | null {
  const raw = input.trim()
  if (!raw) return null
  if (ID.test(raw)) return { id: raw, start: 0 }
  let u: URL
  try { u = new URL(/^https?:\/\//i.test(raw) ? raw : `https://${raw}`) } catch { return null }
  const host = u.hostname.replace(/^www\.|^m\./, '').toLowerCase()
  let id: string | null = null
  if (host === 'youtu.be') id = u.pathname.split('/')[1] ?? null
  else if (host === 'youtube.com' || host === 'youtube-nocookie.com' || host === 'music.youtube.com') {
    const parts = u.pathname.split('/').filter(Boolean)
    if (parts[0] === 'watch') id = u.searchParams.get('v')
    else if (['embed', 'shorts', 'live', 'v'].includes(parts[0])) id = parts[1] ?? null
  }
  if (!id || !ID.test(id)) return null
  return { id, start: parseStart(u.searchParams.get('t') ?? u.searchParams.get('start')) }
}

/** The address to put into an iframe. Uses the privacy-friendly domain and keeps related videos to the same channel. */
export function youTubeEmbed(input: string): string | null {
  const y = parseYouTube(input)
  if (!y) return null
  return `https://www.youtube-nocookie.com/embed/${y.id}?rel=0${y.start ? `&start=${y.start}` : ''}`
}

export const isPdf = (url: string) => /\.pdf(?:[?#].*)?$/i.test(url.trim())

/** Only web addresses and paths on this site are opened. Anything else (javascript:, data:) is refused. */
export function safeUrl(url: string): string | null {
  const t = url.trim()
  if (!t) return null
  if (t.startsWith('/') && !t.startsWith('//')) return t
  try { const u = new URL(t); return u.protocol === 'https:' || u.protocol === 'http:' ? u.toString() : null } catch { return null }
}

export const sortByPosition = <T extends { position: number }>(list: T[]): T[] => [...list].sort((a, b) => a.position - b.position)

/** Move one entry of a list; returns the same list when nothing changes. */
export function moveInList<T>(arr: T[], from: number, to: number): T[] {
  if (from === to || from < 0 || to < 0 || from >= arr.length || to >= arr.length) return arr
  const out = arr.slice()
  const [x] = out.splice(from, 1)
  out.splice(to, 0, x)
  return out
}
