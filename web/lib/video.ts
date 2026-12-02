// Videos an Übungen: Adresse erkennen, Markierungen (Zeichnung + Text zu einem Zeitpunkt) auswählen.
import type { Shape } from '@/components/AnnotationCanvas'
import { isAnimated, resolveAll, spanEnd } from './annoAnim.ts'

export type VideoSource =
  | { kind: 'youtube'; id: string; embed: string; start: number }
  | { kind: 'file'; src: string }
  | { kind: 'link'; href: string }

export type VideoNote = {
  id: string
  /** Sekunde im Video, an der die Markierung beginnt */
  t: number
  /** Sekunde, an der sie endet */
  end: number
  shapes: Shape[]
  text: string
  /** Video an dieser Stelle automatisch anhalten */
  pause: boolean
}

export type FormVideoRow = {
  id: string
  form_id: string
  position: number
  url: string
  title: string
  notes: VideoNote[]
  created_at?: string
  updated_at?: string
}

const YT_ID = /^[A-Za-z0-9_-]{11}$/

function startOf(u: URL): number {
  const raw = u.searchParams.get('t') ?? u.searchParams.get('start') ?? ''
  const m = /^(?:(\d+)h)?(?:(\d+)m)?(?:(\d+)s?)?$/.exec(raw)
  if (!m || !raw) return 0
  return (Number(m[1] ?? 0) * 3600) + (Number(m[2] ?? 0) * 60) + Number(m[3] ?? 0)
}

/** Erkennt YouTube (watch, youtu.be, shorts, embed), direkte Videodateien und sonstige Links. null = keine gültige Adresse. */
export function parseVideoUrl(input: string): VideoSource | null {
  const raw = input.trim()
  if (!raw || /\s/.test(raw)) return null
  let u: URL
  try { u = new URL(/^[a-z]+:\/\//i.test(raw) ? raw : `https://${raw}`) } catch { return null }
  if (u.protocol !== 'https:' && u.protocol !== 'http:') return null
  if (!u.hostname.includes('.') && u.hostname !== 'localhost') return null
  const host = u.hostname.replace(/^www\.|^m\./, '')
  let id = ''
  if (host === 'youtu.be') id = u.pathname.slice(1).split('/')[0]
  else if (host === 'youtube.com' || host === 'youtube-nocookie.com') {
    if (u.pathname === '/watch') id = u.searchParams.get('v') ?? ''
    else { const m = /^\/(?:shorts|embed|live|v)\/([^/?]+)/.exec(u.pathname); if (m) id = m[1] }
  }
  if (YT_ID.test(id)) return { kind: 'youtube', id, embed: `https://www.youtube.com/embed/${id}`, start: startOf(u) }
  if (/\.(mp4|webm|ogv|mov|m4v)$/i.test(u.pathname)) return { kind: 'file', src: u.toString() }
  return { kind: 'link', href: u.toString() }
}

export const canAnnotate = (s: VideoSource | null): boolean => !!s && s.kind !== 'link'

/** Markierungen, die zur Zeit `time` sichtbar sind. */
export function activeNotes(notes: VideoNote[], time: number): VideoNote[] {
  return notes.filter(n => time >= n.t - 0.05 && time < n.end)
}

/** Die Markierung, bei der das Video anhalten soll, wenn es von `prev` nach `now` läuft (kleiner Sprung, kein Vorspulen). */
export function pauseTarget(notes: VideoNote[], prev: number, now: number, fired: ReadonlySet<string>): VideoNote | null {
  if (now < prev || now - prev > 1.5) return null
  return notes.find(n => n.pause && !fired.has(n.id) && n.t > prev - 0.0001 && n.t <= now + 0.0001) ?? null
}

export function mmss(sec: number): string {
  const s = Math.max(0, Math.floor(sec))
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`
}

export function copyOfVideo(src: FormVideoRow, formId: string): Record<string, unknown> {
  return { form_id: formId, position: src.position, url: src.url, title: src.title, notes: src.notes }
}

const GAME_PATH = /\/game\/([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})(?:[/?#]|$)/i

/** Spiel-Nummer aus einer Adresse wie https://…/game/<id> (auch mit ?share=…), sonst null. */
export function gameIdFromUrl(input: string): string | null {
  const raw = input.trim()
  if (!raw || /\s/.test(raw)) return null
  let u: URL
  try { u = new URL(/^[a-z]+:\/\//i.test(raw) ? raw : `https://${raw}`) } catch { return null }
  return GAME_PATH.exec(u.pathname)?.[1]?.toLowerCase() ?? null
}

export type GameAnnotation = {
  id: string; timestamp_sec: number; annotation_end_sec?: number | null; note?: string | null; label?: string | null; shapes?: Shape[] | null
}

const ANIM_KEYS = ['kf', 't0', 't1', 'draw']

/** Eine Zeichnung aus dem Spiel als ruhendes Bild: Animationen auf den Endzustand gesetzt, Animationsfelder entfernt. */
export function flattenShapes(shapes: Shape[]): Shape[] {
  const live = isAnimated(shapes) ? resolveAll(shapes, spanEnd(shapes)).map(r => r.s) : shapes
  return live.map(s => { const c = { ...s } as unknown as Record<string, unknown>; for (const k of ANIM_KEYS) delete c[k]; return c as unknown as Shape })
}

/** Annotationen eines Spiels → Markierungen. Ohne Zeichnung und ohne Text wird nichts übernommen. */
export function notesFromAnnotations(anns: GameAnnotation[]): VideoNote[] {
  const out: VideoNote[] = []
  for (const a of anns) {
    const shapes = flattenShapes(a.shapes ?? [])
    const text = (a.note ?? '').trim()
    if (shapes.length === 0 && !text) continue
    const t = Math.round(a.timestamp_sec * 10) / 10
    out.push({ id: `g-${a.id}`, t, end: Math.max(a.annotation_end_sec ?? a.timestamp_sec + 1.5, t + 3), shapes, text, pause: true })
  }
  return out.sort((x, y) => x.t - y.t)
}
