// Spielmodell-Seiten: pro Konzept eine Seite mit Erklärung, Bildern, Videos und Coaching Points.
import { CONCEPTS, type Concept } from './gameModel.ts'

export type ConceptItemKind = 'text' | 'image' | 'form' | 'video' | 'slides' | 'link'
export const CONCEPT_KIND_LABELS: Record<ConceptItemKind, string> = { text: 'Text', image: 'Bild', form: 'Skizze / Animation', video: 'Video', slides: 'Folien', link: 'Link' }

export type ConceptPage = { concept_id: string; summary: string; published: boolean }
// kind 'form': `url` holds the id of an exercise or game form from the training editor (shown as sketch, or as animation when it has several sketches).
export type ConceptItem = { id: string; concept_id: string; position: number; kind: ConceptItemKind; title: string; url: string; body: string }

const UMLAUT: Record<string, string> = { ä: 'ae', ö: 'oe', ü: 'ue', ß: 'ss' }

/** Address-friendly name: "Spiel über den Dritten" → "spiel-ueber-den-dritten". */
export function slugify(name: string): string {
  return name.toLowerCase().replace(/[äöüß]/g, ch => UMLAUT[ch]).replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '')
}

const slugs = new Map<string, string>()   // id → slug
const bySlug = new Map<string, Concept>()
for (const c of CONCEPTS) {
  let s = slugify(c.name) || c.id
  if (bySlug.has(s)) s = `${s}-${c.id}`
  slugs.set(c.id, s); bySlug.set(s, c)
}

export const conceptSlug = (id: string): string => slugs.get(id) ?? id
export const conceptBySlug = (slug: string): Concept | undefined => bySlug.get(slug)
export const conceptHref = (id: string): string => `/spielmodell/${conceptSlug(id)}`
