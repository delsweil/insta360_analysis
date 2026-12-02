// Spieleliste: Suche, Mannschaft, Saison (August bis Juli) und Sortierung.
export type GameLike = { id: string; title: string; home_team: string; away_team: string; date: string }
export type GameFilter = { q: string; team: string; season: string; sort: 'new' | 'old' | 'title' }
export const NO_FILTER: GameFilter = { q: '', team: '', season: '', sort: 'new' }

const fold = (s: string) => s.toLowerCase().normalize('NFD').replace(/[̀-ͯ]/g, '').replace(/ß/g, 'ss')

/** Saison eines Datums: ab August beginnt die neue, "2025/26". Ungültiges Datum → ''. */
export function seasonOf(date: string): string {
  const d = new Date(date)
  if (isNaN(d.getTime())) return ''
  const y = d.getFullYear() - (d.getMonth() < 7 ? 1 : 0)
  return `${y}/${String((y + 1) % 100).padStart(2, '0')}`
}

export function seasonsOf(games: GameLike[]): string[] {
  return [...new Set(games.map(g => seasonOf(g.date)).filter(Boolean))].sort().reverse()
}

export function teamsOf(games: GameLike[]): string[] {
  const m = new Map<string, string>()
  for (const g of games) for (const t of [g.home_team, g.away_team]) { const k = fold((t ?? '').trim()); if (k && !m.has(k)) m.set(k, t.trim()) }
  return [...m.values()].sort((a, b) => a.localeCompare(b, 'de'))
}

export function filterGames<T extends GameLike>(games: T[], f: GameFilter): T[] {
  const words = fold(f.q).split(/\s+/).filter(Boolean)
  const team = fold(f.team)
  const out = games.filter(g => {
    if (f.season && seasonOf(g.date) !== f.season) return false
    if (team && fold(g.home_team ?? '').trim() !== team && fold(g.away_team ?? '').trim() !== team) return false
    const hay = fold(`${g.title} ${g.home_team ?? ''} ${g.away_team ?? ''}`)
    return words.every(w => hay.includes(w))
  })
  const t = (g: T) => new Date(g.date).getTime() || 0
  return out.sort(f.sort === 'title' ? (a, b) => a.title.localeCompare(b.title, 'de') : f.sort === 'old' ? (a, b) => t(a) - t(b) : (a, b) => t(b) - t(a))
}

export const isFiltered = (f: GameFilter) => !!(f.q.trim() || f.team || f.season)
