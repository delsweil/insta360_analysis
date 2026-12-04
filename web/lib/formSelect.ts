// Löschen von Formen und Skizzen: wer darf, und wie Mehrfachauswahl funktioniert.
export type FormStatusLike = 'private' | 'proposed' | 'library' | 'archived'

/** Wie die Datenbank-Regel „forms: delete": Autor nur Entwürfe, Admins nur, was schon im Prüf-/Bibliotheksprozess ist. */
export function canDeleteForm(o: { isSessionOwner: boolean; isAdmin: boolean; status: FormStatusLike }): boolean {
  return (o.isSessionOwner && o.status === 'private') || (o.isAdmin && o.status !== 'private')
}

/** Eine Auswahl umschalten. Mit `anchor` und `range` wird der ganze Bereich dazwischen (um)geschaltet, wie bei Dateilisten. */
export function toggleSelection(ids: string[], selected: ReadonlySet<string>, id: string, opts: { anchor?: string | null; range?: boolean } = {}): Set<string> {
  const next = new Set(selected)
  const i = ids.indexOf(id)
  if (i < 0) return next
  const a = opts.range && opts.anchor ? ids.indexOf(opts.anchor) : -1
  if (a >= 0) {
    const [from, to] = a < i ? [a, i] : [i, a]
    const on = !selected.has(id)
    for (const k of ids.slice(from, to + 1)) { if (on) next.add(k); else next.delete(k) }
    return next
  }
  if (next.has(id)) next.delete(id); else next.add(id)
  return next
}

export function wording(n: number, one: string, many: string): string { return `${n} ${n === 1 ? one : many}` }
