'use client'

// The clickable concept map of a phase, for use inside Ausbildung modules.

import { useEffect, useState } from 'react'
import { useRouter } from 'next/navigation'
import { supabase } from '@/lib/supabase'
import ConceptMapImage from './ConceptMapImage'
import { conceptHref } from '@/lib/concepts'
import { CONCEPT_MAPS } from '@/lib/conceptMap'
import type { PhaseId } from '@/lib/gameModel'

export default function ConceptMapEmbed({ phase, admin }: { phase: string; admin: boolean }) {
  const router = useRouter()
  const [pages, setPages] = useState<Record<string, boolean>>({})
  useEffect(() => {
    supabase.from('concept_pages').select('concept_id, published').then(({ data }) => {
      const m: Record<string, boolean> = {}
      for (const r of (data ?? []) as { concept_id: string; published: boolean }[]) m[r.concept_id] = r.published
      setPages(m)
    })
  }, [])
  const p = phase as PhaseId
  if (!CONCEPT_MAPS[p]) return <div style={{ fontSize: 13, color: '#92400e' }}>Für diese Phase gibt es noch keine Karte.</div>
  return (
    <div data-testid="map-embed">
      <ConceptMapImage phase={p} pages={pages} admin={admin} onOpen={id => router.push(conceptHref(id))} />
      <div style={{ fontSize: 12, color: '#8A8F9E', marginTop: 6 }}>Tippe auf einen Text im Bild. Grüner Punkt: Seite vorhanden.</div>
    </div>
  )
}
