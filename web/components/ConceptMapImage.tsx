'use client'

// The slide "Konzepte: Im Ballbesitz" as a picture; the texts on it are links to the concept pages.

import React from 'react'
import { CONCEPT_MAPS } from '@/lib/conceptMap'
import { conceptById, phaseById, type PhaseId } from '@/lib/gameModel'

export default function ConceptMapImage({ phase, pages, admin, onOpen }: { phase: PhaseId; pages: Record<string, boolean>; admin: boolean; onOpen: (id: string) => void }) {
  const map = CONCEPT_MAPS[phase]
  if (!map) return null
  const { src, width, height, hotspots } = map
  return (
    <div data-testid="map-image" data-phase={phase} style={{ position: 'relative', width: '100%', lineHeight: 0, borderRadius: 12, overflow: 'hidden', border: '1px solid #E4E6EE', background: '#fff' }}>
      {/* eslint-disable-next-line @next/next/no-img-element -- fixed picture with overlay positions in percent */}
      <img src={src} alt={`Konzepte: ${phaseById(phase).name}`} width={width} height={height} style={{ width: '100%', height: 'auto', display: 'block' }} />
      {hotspots.map(h => {
        const has = h.id in pages
        const live = has && (pages[h.id] || admin)
        const enabled = live || admin
        const [x1, y1, x2, y2] = h.box
        const name = conceptById(h.id)?.name ?? h.id
        return (
          <button key={h.id} className="map-hotspot" data-testid="map-hotspot" data-concept={h.id} data-has-page={live ? '1' : '0'}
            aria-label={name} title={live ? name : `${name} (noch keine Seite)`}
            disabled={!enabled} onClick={() => onOpen(h.id)}
            style={{ position: 'absolute', left: `${(x1 / width) * 100}%`, top: `${(y1 / height) * 100}%`, width: `${((x2 - x1) / width) * 100}%`, height: `${((y2 - y1) / height) * 100}%`, border: 'none', padding: 0, margin: 0, background: 'transparent', cursor: enabled ? 'pointer' : 'default', borderRadius: 6 }}>
            {live && <span aria-hidden style={{ position: 'absolute', top: 2, right: 2, width: 9, height: 9, borderRadius: 99, background: '#3ddc84', boxShadow: '0 0 0 2px rgba(0,0,0,0.35)' }} />}
            {has && !pages[h.id] && <span aria-hidden style={{ position: 'absolute', top: 2, right: 2, width: 9, height: 9, borderRadius: 99, background: '#f5a623', boxShadow: '0 0 0 2px rgba(0,0,0,0.35)' }} />}
          </button>
        )
      })}
    </div>
  )
}
