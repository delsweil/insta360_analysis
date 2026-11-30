'use client'

export const dynamic = 'force-dynamic'

import React, { useEffect, useState } from 'react'
import { useRouter } from 'next/navigation'
import { supabase, getCurrentUserRole, isCoachOrAdmin, isAdmin, type UserRole } from '@/lib/supabase'
import Topbar from '@/components/Topbar'
import { phaseColor } from '@/components/ConceptPicker'
import { PHASES, groupsOfPhase, phaseById, type PhaseId } from '@/lib/gameModel'
import { conceptHref } from '@/lib/concepts'
import { CONCEPT_MAPS } from '@/lib/conceptMap'
import ConceptMapImage from '@/components/ConceptMapImage'

const NAVY = '#0f2972'
const MUTED = '#8A8F9E'

export default function SpielmodellPage() {
  const router = useRouter()
  const [email, setEmail] = useState<string | undefined>()
  const [role, setRole] = useState<UserRole | null>(null)
  const [loading, setLoading] = useState(true)
  const [pages, setPages] = useState<Record<string, boolean>>({})   // concept_id → published
  const [phase, setPhase] = useState<PhaseId>('ballbesitz')

  useEffect(() => {
    const p = new URLSearchParams(window.location.search).get('phase')
    // eslint-disable-next-line react-hooks/set-state-in-effect -- initial phase comes from the address once
    if (p && PHASES.some(x => x.id === p)) setPhase(p as PhaseId)
    async function load() {
      const { data: { user } } = await supabase.auth.getUser()
      if (!user) { router.push('/login'); return }
      setEmail(user.email ?? undefined)
      const r = await getCurrentUserRole(); setRole(r)
      if (isCoachOrAdmin(r)) {
        const { data } = await supabase.from('concept_pages').select('concept_id, published')
        const m: Record<string, boolean> = {}
        for (const row of (data ?? []) as { concept_id: string; published: boolean }[]) m[row.concept_id] = row.published
        setPages(m)
      }
      setLoading(false)
    }
    load()
  }, [router])

  const handleSignOut = async () => { await supabase.auth.signOut(); router.push('/login') }
  const admin = isAdmin(role)
  const col = phaseColor(phase)
  const ph = phaseById(phase)
  const groups = groupsOfPhase(phase)
  const hasMap = !!CONCEPT_MAPS[phase]
  const principles = groups.find(g => g.group === 'Prinzipien')
  const zones = groups.filter(g => g.group !== 'Prinzipien')

  if (loading) return <div style={{ minHeight: '100vh', background: '#F8F8F6', display: 'flex', alignItems: 'center', justifyContent: 'center', fontFamily: 'DM Sans, sans-serif', color: '#4A4F5C' }}>Lädt …</div>

  const node = (id: string, name: string, hint?: string) => {
    const has = id in pages
    const live = has && (pages[id] || admin)
    const style: React.CSSProperties = {
      fontSize: 13, fontWeight: 600, padding: '9px 12px', minHeight: 38, borderRadius: 10, textAlign: 'left', fontFamily: 'DM Sans, sans-serif', lineHeight: 1.25,
      border: `1.5px solid ${live ? col : '#d6d9e3'}`, background: live ? col : 'rgba(255,255,255,0.7)', color: live ? '#fff' : '#9aa0b0',
      cursor: live || admin ? 'pointer' : 'default',
    }
    return (
      <button key={id} data-testid="concept-node" data-concept={id} data-has-page={live ? '1' : '0'} title={hint} disabled={!live && !admin} onClick={() => router.push(conceptHref(id))} style={style}>
        {name}{has && !pages[id] && <span style={{ fontSize: 10, marginLeft: 6, opacity: 0.85 }}>(Entwurf)</span>}
      </button>
    )
  }

  return (
    <div style={{ minHeight: '100vh', background: '#F8F8F6', fontFamily: 'DM Sans, sans-serif' }}>
      <Topbar role={role} email={email} onSignOut={handleSignOut} backHref="/" />
      <div style={{ padding: 16, maxWidth: 1000, margin: '0 auto' }}>
        <button onClick={() => router.push('/')} style={{ fontSize: 12, fontWeight: 600, color: NAVY, background: 'none', border: 'none', cursor: 'pointer', padding: 0, marginBottom: 10, fontFamily: 'DM Sans, sans-serif' }}>← Portal</button>
        <h1 style={{ fontFamily: 'Bebas Neue, sans-serif', fontSize: 34, color: NAVY, letterSpacing: '0.02em', lineHeight: 1, margin: 0 }}>Unser Spielmodell</h1>
        <p style={{ fontSize: 14, color: '#4A4F5C', margin: '6px 0 14px' }}>Tippe auf ein Konzept: Erklärung, Videos, Coaching Points und passende Übungen.</p>
        {!isCoachOrAdmin(role) ? (
          <div style={{ background: '#fff', border: '1px solid #E4E6EE', borderRadius: 12, padding: '40px 20px', textAlign: 'center', color: MUTED, fontSize: 14 }}>Dieser Bereich ist für Trainerinnen und Trainer.</div>
        ) : (
          <>
            <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', marginBottom: 12 }}>
              {PHASES.map(p => <button key={p.id} data-testid={`phase-${p.id}`} onClick={() => setPhase(p.id)} style={{ fontSize: 13, fontWeight: 600, padding: '8px 14px', minHeight: 38, borderRadius: 99, cursor: 'pointer', fontFamily: 'DM Sans, sans-serif', border: `1.5px solid ${phaseColor(p.id)}`, background: phase === p.id ? phaseColor(p.id) : '#fff', color: phase === p.id ? '#fff' : phaseColor(p.id) }}>{p.name}</button>)}
            </div>
            {hasMap && (
              <>
                <ConceptMapImage phase={phase} pages={pages} admin={admin} onOpen={id => router.push(conceptHref(id))} />
                <div style={{ fontSize: 12, color: MUTED, margin: '8px 0 14px', display: 'flex', gap: 14, flexWrap: 'wrap', alignItems: 'center' }}>
                  <span>Tippe auf einen Text im Bild.</span>
                  <span><span style={{ display: 'inline-block', width: 9, height: 9, borderRadius: 99, background: '#3ddc84', marginRight: 5 }} />Seite vorhanden</span>
                  {admin && <span><span style={{ display: 'inline-block', width: 9, height: 9, borderRadius: 99, background: '#f5a623', marginRight: 5 }} />Entwurf</span>}
                </div>
                <div style={{ fontSize: 11, fontWeight: 700, color: MUTED, letterSpacing: '0.08em', textTransform: 'uppercase', marginBottom: 6 }}>Prinzipien{ph.acronym ? ` (${ph.acronym})` : ''}</div>
                <div data-testid="principles" style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(170px, 1fr))', gap: 6 }}>{(principles?.items ?? []).map(c => node(c.id, c.name, c.hint))}</div>
              </>
            )}
            {!hasMap && <div data-testid="map" style={{ borderRadius: 16, border: `2px solid ${col}33`, background: 'linear-gradient(180deg,#eef6ee,#e6f0e6)', padding: 14, display: 'flex', flexDirection: 'column', gap: 14 }}>
              {(ph.motto || ph.acronym) && <div style={{ display: 'flex', gap: 10, alignItems: 'baseline', flexWrap: 'wrap' }}>
                {ph.acronym && <span style={{ fontFamily: 'Bebas Neue, sans-serif', fontSize: 26, color: col, letterSpacing: '0.06em' }}>{ph.acronym}</span>}
                {ph.motto && <span style={{ fontSize: 13, color: '#4A4F5C' }}>{ph.motto}</span>}
              </div>}
              {principles && (
                <div>
                  <div style={{ fontSize: 11, fontWeight: 700, color: MUTED, letterSpacing: '0.08em', textTransform: 'uppercase', marginBottom: 6 }}>Prinzipien</div>
                  <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(170px, 1fr))', gap: 6 }}>{principles.items.map(c => node(c.id, c.name, c.hint))}</div>
                </div>
              )}
              <div style={{ display: 'grid', gridTemplateColumns: `repeat(auto-fit, minmax(${zones.length > 1 ? 230 : 300}px, 1fr))`, gap: 12 }}>
                {zones.map((g, i) => (
                  <div key={g.group} data-testid="zone" style={{ background: 'rgba(255,255,255,0.55)', border: '1.5px dashed #b9c9b9', borderRadius: 12, padding: 10, display: 'flex', flexDirection: 'column', gap: 6 }}>
                    <div style={{ fontFamily: 'Bebas Neue, sans-serif', fontSize: 20, color: NAVY, letterSpacing: '0.04em' }}>{zones.length > 1 && <span style={{ color: MUTED, marginRight: 6 }}>{i + 1}</span>}{g.group}</div>
                    {g.items.map(c => node(c.id, c.name, c.hint))}
                  </div>
                ))}
              </div>
            </div>}
            <div style={{ fontSize: 12, color: MUTED, marginTop: 8 }}>Ausgegraute Konzepte haben noch keine Seite.{admin && ' Als Admin kannst du sie antippen und anlegen.'}</div>
          </>
        )}
      </div>
    </div>
  )
}
