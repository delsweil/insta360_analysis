'use client'

// Read-only view of a session or a form for people without an account, reached through a secret link (see supabase/view_links.sql).

export const dynamic = 'force-dynamic'

import React, { useEffect, useMemo, useState } from 'react'
import Image from 'next/image'
import { supabase } from '@/lib/supabase'
import SceneCanvas from '@/components/SceneCanvas'
import SceneAnimator from '@/components/SceneAnimator'
import { ConceptChips } from '@/components/ConceptPicker'
import { printedScenes, type Step } from '@/lib/anim'
import FormVideos from '@/components/FormVideos'
import type { FormVideoRow } from '@/lib/video'
import { isToken } from '@/lib/share'
import { FORM_KIND_LABELS, sceneOf, totalMinutes, type FormSceneRow, type SessionForm, type TrainingSession } from '@/lib/sessions'

const NAVY = '#0f2972'
const MUTED = '#6b7080'

type Shared = { kind: 'session' | 'form'; session: TrainingSession | null; forms: SessionForm[]; scenes: FormSceneRow[]; videos?: FormVideoRow[] }

function dateDe(d: string | null): string {
  if (!d) return ''
  const t = new Date(`${d}T12:00:00`)
  return Number.isNaN(t.getTime()) ? d : t.toLocaleDateString('de-DE', { weekday: 'long', day: 'numeric', month: 'long', year: 'numeric' })
}

function FormView({ f, scenes, videos = [], index, total }: { f: SessionForm; scenes: FormSceneRow[]; videos?: FormVideoRow[]; index?: number; total?: number }) {
  const shown = printedScenes(scenes)
  const steps = useMemo<Step[]>(() => scenes.map(r => ({ scene: sceneOf(r), timing: r.timing })), [scenes])
  const meta = [f.duration_min ? `${f.duration_min} Min.` : '', f.players?.trim()].filter(Boolean).join('  ·  ')
  const sections = (f.sections ?? []).filter(s => s.title.trim() || s.text.trim())
  const single = shown.length === 1
  return (
    <section data-testid="shared-form" style={{ background: '#fff', border: '1px solid #E4E6EE', borderRadius: 14, padding: 16, display: 'flex', flexDirection: 'column', gap: 12 }}>
      <header>
        <div style={{ fontSize: 11, fontWeight: 600, letterSpacing: '0.08em', textTransform: 'uppercase', color: MUTED }}>{index !== undefined ? `${index} von ${total} · ` : ''}{FORM_KIND_LABELS[f.kind]}</div>
        <h2 style={{ fontFamily: 'Bebas Neue, sans-serif', fontSize: 30, letterSpacing: '0.02em', color: NAVY, margin: '2px 0', fontWeight: 400, lineHeight: 1.05 }}>{f.title || 'Ohne Titel'}</h2>
        {meta && <div style={{ fontSize: 13, color: MUTED, fontWeight: 500 }}>{meta}</div>}
        {(f.concepts ?? []).length > 0 && <div style={{ marginTop: 6 }}><ConceptChips ids={f.concepts ?? []} /></div>}
      </header>
      {scenes.length > 1 && <div data-testid="shared-animation"><SceneAnimator steps={steps} showJump={false} /></div>}
      {shown.length > 0 && (
        <div style={{ display: 'grid', gap: 12, gridTemplateColumns: single ? '1fr' : 'repeat(auto-fit, minmax(240px, 1fr))' }}>
          {shown.map((r, i) => (
            <figure key={r.id} style={{ margin: 0 }}>
              <SceneCanvas scene={sceneOf(r)} look="clean" style={{ border: '1px solid #d9dce6', borderRadius: 8, maxHeight: single ? 520 : 360 }} testId="shared-scene" />
              {(r.caption?.trim() || !single) && <figcaption style={{ fontSize: 12.5, color: '#33384a', marginTop: 4 }}>{!single && <b style={{ color: NAVY }}>{i + 1}. </b>}{r.caption}</figcaption>}
            </figure>
          ))}
        </div>
      )}
      {videos.length > 0 && <FormVideos formId={f.id} editable={false} initial={videos} />}
      {sections.map(s => (
        <div key={s.id}>
          {s.title.trim() && <h3 style={{ fontSize: 12, fontWeight: 700, letterSpacing: '0.06em', textTransform: 'uppercase', color: NAVY, margin: '0 0 2px' }}>{s.title}</h3>}
          <div style={{ fontSize: 14, lineHeight: 1.55, color: '#1c2033', whiteSpace: 'pre-wrap' }}>{s.text}</div>
        </div>
      ))}
    </section>
  )
}

export default function SharedView({ params }: { params: Promise<{ token: string }> }) {
  const { token } = React.use(params)
  const [data, setData] = useState<Shared | null | undefined>(undefined)

  useEffect(() => {
    let alive = true
    if (!isToken(token)) { setData(null); return }
    supabase.rpc('shared_training_content', { p_token: token }).then(({ data: d, error }) => { if (alive) setData(error ? null : (d as Shared | null)) })
    return () => { alive = false }
  }, [token])

  const videosBy = useMemo(() => {
    const m: Record<string, FormVideoRow[]> = {}
    for (const r of [...(data?.videos ?? [])].sort((a, b) => a.position - b.position)) (m[r.form_id] ??= []).push(r)
    return m
  }, [data])

  const byForm = useMemo(() => {
    const m: Record<string, FormSceneRow[]> = {}
    for (const r of [...(data?.scenes ?? [])].sort((a, b) => a.position - b.position)) (m[r.form_id] ??= []).push(r)
    return m
  }, [data])

  const forms = useMemo(() => [...(data?.forms ?? [])].sort((a, b) => a.position - b.position), [data])
  const s = data?.session ?? null
  const title = s?.title ?? forms[0]?.title ?? 'ASN Trainerportal'

  return (
    <div style={{ minHeight: '100vh', background: '#F8F8F6', fontFamily: 'DM Sans, sans-serif' }}>
      <meta name="robots" content="noindex,nofollow" />
      <title>{data ? `${title} · ASN Pfeil Phönix` : 'ASN Trainerportal'}</title>
      <header style={{ background: NAVY, color: '#fff', padding: '10px 16px', display: 'flex', alignItems: 'center', gap: 10 }}>
        <Image src="/asn-logo.svg" alt="" width={32} height={32} style={{ filter: 'brightness(0) invert(1)', flexShrink: 0 }} />
        <div>
          <div style={{ fontFamily: 'Bebas Neue, sans-serif', fontSize: 20, letterSpacing: '0.06em', lineHeight: 1 }}>ASN Trainerportal</div>
          <div style={{ fontSize: 10.5, letterSpacing: '0.1em', textTransform: 'uppercase', opacity: 0.65 }}>Pfeil Phönix · Nürnberg</div>
        </div>
        <span style={{ flex: 1 }} />
        {data && <button data-testid="shared-print" onClick={() => window.print()} style={{ fontSize: 12, fontWeight: 600, color: '#fff', background: 'transparent', border: '1.5px solid rgba(255,255,255,0.5)', borderRadius: 8, padding: '6px 12px', cursor: 'pointer', fontFamily: 'DM Sans, sans-serif' }}>Drucken / PDF</button>}
      </header>
      <div style={{ padding: 16, maxWidth: 860, margin: '0 auto', display: 'flex', flexDirection: 'column', gap: 14 }}>
        {data === undefined && <div style={{ color: '#4A4F5C', padding: 40, textAlign: 'center' }}>Lädt …</div>}
        {data === null && <div data-testid="shared-missing" style={{ background: '#fff', border: '1px solid #E4E6EE', borderRadius: 12, padding: '40px 20px', textAlign: 'center', color: MUTED, fontSize: 14 }}>Dieser Link ist nicht (mehr) gültig. Frag die Person, die ihn dir geschickt hat, nach einem neuen.</div>}
        {data && (
          <>
            {s && (
              <div data-testid="shared-cover">
                <div style={{ fontSize: 11, fontWeight: 600, letterSpacing: '0.08em', textTransform: 'uppercase', color: MUTED }}>Trainingseinheit{s.session_date ? ` · ${dateDe(s.session_date)}` : ''}</div>
                <h1 style={{ fontFamily: 'Bebas Neue, sans-serif', fontSize: 42, letterSpacing: '0.02em', color: NAVY, margin: '2px 0 4px', fontWeight: 400, lineHeight: 1.05 }}>{s.title}</h1>
                {s.focus?.trim() && <div style={{ fontSize: 14, color: '#1c2033', whiteSpace: 'pre-wrap', marginBottom: 6 }}>{s.focus}</div>}
                {(s.concepts ?? []).length > 0 && <div style={{ marginBottom: 6 }}><ConceptChips ids={s.concepts ?? []} /></div>}
                <div style={{ fontSize: 13, color: MUTED, fontWeight: 500 }}>{forms.length} {forms.length === 1 ? 'Form' : 'Formen'}{totalMinutes(forms) > 0 ? `  ·  ${totalMinutes(forms)} Min. gesamt` : ''}</div>
                {s.layout && s.layout.shapes.length > 0 && (
                  <div style={{ marginTop: 12, background: '#fff', border: '1px solid #E4E6EE', borderRadius: 14, padding: 14 }}>
                    <div style={{ fontSize: 11, fontWeight: 600, letterSpacing: '0.08em', textTransform: 'uppercase', color: MUTED, marginBottom: 6 }}>Feldaufbau</div>
                    <SceneCanvas scene={s.layout} look="clean" style={{ border: '1px solid #d9dce6', borderRadius: 8, maxHeight: 420 }} testId="shared-layout" />
                  </div>
                )}
              </div>
            )}
            {forms.map((f, i) => <FormView key={f.id} f={f} scenes={byForm[f.id] ?? []} videos={videosBy[f.id] ?? []} index={s ? i + 1 : undefined} total={s ? forms.length : undefined} />)}
            <div style={{ fontSize: 12, color: MUTED, textAlign: 'center', padding: '6px 0 20px' }}>Nur Ansicht · ASN Pfeil Phönix Nürnberg</div>
          </>
        )}
      </div>
    </div>
  )
}
