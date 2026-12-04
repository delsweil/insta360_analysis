'use client'

export const dynamic = 'force-dynamic'

import { copyOfVideo, type FormVideoRow } from '@/lib/video'
import React, { useCallback, useEffect, useRef, useState } from 'react'
import { useRouter } from 'next/navigation'
import { supabase, getCurrentUserRole, isCoachOrAdmin, isAdmin } from '@/lib/supabase'
import Topbar from '@/components/Topbar'
import ShareLink from '@/components/ShareLink'
import SceneCanvas from '@/components/SceneCanvas'
import SceneEditor from '@/components/SceneEditor'
import ConceptPicker, { ConceptChips } from '@/components/ConceptPicker'
import { normalizeConceptIds, conceptById } from '@/lib/gameModel'
import { defaultBackground, emptyScene, type BackgroundType, type Scene } from '@/lib/scene'
import { canDeleteForm, toggleSelection, wording } from '@/lib/formSelect'
import { parseTags, moveItem, reindex, totalMinutes, sceneOf, formFootprint, FORM_KIND_LABELS, type TrainingSession, type SessionForm, type FormSceneRow, type FormKind } from '@/lib/sessions'

const NAVY = '#0f2972'
const MUTED = '#8A8F9E'
const FORM_COLORS = ['#ef4444', '#3b82e8', '#49b05c', '#f59e0b', '#e94fae', '#111827', '#f5c542']

type SaveState = 'idle' | 'saving' | 'saved' | 'error'

export default function SessionPage({ params }: { params: Promise<{ id: string }> }) {
  const { id } = React.use(params)
  const router = useRouter()
  const [user, setUser] = useState<{ id: string; email?: string } | null>(null)
  const [role, setRole] = useState<'admin' | 'coach' | 'player' | null>(null)
  const [session, setSession] = useState<TrainingSession | null>(null)
  const [notFound, setNotFound] = useState(false)
  const [loading, setLoading] = useState(true)
  const [save, setSave] = useState<SaveState>('idle')
  const [saveMsg, setSaveMsg] = useState('')
  const [tagText, setTagText] = useState('')
  const [confirmDelete, setConfirmDelete] = useState(false)
  const [forms, setForms] = useState<SessionForm[]>([])
  const [firstScene, setFirstScene] = useState<Record<string, FormSceneRow>>({})
  const [confirmForm, setConfirmForm] = useState<string | null>(null)
  const [selMode, setSelMode] = useState(false)
  const [picked, setPicked] = useState<Set<string>>(new Set())
  const [anchor, setAnchor] = useState<string | null>(null)
  const [confirmPicked, setConfirmPicked] = useState(false)
  const savedTimer = useRef<ReturnType<typeof setTimeout> | null>(null)
  const layoutTimer = useRef<ReturnType<typeof setTimeout> | null>(null)
  const layoutPending = useRef<Scene | null>(null)
  const [confirmLayout, setConfirmLayout] = useState(false)
  const [copied, setCopied] = useState(false)

  useEffect(() => {
    async function load() {
      const { data: { user } } = await supabase.auth.getUser()
      if (!user) { router.push('/login'); return }
      setUser({ id: user.id, email: user.email })
      const r = await getCurrentUserRole()
      setRole(r)
      if (isCoachOrAdmin(r)) {
        const { data } = await supabase.from('training_sessions').select('*').eq('id', id).maybeSingle()
        if (data) {
          setSession(data as TrainingSession); setTagText((data as TrainingSession).tags.join(', '))
          const { data: fs } = await supabase.from('session_forms').select('*').eq('session_id', id)
          const list = ((fs ?? []) as SessionForm[]).sort((a, b) => a.position - b.position)
          setForms(list)
          if (list.length) {
            const { data: sc } = await supabase.from('form_scenes').select('*').in('form_id', list.map(f => f.id))
            const first: Record<string, FormSceneRow> = {}
            for (const r of ((sc ?? []) as FormSceneRow[]).sort((a, b) => a.position - b.position)) if (!first[r.form_id]) first[r.form_id] = r
            setFirstScene(first)
          }
        } else setNotFound(true)
      } else setNotFound(true)
      setLoading(false)
    }
    load()
  }, [id, router])

  const mine = !!session && session.created_by === user?.id

  const patch = useCallback(async (p: Partial<TrainingSession>) => {
    if (!session) return
    setSession(s => (s ? { ...s, ...p } : s))
    setSave('saving')
    const { error } = await supabase.from('training_sessions').update(p).eq('id', session.id)
    if (error) { setSave('error'); setSaveMsg(error.message); return }
    setSave('saved')
    if (savedTimer.current) clearTimeout(savedTimer.current)
    savedTimer.current = setTimeout(() => setSave('idle'), 1800)
  }, [session])

  const flushLayout = useCallback(async () => {
    if (layoutTimer.current) { clearTimeout(layoutTimer.current); layoutTimer.current = null }
    const sc = layoutPending.current
    if (!sc || !session) return
    layoutPending.current = null
    await patch({ layout: sc })
  }, [session, patch])
  const queueLayout = (sc: Scene) => {
    layoutPending.current = sc
    if (layoutTimer.current) clearTimeout(layoutTimer.current)
    layoutTimer.current = setTimeout(() => { flushLayout() }, 700)
  }
  useEffect(() => {
    const onHide = () => { if (document.visibilityState === 'hidden') flushLayout() }
    document.addEventListener('visibilitychange', onHide)
    return () => { document.removeEventListener('visibilitychange', onHide); flushLayout() }
  }, [flushLayout])

  async function copyLink() {
    try { await navigator.clipboard.writeText(`${window.location.origin}/sessions/${id}`); setCopied(true); setTimeout(() => setCopied(false), 2000) } catch { /* clipboard blocked */ }
  }

  async function writeFormPositions(list: SessionForm[]) {
    for (const f of list) {
      const { error } = await supabase.from('session_forms').update({ position: f.position }).eq('id', f.id)
      if (error) { setSave('error'); setSaveMsg(error.message); return }
    }
  }

  async function addForm(kind: FormKind) {
    if (!session) return
    const { data, error } = await supabase.from('session_forms').insert({ session_id: session.id, position: forms.length, kind, title: kind === 'spielform' ? 'Neue Spielform' : 'Neue Übung' }).select().single()
    if (error || !data) { setSave('error'); setSaveMsg(error?.message ?? 'Konnte nicht angelegt werden.'); return }
    const f = data as SessionForm
    // a first, empty sketch so drawing can start right away
    await supabase.from('form_scenes').insert({ form_id: f.id, position: 0, background: defaultBackground('free'), shapes: [], caption: '' })
    router.push(`/sessions/${session.id}/forms/${f.id}`)
  }

  async function moveForm(i: number, to: number) {
    if (to < 0 || to >= forms.length) return
    const next = reindex(moveItem(forms, i, to))
    setForms(next)
    await writeFormPositions(next)
  }

  async function duplicateForm(f: SessionForm) {
    if (!session) return
    const i = forms.findIndex(x => x.id === f.id)
    const { data, error } = await supabase.from('session_forms').insert({ session_id: session.id, position: i + 1, kind: f.kind, title: `${f.title} (Kopie)`, duration_min: f.duration_min, players: f.players, sections: f.sections }).select().single()
    if (error || !data) { setSave('error'); setSaveMsg(error?.message ?? 'Konnte nicht kopiert werden.'); return }
    const copy = data as SessionForm
    const { data: sc } = await supabase.from('form_scenes').select('*').eq('form_id', f.id)
    const rows = ((sc ?? []) as FormSceneRow[]).sort((a, b) => a.position - b.position)
    for (const r of rows) await supabase.from('form_scenes').insert({ form_id: copy.id, position: r.position, background: r.background, shapes: r.shapes, caption: r.caption })
    const { data: vids } = await supabase.from('form_videos').select('*').eq('form_id', f.id)
    for (const v of (vids ?? []) as FormVideoRow[]) await supabase.from('form_videos').insert(copyOfVideo(v, copy.id))
    const next = reindex([...forms.slice(0, i + 1), copy, ...forms.slice(i + 1)])
    setForms(next)
    if (rows[0]) setFirstScene(m => ({ ...m, [copy.id]: { ...rows[0], id: 'copy-' + copy.id, form_id: copy.id } }))
    await writeFormPositions(next.filter((_, k) => k > i + 1))
  }

  async function deleteForm(f: SessionForm) {
    const { data: gone, error } = await supabase.from('session_forms').delete().eq('id', f.id).select('id')
    if (error) { setSave('error'); setSaveMsg(error.message); return }
    if (!gone || gone.length === 0) { setSave('error'); setSaveMsg('Diese Form kann nicht gelöscht werden (Bibliothek oder Vorschlag: nur ein Admin).'); setConfirmForm(null); return }
    const next = reindex(forms.filter(x => x.id !== f.id))
    setForms(next); setConfirmForm(null)
    await writeFormPositions(next.filter((_, k) => k >= forms.findIndex(x => x.id === f.id)))
  }

  const deletable = (f: SessionForm) => canDeleteForm({ isSessionOwner: mine, isAdmin: isAdmin(role), status: f.library_status ?? 'private' })
  function leaveSelection() { setSelMode(false); setPicked(new Set()); setAnchor(null); setConfirmPicked(false) }
  async function deletePicked() {
    const ids = forms.filter(f => picked.has(f.id) && deletable(f)).map(f => f.id)
    if (ids.length === 0) return
    const { data: gone, error } = await supabase.from('session_forms').delete().in('id', ids).select('id')
    if (error) { setSave('error'); setSaveMsg(error.message); return }
    const goneIds = new Set((gone ?? []).map(r => (r as { id: string }).id))
    const rest = forms.filter(f => !goneIds.has(f.id))
    const next = reindex(rest)
    const first = next.findIndex((f, i) => rest[i].position !== i)
    setForms(next); leaveSelection()
    if (goneIds.size < ids.length) { setSave('error'); setSaveMsg(`${ids.length - goneIds.size} Form(en) konnten nicht gelöscht werden.`) }
    if (first >= 0) await writeFormPositions(next.slice(first).filter(f => (f.library_status ?? 'private') === 'private'))
  }

  async function remove() {
    if (!session) return
    const { error } = await supabase.from('training_sessions').delete().eq('id', session.id)
    if (error) { setSave('error'); setSaveMsg(error.message); return }
    router.push('/sessions')
  }

  const handleSignOut = async () => { await supabase.auth.signOut(); router.push('/login') }

  const field: React.CSSProperties = {
    width: '100%', fontSize: 14, padding: '8px 12px', borderRadius: 8, border: '1px solid #E4E6EE',
    fontFamily: 'DM Sans, sans-serif', outline: 'none', background: mine ? '#fff' : '#f7f7f5', color: '#1c2333', boxSizing: 'border-box',
  }
  const label: React.CSSProperties = { fontSize: 11, fontWeight: 600, color: MUTED, letterSpacing: '0.06em', textTransform: 'uppercase', marginBottom: 4 }

  if (loading) return (
    <div style={{ minHeight: '100vh', background: '#F8F8F6', display: 'flex', alignItems: 'center', justifyContent: 'center', fontFamily: 'DM Sans, sans-serif', color: '#4A4F5C' }}>Lädt …</div>
  )

  return (
    <div style={{ minHeight: '100vh', background: '#F8F8F6', fontFamily: 'DM Sans, sans-serif' }}>
      <Topbar role={role} email={user?.email} onSignOut={handleSignOut} backHref="/sessions" />
      <div style={{ padding: 20, maxWidth: 900, margin: '0 auto' }}>
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 12, gap: 8 }}>
          <button onClick={() => router.push('/sessions')} style={{ fontSize: 12, fontWeight: 600, color: NAVY, background: 'none', border: 'none', cursor: 'pointer', padding: 0, fontFamily: 'DM Sans, sans-serif' }}>
            ← Trainingseinheiten
          </button>
          {session && (
            <div style={{ display: 'flex', gap: 6, alignItems: 'center', flexWrap: 'wrap', justifyContent: 'flex-end' }}>
              <span data-testid="share-chip" style={{ fontSize: 11, fontWeight: 700, padding: '5px 10px', borderRadius: 99, background: session.visibility === 'shared' ? '#dcf5e3' : '#eceef3', color: session.visibility === 'shared' ? '#1d6b36' : '#4A4F5C' }}>
                {session.visibility === 'shared' ? 'Mit Trainern geteilt' : 'Privat'}
              </span>
              {mine && (
                <button data-testid="share-top" onClick={() => patch({ visibility: session.visibility === 'shared' ? 'private' : 'shared' })} style={{ fontSize: 12, fontWeight: 600, color: session.visibility === 'shared' ? NAVY : '#fff', background: session.visibility === 'shared' ? '#fff' : NAVY, border: `1.5px solid ${session.visibility === 'shared' ? '#E4E6EE' : NAVY}`, borderRadius: 8, cursor: 'pointer', padding: '7px 12px', fontFamily: 'DM Sans, sans-serif' }}>
                  {session.visibility === 'shared' ? 'Nicht mehr teilen' : 'Mit Trainern teilen'}
                </button>
              )}
              {session.visibility === 'shared' && (
                <button data-testid="copy-link" onClick={copyLink} style={{ fontSize: 12, fontWeight: 600, color: NAVY, background: '#fff', border: '1.5px solid #E4E6EE', borderRadius: 8, cursor: 'pointer', padding: '7px 12px', fontFamily: 'DM Sans, sans-serif' }}>
                  {copied ? 'Link kopiert' : 'Link kopieren'}
                </button>
              )}
              {(mine || isAdmin(role)) && <ShareLink kind="session" targetId={session.id} />}
              <button data-testid="pdf-session" onClick={() => window.open(`/sessions/${session.id}/print`, '_blank')} style={{ fontSize: 12, fontWeight: 600, color: NAVY, background: '#fff', border: '1.5px solid #E4E6EE', borderRadius: 8, cursor: 'pointer', padding: '7px 12px', fontFamily: 'DM Sans, sans-serif' }}>
                PDF der Einheit
              </button>
            </div>
          )}
        </div>

        {notFound || !session ? (
          <div style={{ background: '#fff', border: '1px solid #E4E6EE', borderRadius: 12, padding: '40px 20px', textAlign: 'center', color: MUTED, fontSize: 14 }}>
            Diese Einheit gibt es nicht, oder sie ist noch nicht für dich geteilt.
          </div>
        ) : (
          <>
            <div style={{ background: '#fff', border: '1px solid #E4E6EE', borderRadius: 12, padding: 18, display: 'flex', flexDirection: 'column', gap: 14 }}>
              <div>
                <div style={label}>Titel</div>
                <input
                  data-testid="title"
                  style={{ ...field, fontSize: 20, fontFamily: 'Bebas Neue, sans-serif', letterSpacing: '0.02em', color: NAVY }}
                  value={session.title}
                  readOnly={!mine}
                  onChange={e => setSession({ ...session, title: e.target.value })}
                  onBlur={e => { if (mine) patch({ title: e.target.value.trim() || 'Neue Trainingseinheit' }) }}
                />
              </div>

              <div style={{ display: 'flex', gap: 12, flexWrap: 'wrap' }}>
                <div style={{ flex: '0 0 170px' }}>
                  <div style={label}>Datum</div>
                  <input
                    data-testid="date" type="date" style={field} readOnly={!mine} disabled={!mine}
                    value={session.session_date ?? ''}
                    onChange={e => patch({ session_date: e.target.value || null })}
                  />
                </div>
                <div style={{ flex: 1, minWidth: 200 }}>
                  <div style={label}>Schwerpunkt</div>
                  <input
                    data-testid="focus" style={field} readOnly={!mine} placeholder="z. B. Freilaufen und Passwege"
                    value={session.focus}
                    onChange={e => setSession({ ...session, focus: e.target.value })}
                    onBlur={e => { if (mine) patch({ focus: e.target.value.trim() }) }}
                  />
                </div>
              </div>

              <div>
                <div style={label}>Schwerpunkt im Spielmodell</div>
                <ConceptPicker testId="session-concepts" value={session.concepts ?? []} readOnly={!mine} onChange={ids => { setSession({ ...session, concepts: ids }); patch({ concepts: ids }) }} />
                {(() => {
                  const covered = normalizeConceptIds(forms.flatMap(f => f.concepts ?? []))
                  const focus = normalizeConceptIds(session.concepts ?? [])
                  const open = focus.filter(i => !covered.includes(i))
                  if (!focus.length && !covered.length) return null
                  return (
                    <div data-testid="coverage" style={{ marginTop: 8, fontSize: 12, color: '#4A4F5C', display: 'flex', flexDirection: 'column', gap: 4 }}>
                      {covered.length > 0 && <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', alignItems: 'center' }}><span>Abgedeckt durch die Formen:</span><ConceptChips ids={covered} /></div>}
                      {open.length > 0 && forms.length > 0 && <div style={{ color: '#92400e' }}>Noch ohne passende Form: {open.map(i => conceptById(i)!.name).join(', ')}</div>}
                    </div>
                  )
                })()}
              </div>

              <div>
                <div style={label}>Tags</div>
                <input
                  data-testid="tags" style={field} readOnly={!mine} placeholder="z. B. U13, Pressing, Spielform (mit Komma trennen)"
                  value={tagText}
                  onChange={e => setTagText(e.target.value)}
                  onBlur={() => { if (!mine) return; const t = parseTags(tagText); setTagText(t.join(', ')); patch({ tags: t }) }}
                />
                {session.tags.length > 0 && (
                  <div style={{ display: 'flex', flexWrap: 'wrap', gap: 5, marginTop: 7 }}>
                    {session.tags.map(t => (
                      <span key={t} style={{ fontSize: 11, fontWeight: 600, color: NAVY, background: '#e8edf8', padding: '3px 10px', borderRadius: 99 }}>{t}</span>
                    ))}
                  </div>
                )}
              </div>

              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 12, flexWrap: 'wrap', borderTop: '1px solid #eceef3', paddingTop: 14 }}>
                <div>
                  <div style={label}>Sichtbarkeit</div>
                  <div data-testid="visibility-text" style={{ fontSize: 13, color: '#4A4F5C' }}>
                    {session.visibility === 'shared'
                      ? 'Geteilt: alle Trainerinnen und Trainer des Vereins können diese Einheit sehen.'
                      : mine ? 'Privat: nur du siehst diese Einheit.' : 'Privat'}
                  </div>
                </div>
                {mine ? (
                  <button
                    data-testid="toggle-visibility"
                    onClick={() => patch({ visibility: session.visibility === 'shared' ? 'private' : 'shared' })}
                    style={{ fontSize: 12, fontWeight: 600, padding: '8px 16px', borderRadius: 8, cursor: 'pointer', fontFamily: 'DM Sans, sans-serif', border: session.visibility === 'shared' ? '1px solid #E4E6EE' : 'none', background: session.visibility === 'shared' ? '#fff' : NAVY, color: session.visibility === 'shared' ? '#4A4F5C' : '#fff' }}
                  >
                    {session.visibility === 'shared' ? 'Wieder privat machen' : 'Für Trainer teilen'}
                  </button>
                ) : (
                  <span style={{ fontSize: 12, color: MUTED }}>Nur der Autor kann bearbeiten.</span>
                )}
              </div>

              <div data-testid="save-state" style={{ fontSize: 12, minHeight: 16, color: save === 'error' ? '#991b1b' : MUTED }}>
                {save === 'saving' && 'Speichert …'}
                {save === 'saved' && 'Gespeichert'}
                {save === 'error' && `Nicht gespeichert: ${saveMsg}`}
              </div>
            </div>

            {(session.layout || mine) && (
              <div data-testid="layout-section" style={{ marginTop: 14, background: '#fff', border: '1px solid #E4E6EE', borderRadius: 12, padding: 14 }}>
                <div style={{ display: 'flex', alignItems: 'baseline', justifyContent: 'space-between', gap: 8, flexWrap: 'wrap', marginBottom: 8 }}>
                  <div>
                    <div style={label}>Feldaufbau</div>
                    <div style={{ fontSize: 12, color: MUTED, marginTop: 2 }}>Wo steht welche Übung auf dem Platz? Auch Felder anderer Teams lassen sich einzeichnen.</div>
                  </div>
                  {mine && session.layout && (
                    !confirmLayout
                      ? <button onClick={() => setConfirmLayout(true)} style={{ fontSize: 12, color: '#991b1b', background: 'none', border: 'none', cursor: 'pointer', padding: 0, fontFamily: 'DM Sans, sans-serif' }}>Feldaufbau entfernen</button>
                      : <span style={{ fontSize: 12 }}>Wirklich entfernen? <button data-testid="layout-remove-yes" onClick={() => { layoutPending.current = null; setConfirmLayout(false); patch({ layout: null }) }} style={{ fontWeight: 700, color: '#991b1b', background: 'none', border: 'none', cursor: 'pointer' }}>Ja</button> · <button onClick={() => setConfirmLayout(false)} style={{ color: MUTED, background: 'none', border: 'none', cursor: 'pointer' }}>Nein</button></span>
                  )}
                </div>
                {!session.layout ? (
                  <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', alignItems: 'center' }}>
                    <span style={{ fontSize: 12, color: '#4A4F5C' }}>Feldaufbau anlegen auf:</span>
                    {(['pitch', 'halfpitch', 'free'] as BackgroundType[]).map(t => (
                      <button key={t} data-testid={`layout-new-${t}`} onClick={() => patch({ layout: emptyScene(t) })} style={{ fontSize: 12, fontWeight: 600, padding: '8px 14px', borderRadius: 8, border: '1.5px solid #E4E6EE', background: '#fff', color: NAVY, cursor: 'pointer', fontFamily: 'DM Sans, sans-serif' }}>
                        {t === 'pitch' ? 'Vollfeld' : t === 'halfpitch' ? 'Halbfeld' : 'Freies Feld'}
                      </button>
                    ))}
                  </div>
                ) : mine ? (
                  <SceneEditor
                    scene={session.layout}
                    onChange={queueLayout}
                    placeables={forms.map((f, i) => { const fp = formFootprint(firstScene[f.id]); return { key: f.id, label: `${i + 1} · ${f.title}`, w: fp.w, h: fp.h, color: FORM_COLORS[i % FORM_COLORS.length] } })}
                  />
                ) : (
                  <SceneCanvas scene={session.layout} testId="layout-readonly" />
                )}
              </div>
            )}

            <div style={{ marginTop: 14 }}>
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8, flexWrap: 'wrap', marginBottom: 8 }}>
                <div style={label}>
                  Formen{forms.length ? ` · ${forms.length}` : ''}{totalMinutes(forms) ? ` · ${totalMinutes(forms)} Min.` : ''}
                </div>
                {(mine || isAdmin(role)) && forms.some(deletable) && (
                  <button data-testid="select-forms" onClick={() => (selMode ? leaveSelection() : setSelMode(true))} style={{ fontSize: 12, fontWeight: 600, padding: '7px 14px', borderRadius: 8, border: '1.5px solid #E4E6EE', background: selMode ? '#e8edf8' : '#fff', color: NAVY, cursor: 'pointer', fontFamily: 'DM Sans, sans-serif' }}>{selMode ? 'Auswahl beenden' : 'Mehrere auswählen'}</button>
                )}
                {mine && (
                  <div style={{ display: 'flex', gap: 6 }}>
                    <button data-testid="add-exercise" onClick={() => addForm('exercise')} style={{ fontSize: 12, fontWeight: 600, padding: '7px 14px', borderRadius: 8, border: 'none', background: NAVY, color: '#fff', cursor: 'pointer', fontFamily: 'DM Sans, sans-serif' }}>+ Übung</button>
                    <button data-testid="add-spielform" onClick={() => addForm('spielform')} style={{ fontSize: 12, fontWeight: 600, padding: '7px 14px', borderRadius: 8, border: 'none', background: NAVY, color: '#fff', cursor: 'pointer', fontFamily: 'DM Sans, sans-serif' }}>+ Spielform</button>
                    <button data-testid="from-library" onClick={() => router.push(`/library?session=${id}${(session.concepts ?? [])[0] ? `&concept=${(session.concepts ?? [])[0]}` : ''}`)} style={{ fontSize: 12, fontWeight: 600, padding: '7px 14px', borderRadius: 8, border: `1.5px solid ${NAVY}`, background: '#fff', color: NAVY, cursor: 'pointer', fontFamily: 'DM Sans, sans-serif' }}>Aus Bibliothek</button>
                  </div>
                )}
              </div>
              {selMode && (
                <div data-testid="form-select-bar" style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap', marginBottom: 8, padding: '8px 10px', background: '#f3f5fb', borderRadius: 10, fontSize: 13, color: '#33384a' }}>
                  <b data-testid="form-select-count">{wording(picked.size, 'Form', 'Formen')} ausgewählt</b>
                  <button data-testid="form-select-all" onClick={() => setPicked(new Set(forms.filter(deletable).map(f => f.id)))} style={{ fontSize: 12, fontWeight: 600, padding: '5px 10px', borderRadius: 8, border: '1.5px solid #E4E6EE', background: '#fff', color: NAVY, cursor: 'pointer' }}>Alle</button>
                  <button onClick={() => { setPicked(new Set()); setConfirmPicked(false) }} style={{ fontSize: 12, fontWeight: 600, padding: '5px 10px', borderRadius: 8, border: '1.5px solid #E4E6EE', background: '#fff', color: NAVY, cursor: 'pointer' }}>Keine</button>
                  <span style={{ fontSize: 12, color: MUTED }}>Shift-Klick wählt einen Bereich.</span>
                  <span style={{ flex: 1 }} />
                  {!confirmPicked
                    ? <button data-testid="form-delete-picked" disabled={picked.size === 0} onClick={() => setConfirmPicked(true)} style={{ fontSize: 12, fontWeight: 600, padding: '5px 12px', borderRadius: 8, border: '1.5px solid #fca5a5', background: '#fff', color: '#991b1b', cursor: 'pointer', opacity: picked.size === 0 ? 0.4 : 1 }}>{picked.size ? `${wording(picked.size, 'Form', 'Formen')} löschen` : 'Löschen'}</button>
                    : <>
                        <span style={{ color: '#991b1b' }}>{wording(picked.size, 'Form', 'Formen')} mit allen Skizzen wirklich löschen?</span>
                        <button onClick={() => setConfirmPicked(false)} style={{ fontSize: 12, fontWeight: 600, padding: '5px 12px', borderRadius: 8, border: '1.5px solid #E4E6EE', background: '#fff', color: NAVY, cursor: 'pointer' }}>Abbrechen</button>
                        <button data-testid="form-delete-picked-confirm" onClick={deletePicked} style={{ fontSize: 12, fontWeight: 600, padding: '5px 12px', borderRadius: 8, border: 'none', background: '#ef4444', color: '#fff', cursor: 'pointer' }}>Löschen</button>
                      </>}
                </div>
              )}
              {forms.length === 0 ? (
                <div style={{ border: '1.5px dashed #cfd4e2', borderRadius: 12, padding: '28px 20px', textAlign: 'center', color: MUTED, fontSize: 13 }}>
                  {mine ? 'Noch keine Formen. Füge eine Übung oder Spielform hinzu.' : 'Diese Einheit hat noch keine Formen.'}
                </div>
              ) : (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                  {forms.map((f, i) => {
                    const fs = firstScene[f.id]
                    return (
                      <div key={f.id}>
                        <div data-testid="form-card" style={{ background: '#fff', border: '1px solid #E4E6EE', borderRadius: confirmForm === f.id ? '12px 12px 0 0' : 12, padding: 10, display: 'flex', alignItems: 'center', gap: 12 }}>
                          {selMode && (
                            <input type="checkbox" data-testid="form-pick" aria-label={`${f.title} auswählen`} disabled={!deletable(f)} checked={picked.has(f.id)} readOnly
                              onClick={e => { setPicked(toggleSelection(forms.filter(deletable).map(x => x.id), picked, f.id, { anchor, range: e.shiftKey })); setAnchor(f.id); setConfirmPicked(false) }}
                              style={{ width: 18, height: 18, flex: '0 0 18px', cursor: deletable(f) ? 'pointer' : 'not-allowed' }} />
                          )}
                          <div onClick={() => { if (selMode) { if (deletable(f)) { setPicked(toggleSelection(forms.filter(deletable).map(x => x.id), picked, f.id)); setAnchor(f.id); setConfirmPicked(false) } return } router.push(`/sessions/${session.id}/forms/${f.id}`) }} style={{ display: 'flex', alignItems: 'center', gap: 12, flex: 1, minWidth: 0, cursor: 'pointer' }}>
                            <div style={{ width: 92, flex: '0 0 92px', borderRadius: 8, overflow: 'hidden', border: '1px solid #eceef3', background: '#fbfbf8' }}>
                              {fs ? <SceneCanvas scene={sceneOf(fs)} look="clean" testId="card-thumb" /> : <div style={{ height: 62 }} />}
                            </div>
                            <div style={{ minWidth: 0 }}>
                              <div style={{ fontFamily: 'Bebas Neue, sans-serif', fontSize: 17, color: NAVY, letterSpacing: '0.02em', lineHeight: 1.1 }}>{i + 1}. {f.title}</div>
                              <div style={{ fontSize: 12, color: MUTED, marginTop: 3 }}>
                                {FORM_KIND_LABELS[f.kind]}{f.duration_min ? ` · ${f.duration_min} Min.` : ''}{f.players ? ` · ${f.players}` : ''}{f.library_status === 'library' ? ' · In der Bibliothek' : f.library_status === 'proposed' ? ' · Vorschlag' : ''}
                              </div>
                              {(f.concepts ?? []).length > 0 && <div style={{ marginTop: 4 }}><ConceptChips ids={f.concepts ?? []} /></div>}
                            </div>
                          </div>
                          {!selMode && (mine || deletable(f)) && (
                            <div style={{ display: 'flex', gap: 2, flexShrink: 0 }}>
                              {mine && <>
                              <button aria-label="Nach oben" disabled={i === 0} onClick={() => moveForm(i, i - 1)} style={{ fontSize: 14, color: MUTED, background: 'none', border: 'none', cursor: 'pointer', padding: '6px', opacity: i === 0 ? 0.35 : 1 }}>↑</button>
                              <button aria-label="Nach unten" disabled={i === forms.length - 1} onClick={() => moveForm(i, i + 1)} style={{ fontSize: 14, color: MUTED, background: 'none', border: 'none', cursor: 'pointer', padding: '6px', opacity: i === forms.length - 1 ? 0.35 : 1 }}>↓</button>
                              <button aria-label="PDF dieser Form" title="PDF dieser Form" data-testid="form-pdf" onClick={() => window.open(`/sessions/${id}/print?form=${f.id}`, '_blank')} style={{ fontSize: 11, fontWeight: 700, color: MUTED, background: 'none', border: 'none', cursor: 'pointer', padding: '6px' }}>PDF</button>
                              <button aria-label="Duplizieren" data-testid="form-duplicate" onClick={() => duplicateForm(f)} style={{ fontSize: 13, color: MUTED, background: 'none', border: 'none', cursor: 'pointer', padding: '6px' }}>⧉</button>
                              </>}
                              {deletable(f) && <button aria-label="Löschen" data-testid="form-delete" onClick={() => setConfirmForm(confirmForm === f.id ? null : f.id)} style={{ fontSize: 14, color: MUTED, background: 'none', border: 'none', cursor: 'pointer', padding: '6px' }}>✕</button>}
                            </div>
                          )}
                        </div>
                        {confirmForm === f.id && (
                          <div style={{ background: '#fef2f2', border: '1px solid #fca5a5', borderTop: 'none', borderRadius: '0 0 12px 12px', padding: '10px 14px', display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 10 }}>
                            <span style={{ fontSize: 13, color: '#991b1b' }}>Form mit allen Skizzen löschen?</span>
                            <div style={{ display: 'flex', gap: 8 }}>
                              <button onClick={() => setConfirmForm(null)} style={{ fontSize: 12, fontWeight: 600, padding: '5px 14px', borderRadius: 6, border: '1px solid #fca5a5', background: '#fff', color: '#991b1b', cursor: 'pointer', fontFamily: 'DM Sans, sans-serif' }}>Abbrechen</button>
                              <button data-testid="form-delete-confirm" onClick={() => deleteForm(f)} style={{ fontSize: 12, fontWeight: 600, padding: '5px 14px', borderRadius: 6, border: 'none', background: '#ef4444', color: '#fff', cursor: 'pointer', fontFamily: 'DM Sans, sans-serif' }}>Löschen</button>
                            </div>
                          </div>
                        )}
                      </div>
                    )
                  })}
                </div>
              )}
            </div>

            {mine && (
              <div style={{ marginTop: 18 }}>
                {!confirmDelete ? (
                  <button onClick={() => setConfirmDelete(true)} style={{ fontSize: 12, color: '#991b1b', background: 'none', border: 'none', cursor: 'pointer', padding: 0, fontFamily: 'DM Sans, sans-serif' }}>
                    Einheit löschen
                  </button>
                ) : (
                  <div style={{ background: '#fef2f2', border: '1px solid #fca5a5', borderRadius: 10, padding: '12px 16px', display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 10 }}>
                    <span style={{ fontSize: 13, color: '#991b1b' }}>Einheit mit allen Formen und Skizzen löschen?</span>
                    <div style={{ display: 'flex', gap: 8 }}>
                      <button onClick={() => setConfirmDelete(false)} style={{ fontSize: 12, fontWeight: 600, padding: '5px 14px', borderRadius: 6, border: '1px solid #fca5a5', background: '#fff', color: '#991b1b', cursor: 'pointer', fontFamily: 'DM Sans, sans-serif' }}>Abbrechen</button>
                      <button data-testid="confirm-delete" onClick={remove} style={{ fontSize: 12, fontWeight: 600, padding: '5px 14px', borderRadius: 6, border: 'none', background: '#ef4444', color: '#fff', cursor: 'pointer', fontFamily: 'DM Sans, sans-serif' }}>Löschen</button>
                    </div>
                  </div>
                )}
              </div>
            )}
          </>
        )}
      </div>
    </div>
  )
}
