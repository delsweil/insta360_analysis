'use client'

export const dynamic = 'force-dynamic'

import React, { useEffect, useState } from 'react'
import { useRouter } from 'next/navigation'
import { supabase, getCurrentUserRole, isCoachOrAdmin, isAdmin, type UserRole } from '@/lib/supabase'
import Topbar from '@/components/Topbar'
import FormEmbed from '@/components/FormEmbed'
import FormPicker from '@/components/FormPicker'
import { phaseColor } from '@/components/ConceptPicker'
import { phaseById } from '@/lib/gameModel'
import { CONCEPT_KIND_LABELS, conceptBySlug, type ConceptItem, type ConceptItemKind, type ConceptPage } from '@/lib/concepts'
import { isPdf, moveInList, safeUrl, sortByPosition, youTubeEmbed } from '@/lib/education'
import type { SessionForm } from '@/lib/sessions'
import { FORM_KIND_LABELS } from '@/lib/sessions'

const NAVY = '#0f2972'
const MUTED = '#8A8F9E'

export default function ConceptPageView({ params }: { params: Promise<{ slug: string }> }) {
  const { slug } = React.use(params)
  const concept = conceptBySlug(slug)
  const router = useRouter()
  const [email, setEmail] = useState<string | undefined>()
  const [role, setRole] = useState<UserRole | null>(null)
  const [loading, setLoading] = useState(true)
  const [page, setPage] = useState<ConceptPage | null>(null)
  const [items, setItems] = useState<ConceptItem[]>([])
  const [forms, setForms] = useState<SessionForm[]>([])
  const [error, setError] = useState('')
  const [confirm, setConfirm] = useState<string | null>(null)
  const [open, setOpen] = useState<string | null>(null)
  const [picking, setPicking] = useState<string | null>(null)

  useEffect(() => {
    async function load() {
      const { data: { user } } = await supabase.auth.getUser()
      if (!user) { router.push('/login'); return }
      setEmail(user.email ?? undefined)
      const r = await getCurrentUserRole(); setRole(r)
      if (!concept || !isCoachOrAdmin(r)) { setLoading(false); return }
      const { data: p } = await supabase.from('concept_pages').select('*').eq('concept_id', concept.id).maybeSingle()
      if (p) {
        setPage(p as ConceptPage)
        const { data: it } = await supabase.from('concept_items').select('*').eq('concept_id', concept.id)
        setItems(sortByPosition((it ?? []) as ConceptItem[]))
      }
      const { data: f } = await supabase.from('session_forms').select('*').eq('library_status', 'library').contains('concepts', [concept.id])
      setForms((f ?? []) as SessionForm[])
      setLoading(false)
    }
    load()
  }, [concept, router])

  const admin = isAdmin(role)
  const fail = (m?: string) => setError(m ? `Nicht gespeichert: ${m}` : '')
  const cid = concept?.id ?? ''

  async function createPage() {
    const { data, error: e } = await supabase.from('concept_pages').insert({ concept_id: cid }).select().single()
    if (e || !data) { fail(e?.message); return }
    setPage(data as ConceptPage)
  }
  async function patchPage(p: Partial<ConceptPage>) {
    setPage(x => (x ? { ...x, ...p } : x))
    const { error: e } = await supabase.from('concept_pages').update(p).eq('concept_id', cid)
    fail(e?.message)
  }
  async function patchItem(id: string, p: Partial<ConceptItem>, save = true) {
    setItems(l => l.map(i => (i.id === id ? { ...i, ...p } : i)))
    if (!save) return
    const { error: e } = await supabase.from('concept_items').update(p).eq('id', id)
    fail(e?.message)
  }
  async function addItem(kind: ConceptItemKind) {
    const { data, error: e } = await supabase.from('concept_items').insert({ concept_id: cid, position: items.length, kind }).select().single()
    if (e || !data) { fail(e?.message); return }
    setItems(l => [...l, data as ConceptItem])
    if (kind === 'form') setPicking((data as ConceptItem).id)
  }
  async function moveItem(i: number, to: number) {
    const next = moveInList(items, i, to).map((x, k) => ({ ...x, position: k }))
    if (next === items) return
    setItems(next)
    for (const x of next) { const { error: e } = await supabase.from('concept_items').update({ position: x.position }).eq('id', x.id); if (e) { fail(e.message); return } }
  }
  async function deleteItem(id: string) {
    const { error: e } = await supabase.from('concept_items').delete().eq('id', id)
    if (e) { fail(e.message); return }
    setItems(l => l.filter(i => i.id !== id)); setConfirm(null)
  }
  async function deletePage() {
    const { error: e } = await supabase.from('concept_pages').delete().eq('concept_id', cid)
    if (e) { fail(e.message); return }
    router.push(`/spielmodell?phase=${concept!.phase}`)
  }

  const handleSignOut = async () => { await supabase.auth.signOut(); router.push('/login') }
  const field: React.CSSProperties = { width: '100%', fontSize: 14, padding: '8px 12px', borderRadius: 8, border: '1px solid #E4E6EE', fontFamily: 'DM Sans, sans-serif', outline: 'none', background: '#fff', color: '#1c2333', boxSizing: 'border-box' }
  const btn = (primary = false, extra: React.CSSProperties = {}): React.CSSProperties => ({ fontSize: 12, fontWeight: 600, padding: '7px 12px', minHeight: 34, borderRadius: 8, cursor: 'pointer', fontFamily: 'DM Sans, sans-serif', whiteSpace: 'nowrap', border: primary ? 'none' : '1.5px solid #E4E6EE', background: primary ? NAVY : '#fff', color: primary ? '#fff' : '#4A4F5C', textDecoration: 'none', display: 'inline-flex', alignItems: 'center', ...extra })

  if (loading) return <div style={{ minHeight: '100vh', background: '#F8F8F6', display: 'flex', alignItems: 'center', justifyContent: 'center', fontFamily: 'DM Sans, sans-serif', color: '#4A4F5C' }}>Lädt …</div>

  const col = concept ? phaseColor(concept.phase) : NAVY
  const back = concept ? `/spielmodell?phase=${concept.phase}` : '/spielmodell'

  const renderItem = (it: ConceptItem, i: number) => {
    const url = safeUrl(it.url)
    const embed = it.kind === 'video' ? youTubeEmbed(it.url) : null
    if (!admin && it.kind === 'video' && !embed) return null   // not uploaded yet
    if (!admin && it.kind === 'form' && !it.url) return null
    return (
      <div key={it.id} data-testid="concept-item" data-kind={it.kind} style={{ background: '#fff', border: '1px solid #E4E6EE', borderRadius: 14, padding: 14, display: 'flex', flexDirection: 'column', gap: 10 }}>
        {admin && (
          <div style={{ display: 'flex', gap: 6, alignItems: 'center', flexWrap: 'wrap' }}>
            <span style={{ fontSize: 11, fontWeight: 700, color: '#fff', background: NAVY, padding: '2px 9px', borderRadius: 99 }}>{CONCEPT_KIND_LABELS[it.kind]}</span>
            <span style={{ flex: 1 }} />
            <button aria-label="Nach oben" disabled={i === 0} onClick={() => moveItem(i, i - 1)} style={btn(false, { opacity: i === 0 ? 0.4 : 1 })}>↑</button>
            <button aria-label="Nach unten" disabled={i === items.length - 1} onClick={() => moveItem(i, i + 1)} style={btn(false, { opacity: i === items.length - 1 ? 0.4 : 1 })}>↓</button>
            {confirm === it.id
              ? <button data-testid="confirm-delete-item" onClick={() => deleteItem(it.id)} style={btn(false, { background: '#ef4444', color: '#fff', borderColor: '#ef4444' })}>Wirklich löschen</button>
              : <button aria-label="Löschen" data-testid="delete-item" onClick={() => setConfirm(it.id)} style={btn(false, { color: '#991b1b', borderColor: '#fca5a5' })}>✕</button>}
          </div>
        )}
        {admin ? (
          <>
            <input data-testid="item-title" style={{ ...field, fontWeight: 700, color: NAVY }} placeholder="Titel" value={it.title} onChange={e => patchItem(it.id, { title: e.target.value }, false)} onBlur={e => patchItem(it.id, { title: e.target.value })} />
            {it.kind !== 'text' && it.kind !== 'form' && <input data-testid="item-url" style={field} placeholder={it.kind === 'video' ? 'YouTube-Link (nach dem Hochladen)' : it.kind === 'image' ? 'Bildadresse, z. B. /spielmodell/bild.png' : it.kind === 'slides' ? 'PDF-Adresse, z. B. /ausbildung/folien.pdf' : 'Adresse'} value={it.url} onChange={e => patchItem(it.id, { url: e.target.value }, false)} onBlur={e => patchItem(it.id, { url: e.target.value.trim() })} />}
            {it.kind === 'video' && !it.url.trim() && <div style={{ fontSize: 12, color: '#92400e' }}>Noch kein Link: Trainerinnen und Trainer sehen dieses Video nicht.</div>}
            {it.kind === 'video' && it.url.trim() && !embed && <div style={{ fontSize: 12, color: '#991b1b' }}>Dieser Link wird nicht als YouTube-Video erkannt.</div>}
            <textarea data-testid="item-body" style={{ ...field, resize: 'vertical', lineHeight: 1.45 }} rows={it.kind === 'text' ? 6 : 2} placeholder={it.kind === 'text' ? 'Text' : 'Beschreibung (optional)'} value={it.body} onChange={e => patchItem(it.id, { body: e.target.value }, false)} onBlur={e => patchItem(it.id, { body: e.target.value })} />
            {(it.kind === 'image' || it.kind === 'form') && (
              <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                <button data-testid="swap-form" onClick={() => setPicking(picking === it.id ? null : it.id)} style={btn()}>{it.kind === 'image' ? 'Durch Skizze / Animation ersetzen' : 'Andere Skizze / Animation wählen'}</button>
                {it.kind === 'form' && <button data-testid="swap-image" onClick={() => patchItem(it.id, { kind: 'image', url: '' })} style={btn()}>Wieder ein Bild verwenden</button>}
              </div>
            )}
            {picking === it.id && <FormPicker conceptId={cid} onCancel={() => setPicking(null)} onPick={f => { patchItem(it.id, { kind: 'form', url: f.id, title: it.title || f.title }); setPicking(null) }} />}
          </>
        ) : (
          it.title && <div style={{ fontFamily: 'Bebas Neue, sans-serif', fontSize: 22, color: NAVY, letterSpacing: '0.02em', lineHeight: 1.1 }}>{it.title}</div>
        )}
        {embed && (
          <div style={{ position: 'relative', paddingTop: '56.25%', borderRadius: 10, overflow: 'hidden', background: '#000' }}>
            <iframe data-testid="video-frame" src={embed} title={it.title || 'Video'} loading="lazy" allow="accelerometer; encrypted-media; gyroscope; picture-in-picture; fullscreen" referrerPolicy="strict-origin-when-cross-origin" style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', border: 0 }} />
          </div>
        )}
        {it.kind === 'image' && url && (
          // eslint-disable-next-line @next/next/no-img-element -- plain static files, sizes are unknown
          <img data-testid="concept-image" src={url} alt={it.title || it.body || 'Bild'} style={{ width: '100%', height: 'auto', borderRadius: 10, border: '1px solid #E4E6EE' }} />
        )}
        {it.kind === 'form' && it.url && <FormEmbed key={it.url} formId={it.url} quiet={!admin} />}
        {it.kind === 'slides' && url && (
          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
            <a data-testid="slides-open" href={url} target="_blank" rel="noopener noreferrer" style={btn(true)}>Folien öffnen</a>
            {isPdf(url) && <button onClick={() => setOpen(open === it.id ? null : it.id)} style={btn()}>{open === it.id ? 'Ansicht schließen' : 'Hier ansehen'}</button>}
          </div>
        )}
        {it.kind === 'slides' && url && isPdf(url) && open === it.id && <iframe src={url} title={it.title || 'Folien'} style={{ width: '100%', height: '70vh', border: '1px solid #E4E6EE', borderRadius: 10 }} />}
        {it.kind === 'link' && url && <div><a data-testid="link-open" href={url} target="_blank" rel="noopener noreferrer" style={btn(true)}>Öffnen</a></div>}
        {!admin && it.body && <div style={{ fontSize: 14, color: '#33384a', lineHeight: 1.6, whiteSpace: 'pre-wrap' }}>{it.body}</div>}
      </div>
    )
  }

  return (
    <div style={{ minHeight: '100vh', background: '#F8F8F6', fontFamily: 'DM Sans, sans-serif' }}>
      <Topbar role={role} email={email} onSignOut={handleSignOut} backHref={back} />
      <div style={{ padding: 16, maxWidth: 820, margin: '0 auto' }}>
        <button onClick={() => router.push(back)} style={{ fontSize: 12, fontWeight: 600, color: NAVY, background: 'none', border: 'none', cursor: 'pointer', padding: 0, marginBottom: 10, fontFamily: 'DM Sans, sans-serif' }}>← Spielmodell</button>
        {!concept || !isCoachOrAdmin(role) ? (
          <div style={{ background: '#fff', border: '1px solid #E4E6EE', borderRadius: 12, padding: '40px 20px', textAlign: 'center', color: MUTED, fontSize: 14 }}>Dieses Konzept gibt es nicht.</div>
        ) : (
          <>
            <div style={{ marginBottom: 14 }}>
              <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', marginBottom: 6 }}>
                <span style={{ fontSize: 11, fontWeight: 700, color: '#fff', background: col, padding: '2px 10px', borderRadius: 99 }}>{phaseById(concept.phase).name}</span>
                <span style={{ fontSize: 11, fontWeight: 700, color: col, border: `1.5px solid ${col}`, padding: '1px 10px', borderRadius: 99 }}>{concept.kind === 'prinzip' ? 'Prinzip' : concept.group}</span>
              </div>
              <h1 data-testid="concept-title" style={{ fontFamily: 'Bebas Neue, sans-serif', fontSize: 36, color: NAVY, letterSpacing: '0.02em', lineHeight: 1, margin: 0 }}>{concept.name}</h1>
              {concept.hint && <p style={{ fontSize: 14, color: '#4A4F5C', margin: '6px 0 0', lineHeight: 1.5 }}>{concept.hint}</p>}
            </div>
            {error && <div style={{ fontSize: 13, color: '#991b1b', marginBottom: 8 }}>{error}</div>}

            {!page ? (
              <div style={{ background: '#fff', border: '1px dashed #cfd4e2', borderRadius: 12, padding: '28px 16px', textAlign: 'center', color: MUTED, fontSize: 13, display: 'flex', flexDirection: 'column', gap: 10, alignItems: 'center' }}>
                Für dieses Konzept gibt es noch keine Seite.
                {admin && <button data-testid="create-page" onClick={createPage} style={btn(true)}>Seite anlegen</button>}
              </div>
            ) : (
              <>
                {admin && (
                  <div style={{ background: '#fff', border: '1px solid #E4E6EE', borderRadius: 14, padding: 14, display: 'flex', flexDirection: 'column', gap: 10, marginBottom: 14 }}>
                    <label style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 13, color: '#33384a', cursor: 'pointer' }}>
                      <input data-testid="page-published" type="checkbox" checked={page.published} onChange={e => patchPage({ published: e.target.checked })} />
                      Für Trainerinnen und Trainer sichtbar {!page.published && <span style={{ color: '#92400e', fontWeight: 600 }}>(Entwurf: nur Admins sehen sie)</span>}
                    </label>
                  </div>
                )}
                <div data-testid="concept-items" style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
                  {items.length === 0 && <div style={{ background: '#fff', border: '1px dashed #cfd4e2', borderRadius: 12, padding: '28px 16px', textAlign: 'center', color: MUTED, fontSize: 13 }}>{admin ? 'Noch kein Inhalt. Füge Text, Bild, Video, Folien oder einen Link hinzu.' : 'Noch kein Inhalt.'}</div>}
                  {items.map(renderItem)}
                </div>
                {admin && (
                  <div style={{ marginTop: 14, display: 'flex', gap: 6, flexWrap: 'wrap', alignItems: 'center' }}>
                    <span style={{ fontSize: 12, color: MUTED }}>Hinzufügen:</span>
                    {(['text', 'image', 'form', 'video', 'slides', 'link'] as ConceptItemKind[]).map(k => <button key={k} data-testid={`add-${k}`} onClick={() => addItem(k)} style={btn(k === 'text')}>+ {CONCEPT_KIND_LABELS[k]}</button>)}
                  </div>
                )}
              </>
            )}

            <div data-testid="concept-exercises" style={{ marginTop: 22 }}>
              <div style={{ fontFamily: 'Bebas Neue, sans-serif', fontSize: 22, color: NAVY, letterSpacing: '0.03em', marginBottom: 8 }}>Übungen und Spielformen</div>
              {forms.length === 0
                ? <div style={{ fontSize: 13, color: MUTED }}>In der Bibliothek gibt es dazu noch nichts.</div>
                : <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                    {forms.slice(0, 8).map(f => (
                      <button key={f.id} data-testid="concept-exercise" onClick={() => router.push(`/library?concept=${cid}`)} style={{ textAlign: 'left', background: '#fff', border: '1px solid #E4E6EE', borderRadius: 10, padding: '10px 12px', cursor: 'pointer', fontFamily: 'DM Sans, sans-serif', fontSize: 14, color: NAVY, fontWeight: 600 }}>
                        {f.title || 'Ohne Titel'} <span style={{ fontWeight: 400, color: MUTED, fontSize: 12 }}>· {FORM_KIND_LABELS[f.kind] ?? f.kind}</span>
                      </button>
                    ))}
                  </div>}
              <div style={{ marginTop: 8 }}><button data-testid="to-library" onClick={() => router.push(`/library?concept=${cid}`)} style={btn()}>Alle in der Bibliothek ansehen</button></div>
            </div>

            {admin && page && (
              <div style={{ marginTop: 22 }}>
                {confirm !== 'page'
                  ? <button data-testid="delete-page" onClick={() => setConfirm('page')} style={{ fontSize: 12, color: '#991b1b', background: 'none', border: 'none', cursor: 'pointer', padding: 0, fontFamily: 'DM Sans, sans-serif' }}>Seite löschen</button>
                  : <div style={{ background: '#fef2f2', border: '1px solid #fca5a5', borderRadius: 10, padding: '12px 16px', display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 10, flexWrap: 'wrap' }}>
                      <span style={{ fontSize: 13, color: '#991b1b' }}>Seite mit allen Inhalten löschen?</span>
                      <span style={{ display: 'flex', gap: 8 }}><button onClick={() => setConfirm(null)} style={btn()}>Abbrechen</button><button data-testid="confirm-delete-page" onClick={deletePage} style={btn(false, { background: '#ef4444', color: '#fff', borderColor: '#ef4444' })}>Löschen</button></span>
                    </div>}
              </div>
            )}
          </>
        )}
      </div>
    </div>
  )
}
