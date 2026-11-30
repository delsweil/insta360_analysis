'use client'

export const dynamic = 'force-dynamic'

import React, { useEffect, useState } from 'react'
import { useRouter } from 'next/navigation'
import { supabase, getCurrentUserRole, isCoachOrAdmin, isAdmin, type UserRole } from '@/lib/supabase'
import Topbar from '@/components/Topbar'
import ConceptMapEmbed from '@/components/ConceptMapEmbed'
import { CONCEPT_MAPS } from '@/lib/conceptMap'
import { phaseById, type PhaseId } from '@/lib/gameModel'
import { ITEM_KIND_LABELS, isPdf, moveInList, safeUrl, sortByPosition, youTubeEmbed, type EduItem, type EduModule, type ItemKind } from '@/lib/education'

const NAVY = '#0f2972'
const MUTED = '#8A8F9E'

export default function ModulePage({ params }: { params: Promise<{ id: string }> }) {
  const { id } = React.use(params)
  const router = useRouter()
  const [email, setEmail] = useState<string | undefined>()
  const [role, setRole] = useState<UserRole | null>(null)
  const [loading, setLoading] = useState(true)
  const [mod, setMod] = useState<EduModule | null>(null)
  const [items, setItems] = useState<EduItem[]>([])
  const [notFound, setNotFound] = useState(false)
  const [error, setError] = useState('')
  const [confirm, setConfirm] = useState<string | null>(null)
  const [open, setOpen] = useState<string | null>(null)

  useEffect(() => {
    async function load() {
      const { data: { user } } = await supabase.auth.getUser()
      if (!user) { router.push('/login'); return }
      setEmail(user.email ?? undefined)
      const r = await getCurrentUserRole(); setRole(r)
      if (!isCoachOrAdmin(r)) { setNotFound(true); setLoading(false); return }
      const { data: m } = await supabase.from('education_modules').select('*').eq('id', id).maybeSingle()
      if (!m) { setNotFound(true); setLoading(false); return }
      setMod(m as EduModule)
      const { data: it } = await supabase.from('education_items').select('*').eq('module_id', id)
      setItems(sortByPosition((it ?? []) as EduItem[]))
      setLoading(false)
    }
    load()
  }, [id, router])

  const admin = isAdmin(role)
  const fail = (m?: string) => setError(m ? `Nicht gespeichert: ${m}` : '')

  async function patchModule(p: Partial<EduModule>) {
    setMod(m => (m ? { ...m, ...p } : m))
    const { error: e } = await supabase.from('education_modules').update(p).eq('id', id)
    fail(e?.message)
  }
  async function patchItem(itemId: string, p: Partial<EduItem>, save = true) {
    setItems(l => l.map(i => (i.id === itemId ? { ...i, ...p } : i)))
    if (!save) return
    const { error: e } = await supabase.from('education_items').update(p).eq('id', itemId)
    fail(e?.message)
  }
  async function addItem(kind: ItemKind) {
    const { data, error: e } = await supabase.from('education_items').insert({ module_id: id, position: items.length, kind, ...(kind === 'map' ? { url: 'ballbesitz', title: 'Konzepte' } : {}) }).select().single()
    if (e || !data) { fail(e?.message); return }
    setItems(l => [...l, data as EduItem])
  }
  async function moveItem(i: number, to: number) {
    const next = moveInList(items, i, to).map((x, k) => ({ ...x, position: k }))
    if (next === items) return
    setItems(next)
    for (const x of next) { const { error: e } = await supabase.from('education_items').update({ position: x.position }).eq('id', x.id); if (e) { fail(e.message); return } }
  }
  async function deleteItem(itemId: string) {
    const { error: e } = await supabase.from('education_items').delete().eq('id', itemId)
    if (e) { fail(e.message); return }
    setItems(l => l.filter(i => i.id !== itemId)); setConfirm(null)
  }
  async function deleteModule() {
    const { error: e } = await supabase.from('education_modules').delete().eq('id', id)
    if (e) { fail(e.message); return }
    router.push('/ausbildung')
  }

  const handleSignOut = async () => { await supabase.auth.signOut(); router.push('/login') }
  const field: React.CSSProperties = { width: '100%', fontSize: 14, padding: '8px 12px', borderRadius: 8, border: '1px solid #E4E6EE', fontFamily: 'DM Sans, sans-serif', outline: 'none', background: '#fff', color: '#1c2333', boxSizing: 'border-box' }
  const label: React.CSSProperties = { fontSize: 11, fontWeight: 600, color: MUTED, letterSpacing: '0.06em', textTransform: 'uppercase', marginBottom: 4 }
  const btn = (primary = false, extra: React.CSSProperties = {}): React.CSSProperties => ({ fontSize: 12, fontWeight: 600, padding: '7px 12px', minHeight: 34, borderRadius: 8, cursor: 'pointer', fontFamily: 'DM Sans, sans-serif', whiteSpace: 'nowrap', border: primary ? 'none' : '1.5px solid #E4E6EE', background: primary ? NAVY : '#fff', color: primary ? '#fff' : '#4A4F5C', textDecoration: 'none', display: 'inline-flex', alignItems: 'center', ...extra })

  if (loading) return <div style={{ minHeight: '100vh', background: '#F8F8F6', display: 'flex', alignItems: 'center', justifyContent: 'center', fontFamily: 'DM Sans, sans-serif', color: '#4A4F5C' }}>Lädt …</div>

  const renderItem = (it: EduItem, i: number) => {
    const url = safeUrl(it.url)
    const embed = it.kind === 'video' ? youTubeEmbed(it.url) : null
    return (
      <div key={it.id} data-testid="edu-item" data-kind={it.kind} style={{ background: '#fff', border: '1px solid #E4E6EE', borderRadius: 14, padding: 14, display: 'flex', flexDirection: 'column', gap: 10 }}>
        {admin && (
          <div style={{ display: 'flex', gap: 6, alignItems: 'center', flexWrap: 'wrap' }}>
            <span style={{ fontSize: 11, fontWeight: 700, color: '#fff', background: NAVY, padding: '2px 9px', borderRadius: 99 }}>{ITEM_KIND_LABELS[it.kind]}</span>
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
            {it.kind === 'map' && (
              <select data-testid="item-phase" style={field} value={it.url} onChange={e => patchItem(it.id, { url: e.target.value })}>
                {(Object.keys(CONCEPT_MAPS) as PhaseId[]).map(ph => <option key={ph} value={ph}>{phaseById(ph).name}</option>)}
              </select>
            )}
            {it.kind !== 'text' && it.kind !== 'map' && <input data-testid="item-url" style={field} placeholder={it.kind === 'video' ? 'YouTube-Link' : it.kind === 'slides' ? 'Adresse der Folien (PDF), z. B. /ausbildung/spielmodell.pdf' : 'Adresse'} value={it.url} onChange={e => patchItem(it.id, { url: e.target.value }, false)} onBlur={e => patchItem(it.id, { url: e.target.value.trim() })} />}
            {it.kind === 'video' && it.url.trim() && !embed && <div style={{ fontSize: 12, color: '#991b1b' }}>Dieser Link wird nicht als YouTube-Video erkannt.</div>}
            {it.kind !== 'video' && it.kind !== 'text' && it.url.trim() && !url && <div style={{ fontSize: 12, color: '#991b1b' }}>Nur Adressen mit https:// oder Pfade auf dieser Seite (/…) sind erlaubt.</div>}
            <textarea data-testid="item-body" style={{ ...field, resize: 'vertical', lineHeight: 1.45 }} rows={it.kind === 'text' ? 6 : 2} placeholder={it.kind === 'text' ? 'Text' : 'Beschreibung (optional)'} value={it.body} onChange={e => patchItem(it.id, { body: e.target.value }, false)} onBlur={e => patchItem(it.id, { body: e.target.value })} />
          </>
        ) : (
          it.title && <div style={{ fontFamily: 'Bebas Neue, sans-serif', fontSize: 22, color: NAVY, letterSpacing: '0.02em', lineHeight: 1.1 }}>{it.title}</div>
        )}

        {embed && (
          <div style={{ position: 'relative', paddingTop: '56.25%', borderRadius: 10, overflow: 'hidden', background: '#000' }}>
            <iframe data-testid="video-frame" src={embed} title={it.title || 'Video'} loading="lazy" allow="accelerometer; encrypted-media; gyroscope; picture-in-picture; fullscreen" referrerPolicy="strict-origin-when-cross-origin" style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', border: 0 }} />
          </div>
        )}
        {it.kind === 'map' && <ConceptMapEmbed key={it.url} phase={it.url} admin={admin} />}
        {it.kind === 'slides' && url && (
          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
            <a data-testid="slides-open" href={url} target="_blank" rel="noopener noreferrer" style={btn(true)}>Folien öffnen</a>
            {isPdf(url) && <button data-testid="slides-inline" onClick={() => setOpen(open === it.id ? null : it.id)} style={btn()}>{open === it.id ? 'Ansicht schließen' : 'Hier ansehen'}</button>}
          </div>
        )}
        {it.kind === 'slides' && url && isPdf(url) && open === it.id && <iframe data-testid="slides-frame" src={url} title={it.title || 'Folien'} style={{ width: '100%', height: '70vh', border: '1px solid #E4E6EE', borderRadius: 10 }} />}
        {it.kind === 'link' && url && <div><a data-testid="link-open" href={url} target="_blank" rel="noopener noreferrer" style={btn(true)}>Öffnen</a></div>}
        {!admin && it.body && <div style={{ fontSize: 14, color: '#33384a', lineHeight: 1.55, whiteSpace: 'pre-wrap' }}>{it.body}</div>}
      </div>
    )
  }

  return (
    <div style={{ minHeight: '100vh', background: '#F8F8F6', fontFamily: 'DM Sans, sans-serif' }}>
      <Topbar role={role} email={email} onSignOut={handleSignOut} backHref="/ausbildung" />
      <div style={{ padding: 16, maxWidth: 820, margin: '0 auto' }}>
        <button onClick={() => router.push('/ausbildung')} style={{ fontSize: 12, fontWeight: 600, color: NAVY, background: 'none', border: 'none', cursor: 'pointer', padding: 0, marginBottom: 10, fontFamily: 'DM Sans, sans-serif' }}>← Ausbildung</button>
        {notFound || !mod ? (
          <div style={{ background: '#fff', border: '1px solid #E4E6EE', borderRadius: 12, padding: '40px 20px', textAlign: 'center', color: MUTED, fontSize: 14 }}>Dieses Modul gibt es nicht, oder es ist noch nicht veröffentlicht.</div>
        ) : (
          <>
            {admin ? (
              <div style={{ background: '#fff', border: '1px solid #E4E6EE', borderRadius: 14, padding: 14, display: 'flex', flexDirection: 'column', gap: 10, marginBottom: 14 }}>
                <div>
                  <div style={label}>Titel des Moduls</div>
                  <input data-testid="module-title" style={{ ...field, fontFamily: 'Bebas Neue, sans-serif', fontSize: 24, color: NAVY, letterSpacing: '0.02em' }} value={mod.title} onChange={e => setMod({ ...mod, title: e.target.value })} onBlur={e => patchModule({ title: e.target.value.trim() || 'Neues Modul' })} />
                </div>
                <div>
                  <div style={label}>Kurzbeschreibung</div>
                  <textarea data-testid="module-summary" style={{ ...field, resize: 'vertical', lineHeight: 1.45 }} rows={2} value={mod.summary} onChange={e => setMod({ ...mod, summary: e.target.value })} onBlur={e => patchModule({ summary: e.target.value })} />
                </div>
                <label style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 13, color: '#33384a', cursor: 'pointer' }}>
                  <input data-testid="module-published" type="checkbox" checked={mod.published} onChange={e => patchModule({ published: e.target.checked })} />
                  Für Trainerinnen und Trainer sichtbar {!mod.published && <span style={{ color: '#92400e', fontWeight: 600 }}>(Entwurf: nur Admins sehen es)</span>}
                </label>
              </div>
            ) : (
              <div style={{ marginBottom: 14 }}>
                <h1 style={{ fontFamily: 'Bebas Neue, sans-serif', fontSize: 34, color: NAVY, letterSpacing: '0.02em', lineHeight: 1, margin: 0 }}>{mod.title}</h1>
                {mod.summary && <p style={{ fontSize: 14, color: '#4A4F5C', margin: '6px 0 0', lineHeight: 1.5 }}>{mod.summary}</p>}
              </div>
            )}
            {error && <div style={{ fontSize: 13, color: '#991b1b', marginBottom: 8 }}>{error}</div>}

            <div data-testid="edu-items" style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
              {items.length === 0 && <div style={{ background: '#fff', border: '1px dashed #cfd4e2', borderRadius: 12, padding: '28px 16px', textAlign: 'center', color: MUTED, fontSize: 13 }}>{admin ? 'Noch kein Inhalt. Füge ein Video, Folien, einen Link oder einen Text hinzu.' : 'Noch kein Inhalt.'}</div>}
              {items.map(renderItem)}
            </div>

            {admin && (
              <div style={{ marginTop: 14, display: 'flex', gap: 6, flexWrap: 'wrap', alignItems: 'center' }}>
                <span style={{ fontSize: 12, color: MUTED }}>Hinzufügen:</span>
                {(['video', 'slides', 'link', 'text', 'map'] as ItemKind[]).map(k => <button key={k} data-testid={`add-${k}`} onClick={() => addItem(k)} style={btn(k === 'video')}>+ {ITEM_KIND_LABELS[k]}</button>)}
              </div>
            )}
            {admin && (
              <div style={{ marginTop: 22 }}>
                {confirm !== 'module'
                  ? <button data-testid="delete-module" onClick={() => setConfirm('module')} style={{ fontSize: 12, color: '#991b1b', background: 'none', border: 'none', cursor: 'pointer', padding: 0, fontFamily: 'DM Sans, sans-serif' }}>Modul löschen</button>
                  : <div style={{ background: '#fef2f2', border: '1px solid #fca5a5', borderRadius: 10, padding: '12px 16px', display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 10, flexWrap: 'wrap' }}>
                      <span style={{ fontSize: 13, color: '#991b1b' }}>Modul mit allen Inhalten löschen?</span>
                      <span style={{ display: 'flex', gap: 8 }}><button onClick={() => setConfirm(null)} style={btn()}>Abbrechen</button><button data-testid="confirm-delete-module" onClick={deleteModule} style={btn(false, { background: '#ef4444', color: '#fff', borderColor: '#ef4444' })}>Löschen</button></span>
                    </div>}
              </div>
            )}
          </>
        )}
      </div>
    </div>
  )
}
