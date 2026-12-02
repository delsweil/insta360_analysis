'use client'

export const dynamic = 'force-dynamic'

import { useEffect, useState } from 'react'
import { useRouter } from 'next/navigation'
import { supabase, getCurrentUserRole, isCoachOrAdmin, isAdmin, type UserRole } from '@/lib/supabase'
import Topbar from '@/components/Topbar'
import { moveInList, sortByPosition, type EduItem, type EduModule } from '@/lib/education'

const NAVY = '#0f2972'
const MUTED = '#8A8F9E'

export default function AusbildungPage() {
  const router = useRouter()
  const [email, setEmail] = useState<string | undefined>()
  const [role, setRole] = useState<UserRole | null>(null)
  const [loading, setLoading] = useState(true)
  const [modules, setModules] = useState<EduModule[]>([])
  const [counts, setCounts] = useState<Record<string, Record<string, number>>>({})
  const [error, setError] = useState('')

  useEffect(() => {
    async function load() {
      const { data: { user } } = await supabase.auth.getUser()
      if (!user) { router.push('/login'); return }
      setEmail(user.email ?? undefined)
      const r = await getCurrentUserRole(); setRole(r)
      if (isCoachOrAdmin(r)) {
        const { data, error: e } = await supabase.from('education_modules').select('*')
        if (e) setError(e.message)
        const list = sortByPosition((data ?? []) as EduModule[])
        setModules(list)
        if (list.length) {
          const { data: it } = await supabase.from('education_items').select('id,module_id,kind').in('module_id', list.map(m => m.id))
          const c: Record<string, Record<string, number>> = {}
          for (const row of (it ?? []) as Pick<EduItem, 'module_id' | 'kind'>[]) { c[row.module_id] ??= {}; c[row.module_id][row.kind] = (c[row.module_id][row.kind] ?? 0) + 1 }
          setCounts(c)
        }
      }
      setLoading(false)
    }
    load()
  }, [router])

  const admin = isAdmin(role)

  async function addModule() {
    setError('')
    const { data, error: e } = await supabase.from('education_modules').insert({ position: modules.length, title: 'Neues Modul' }).select().single()
    if (e || !data) { setError(e?.message ?? 'Konnte nicht angelegt werden.'); return }
    router.push(`/ausbildung/${(data as EduModule).id}`)
  }

  async function moveModule(i: number, to: number) {
    const next = moveInList(modules, i, to).map((x, k) => ({ ...x, position: k }))
    if (next === modules) return
    const before = modules
    setModules(next); setError('')
    for (const x of next) {
      if (before.find(b => b.id === x.id)?.position === x.position) continue
      const { error: e } = await supabase.from('education_modules').update({ position: x.position }).eq('id', x.id)
      if (e) { setError(e.message); setModules(before); return }
    }
  }

  const handleSignOut = async () => { await supabase.auth.signOut(); router.push('/login') }
  const summary = (id: string) => {
    const c = counts[id] ?? {}
    const parts = [c.video ? `${c.video} ${c.video === 1 ? 'Video' : 'Videos'}` : '', c.slides ? `${c.slides} ${c.slides === 1 ? 'Foliensatz' : 'Foliensätze'}` : '', c.link ? `${c.link} ${c.link === 1 ? 'Link' : 'Links'}` : '', c.text ? `${c.text} ${c.text === 1 ? 'Text' : 'Texte'}` : ''].filter(Boolean)
    return parts.length ? parts.join(' · ') : 'Noch leer'
  }

  if (loading) return <div style={{ minHeight: '100vh', background: '#F8F8F6', display: 'flex', alignItems: 'center', justifyContent: 'center', fontFamily: 'DM Sans, sans-serif', color: '#4A4F5C' }}>Lädt …</div>

  return (
    <div style={{ minHeight: '100vh', background: '#F8F8F6', fontFamily: 'DM Sans, sans-serif' }}>
      <Topbar role={role} email={email} onSignOut={handleSignOut} />
      <div style={{ padding: 16, maxWidth: 900, margin: '0 auto' }}>
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 10, flexWrap: 'wrap', marginBottom: 14 }}>
          <div>
            <div style={{ fontFamily: 'Bebas Neue, sans-serif', fontSize: 30, color: NAVY, letterSpacing: '0.02em', lineHeight: 1 }}>Ausbildung</div>
            <div style={{ fontSize: 13, color: '#4A4F5C', marginTop: 3 }}>Videos und Material für Trainerinnen und Trainer.</div>
          </div>
          <div style={{ display: 'flex', gap: 8 }}>
            <button onClick={() => router.push('/')} style={{ fontSize: 12, fontWeight: 600, padding: '7px 14px', borderRadius: 8, border: '1.5px solid #E4E6EE', background: '#fff', color: '#4A4F5C', cursor: 'pointer', fontFamily: 'DM Sans, sans-serif' }}>← Portal</button>
            {admin && <button data-testid="add-module" onClick={addModule} style={{ fontSize: 12, fontWeight: 600, padding: '7px 14px', borderRadius: 8, border: 'none', background: NAVY, color: '#fff', cursor: 'pointer', fontFamily: 'DM Sans, sans-serif' }}>+ Neues Modul</button>}
          </div>
        </div>
        {error && <div style={{ fontSize: 13, color: '#991b1b', marginBottom: 8 }}>{error}</div>}

        {!isCoachOrAdmin(role) ? (
          <div style={{ background: '#fff', border: '1px solid #E4E6EE', borderRadius: 12, padding: '40px 20px', textAlign: 'center', color: MUTED, fontSize: 14 }}>Die Ausbildung ist für Trainerinnen und Trainer.</div>
        ) : modules.length === 0 ? (
          <div style={{ background: '#fff', border: '1px dashed #cfd4e2', borderRadius: 12, padding: '36px 20px', textAlign: 'center', color: MUTED, fontSize: 14 }}>{admin ? 'Noch kein Modul. Lege das erste an.' : 'Noch keine Module veröffentlicht.'}</div>
        ) : (
          <div data-testid="module-list" style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(260px, 1fr))', gap: 12 }}>
            {modules.map((m, i) => (
              <div key={m.id} style={{ position: 'relative', display: 'flex' }}>
              <button data-testid="module-card" onClick={() => router.push(`/ausbildung/${m.id}`)} style={{ flex: 1, textAlign: 'left', background: '#fff', border: '1px solid #E4E6EE', borderRadius: 14, padding: 16, cursor: 'pointer', fontFamily: 'DM Sans, sans-serif', display: 'flex', flexDirection: 'column', gap: 6 }}>
                <span style={{ display: 'flex', alignItems: 'center', gap: 8, justifyContent: 'space-between' }}>
                  <span style={{ fontFamily: 'Bebas Neue, sans-serif', fontSize: 24, color: NAVY, letterSpacing: '0.02em', lineHeight: 1.05 }}>{m.title || 'Ohne Titel'}</span>
                  {!m.published && <span data-testid="draft-badge" style={{ fontSize: 10, fontWeight: 700, padding: '2px 8px', borderRadius: 99, background: '#fef3c7', color: '#92400e', flexShrink: 0 }}>Entwurf</span>}
                </span>
                {m.summary && <span style={{ fontSize: 13, color: '#4A4F5C', lineHeight: 1.4 }}>{m.summary}</span>}
                <span style={{ fontSize: 12, color: MUTED, marginTop: 'auto', paddingBottom: admin ? 26 : 0 }}>{summary(m.id)}</span>
              </button>
              {admin && (
                <span data-testid="module-order" style={{ position: 'absolute', right: 8, bottom: 8, display: 'flex', gap: 4 }}>
                  <button aria-label="Nach vorn" data-testid="module-up" disabled={i === 0} onClick={() => moveModule(i, i - 1)} style={{ fontSize: 13, width: 28, height: 26, borderRadius: 6, border: '1px solid #E4E6EE', background: '#fff', color: NAVY, cursor: i === 0 ? 'default' : 'pointer', opacity: i === 0 ? 0.35 : 1 }}>←</button>
                  <button aria-label="Nach hinten" data-testid="module-down" disabled={i === modules.length - 1} onClick={() => moveModule(i, i + 1)} style={{ fontSize: 13, width: 28, height: 26, borderRadius: 6, border: '1px solid #E4E6EE', background: '#fff', color: NAVY, cursor: i === modules.length - 1 ? 'default' : 'pointer', opacity: i === modules.length - 1 ? 0.35 : 1 }}>→</button>
                </span>
              )}
            </div>
            ))}
          </div>
        )}
      </div>
    </div>
  )
}
