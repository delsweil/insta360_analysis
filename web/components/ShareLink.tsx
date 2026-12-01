'use client'

// "Ansichts-Link": a secret address that shows a session or a form read-only to people without an account.

import { useEffect, useState } from 'react'
import { supabase } from '@/lib/supabase'
import { newToken, shareUrl, type ShareKind } from '@/lib/share'

const NAVY = '#0f2972'
const btn: React.CSSProperties = { fontSize: 12, fontWeight: 600, color: NAVY, background: '#fff', border: '1.5px solid #E4E6EE', borderRadius: 8, cursor: 'pointer', padding: '7px 12px', fontFamily: 'DM Sans, sans-serif' }

export default function ShareLink({ kind, targetId }: { kind: ShareKind; targetId: string }) {
  const [open, setOpen] = useState(false)
  const [token, setToken] = useState<string | null | undefined>(undefined)   // undefined = loading
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [copied, setCopied] = useState(false)
  const [confirm, setConfirm] = useState(false)

  useEffect(() => {
    if (!open || token !== undefined) return
    supabase.from('share_links').select('token').eq('kind', kind).eq('target_id', targetId).maybeSingle()
      .then(({ data, error: e }) => { if (e) setError(e.message); setToken((data as { token: string } | null)?.token ?? null) })
  }, [open, token, kind, targetId])

  async function create() {
    setBusy(true); setError('')
    const t = newToken()
    const { error: e } = await supabase.from('share_links').insert({ token: t, kind, target_id: targetId })
    if (e) {
      // another tab may have made the link in the meantime
      const { data } = await supabase.from('share_links').select('token').eq('kind', kind).eq('target_id', targetId).maybeSingle()
      if (data) setToken((data as { token: string }).token); else setError(e.message)
    } else setToken(t)
    setBusy(false)
  }
  async function revoke() {
    if (!token) return
    setBusy(true)
    const { error: e } = await supabase.from('share_links').delete().eq('token', token)
    if (e) setError(e.message); else { setToken(null); setConfirm(false) }
    setBusy(false)
  }
  const url = token ? shareUrl(window.location.origin, token) : ''
  async function copy() {
    try { await navigator.clipboard.writeText(url); setCopied(true); setTimeout(() => setCopied(false), 2000) } catch { setError('Kopieren nicht möglich: Markiere den Link und kopiere ihn von Hand.') }
  }

  return (
    <span style={{ display: 'inline-flex', flexDirection: 'column', gap: 6, alignItems: 'flex-start' }}>
      <button data-testid="share-open" aria-expanded={open} onClick={() => setOpen(o => !o)} style={btn}>Ansichts-Link {open ? '▴' : '▾'}</button>
      {open && (
        <span data-testid="share-panel" style={{ display: 'flex', flexDirection: 'column', gap: 8, background: '#f5f7fc', border: '1.5px solid #cfd8ee', borderRadius: 10, padding: 12, maxWidth: 420, fontSize: 12.5, color: '#33384a', lineHeight: 1.45 }}>
          {token === undefined && <span>Lädt …</span>}
          {token === null && (
            <>
              <span>Wer den Link kennt, kann {kind === 'session' ? 'diese Einheit mit allen Formen' : 'diese Form'} ansehen, auch ohne Konto. Bearbeiten ist nicht möglich. Du kannst den Link jederzeit wieder löschen.</span>
              <span><button data-testid="share-create" disabled={busy} onClick={create} style={{ ...btn, background: NAVY, color: '#fff', border: 'none' }}>Link erstellen</button></span>
            </>
          )}
          {token && (
            <>
              <input data-testid="share-url" readOnly value={url} onFocus={e => e.currentTarget.select()} style={{ fontSize: 12.5, padding: '8px 10px', borderRadius: 8, border: '1px solid #E4E6EE', fontFamily: 'DM Sans, sans-serif', width: '100%', boxSizing: 'border-box' }} />
              <span style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                <button data-testid="share-copy" onClick={copy} style={{ ...btn, background: NAVY, color: '#fff', border: 'none' }}>{copied ? 'Kopiert' : 'Link kopieren'}</button>
                <button data-testid="share-view" onClick={() => window.open(url, '_blank')} style={btn}>Ansehen</button>
                {confirm
                  ? <button data-testid="share-revoke-confirm" disabled={busy} onClick={revoke} style={{ ...btn, background: '#ef4444', color: '#fff', borderColor: '#ef4444' }}>Wirklich beenden</button>
                  : <button data-testid="share-revoke" onClick={() => setConfirm(true)} style={{ ...btn, color: '#991b1b', borderColor: '#fca5a5' }}>Link löschen</button>}
              </span>
              <span style={{ color: '#6b7080' }}>Wer den Link hat, sieht immer den aktuellen Stand. Nach dem Löschen funktioniert er nicht mehr.</span>
            </>
          )}
          {error && <span style={{ color: '#991b1b' }}>{error}</span>}
        </span>
      )}
    </span>
  )
}
