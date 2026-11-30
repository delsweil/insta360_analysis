'use client'

// Admin picks an exercise or game form from the training editor.

import { useEffect, useState } from 'react'
import { supabase } from '@/lib/supabase'
import { ConceptChips } from './ConceptPicker'
import { FORM_KIND_LABELS, type SessionForm } from '@/lib/sessions'
import { STATUS_LABELS } from '@/lib/library'

export default function FormPicker({ conceptId, onPick, onCancel }: { conceptId: string; onPick: (f: SessionForm) => void; onCancel: () => void }) {
  const [forms, setForms] = useState<SessionForm[] | null>(null)
  const [q, setQ] = useState('')
  const [onlyConcept, setOnlyConcept] = useState(true)

  useEffect(() => {
    supabase.from('session_forms').select('*').order('updated_at', { ascending: false }).limit(300).then(({ data }) => setForms((data ?? []) as SessionForm[]))
  }, [])

  const list = (forms ?? [])
    .filter(f => (!onlyConcept || (f.concepts ?? []).includes(conceptId)) && (f.title || '').toLowerCase().includes(q.trim().toLowerCase()))
  return (
    <div data-testid="form-picker" style={{ border: '1.5px solid #0f2972', borderRadius: 12, padding: 12, background: '#f5f7fc', display: 'flex', flexDirection: 'column', gap: 8 }}>
      <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', alignItems: 'center' }}>
        <input data-testid="picker-search" value={q} onChange={e => setQ(e.target.value)} placeholder="Suchen …" style={{ flex: 1, minWidth: 160, fontSize: 14, padding: '8px 12px', borderRadius: 8, border: '1px solid #E4E6EE', fontFamily: 'DM Sans, sans-serif' }} />
        <label style={{ fontSize: 12, color: '#33384a', display: 'flex', gap: 6, alignItems: 'center', cursor: 'pointer' }}><input data-testid="picker-only-concept" type="checkbox" checked={onlyConcept} onChange={e => setOnlyConcept(e.target.checked)} />nur dieses Konzept</label>
        <button onClick={onCancel} style={{ fontSize: 12, fontWeight: 600, padding: '7px 12px', borderRadius: 8, border: '1.5px solid #E4E6EE', background: '#fff', cursor: 'pointer', fontFamily: 'DM Sans, sans-serif' }}>Abbrechen</button>
      </div>
      <div style={{ fontSize: 12, color: '#8A8F9E' }}>Trainerinnen und Trainer sehen nur Formen, die in der Bibliothek aufgenommen sind.</div>
      <div style={{ display: 'flex', flexDirection: 'column', gap: 6, maxHeight: 320, overflowY: 'auto' }}>
        {forms === null && <div style={{ fontSize: 13, color: '#8A8F9E' }}>Lädt …</div>}
        {forms && list.length === 0 && <div style={{ fontSize: 13, color: '#8A8F9E' }}>Nichts gefunden.{onlyConcept && ' Entferne den Haken „nur dieses Konzept", um alle Formen zu sehen.'}</div>}
        {list.map(f => (
          <button key={f.id} data-testid="picker-form" onClick={() => onPick(f)} style={{ textAlign: 'left', background: '#fff', border: '1px solid #E4E6EE', borderRadius: 10, padding: '9px 12px', cursor: 'pointer', fontFamily: 'DM Sans, sans-serif', display: 'flex', flexDirection: 'column', gap: 4 }}>
            <span style={{ fontSize: 14, fontWeight: 600, color: '#0f2972' }}>{f.title || 'Ohne Titel'} <span style={{ fontWeight: 400, color: '#8A8F9E', fontSize: 12 }}>· {FORM_KIND_LABELS[f.kind] ?? f.kind} · {STATUS_LABELS[f.library_status ?? 'private']}</span></span>
            <ConceptChips ids={f.concepts ?? []} />
          </button>
        ))}
      </div>
    </div>
  )
}
