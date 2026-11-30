'use client'

// A sketch or animation from the training editor, shown on a concept page. Several sketches play as an animation.

import { useEffect, useMemo, useState } from 'react'
import { supabase } from '@/lib/supabase'
import SceneCanvas from './SceneCanvas'
import SceneAnimator from './SceneAnimator'
import type { Step } from '@/lib/anim'
import { sceneOf, type FormSceneRow, type SessionForm } from '@/lib/sessions'

export default function FormEmbed({ formId, showTitle = false, quiet = false }: { formId: string; showTitle?: boolean; quiet?: boolean }) {
  const [form, setForm] = useState<SessionForm | null>(null)
  const [scenes, setScenes] = useState<FormSceneRow[]>([])
  const [state, setState] = useState<'loading' | 'ok' | 'missing'>('loading')

  useEffect(() => {
    let alive = true
    async function load() {
      const { data: f } = await supabase.from('session_forms').select('*').eq('id', formId).maybeSingle()
      if (!alive) return
      if (!f) { setState('missing'); return }
      const { data: sc } = await supabase.from('form_scenes').select('*').eq('form_id', formId)
      if (!alive) return
      setForm(f as SessionForm)
      setScenes(((sc ?? []) as FormSceneRow[]).sort((a, b) => a.position - b.position))
      setState('ok')
    }
    load()
    return () => { alive = false }
  }, [formId])

  const steps = useMemo<Step[]>(() => scenes.map(r => ({ scene: sceneOf(r), timing: r.timing })), [scenes])

  if (state === 'loading') return <div style={{ fontSize: 13, color: '#8A8F9E' }}>Lädt …</div>
  if ((state === 'missing' || !form) && quiet) return null
  if (state === 'missing' || !form) return <div data-testid="form-missing" style={{ fontSize: 13, color: '#92400e' }}>Diese Skizze ist nicht mehr verfügbar, oder sie ist noch nicht in der Bibliothek.</div>
  if (scenes.length === 0) return <div style={{ fontSize: 13, color: '#8A8F9E' }}>Diese Form hat noch keine Skizze.</div>
  return (
    <div data-testid="form-embed" data-animated={scenes.length > 1 ? '1' : '0'} style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
      {showTitle && <div style={{ fontSize: 12, color: '#8A8F9E' }}>{form.title}</div>}
      {scenes.length > 1
        ? <SceneAnimator steps={steps} />
        : <div style={{ maxWidth: 520 }}><SceneCanvas scene={sceneOf(scenes[0])} look="clean" testId="embed-svg" /></div>}
    </div>
  )
}
