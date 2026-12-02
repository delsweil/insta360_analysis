'use client'

// Videos an einer Übung / Form: YouTube oder direkte Videodatei, mit Markierungen (Zeichnung + Text zu einem Zeitpunkt).
// Zeichnen mit denselben Werkzeugen wie bei den Spielen (AnnotationCanvas). Andere Links werden nur angezeigt.

import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { supabase } from '@/lib/supabase'
import AnnotationCanvas, { type NPoint, type Shape, type Tool } from './AnnotationCanvas'
import DrawTools from './DrawTools'
import { activeNotes, gameIdFromUrl, mmss, notesFromAnnotations, parseVideoUrl, pauseTarget, type FormVideoRow, type GameAnnotation, type VideoNote, type VideoSource } from '@/lib/video'

const NAVY = '#0f2972'
const MUTED = '#6b7080'
const btn: React.CSSProperties = { fontSize: 12, fontWeight: 600, padding: '5px 10px', borderRadius: 8, border: '1.5px solid #E4E6EE', background: '#fff', color: NAVY, cursor: 'pointer', fontFamily: 'DM Sans, sans-serif' }
const input: React.CSSProperties = { fontSize: 13, padding: '6px 10px', borderRadius: 8, border: '1px solid #E4E6EE', fontFamily: 'DM Sans, sans-serif', boxSizing: 'border-box' }
const uid = () => (globalThis.crypto?.randomUUID?.() ?? `${Date.now()}-${Math.random().toString(16).slice(2)}`)

function useVideoPlayer(src: VideoSource | null) {
  const frame = useRef<HTMLIFrameElement>(null)
  const media = useRef<HTMLVideoElement>(null)
  const [time, setTime] = useState(0)
  const [playing, setPlaying] = useState(false)

  useEffect(() => {
    if (src?.kind !== 'youtube') return
    const onMsg = (e: MessageEvent) => {
      if (e.source !== frame.current?.contentWindow) return
      try {
        const d = typeof e.data === 'string' ? JSON.parse(e.data) : e.data
        if (d?.event === 'infoDelivery' && d.info) {
          if (typeof d.info.currentTime === 'number') setTime(d.info.currentTime)
          if (d.info.playerState !== undefined) setPlaying(d.info.playerState === 1)
        }
      } catch {}
    }
    window.addEventListener('message', onMsg)
    const iv = setInterval(() => frame.current?.contentWindow?.postMessage(JSON.stringify({ event: 'listening' }), '*'), 500)
    return () => { window.removeEventListener('message', onMsg); clearInterval(iv) }
  }, [src?.kind])

  const cmd = useCallback((func: string, args: unknown[] = []) => {
    frame.current?.contentWindow?.postMessage(JSON.stringify({ event: 'command', func, args }), '*')
  }, [])
  const seek = useCallback((t: number) => {
    if (src?.kind === 'youtube') { cmd('seekTo', [t, true]); setTime(t) }
    else if (media.current) { media.current.currentTime = t; setTime(t) }
  }, [src?.kind, cmd])
  const pause = useCallback(() => { if (src?.kind === 'youtube') cmd('pauseVideo'); else media.current?.pause() }, [src?.kind, cmd])
  return { frame, media, time, playing, setTime, setPlaying, seek, pause }
}

function VideoCard({ video, editable, onPatch, onDelete }: { video: FormVideoRow; editable: boolean; onPatch: (p: Partial<FormVideoRow>) => void; onDelete: () => void }) {
  const src = useMemo(() => parseVideoUrl(video.url), [video.url])
  const { frame, media, time, playing, setTime, setPlaying, seek, pause } = useVideoPlayer(src)
  const notes = video.notes ?? []
  const [draft, setDraft] = useState<VideoNote | null>(null)
  const [isNew, setIsNew] = useState(false)
  const [tool, setTool] = useState<Tool>('curve')
  const [sel, setSel] = useState<string | null>(null)
  const [labelAt, setLabelAt] = useState<NPoint | null>(null)
  const [labelText, setLabelText] = useState('')
  const [urlText, setUrlText] = useState(video.url)
  const prev = useRef(0)
  const fired = useRef<Set<string>>(new Set())

  // Anhalten, wenn das Video eine Markierung mit „anhalten“ erreicht
  useEffect(() => {
    if (draft) { prev.current = time; return }
    if (time < prev.current - 0.5) fired.current.clear()
    const hit = pauseTarget(notes, prev.current, time, fired.current)
    if (hit) { fired.current.add(hit.id); pause() }
    prev.current = time
  }, [time]) // eslint-disable-line react-hooks/exhaustive-deps

  const shown: Shape[] = draft ? draft.shapes : activeNotes(notes, time).flatMap(n => n.shapes)
  const captions = draft ? [] : activeNotes(notes, time).filter(n => n.text.trim())
  const setShapes = (f: (s: Shape[]) => Shape[]) => setDraft(d => (d ? { ...d, shapes: f(d.shapes) } : d))

  function start() {
    pause()
    const t = Math.round(time * 10) / 10
    setDraft({ id: uid(), t, end: t + 5, shapes: [], text: '', pause: true }); setIsNew(true); setTool('curve'); setSel(null)
  }
  function edit(n: VideoNote) { seek(n.t); pause(); setDraft({ ...n, shapes: [...n.shapes] }); setIsNew(false); setSel(null) }
  function commit() {
    if (!draft) return
    if (draft.shapes.length === 0 && !draft.text.trim()) { setDraft(null); return }
    const clean = { ...draft, end: Math.max(draft.end, draft.t + 0.5) }
    const next = isNew ? [...notes, clean] : notes.map(n => (n.id === clean.id ? clean : n))
    onPatch({ notes: next.sort((a, b) => a.t - b.t) })
    setDraft(null); setLabelAt(null)
  }
  function removeNote(id: string) { onPatch({ notes: notes.filter(n => n.id !== id) }); setDraft(null) }

  return (
    <div data-testid="form-video" style={{ border: '1px solid #E4E6EE', borderRadius: 12, padding: 12, background: '#fff' }}>
      <div style={{ display: 'flex', gap: 8, alignItems: 'center', marginBottom: 8, flexWrap: 'wrap' }}>
        {editable
          ? <input data-testid="video-title" style={{ ...input, flex: 1, minWidth: 140, fontWeight: 700, color: NAVY }} placeholder="Titel (optional)" defaultValue={video.title} onBlur={e => { if (e.target.value !== video.title) onPatch({ title: e.target.value }) }} />
          : <div style={{ flex: 1, fontWeight: 700, color: NAVY, fontSize: 14 }}>{video.title}</div>}
        {editable && <button data-testid="video-delete" style={{ ...btn, color: '#b91c1c', borderColor: '#fde0e0' }} onClick={() => { if (window.confirm('Video und alle Markierungen entfernen?')) onDelete() }}>Entfernen</button>}
      </div>
      {editable && (
        <input data-testid="video-url" style={{ ...input, width: '100%', marginBottom: 8 }} placeholder="Link zum Video (YouTube oder Videodatei)" value={urlText}
          onChange={e => setUrlText(e.target.value)} onBlur={() => { if (urlText.trim() !== video.url && parseVideoUrl(urlText)) onPatch({ url: urlText.trim() }); else setUrlText(video.url) }} />
      )}

      {!src && <div style={{ fontSize: 13, color: '#b91c1c' }}>Dieser Link ist keine gültige Adresse.</div>}
      {src?.kind === 'link' && (
        <div data-testid="video-link" style={{ fontSize: 13, color: '#33384a' }}>
          <a href={src.href} target="_blank" rel="noopener noreferrer" style={{ color: NAVY, fontWeight: 600 }}>Video öffnen ↗</a>
          <div style={{ color: MUTED, marginTop: 4 }}>Dieser Anbieter lässt sich nicht einbetten, deshalb gibt es hier keine Markierungen. Mit YouTube-Links oder direkten Videodateien (.mp4) geht es.</div>
        </div>
      )}
      {src && src.kind !== 'link' && (
        <>
          <div style={{ position: 'relative', width: '100%', aspectRatio: '16 / 9', background: '#000', borderRadius: 8, overflow: 'hidden' }}>
            {src.kind === 'youtube'
              ? <iframe ref={frame} data-testid="video-frame" title={video.title || 'Video'} src={`${src.embed}?enablejsapi=1&rel=0&playsinline=1&modestbranding=1${src.start ? `&start=${src.start}` : ''}`} allow="autoplay; encrypted-media; picture-in-picture; fullscreen" allowFullScreen style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', border: 0 }} />
              : <video ref={media} data-testid="video-file" src={src.src} controls playsInline preload="metadata" style={{ position: 'absolute', inset: 0, width: '100%', height: '100%' }}
                  onTimeUpdate={e => setTime((e.target as HTMLVideoElement).currentTime)} onPlay={() => setPlaying(true)} onPause={() => setPlaying(false)} />}
            <AnnotationCanvas
              shapes={shown} editable={!!draft} tool={tool} showSettings
              onAddShape={s => setShapes(l => [...l, s])}
              onUpdateShape={(id, patch) => setShapes(l => l.map(s => (s.id === id ? ({ ...s, ...patch } as Shape) : s)))}
              onRemoveShape={id => setShapes(l => l.filter(s => s.id !== id))}
              onRequestLabelText={p => { setLabelAt(p); setLabelText('') }}
              selectedId={sel} onSelect={setSel}
            />
          </div>
          {captions.map(n => <div key={n.id} data-testid="video-caption" style={{ fontSize: 13.5, color: '#1c2033', marginTop: 6, padding: '6px 10px', background: '#f3f5fb', borderRadius: 8 }}>{n.text}</div>)}

          {draft && (
            <div data-testid="video-draft" style={{ marginTop: 8, borderTop: '1px solid #eceef3', paddingTop: 8 }}>
              <DrawTools tool={tool} onChange={t => { setTool(t); setLabelAt(null) }} canUndo={draft.shapes.length > 0}
                onUndo={() => setShapes(l => l.slice(0, -1))} onClear={() => setShapes(() => [])} onDone={commit} />
              {labelAt && (
                <div style={{ display: 'flex', gap: 6, margin: '6px 0' }}>
                  <input data-testid="video-label-text" autoFocus style={{ ...input, flex: 1 }} placeholder="Beschriftung" value={labelText} onChange={e => setLabelText(e.target.value)}
                    onKeyDown={e => { if (e.key === 'Enter' && labelText.trim()) { setShapes(l => [...l, { id: uid(), type: 'label', pos: labelAt, text: labelText.trim(), color: '#ffffff' }]); setLabelAt(null) } }} />
                  <button style={btn} onClick={() => { if (labelText.trim()) setShapes(l => [...l, { id: uid(), type: 'label', pos: labelAt, text: labelText.trim(), color: '#ffffff' }]); setLabelAt(null) }}>OK</button>
                </div>
              )}
              <textarea data-testid="video-note-text" style={{ ...input, width: '100%', minHeight: 54, margin: '6px 0' }} placeholder="Text dazu (erscheint unter dem Video)" value={draft.text} onChange={e => setDraft({ ...draft, text: e.target.value })} />
              <div style={{ display: 'flex', gap: 12, alignItems: 'center', flexWrap: 'wrap', fontSize: 12.5, color: '#33384a' }}>
                <span>ab {mmss(draft.t)}</span>
                <label>sichtbar für <input data-testid="video-note-len" type="number" min={1} max={120} style={{ ...input, width: 64 }} value={Math.round(draft.end - draft.t)} onChange={e => setDraft({ ...draft, end: draft.t + Math.max(1, Number(e.target.value) || 1) })} /> Sek.</label>
                <label style={{ display: 'flex', gap: 4, alignItems: 'center' }}><input data-testid="video-note-pause" type="checkbox" checked={draft.pause} onChange={e => setDraft({ ...draft, pause: e.target.checked })} />Video hier anhalten</label>
                <span style={{ flex: 1 }} />
                {!isNew && <button data-testid="video-note-delete" style={{ ...btn, color: '#b91c1c', borderColor: '#fde0e0' }} onClick={() => removeNote(draft.id)}>Löschen</button>}
                <button data-testid="video-note-cancel" style={btn} onClick={() => { setDraft(null); setLabelAt(null) }}>Abbrechen</button>
                <button data-testid="video-note-save" style={{ ...btn, background: NAVY, color: '#fff', borderColor: NAVY }} onClick={commit}>Speichern</button>
              </div>
            </div>
          )}

          {!draft && editable && <button data-testid="video-mark" style={{ ...btn, marginTop: 8 }} onClick={start}>＋ Markierung bei {mmss(time)}{playing ? ' (pausiert das Video)' : ''}</button>}
          {notes.length > 0 && (
            <ul data-testid="video-notes" style={{ listStyle: 'none', margin: '8px 0 0', padding: 0, display: 'flex', flexDirection: 'column', gap: 4 }}>
              {notes.map(n => (
                <li key={n.id} data-testid="video-note" style={{ display: 'flex', gap: 8, alignItems: 'center', fontSize: 13 }}>
                  <button style={{ ...btn, padding: '2px 8px' }} onClick={() => seek(n.t)} title="Zu dieser Stelle springen">▶ {mmss(n.t)}</button>
                  <span style={{ flex: 1, color: '#1c2033', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{n.text.trim() || (n.shapes.length ? 'Zeichnung' : '')}</span>
                  {editable && <button data-testid="video-note-edit" style={{ ...btn, padding: '2px 8px' }} onClick={() => edit(n)}>Bearbeiten</button>}
                </li>
              ))}
            </ul>
          )}
        </>
      )}
    </div>
  )
}

/** `initial` gesetzt = nur Anzeige (Freigabelink); sonst werden die Videos der Form geladen und gespeichert. */
export default function FormVideos({ formId, editable, initial }: { formId: string; editable: boolean; initial?: FormVideoRow[] }) {
  const [rows, setRows] = useState<FormVideoRow[]>(initial ?? [])
  const [url, setUrl] = useState('')
  const [err, setErr] = useState('')
  const readonly = initial !== undefined
  const [game, setGame] = useState<{ id: string; title: string; video_url: string; anns: GameAnnotation[]; picked: Set<string> } | null>(null)

  useEffect(() => {
    if (readonly) return
    let alive = true
    supabase.from('form_videos').select('*').eq('form_id', formId).then(({ data }) => {
      if (alive) setRows(((data ?? []) as FormVideoRow[]).sort((a, b) => a.position - b.position))
    })
    return () => { alive = false }
  }, [formId, readonly])

  async function loadGame(gid: string) {
    const { data: g } = await supabase.from('games').select('id,title,video_url').eq('id', gid).maybeSingle()
    if (!g) { setErr('Dieses Spiel gibt es nicht, oder du darfst es nicht ansehen.'); return }
    if (!parseVideoUrl((g as { video_url: string }).video_url)) { setErr('Das Video dieses Spiels lässt sich hier nicht einbinden.'); return }
    const { data: a } = await supabase.from('annotations').select('id,timestamp_sec,annotation_end_sec,note,label,shapes').eq('game_id', gid)
    const anns = ((a ?? []) as GameAnnotation[]).filter(x => notesFromAnnotations([x]).length > 0).sort((x, y) => x.timestamp_sec - y.timestamp_sec)
    const gg = g as { id: string; title: string; video_url: string }
    setGame({ ...gg, anns, picked: new Set(anns.map(x => x.id)) })
  }
  async function importGame() {
    if (!game) return
    setErr('')
    const notes = notesFromAnnotations(game.anns.filter(x => game.picked.has(x.id)))
    const position = rows.reduce((m, r) => Math.max(m, r.position), -1) + 1
    const { data, error } = await supabase.from('form_videos').insert({ form_id: formId, position, url: game.video_url, title: game.title, notes }).select().single()
    if (error || !data) { setErr(error?.message ?? 'Konnte nicht gespeichert werden.'); return }
    setRows(l => [...l, data as FormVideoRow]); setGame(null); setUrl('')
  }
  async function add() {
    setErr('')
    const gid = gameIdFromUrl(url)
    if (gid) { await loadGame(gid); return }
    if (!parseVideoUrl(url)) { setErr('Das ist keine gültige Adresse.'); return }
    const position = rows.reduce((m, r) => Math.max(m, r.position), -1) + 1
    const { data, error } = await supabase.from('form_videos').insert({ form_id: formId, position, url: url.trim(), title: '', notes: [] }).select().single()
    if (error || !data) { setErr(error?.message ?? 'Konnte nicht gespeichert werden.'); return }
    setRows(l => [...l, data as FormVideoRow]); setUrl('')
  }
  async function patch(id: string, p: Partial<FormVideoRow>) {
    setRows(l => l.map(r => (r.id === id ? { ...r, ...p } : r)))
    const { error } = await supabase.from('form_videos').update(p).eq('id', id)
    if (error) setErr(error.message)
  }
  async function remove(id: string) {
    setRows(l => l.filter(r => r.id !== id))
    await supabase.from('form_videos').delete().eq('id', id)
  }

  if (readonly && rows.length === 0) return null
  return (
    <div data-testid="videos-card" style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
      {rows.map(r => <VideoCard key={r.id} video={r} editable={editable && !readonly} onPatch={p => patch(r.id, p)} onDelete={() => remove(r.id)} />)}
      {editable && !readonly && (
        <div>
          <div style={{ display: 'flex', gap: 6 }}>
            <input data-testid="video-add-url" style={{ ...input, flex: 1 }} placeholder="Link einfügen: YouTube, Videodatei oder Spiel aus dem Portal" value={url} onChange={e => setUrl(e.target.value)} onKeyDown={e => { if (e.key === 'Enter') add() }} />
            <button data-testid="video-add" style={btn} onClick={add}>Video hinzufügen</button>
          </div>
          {err && <div style={{ fontSize: 12, color: '#b91c1c', marginTop: 4 }}>{err}</div>}
          {game && (
            <div data-testid="game-import" style={{ marginTop: 8, border: '1px solid #E4E6EE', borderRadius: 10, padding: 10, background: '#f7f8fc' }}>
              <div style={{ fontWeight: 700, color: NAVY, fontSize: 13 }}>{game.title}</div>
              {game.anns.length === 0
                ? <div style={{ fontSize: 12.5, color: MUTED, margin: '4px 0' }}>Dieses Spiel hat noch keine Markierungen. Das Video wird ohne Markierungen eingefügt.</div>
                : (
                  <>
                    <div style={{ fontSize: 12.5, color: MUTED, margin: '4px 0' }}>Welche Markierungen sollen übernommen werden? Sie werden kopiert, Animationen erscheinen als ruhendes Bild.</div>
                    <ul style={{ listStyle: 'none', margin: 0, padding: 0, display: 'flex', flexDirection: 'column', gap: 3 }}>
                      {game.anns.map(a => (
                        <li key={a.id}>
                          <label data-testid="game-ann" style={{ display: 'flex', gap: 6, alignItems: 'center', fontSize: 13 }}>
                            <input type="checkbox" checked={game.picked.has(a.id)} onChange={e => setGame(g => { if (!g) return g; const n = new Set(g.picked); if (e.target.checked) n.add(a.id); else n.delete(a.id); return { ...g, picked: n } })} />
                            <b>{mmss(a.timestamp_sec)}</b><span style={{ color: '#33384a' }}>{(a.note ?? '').trim() || ((a.shapes ?? []).length ? 'Zeichnung' : '')}</span>
                          </label>
                        </li>
                      ))}
                    </ul>
                  </>
                )}
              <div style={{ display: 'flex', gap: 6, marginTop: 8 }}>
                <button data-testid="game-import-go" style={{ ...btn, background: NAVY, color: '#fff', borderColor: NAVY }} onClick={importGame}>Übernehmen</button>
                <button data-testid="game-import-cancel" style={btn} onClick={() => setGame(null)}>Abbrechen</button>
              </div>
            </div>
          )}
        </div>
      )}
      {!editable && !readonly && rows.length === 0 && <div style={{ fontSize: 13, color: MUTED }}>Kein Video.</div>}
    </div>
  )
}
