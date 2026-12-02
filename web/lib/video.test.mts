import test from 'node:test'
import assert from 'node:assert/strict'
import { parseVideoUrl, activeNotes, pauseTarget, mmss, copyOfVideo, canAnnotate, gameIdFromUrl, notesFromAnnotations, flattenShapes, type VideoNote } from './video.ts'

test('YouTube-Adressen', () => {
  for (const u of ['https://www.youtube.com/watch?v=dQw4w9WgXcQ', 'youtu.be/dQw4w9WgXcQ', 'https://m.youtube.com/shorts/dQw4w9WgXcQ', 'https://www.youtube.com/embed/dQw4w9WgXcQ?x=1']) {
    const s = parseVideoUrl(u); assert.equal(s?.kind, 'youtube'); assert.equal((s as { id: string }).id, 'dQw4w9WgXcQ')
  }
  assert.equal((parseVideoUrl('https://youtu.be/dQw4w9WgXcQ?t=1m30s') as { start: number }).start, 90)
  assert.equal((parseVideoUrl('https://youtu.be/dQw4w9WgXcQ?t=45') as { start: number }).start, 45)
})
test('Dateien, Links, Unsinn', () => {
  assert.equal(parseVideoUrl('https://x.de/a/clip.MP4?dl=1')?.kind, 'file')
  assert.equal(parseVideoUrl('https://vimeo.com/123')?.kind, 'link')
  assert.equal(parseVideoUrl('https://www.youtube.com/watch?v=kurz')?.kind, 'link')
  assert.equal(parseVideoUrl('javascript:alert(1)'), null)
  assert.equal(parseVideoUrl('   '), null)
  assert.equal(parseVideoUrl('kein link'), null)
  assert.equal(parseVideoUrl('wort'), null)
  assert.equal(canAnnotate(parseVideoUrl('https://vimeo.com/1')), false)
  assert.equal(canAnnotate(parseVideoUrl('youtu.be/dQw4w9WgXcQ')), true)
})
const n = (id: string, t: number, end: number, pause = false): VideoNote => ({ id, t, end, shapes: [], text: '', pause })
test('aktive Markierungen', () => {
  const l = [n('a', 5, 9), n('b', 8, 12)]
  assert.deepEqual(activeNotes(l, 4).map(x => x.id), [])
  assert.deepEqual(activeNotes(l, 8.5).map(x => x.id), ['a', 'b'])
  assert.deepEqual(activeNotes(l, 9).map(x => x.id), ['b'])
})
test('Anhalten nur beim normalen Abspielen', () => {
  const l = [n('a', 5, 9, true), n('b', 20, 25, false)]
  assert.equal(pauseTarget(l, 4.8, 5.1, new Set())?.id, 'a')
  assert.equal(pauseTarget(l, 4.8, 5.1, new Set(['a'])), null)
  assert.equal(pauseTarget(l, 10, 3, new Set()), null) // zurückgespult
  assert.equal(pauseTarget(l, 0, 6, new Set()), null) // vorgespult
  assert.equal(pauseTarget(l, 19.8, 20.1, new Set()), null) // ohne Anhalten
})
test('Zeit & Kopie', () => {
  assert.equal(mmss(65.9), '1:05')
  const c = copyOfVideo({ id: 'v', form_id: 'f', position: 2, url: 'u', title: 't', notes: [] }, 'g')
  assert.deepEqual(c, { form_id: 'g', position: 2, url: 'u', title: 't', notes: [] })
})

test('Spiel-Adresse', () => {
  const id = '5bfe1ece-feee-4e02-8345-c5697176c631'
  assert.equal(gameIdFromUrl(`https://insta360-analysis.vercel.app/game/${id}`), id)
  assert.equal(gameIdFromUrl(`insta360-analysis.vercel.app/game/${id}?share=abc`), id)
  assert.equal(gameIdFromUrl('https://youtu.be/dQw4w9WgXcQ'), null)
  assert.equal(gameIdFromUrl('https://x.de/game/kurz'), null)
})
test('Annotationen werden zu Markierungen', () => {
  const zone = { id: 'z', type: 'zone', points: [[0, 0], [1, 0], [1, 1]], color: '#fff', opacity: 0.3, dash: 'solid' }
  const hl = { id: 'h', type: 'highlight', pos: [0.5, 0.5], radiusX: .1, radiusY: .1, style: 'circle', color: '#ff0', opacity: 1, dash: 'solid', kf: [{ t: 0, v: { pos: [0.1, 0.1] } }, { t: 2, v: { pos: [0.8, 0.8] } }], t0: 0.5 }
  const notes = notesFromAnnotations([
    { id: 'b', timestamp_sec: 30.04, annotation_end_sec: 31, note: ' Weit ', shapes: [] },
    { id: 'a', timestamp_sec: 10, shapes: [zone, hl] as never },
    { id: 'c', timestamp_sec: 50, note: '', shapes: [] }, // leer: weg
  ])
  assert.deepEqual(notes.map(n => n.id), ['g-a', 'g-b'])
  assert.equal(notes[0].end, 13) // mindestens 3 s
  assert.equal(notes[1].text, 'Weit'); assert.equal(notes[1].t, 30)
  const h = notes[0].shapes.find(s => s.type === 'highlight') as unknown as Record<string, unknown>
  assert.deepEqual(h.pos, [0.8, 0.8]); assert.equal('kf' in h, false); assert.equal('t0' in h, false)
  assert.equal(flattenShapes([zone as never]).length, 1)
})
