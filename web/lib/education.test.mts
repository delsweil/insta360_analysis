import test from 'node:test'
import assert from 'node:assert/strict'
import { parseYouTube, youTubeEmbed, parseStart, isPdf, safeUrl } from './education.ts'

test('YouTube links in all common forms', () => {
  const id = 'dQw4w9WgXcQ'
  for (const u of [`https://www.youtube.com/watch?v=${id}`, `https://youtu.be/${id}`, `youtube.com/watch?v=${id}&list=PL1`, `https://m.youtube.com/watch?v=${id}`, `https://www.youtube.com/embed/${id}`, `https://www.youtube.com/shorts/${id}`, `https://www.youtube.com/live/${id}?feature=share`, id, `  https://youtu.be/${id}?si=abc `])
    assert.equal(parseYouTube(u)?.id, id, u)
  assert.equal(parseYouTube('https://example.com/watch?v=' + id), null)
  assert.equal(parseYouTube('https://www.youtube.com/watch?v=short'), null)
  assert.equal(parseYouTube(''), null)
  assert.equal(parseYouTube('javascript:alert(1)'), null)
})

test('start time and embed address', () => {
  assert.equal(parseStart('90'), 90); assert.equal(parseStart('1m30s'), 90); assert.equal(parseStart('2m'), 120); assert.equal(parseStart('1h2m3s'), 3723); assert.equal(parseStart('x'), 0); assert.equal(parseStart(null), 0)
  assert.equal(parseYouTube('https://youtu.be/dQw4w9WgXcQ?t=1m5s')?.start, 65)
  assert.equal(youTubeEmbed('https://youtu.be/dQw4w9WgXcQ'), 'https://www.youtube-nocookie.com/embed/dQw4w9WgXcQ?rel=0')
  assert.equal(youTubeEmbed('https://youtu.be/dQw4w9WgXcQ?t=30'), 'https://www.youtube-nocookie.com/embed/dQw4w9WgXcQ?rel=0&start=30')
  assert.equal(youTubeEmbed('nothing'), null)
})

test('pdf detection and safe urls', () => {
  assert.ok(isPdf('/ausbildung/spielmodell.pdf') && isPdf('https://x.de/a.PDF?dl=1') && !isPdf('https://x.de/a.html'))
  assert.equal(safeUrl('/ausbildung/a.pdf'), '/ausbildung/a.pdf')
  assert.equal(safeUrl('https://x.de/a'), 'https://x.de/a')
  assert.equal(safeUrl('javascript:alert(1)'), null); assert.equal(safeUrl('//evil.com'), null); assert.equal(safeUrl('data:text/html,x'), null); assert.equal(safeUrl(''), null)
})

test('moveInList', async () => {
  const { moveInList } = await import('./education.ts')
  assert.deepEqual(moveInList(['a', 'b', 'c'], 0, 2), ['b', 'c', 'a'])
  const l = ['a', 'b']; assert.equal(moveInList(l, 0, 5), l); assert.equal(moveInList(l, 1, 1), l)
})
