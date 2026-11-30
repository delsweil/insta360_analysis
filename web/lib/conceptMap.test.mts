import test from 'node:test'
import assert from 'node:assert/strict'
import { HOTSPOTS_BALLBESITZ, MAP_BALLBESITZ } from './conceptMap.ts'
import { conceptById } from './gameModel.ts'

test('hotspots: known unique concepts of the phase, boxes inside the image and not overlapping', () => {
  const ids = HOTSPOTS_BALLBESITZ.map(h => h.id)
  assert.equal(new Set(ids).size, ids.length)
  for (const h of HOTSPOTS_BALLBESITZ) {
    assert.equal(conceptById(h.id)?.phase, 'ballbesitz', h.id)
    const [x1, y1, x2, y2] = h.box
    assert.ok(x1 >= 0 && y1 >= 0 && x2 <= MAP_BALLBESITZ.width && y2 <= MAP_BALLBESITZ.height && x1 < x2 && y1 < y2, h.id)
  }
  const ov = (a: number[], b: number[]) => a[0] < b[2] && b[0] < a[2] && a[1] < b[3] && b[1] < a[3]
  for (let i = 0; i < HOTSPOTS_BALLBESITZ.length; i++) for (let j = i + 1; j < HOTSPOTS_BALLBESITZ.length; j++)
    assert.ok(!ov(HOTSPOTS_BALLBESITZ[i].box, HOTSPOTS_BALLBESITZ[j].box), `${HOTSPOTS_BALLBESITZ[i].id} overlaps ${HOTSPOTS_BALLBESITZ[j].id}`)
})
