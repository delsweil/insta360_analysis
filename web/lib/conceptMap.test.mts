import test from 'node:test'
import assert from 'node:assert/strict'
import { CONCEPT_MAPS } from './conceptMap.ts'
import { conceptById, CONCEPTS, type PhaseId } from './gameModel.ts'

for (const [phase, map] of Object.entries(CONCEPT_MAPS) as [PhaseId, NonNullable<(typeof CONCEPT_MAPS)[PhaseId]>][]) {
  test(`${phase}: hotspots are known unique concepts, inside the image and not overlapping`, () => {
    const ids = map.hotspots.map(h => h.id)
    assert.equal(new Set(ids).size, ids.length)
    for (const h of map.hotspots) {
      assert.equal(conceptById(h.id)?.phase, phase, h.id)
      const [x1, y1, x2, y2] = h.box
      assert.ok(x1 >= 0 && y1 >= 0 && x2 <= map.width && y2 <= map.height && x1 < x2 && y1 < y2, h.id)
    }
    const ov = (a: number[], b: number[]) => a[0] < b[2] && b[0] < a[2] && a[1] < b[3] && b[1] < a[3]
    for (let i = 0; i < map.hotspots.length; i++) for (let j = i + 1; j < map.hotspots.length; j++)
      assert.ok(!ov(map.hotspots[i].box, map.hotspots[j].box), `${map.hotspots[i].id} overlaps ${map.hotspots[j].id}`)
  })
}

test('every Konzept (not Prinzip) of a mapped phase is on its map', () => {
  for (const phase of Object.keys(CONCEPT_MAPS) as PhaseId[]) {
    const onMap = new Set(CONCEPT_MAPS[phase]!.hotspots.map(h => h.id))
    for (const c of CONCEPTS.filter(x => x.phase === phase && x.kind === 'konzept')) assert.ok(onMap.has(c.id), `${c.id} missing on map`)
  }
})
