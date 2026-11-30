import test from 'node:test'
import assert from 'node:assert/strict'
import { slugify, conceptSlug, conceptBySlug, conceptHref } from './concepts.ts'
import { CONCEPTS } from './gameModel.ts'

test('slugify handles umlauts and punctuation', () => {
  assert.equal(slugify('Spiel über den Dritten'), 'spiel-ueber-den-dritten')
  assert.equal(slugify('Ins 1gg1 kommen'), 'ins-1gg1-kommen')
  assert.equal(slugify('Max. 2 Spieler in derselben vertikalen Zone'), 'max-2-spieler-in-derselben-vertikalen-zone')
  assert.equal(slugify('  Halbraum-Flanken! '), 'halbraum-flanken')
})
test('every concept has a unique slug that resolves back', () => {
  const seen = new Set<string>()
  for (const c of CONCEPTS) {
    const s = conceptSlug(c.id)
    assert.match(s, /^[a-z0-9-]+$/, c.id)
    assert.ok(!seen.has(s), `duplicate ${s}`); seen.add(s)
    assert.equal(conceptBySlug(s)?.id, c.id)
  }
  assert.equal(conceptHref('bb-k-dritter'), '/spielmodell/spiel-ueber-den-dritten')
  assert.equal(conceptBySlug('gibt-es-nicht'), undefined)
})
