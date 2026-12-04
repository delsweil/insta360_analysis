import test from 'node:test'
import assert from 'node:assert/strict'
import { parseInviteList, chunk } from './bulkInvite.ts'

test('verschiedene Schreibweisen', () => {
  const r = parseInviteList(`anna@club.de
Ben Muster <Ben@Club.de>
carla@club.de, Carla Schmidt
Dirk Vogel; dirk@club.de
eva@club.de\tEva K.
"Frank, Dr." <frank@club.de>`)
  assert.deepEqual(r.entries, [
    { email: 'anna@club.de', name: '' }, { email: 'ben@club.de', name: 'Ben Muster' }, { email: 'carla@club.de', name: 'Carla Schmidt' },
    { email: 'dirk@club.de', name: 'Dirk Vogel' }, { email: 'eva@club.de', name: 'Eva K.' }, { email: 'frank@club.de', name: 'Frank Dr.' },
  ])
  assert.deepEqual(r.invalid, [])
})
test('mehrere Adressen in einer Zeile, Duplikate, Ungültiges', () => {
  const r = parseInviteList('a@x.de, b@x.de; c@x.de\n\nA@X.de\nkeine adresse\nfoo@bar')
  assert.deepEqual(r.entries.map(e => e.email), ['a@x.de', 'b@x.de', 'c@x.de'])
  assert.deepEqual(r.duplicates, ['a@x.de'])
  assert.deepEqual(r.invalid, ['keine adresse', 'foo@bar'])
})
test('Windows-Zeilenenden, leerer Text, Chunks', () => {
  assert.equal(parseInviteList('a@x.de\r\nb@x.de\r\n').entries.length, 2)
  assert.deepEqual(parseInviteList('  \n'), { entries: [], invalid: [], duplicates: [] })
  assert.deepEqual(chunk([1, 2, 3, 4, 5], 2), [[1, 2], [3, 4], [5]]); assert.deepEqual(chunk([], 3), [])
})
