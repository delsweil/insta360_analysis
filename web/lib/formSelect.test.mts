import test from 'node:test'
import assert from 'node:assert/strict'
import { canDeleteForm, toggleSelection, wording } from './formSelect.ts'

test('Löschrecht wie in der Datenbank', () => {
  assert.equal(canDeleteForm({ isSessionOwner: true, isAdmin: false, status: 'private' }), true)
  assert.equal(canDeleteForm({ isSessionOwner: true, isAdmin: false, status: 'library' }), false)
  assert.equal(canDeleteForm({ isSessionOwner: true, isAdmin: false, status: 'proposed' }), false)
  assert.equal(canDeleteForm({ isSessionOwner: false, isAdmin: true, status: 'library' }), true)
  assert.equal(canDeleteForm({ isSessionOwner: false, isAdmin: true, status: 'archived' }), true)
  assert.equal(canDeleteForm({ isSessionOwner: false, isAdmin: true, status: 'private' }), false)
  assert.equal(canDeleteForm({ isSessionOwner: true, isAdmin: true, status: 'private' }), true)
  assert.equal(canDeleteForm({ isSessionOwner: false, isAdmin: false, status: 'private' }), false)
})
test('Auswahl umschalten und Bereich', () => {
  const ids = ['a', 'b', 'c', 'd', 'e']
  let s = toggleSelection(ids, new Set(), 'b'); assert.deepEqual([...s], ['b'])
  s = toggleSelection(ids, s, 'b'); assert.deepEqual([...s], [])
  s = toggleSelection(ids, new Set(['b']), 'e', { anchor: 'b', range: true }); assert.deepEqual([...s].sort(), ['b', 'c', 'd', 'e'])
  s = toggleSelection(ids, s, 'c', { anchor: 'e', range: true }); assert.deepEqual([...s].sort(), ['b']) // Bereich c–e wieder abwählen
  s = toggleSelection(ids, new Set(), 'c', { range: true }); assert.deepEqual([...s], ['c']) // ohne Anker: einzeln
  assert.deepEqual([...toggleSelection(ids, new Set(['a']), 'zz')], ['a'])
})
test('Zahlwörter', () => { assert.equal(wording(1, 'Skizze', 'Skizzen'), '1 Skizze'); assert.equal(wording(3, 'Skizze', 'Skizzen'), '3 Skizzen') })
