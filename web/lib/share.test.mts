import test from 'node:test'
import assert from 'node:assert/strict'
import { isToken, newToken, shareUrl } from './share.ts'

test('tokens are long, address-safe and different every time', () => {
  const seen = new Set<string>()
  for (let i = 0; i < 200; i++) { const t = newToken(); assert.equal(t.length, 24); assert.ok(isToken(t), t); seen.add(t) }
  assert.equal(seen.size, 200)
  assert.equal(newToken(new Uint8Array(18)), 'AAAAAAAAAAAAAAAAAAAAAAAA')
  assert.equal(newToken(new Uint8Array(18).fill(255)), '_'.repeat(24))
})
test('only well-formed tokens are accepted', () => {
  assert.ok(!isToken('short') && !isToken('has space has space has') && !isToken('a'.repeat(65)) && !isToken("x'; drop table share_links; --"))
})
test('share address', () => { assert.equal(shareUrl('https://a.example/', 'abc'), 'https://a.example/v/abc') })
