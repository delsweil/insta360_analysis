import test from 'node:test'
import assert from 'node:assert/strict'
import { filterGames, seasonOf, seasonsOf, teamsOf, NO_FILTER, isFiltered } from './gameFilter.ts'

const g = (id: string, title: string, home: string, away: string, date: string) => ({ id, title, home_team: home, away_team: away, date })
const L = [
  g('1', 'Buch A Jugend', 'ASN Pfeil', 'SV Büchenbach', '2025-09-14'),
  g('2', 'Pokal Viertelfinale', 'TSV Röthenbach', 'ASN Pfeil', '2026-03-02'),
  g('3', 'Testspiel', 'ASN Pfeil', 'FC Eibach', '2025-07-20'),
]
test('Saison', () => {
  assert.equal(seasonOf('2025-09-14'), '2025/26'); assert.equal(seasonOf('2026-07-31'), '2025/26'); assert.equal(seasonOf('2026-08-01'), '2026/27')
  assert.equal(seasonOf('kaputt'), ''); assert.deepEqual(seasonsOf(L), ['2025/26', '2024/25'])
})
test('Mannschaften ohne Dopplung, sortiert', () => { assert.deepEqual(teamsOf(L), ['ASN Pfeil', 'FC Eibach', 'SV Büchenbach', 'TSV Röthenbach']) })
test('Filter', () => {
  assert.deepEqual(filterGames(L, NO_FILTER).map(x => x.id), ['2', '1', '3'])
  assert.deepEqual(filterGames(L, { ...NO_FILTER, sort: 'old' }).map(x => x.id), ['3', '1', '2'])
  assert.deepEqual(filterGames(L, { ...NO_FILTER, sort: 'title' }).map(x => x.id), ['1', '2', '3'])
  assert.deepEqual(filterGames(L, { ...NO_FILTER, q: 'buchenbach' }).map(x => x.id), ['1'])
  assert.deepEqual(filterGames(L, { ...NO_FILTER, q: 'pokal röthen' }).map(x => x.id), ['2'])
  assert.deepEqual(filterGames(L, { ...NO_FILTER, team: 'FC Eibach' }).map(x => x.id), ['3'])
  assert.deepEqual(filterGames(L, { ...NO_FILTER, season: '2025/26' }).map(x => x.id), ['2', '1'])
  assert.deepEqual(filterGames(L, { ...NO_FILTER, season: '2025/26', team: 'asn pfeil', q: 'buch' }).map(x => x.id), ['1'])
  assert.deepEqual(filterGames(L, { ...NO_FILTER, q: 'xyz' }), [])
  assert.equal(isFiltered(NO_FILTER), false); assert.equal(isFiltered({ ...NO_FILTER, q: ' ' }), false); assert.equal(isFiltered({ ...NO_FILTER, team: 'a' }), true)
})
