'use client'

export const dynamic = 'force-dynamic'

import { useEffect, useState } from 'react'
import { supabase, type Game, getCurrentUserRole, isCoachOrAdmin } from '@/lib/supabase'
import { useRouter } from 'next/navigation'
import Topbar from '@/components/Topbar'
import { filterGames, isFiltered, NO_FILTER, seasonsOf, teamsOf, type GameFilter } from '@/lib/gameFilter'

export default function GamesPage() {
  const [games, setGames] = useState<Game[]>([])
  const [user, setUser] = useState<{ email?: string } | null>(null)
  const [canDelete, setCanDelete] = useState(false)
  const [loading, setLoading] = useState(true)
  const [confirmDelete, setConfirmDelete] = useState<string | null>(null)
  const [filter, setFilter] = useState<GameFilter>(NO_FILTER)
  const router = useRouter()

  useEffect(() => {
    async function load() {
      const { data: { user } } = await supabase.auth.getUser()
      if (!user) {
        router.push('/login')
        return
      }
      setUser(user)

      const role = await getCurrentUserRole()
      setCanDelete(isCoachOrAdmin(role))

      const { data } = await supabase
        .from('games')
        .select('*')
        .order('date', { ascending: false })

      if (data) setGames(data)
      setLoading(false)
    }
    load()
  }, [router])

  const handleSignOut = async () => {
    await supabase.auth.signOut()
    router.push('/login')
  }

  const handleDeleteGame = async (gameId: string) => {
    const { error } = await supabase.from('games').delete().eq('id', gameId)
    if (error) {
      console.error('Delete failed:', error.message)
      alert(`Delete failed: ${error.message}`)
      return
    }
    setGames(prev => prev.filter(g => g.id !== gameId))
    setConfirmDelete(null)
  }

  const shown = filterGames(games, filter)
  const sel: React.CSSProperties = { fontSize: 13, padding: '7px 10px', borderRadius: 8, border: '1px solid #E4E6EE', background: '#fff', color: '#0f2972', fontFamily: 'DM Sans, sans-serif' }

  if (loading) return (
    <div style={{
      minHeight: '100vh', background: '#F8F8F6',
      display: 'flex', alignItems: 'center', justifyContent: 'center',
      fontFamily: 'DM Sans, sans-serif', color: '#4A4F5C',
    }}>
      Loading...
    </div>
  )

  return (
    <div style={{ minHeight: '100vh', background: '#F8F8F6', fontFamily: 'DM Sans, sans-serif' }}>
      <Topbar
        role={canDelete ? 'coach' : 'player'}
        email={user?.email}
        onSignOut={handleSignOut}
      />
      <div style={{ padding: '20px', maxWidth: 900, margin: '0 auto' }}>
        {/* Header */}
        <div style={{
          display: 'flex', alignItems: 'center',
          justifyContent: 'space-between', marginBottom: 16,
        }}>
          <div>
            <div style={{
              fontFamily: 'Bebas Neue, sans-serif',
              fontSize: 28, color: '#0f2972',
              letterSpacing: '0.02em', lineHeight: 1,
            }}>
              Spiele
            </div>
            <div style={{ fontSize: 12, color: '#8A8F9E', marginTop: 2 }}>
              {isFiltered(filter) ? `${shown.length} von ${games.length}` : games.length} {games.length === 1 ? 'Spiel' : 'Spiele'} {isFiltered(filter) ? 'gefunden' : 'verfügbar'}
            </div>
          </div>
          {canDelete && (
            <div style={{ display: 'flex', gap: 8 }}>
              <button
                onClick={() => router.push('/add-game')}
                style={{
                  fontSize: 12, fontWeight: 600,
                  padding: '7px 16px', borderRadius: 8,
                  border: 'none', background: '#0f2972',
                  color: '#fff', cursor: 'pointer',
                  fontFamily: 'DM Sans, sans-serif',
                }}
              >
                + Spiel hinzufügen
              </button>
            </div>
          )}
        </div>

        {games.length > 1 && (
          <div data-testid="game-filter" style={{ display: 'flex', gap: 8, flexWrap: 'wrap', marginBottom: 12 }}>
            <input data-testid="filter-q" type="search" placeholder="Suchen: Titel oder Mannschaft" value={filter.q} onChange={e => setFilter({ ...filter, q: e.target.value })} style={{ ...sel, flex: '1 1 200px', minWidth: 160 }} />
            <select data-testid="filter-team" aria-label="Mannschaft" value={filter.team} onChange={e => setFilter({ ...filter, team: e.target.value })} style={sel}>
              <option value="">Alle Mannschaften</option>
              {teamsOf(games).map(t => <option key={t} value={t}>{t}</option>)}
            </select>
            <select data-testid="filter-season" aria-label="Saison" value={filter.season} onChange={e => setFilter({ ...filter, season: e.target.value })} style={sel}>
              <option value="">Alle Saisons</option>
              {seasonsOf(games).map(t => <option key={t} value={t}>Saison {t}</option>)}
            </select>
            <select data-testid="filter-sort" aria-label="Sortierung" value={filter.sort} onChange={e => setFilter({ ...filter, sort: e.target.value as GameFilter['sort'] })} style={sel}>
              <option value="new">Neueste zuerst</option>
              <option value="old">Älteste zuerst</option>
              <option value="title">Nach Titel</option>
            </select>
            {isFiltered(filter) && <button data-testid="filter-reset" onClick={() => setFilter({ ...NO_FILTER, sort: filter.sort })} style={{ ...sel, cursor: 'pointer', color: '#4A4F5C' }}>Zurücksetzen</button>}
          </div>
        )}

        {/* Games list */}
        {games.length === 0 ? (
          <div style={{
            background: '#fff', border: '1px solid #E4E6EE',
            borderRadius: 12, padding: '40px 20px',
            textAlign: 'center', color: '#8A8F9E', fontSize: 14,
          }}>
            Noch keine Spiele hochgeladen.
          </div>
        ) : shown.length === 0 ? (
          <div data-testid="no-match" style={{ background: '#fff', border: '1px solid #E4E6EE', borderRadius: 12, padding: '30px 20px', textAlign: 'center', color: '#8A8F9E', fontSize: 14 }}>
            Kein Spiel passt zu diesem Filter.
          </div>
        ) : (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
            {shown.map(game => (
              <div key={game.id}>
                <div
                  style={{
                    background: '#fff', border: '1px solid #E4E6EE',
                    borderRadius: confirmDelete === game.id ? '12px 12px 0 0' : 12,
                    padding: '14px 18px', cursor: 'pointer',
                    display: 'flex', alignItems: 'center',
                    justifyContent: 'space-between',
                  }}
                  onMouseEnter={e => {
                    if (confirmDelete !== game.id)
                      e.currentTarget.style.boxShadow = '0 4px 20px rgba(15,41,114,0.1)'
                  }}
                  onMouseLeave={e => {
                    e.currentTarget.style.boxShadow = 'none'
                  }}
                >
                  <div
                    style={{ flex: 1 }}
                    onClick={() => router.push(`/game/${game.id}`)}
                  >
                    <div style={{
                      fontFamily: 'Bebas Neue, sans-serif',
                      fontSize: 18, color: '#0f2972',
                      letterSpacing: '0.02em', lineHeight: 1.1,
                    }}>
                      {game.title}
                    </div>
                    <div style={{ fontSize: 12, color: '#8A8F9E', marginTop: 3 }}>
                      {new Date(game.date).toLocaleDateString('de-DE', {
                        day: '2-digit', month: 'long', year: 'numeric',
                      })}
                      {game.duration_sec && (
                        <> &nbsp;·&nbsp; {Math.floor(game.duration_sec / 60)} min</>
                      )}
                    </div>
                  </div>

                  <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                    <div
                      onClick={() => router.push(`/game/${game.id}`)}
                      style={{
                        fontSize: 11, fontWeight: 600,
                        color: '#0f2972', background: '#e8edf8',
                        padding: '4px 12px', borderRadius: 99,
                        cursor: 'pointer',
                      }}
                    >
                      Ansehen →
                    </div>
                    {canDelete && (
                      <button
                        onClick={(e) => { e.stopPropagation(); router.push(`/game/${game.id}/edit`) }}
                        style={{
                          fontSize: 13, color: '#8A8F9E', background: 'none', border: 'none',
                          cursor: 'pointer', padding: '4px 6px', lineHeight: 1,
                        }}
                        title="Spiel bearbeiten"
                      >
                        ✎
                      </button>
                    )}
                    {canDelete && (
                      <button
                        onClick={(e) => {
                          e.stopPropagation()
                          setConfirmDelete(
                            confirmDelete === game.id ? null : game.id
                          )
                        }}
                        style={{
                          fontSize: 14, color: '#8A8F9E',
                          background: 'none', border: 'none',
                          cursor: 'pointer', padding: '4px 6px',
                          lineHeight: 1,
                        }}
                        title="Delete game"
                      >
                        ✕
                      </button>
                    )}
                  </div>
                </div>

                {/* Confirm delete panel */}
                {confirmDelete === game.id && (
                  <div style={{
                    background: '#fef2f2',
                    border: '1px solid #fca5a5',
                    borderTop: 'none',
                    borderRadius: '0 0 12px 12px',
                    padding: '12px 18px',
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                    gap: 10,
                  }}>
                    <span style={{ fontSize: 13, color: '#991b1b' }}>
                      Spiel und alle Annotationen löschen?
                    </span>
                    <div style={{ display: 'flex', gap: 8 }}>
                      <button
                        onClick={() => setConfirmDelete(null)}
                        style={{
                          fontSize: 12, fontWeight: 600,
                          padding: '5px 14px', borderRadius: 6,
                          border: '1px solid #fca5a5',
                          background: '#fff', color: '#991b1b',
                          cursor: 'pointer', fontFamily: 'DM Sans, sans-serif',
                        }}
                      >
                        Abbrechen
                      </button>
                      <button
                        onClick={() => handleDeleteGame(game.id)}
                        style={{
                          fontSize: 12, fontWeight: 600,
                          padding: '5px 14px', borderRadius: 6,
                          border: 'none', background: '#ef4444',
                          color: '#fff', cursor: 'pointer',
                          fontFamily: 'DM Sans, sans-serif',
                        }}
                      >
                        Löschen
                      </button>
                    </div>
                  </div>
                )}
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  )
}
