'use client'

export const dynamic = 'force-dynamic'

import { useEffect, useState } from 'react'
import { useRouter } from 'next/navigation'
import { supabase, getCurrentUserRole, isCoachOrAdmin, type UserRole } from '@/lib/supabase'
import Topbar from '@/components/Topbar'

const NAVY = '#0f2972'

type Tile = { id: string; title: string; text: string; href: string; icon: React.ReactNode; links?: { label: string; href: string }[]; coachOnly?: boolean }

const icon = (d: React.ReactNode) => <svg width="34" height="34" viewBox="0 0 34 34" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden>{d}</svg>

const TILES: Tile[] = [
  {
    id: 'games', title: 'Spiele', href: '/games',
    text: 'Aufgezeichnete Spiele mit der Insta360 ansehen, markieren und analysieren.',
    icon: icon(<><rect x="3" y="7" width="28" height="20" rx="3" /><path d="M14 12.5L21.5 17L14 21.5Z" /></>),
  },
  {
    id: 'training', title: 'Training', href: '/sessions', coachOnly: true,
    text: 'Trainingseinheiten planen, Übungen und Spielformen zeichnen und animieren, die Bibliothek nutzen.',
    icon: icon(<><rect x="4" y="5" width="26" height="24" rx="3" /><path d="M4 12H30M11 18H17M11 23H23" /></>),
    links: [{ label: 'Einheiten', href: '/sessions' }, { label: 'Bibliothek', href: '/library' }],
  },
  {
    id: 'ausbildung', title: 'Ausbildung', href: '/ausbildung', coachOnly: true,
    text: 'Videos und Material für Trainerinnen und Trainer, zum Beispiel zu unserem Spielmodell.',
    icon: icon(<><path d="M17 6L3 13L17 20L31 13Z" /><path d="M8 16V23C8 23 11 27 17 27C23 27 26 23 26 23V16" /></>),
    links: [{ label: 'Module', href: '/ausbildung' }, { label: 'Spielmodell', href: '/spielmodell' }],
  },
]

export default function PortalPage() {
  const router = useRouter()
  const [email, setEmail] = useState<string | undefined>()
  const [role, setRole] = useState<UserRole | null>(null)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    async function load() {
      const { data: { user } } = await supabase.auth.getUser()
      if (!user) { router.push('/login'); return }
      setEmail(user.email ?? undefined)
      setRole(await getCurrentUserRole())
      setLoading(false)
    }
    load()
  }, [router])

  const handleSignOut = async () => { await supabase.auth.signOut(); router.push('/login') }
  const coach = isCoachOrAdmin(role)

  if (loading) return <div style={{ minHeight: '100vh', background: '#F8F8F6', display: 'flex', alignItems: 'center', justifyContent: 'center', fontFamily: 'DM Sans, sans-serif', color: '#4A4F5C' }}>Lädt …</div>

  return (
    <div style={{ minHeight: '100vh', background: '#F8F8F6', fontFamily: 'DM Sans, sans-serif' }}>
      <Topbar role={role} email={email} onSignOut={handleSignOut} />
      <div style={{ padding: '28px 20px', maxWidth: 960, margin: '0 auto' }}>
        <h1 style={{ fontFamily: 'Bebas Neue, sans-serif', fontSize: 38, color: NAVY, letterSpacing: '0.02em', lineHeight: 1, margin: 0 }}>ASN Trainerportal</h1>
        <p style={{ fontSize: 14, color: '#4A4F5C', margin: '6px 0 22px' }}>Alles für unsere Trainerinnen und Trainer an einem Ort.</p>
        <div data-testid="portal-tiles" style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))', gap: 14 }}>
          {TILES.filter(t => coach || !t.coachOnly).map(t => (
            <div key={t.id} data-testid={`tile-${t.id}`} style={{ background: '#fff', border: '1px solid #E4E6EE', borderRadius: 16, padding: 18, display: 'flex', flexDirection: 'column', gap: 10 }}>
              <button onClick={() => router.push(t.href)} data-testid={`open-${t.id}`} style={{ all: 'unset', cursor: 'pointer', display: 'flex', flexDirection: 'column', gap: 10, flex: 1 }}>
                <span style={{ color: '#fff', background: NAVY, width: 56, height: 56, borderRadius: 14, display: 'inline-flex', alignItems: 'center', justifyContent: 'center' }}>{t.icon}</span>
                <span style={{ fontFamily: 'Bebas Neue, sans-serif', fontSize: 28, color: NAVY, letterSpacing: '0.03em', lineHeight: 1 }}>{t.title}</span>
                <span style={{ fontSize: 13, color: '#4A4F5C', lineHeight: 1.45 }}>{t.text}</span>
              </button>
              {t.links && (
                <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                  {t.links.map(l => <button key={l.href} data-testid={`link-${l.label.toLowerCase()}`} onClick={() => router.push(l.href)} style={{ fontSize: 12, fontWeight: 600, padding: '6px 12px', borderRadius: 99, border: '1.5px solid #E4E6EE', background: '#fff', color: NAVY, cursor: 'pointer', fontFamily: 'DM Sans, sans-serif' }}>{l.label}</button>)}
                </div>
              )}
            </div>
          ))}
        </div>
      </div>
    </div>
  )
}
