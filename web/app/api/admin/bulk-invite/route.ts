// app/api/admin/bulk-invite/route.ts
//
// Admin-only bulk invites for coaches or players.
//   mode 'emails': one invitation email per person (Supabase inviteUserByEmail) with the role set right away.
//   mode 'links' : one personal single-use link per person, to send yourself (WhatsApp, mail, …).
// Both are personal, so a leaked link or mail reaches one person only. That is why coach is allowed here
// even though shared multi-use links stay player-only. Admin accounts are never created in bulk.
// Send at most 20 people per request in 'emails' mode (server time limit); 'links' accepts up to 100.

import { NextRequest, NextResponse } from 'next/server'
import { createClient } from '@supabase/supabase-js'

const supabaseUrl = process.env.NEXT_PUBLIC_SUPABASE_URL!
const anonKey = process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY!
const serviceKey = process.env.SUPABASE_SERVICE_ROLE_KEY!

type Entry = { email: string; name: string }
const EMAIL_OK = /^[^\s@]+@[^\s@]+\.[^\s@]+$/

export async function POST(req: NextRequest) {
  try {
    const token = req.headers.get('authorization')?.replace('Bearer ', '')
    if (!token) return NextResponse.json({ error: 'Missing auth token' }, { status: 401 })
    const callerClient = createClient(supabaseUrl, anonKey, { global: { headers: { Authorization: `Bearer ${token}` } } })
    const { data: { user: caller }, error: callerErr } = await callerClient.auth.getUser()
    if (callerErr || !caller) return NextResponse.json({ error: 'Invalid session' }, { status: 401 })
    const { data: callerRole } = await callerClient.from('user_roles').select('role').eq('user_id', caller.id).single()
    if (callerRole?.role !== 'admin') return NextResponse.json({ error: 'Admins only' }, { status: 403 })

    const body = await req.json()
    const mode = body.mode as string
    const role = body.role as string
    if (!['emails', 'links'].includes(mode)) return NextResponse.json({ error: 'Invalid mode' }, { status: 400 })
    if (!['coach', 'player'].includes(role)) return NextResponse.json({ error: 'Bulk invites are for coach or player only' }, { status: 400 })
    const entries: Entry[] = Array.isArray(body.entries)
      ? body.entries.filter((e: Entry) => e && typeof e.email === 'string' && EMAIL_OK.test(e.email)).map((e: Entry) => ({ email: e.email.trim().toLowerCase(), name: String(e.name ?? '').trim().slice(0, 80) }))
      : []
    const limit = mode === 'emails' ? 20 : 100
    if (entries.length === 0) return NextResponse.json({ error: 'No valid entries' }, { status: 400 })
    if (entries.length > limit) return NextResponse.json({ error: `At most ${limit} entries per request` }, { status: 400 })

    const adminClient = createClient(supabaseUrl, serviceKey)

    if (mode === 'links') {
      const expiryDays = Number.isInteger(body.expiryDays) && body.expiryDays >= 1 && body.expiryDays <= 90 ? body.expiryDays : 14
      const expiresAt = new Date(); expiresAt.setDate(expiresAt.getDate() + expiryDays)
      const rows = entries.map(() => ({ role, created_by: caller.id, expires_at: expiresAt.toISOString(), max_uses: 1 }))
      const { data, error } = await adminClient.from('invite_tokens').insert(rows).select('token')
      if (error || !data || data.length !== entries.length) return NextResponse.json({ error: error?.message ?? 'Failed to create links' }, { status: 500 })
      return NextResponse.json({ results: entries.map((e, i) => ({ ...e, status: 'invited', token: data[i].token })) })
    }

    const results: Array<Entry & { status: 'invited' | 'exists' | 'error'; message?: string; userId?: string }> = []
    for (const e of entries) {
      const { data: invited, error: inviteErr } = await adminClient.auth.admin.inviteUserByEmail(e.email)
      if (inviteErr || !invited?.user) {
        const msg = inviteErr?.message ?? 'Invite failed'
        results.push({ ...e, status: /already|registered|exists/i.test(msg) ? 'exists' : 'error', message: msg })
        continue
      }
      const uid = invited.user.id
      const { error: roleErr } = await adminClient.from('user_roles').upsert({ user_id: uid, role }, { onConflict: 'user_id' })
      if (roleErr) { results.push({ ...e, status: 'error', message: `Invited, but role failed: ${roleErr.message}` }); continue }
      if (e.name) await adminClient.from('profiles').upsert({ id: uid, email: e.email, display_name: e.name }, { onConflict: 'id' })
      results.push({ ...e, status: 'invited', userId: uid })
    }
    return NextResponse.json({ results })
  } catch (err) {
    console.error('[bulk-invite] unexpected error:', err)
    return NextResponse.json({ error: 'Unexpected server error' }, { status: 500 })
  }
}
