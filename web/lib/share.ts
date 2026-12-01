// Ansichts-Links: geheime Adressen, über die Einheiten und Formen ohne Konto gelesen werden können.

export type ShareKind = 'session' | 'form'
export type ShareLink = { token: string; kind: ShareKind; target_id: string }

const TOKEN = /^[A-Za-z0-9_-]{16,64}$/
export const isToken = (t: string): boolean => TOKEN.test(t)

/** 24 random characters (144 bits), safe in an address. */
export function newToken(bytes: Uint8Array = crypto.getRandomValues(new Uint8Array(18))): string {
  let bin = ''
  for (const b of bytes) bin += String.fromCharCode(b)
  return btoa(bin).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '')
}

export const shareUrl = (origin: string, token: string): string => `${origin.replace(/\/+$/, '')}/v/${token}`
