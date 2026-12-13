import { useEffect, useState, type FormEvent, type ReactNode } from 'react'
import { ShieldCheck } from 'lucide-react'
import { api } from './api'
import { Feedback } from './ui'

interface Session { authenticated: boolean; configured: boolean }

export function AuthGate({ children }: { children: (signOut: () => Promise<void>) => ReactNode }) {
  const [session, setSession] = useState<Session>()
  const [password, setPassword] = useState('')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)

  useEffect(() => {
    const abort = new AbortController()
    // Recheck the cookie when a user returns to the tab after a session may have expired.
    const check = () => {
      if (!abort.signal.aborted) {
        void api<Session>('/auth/session', abort.signal)
          .then(data => { if (!abort.signal.aborted) setSession(data) })
          .catch(error => { if (!abort.signal.aborted) setError(error.message) })
      }
    }
    function expired() {
      setSession(previous => previous && { ...previous, authenticated: false })
      setError('Your session has ended. Sign in again.')
    }
    check()
    window.addEventListener('focus', check)
    window.addEventListener('session-expired', expired)
    return () => {
      abort.abort()
      window.removeEventListener('focus', check)
      window.removeEventListener('session-expired', expired)
    }
  }, [])

  async function signIn(event: FormEvent) {
    event.preventDefault()
    if (busy || !password) return
    setBusy(true)
    setError('')
    try {
      // The API sets the session cookie. The React form only submits the password.
      await api('/auth/login', undefined, { password })
      setSession({ authenticated: true, configured: true })
      setPassword('')
    } catch (error) {
      setError((error as Error).message)
    } finally {
      setBusy(false)
    }
  }

  async function signOut() {
    await api('/auth/logout', undefined, {})
    setSession({ authenticated: false, configured: true })
    setError('')
  }

  if (session?.authenticated) return children(signOut)
  return <main className="login-shell">
    <section className="card login-card" aria-labelledby="login-title">
      <span className="brand-icon"><ShieldCheck size={25} /></span>
      <h1 id="login-title">Sign in to PhiUSIIL</h1>
      <p>Enter the operator password to access the workbench.</p>
      {!session && !error && <Feedback>Checking session…</Feedback>}
      {!session?.configured && session && <Feedback error="The operator password has not been configured on the server." />}
      {error && <Feedback error={error} />}
      {session?.configured && <form onSubmit={signIn}>
        <label htmlFor="operator-password">Password</label>
        <input id="operator-password" type="password" autoComplete="current-password"
          value={password} onChange={event => setPassword(event.target.value)} required maxLength={256} />
        <button className="button primary" disabled={busy || !password}>{busy ? 'Signing in…' : 'Sign in'}</button>
      </form>}
    </section>
  </main>
}
