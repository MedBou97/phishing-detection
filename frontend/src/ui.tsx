import type { ReactNode } from 'react'
import { AlertCircle, LoaderCircle } from 'lucide-react'
import { statusLabel } from './api'

export function PageTitle({ title, description, action }: { title: string; description: string; action?: ReactNode }) {
  return <header className="page-heading"><div><h1>{title}</h1><p>{description}</p></div>{action}</header>
}
export function Card({ title, description, action, children, className = '' }: {
  title: string; description?: string; action?: ReactNode; children: ReactNode; className?: string
}) {
  return <section className={'card ' + className}>
    <div className="card-heading"><div><h2>{title}</h2>{description && <p>{description}</p>}</div>{action}</div>
    {children}
  </section>
}
export function Feedback({ error, children }: { error?: string; children?: ReactNode }) {
  return error ? <div className="notice error" role="alert"><AlertCircle size={17} />{error}</div>
    : <div className="notice" role="status"><LoaderCircle className="animate-spin" size={17} />{children ?? 'Loading…'}</div>
}
export function Status({ value }: { value: string }) {
  const tone = value === 'completed' ? 'green' : value.startsWith('awaiting') ? 'amber'
    : ['failed', 'interrupted'].includes(value) ? 'rose' : 'slate'
  return <span className={`pill ${tone}`}><span className="status-dot" />{statusLabel(value)}</span>
}
// PhiUSIIL uses label 0 for phishing and label 1 for legitimate.
export function ClassLabel({ value }: { value: string | number }) {
  return <span className={`pill ${Number(value) === 0 ? 'rose' : 'green'}`}>{Number(value) === 0 ? 'Phishing' : 'Legitimate'}</span>
}
