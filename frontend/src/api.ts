export interface Dataset {
  name: string
  rows: number
  feature_count: number
  class_counts: { phishing: number; legitimate: number }
  numeric_features: string[]
  training_features: string[]
}

export interface Sample {
  source_row: number
  URL: string
  Domain: string
  URLLength: string
  IsHTTPS: string
  label: string
}
export interface Samples { total: number; offset: number; rows: Sample[] }
export interface Distribution {
  feature: string
  missing: number
  bins: { start: number; end: number; count: number }[]
}

export interface Plan {
  training_percent: number
  detect_outliers?: boolean
  exclude_outliers: boolean
  parameters: Record<string, Record<string, number | null>>
}
export interface Run {
  run_id: string
  status: string
  busy: boolean
  plan?: Plan | null
  summary?: string | null
  parent_run?: string | null
  reports?: Record<string, Record<string, unknown>>
}
export interface RunEvent {
  id: number
  event: string
  time?: string
  stage?: string
  instruction?: string
  message?: string
  reason?: string
  report?: Record<string, unknown> | null
  approved?: boolean
  duration_seconds?: number
}

export interface ModelResult {
  accuracy: number
  precision: number
  recall: number
  f1: number
  runtime_seconds: number
  peak_rss_mib: number
  confusion_matrix: number[][]
  parameters: Record<string, unknown>
}
export interface Results {
  holdout_rows: number
  positive_label: number
  confusion_matrix_label_order: number[]
  models: Record<string, ModelResult>
}
export interface Prediction {
  source_row: number
  actual_label: number
  [model: string]: number
}

// Relative URLs keep the session cookie on the same origin in development and production.
export async function api<T>(path: string, signal?: AbortSignal, body?: object): Promise<T> {
  const response = await fetch('/api' + path, {
    signal,
    ...(body && { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }),
  })
  if (!response.ok) {
    // Let the application-wide sign-in screen handle an expired session.
    if (response.status === 401 && !path.startsWith('/auth/')) window.dispatchEvent(new Event('session-expired'))
    const error = await response.json().catch(() => null)
    throw new Error(typeof error?.detail === 'string' ? error.detail : `Request failed (${response.status}).`)
  }
  return response.json() as Promise<T>
}

export const integer = new Intl.NumberFormat('en-US')
export const percent = (value: number) => (value * 100).toFixed(2) + '%'
export const modelNames: Record<string, string> = {
  gaussian_nb: 'Gaussian Naive Bayes', decision_tree: 'Decision Tree', linear_svm: 'Linear SVM',
}
export const stages: Record<string, string> = {
  transform: 'Data transformation', filter: 'Data filtering', extract_features: 'Feature extraction',
  detect_outliers: 'Outlier detection', execute_algorithms: 'Algorithm execution', evaluate: 'Evaluation',
}
export const terminal = new Set(['completed', 'declined', 'failed', 'interrupted'])
export const statusLabel = (value: string) => ({
  queued: 'Queued', planning: 'Planning', running: 'Running', completed: 'Completed',
  awaiting_plan_approval: 'Awaiting plan approval', awaiting_outlier_approval: 'Awaiting outlier approval',
  failed: 'Failed', declined: 'Declined', interrupted: 'Interrupted',
}[value] ?? value.replaceAll('_', ' '))
