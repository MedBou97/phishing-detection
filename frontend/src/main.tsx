import { lazy, StrictMode, Suspense, useEffect, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { Activity, ChevronRight, Database, PanelsTopLeft, ShieldCheck } from 'lucide-react'
import { Feedback } from './ui'
import { AuthGate } from './AuthGate'
import './style.css'

// Load charts and page code only when the corresponding screen opens.
const DatasetPage = lazy(() => import('./pages/DatasetPage').then(module => ({ default: module.DatasetPage })))
const WorkflowPage = lazy(() => import('./pages/WorkflowPage').then(module => ({ default: module.WorkflowPage })))
const ResultsPage = lazy(() => import('./pages/ResultsPage').then(module => ({ default: module.ResultsPage })))

const navigation = [
  { page: 'dataset', label: 'Dataset Manager', icon: Database },
  { page: 'workflow', label: 'Workflow Runner', icon: Activity },
  { page: 'results', label: 'Results & Analysis', icon: PanelsTopLeft },
]

// Hash routes preserve deep links when FastAPI serves one static HTML entry point.
function currentRoute() {
  const [page, candidate] = window.location.hash.slice(1).split('/')
  const id = candidate && /^workflow-[a-f0-9]{12}$/.test(candidate) ? candidate : undefined
  return { page: page === 'workflow' || page === 'results' ? page : 'dataset', id }
}

function App({ signOut }: { signOut: () => Promise<void> }) {
  const [logoutError, setLogoutError] = useState('')
  const [route, setRoute] = useState(currentRoute)
  useEffect(() => {
    const sync = () => setRoute(currentRoute())
    window.addEventListener('hashchange', sync)
    return () => window.removeEventListener('hashchange', sync)
  }, [])
  useEffect(() => { window.scrollTo(0, 0) }, [route.page, route.id])
  const current = navigation.find(item => item.page === route.page)
  return <div className="shell">
    <aside className="sidebar">
      <a className="brand" href="#dataset"><span className="brand-icon"><ShieldCheck size={25} /></span><span>PhiUSIIL<small>Research workbench</small></span></a>
      <nav aria-label="Main navigation">
        {navigation.map(({ page, label, icon: Icon }) => <a href={'#' + page} key={page} aria-current={route.page === page ? 'page' : undefined}>
          <Icon size={19} /><span>{label}</span>
        </a>)}
      </nav>
    </aside>
    <div className="workspace">
      <div className="topbar"><span>Phishing Detection</span><ChevronRight size={14} /><strong>{current?.label}</strong>
        <button className="button secondary logout" onClick={() => { void signOut().catch(error => setLogoutError(error.message)) }}>Sign out</button></div>
      <main className="content" key={route.page}>
        {logoutError && <Feedback error={logoutError} />}
        <Suspense fallback={<Feedback>Loading screen…</Feedback>}>
          {route.page === 'dataset' && <DatasetPage />}
          {route.page === 'workflow' && <WorkflowPage key={route.id ?? 'new'} id={route.id} />}
          {route.page === 'results' && <ResultsPage id={route.id} />}
        </Suspense>
      </main>
    </div>
  </div>
}

createRoot(document.getElementById('root')!).render(<StrictMode><AuthGate>{signOut => <App signOut={signOut} />}</AuthGate></StrictMode>)
