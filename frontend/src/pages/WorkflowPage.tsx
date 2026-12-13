import { useState, type FormEvent } from 'react'
import { Activity, ArrowRight, CircleCheck, Clock3, GitBranch, History, Play, Radio, ShieldAlert } from 'lucide-react'
import { api, integer, modelNames, stages, statusLabel, terminal, type Run, type RunEvent } from '../api'
import { useData, useRun } from '../hooks'
import { Card, Feedback, PageTitle, Status } from '../ui'

const sample = 'Compare all three models on 10 percent of training and ask before excluding outliers.'
const eventNames: Record<string, string> = {
  created: 'Run created', plan_proposed: 'Plan proposed', plan_decision: 'Plan decision',
  stage_started: 'Agent started', stage_report: 'Agent report', stage_accepted: 'Report accepted',
  stage_reused: 'Reused prepared data', stage_skipped: 'Skipped by plan', stage_retry_requested: 'Retry requested', stage_error: 'Agent error',
  awaiting_outlier_approval: 'Outlier approval requested', outlier_approval_required: 'Outlier approval requested',
  outlier_decision: 'Outlier decision', completed: 'Run completed', failed: 'Run failed',
}

function EventFeed({ events }: { events: RunEvent[] }) {
  const visible = events.filter(event => event.event in eventNames).slice().reverse()
  return visible.length ? <ol className="event-feed">{visible.map(event => <li key={event.id}>
    <span className="event-dot" /><div><div className="event-title"><strong>{event.stage ? `${eventNames[event.event]} · ${stages[event.stage] ?? event.stage}` : eventNames[event.event]}</strong>
      {event.time && <time dateTime={event.time}>{new Date(event.time).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' })}</time>}</div>
      {(event.message || event.instruction || event.reason) && <p>{event.message || event.instruction || event.reason}</p>}
      {event.approved !== undefined && <p>{event.approved ? 'Approved' : 'Declined'}</p>}
      {event.duration_seconds !== undefined && <small>{event.duration_seconds.toFixed(2)} seconds</small>}
      {event.report && <details><summary>View report</summary><pre>{JSON.stringify(event.report, null, 2)}</pre></details>}
    </div>
  </li>)}</ol> : <div className="empty compact"><Activity size={24} /><p>Agent activity will appear here.</p></div>
}

export function WorkflowPage({ id }: { id?: string }) {
  const { run, error, events, connection } = useRun(id)
  const history = useData<Run[]>('/runs')
  const [request, setRequest] = useState('')
  const [detectionChoice, setDetectionChoice] = useState<boolean>()
  const detectOutliers = detectionChoice ?? run?.plan?.detect_outliers ?? true
  const [actionError, setActionError] = useState('')
  const [submitting, setSubmitting] = useState(false)
  const [decisionSubmitted, setDecisionSubmitted] = useState<string>()
  const recent = history.data?.map(item => item.run_id === id && run ? run : item) ?? []
  if (run && !recent.some(item => item.run_id === run.run_id)) recent.unshift(run)
  const complete = run?.status === 'completed'
  // Each decision targets the approval that the backend is currently waiting for.
  const planApproval = run?.status === 'awaiting_plan_approval'
  const outlierApproval = run?.status === 'awaiting_outlier_approval'
  const approvalKind = planApproval ? 'plan' : 'outliers'
  const canDecide = (planApproval || outlierApproval) && !run?.busy && !submitting && decisionSubmitted !== approvalKind
  // Infer the active stage from live events and accepted stages from the snapshot.
  const latestStage = [...events].reverse().find(event => event.event.startsWith('stage_'))?.stage
  const done = Object.keys(run?.reports ?? {}).length
  const proposal = run?.reports?.detect_outliers
  const counts = proposal?.class_counts as { phishing: number; legitimate: number } | undefined

  async function start(event: FormEvent) {
    event.preventDefault()
    if (!request.trim() || submitting) return
    setSubmitting(true)
    setActionError('')
    try {
      // A follow-up links to a completed run so the backend can reuse preparation.
      const result = await api<{ run_id: string }>('/runs', undefined,
        { request: request.trim(), detect_outliers: detectOutliers, ...(complete && { parent_run: id }) })
      window.location.hash = `workflow/${result.run_id}`
      setRequest('')
    } catch (error) {
      setActionError((error as Error).message)
    } finally { setSubmitting(false) }
  }

  async function decide(approved: boolean) {
    if (!canDecide) return
    setSubmitting(true)
    setActionError('')
    try {
      await api(`/runs/${id}/approvals/${approvalKind}`, undefined, { approved })
      setDecisionSubmitted(approvalKind)
    } catch (error) {
      setActionError((error as Error).message)
    } finally { setSubmitting(false) }
  }

  return <>
    <PageTitle title="Workflow Runner" description="Plan a comparison, approve each decision, and follow the agents live."
      action={id && <a className="button secondary" href="#workflow">New comparison <ArrowRight size={16} /></a>} />
    <div className="workflow-grid">
      <div className="stack">
        {(!id || complete) && <Card title={complete ? 'Run a follow-up' : 'New comparison'}
          description={complete ? 'Adjust a parameter or the training size for this run.' : 'Describe the models, training size, or outlier handling you want to compare.'}>
          <form onSubmit={start}>
            <label className="sr-only" htmlFor="request">Comparison request</label>
            <textarea id="request" value={request} maxLength={3000} onChange={event => setRequest(event.target.value)} rows={4}
              placeholder={complete ? 'Set the Decision Tree maximum depth to 4.' : 'Compare all three models on the full training set.'} />
            <label className="inline small">
              <input type="checkbox" checked={detectOutliers} onChange={event => setDetectionChoice(event.target.checked)} />
              Run Outlier Detection Agent
            </label>
            <div className="form-actions">
              <button type="button" className="text-button" onClick={() => setRequest(complete ? 'Set the Decision Tree maximum depth to 4.' : sample)}>Use an example</button>
              <button className="button primary" disabled={!request.trim() || submitting}><Play size={16} />{submitting ? 'Submitting…' : 'Propose plan'}</button>
            </div>
          </form>
        </Card>}
        {(error || actionError) && <Feedback error={actionError || error} />}
        {id && !run && !error && <Feedback>Loading run…</Feedback>}
        {run && <>
          <Card title="Run overview" description={run.run_id} action={<Status value={run.status} />}>
            <div className="progress-caption"><span>{done} of {Object.keys(stages).length} stages processed</span><span className="inline">{connection && <><Radio size={14} />{connection}</>}</span></div>
            <progress value={done} max={Object.keys(stages).length} aria-label="Processed workflow stages" />
            {run.summary && <p className="run-summary">{run.summary}</p>}
            {run.parent_run && <a className="text-link small" href={`#workflow/${run.parent_run}`}><GitBranch size={15} /> Parent run</a>}
            {run.plan && <details className="plan-details" open={planApproval || undefined}>
              <summary>Plan and parameters</summary>
              <div className="parameter-grid">
                <div><small>Training partition</small><strong>{run.plan.training_percent}%</strong></div>
                <div><small>Outlier handling</small><strong>{run.plan.detect_outliers === false ? 'Detection off' : run.plan.exclude_outliers ? 'Request exclusion' : 'Detect and keep all rows'}</strong></div>
                {Object.entries(run.plan.parameters).map(([model, params]) => <div key={model}>
                  <small>{modelNames[model] ?? model}</small><strong>{Object.entries(params).map(([key, value]) => `${key}: ${value ?? 'unlimited'}`).join(', ')}</strong>
                </div>)}
              </div>
            </details>}
            {complete && <a className="button primary" href={`#results/${id}`}>View results <ArrowRight size={16} /></a>}
          </Card>
          {(planApproval || outlierApproval) && <Card className="approval-card"
            title={planApproval ? 'Approve the proposed plan' : 'Review outlier exclusion'}
            description={planApproval ? 'Agents start after you approve this plan.' : 'This decision applies to the training partition.'}
            action={<ShieldAlert size={22} />}>
            {outlierApproval && <p className="proposal-count">{integer.format(Number(proposal?.flagged ?? 0))} flagged rows
              {counts && <> · {integer.format(counts.phishing)} phishing · {integer.format(counts.legitimate)} legitimate</>}</p>}
            <div className="inline wrap">
              <button className="button primary" onClick={() => void decide(true)} disabled={!canDecide}>{planApproval ? 'Approve and start' : 'Exclude flagged rows'}</button>
              <button className="button secondary" onClick={() => void decide(false)} disabled={!canDecide}>{planApproval ? 'Decline plan' : 'Keep all rows'}</button>
            </div>
          </Card>}
          <Card title="Agent activity" description="Delegations, reports, and decisions for this run."><EventFeed events={events} /></Card>
        </>}
      </div>
      <div className="stack">
        <Card title="Agent stages" description="The main agent delegates one stage at a time.">
          <ol className="stage-list">{Object.entries(stages).map(([key, label], index) => {
            const skipped = run?.reports?.[key]?.skipped === true
            const accepted = Boolean(run?.reports?.[key]) && !skipped
            const active = !accepted && !skipped && latestStage === key && run?.status === 'running'
            return <li key={key} className={accepted ? 'accepted' : active ? 'current' : ''}>
              <span className="stage-number">{accepted ? <CircleCheck size={18} /> : index + 1}</span>
              <div><strong>{label}</strong><small>{skipped ? 'Skipped by plan' : accepted ? 'Accepted' : active ? 'In progress' : 'Waiting'}</small></div>
            </li>
          })}</ol>
        </Card>
        <Card title="Recent runs" action={<History size={18} />}>
          {history.error ? <Feedback error={history.error} /> : !history.data ? <Feedback /> : recent.length ? <ul className="run-list">
            {recent.slice(0, 8).map(item => <li key={item.run_id}>
              <a href={`#workflow/${item.run_id}`} aria-current={id === item.run_id ? 'page' : undefined}>
                <span><strong>{item.run_id}</strong><small>{statusLabel(item.status)}</small></span>
                {terminal.has(item.status) ? <ArrowRight size={15} /> : <Clock3 size={15} />}
              </a>
            </li>)}
          </ul> : <p className="field-note">No runs yet.</p>}
        </Card>
      </div>
    </div>
  </>
}
