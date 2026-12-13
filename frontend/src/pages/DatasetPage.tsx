import { useState } from 'react'
import { ArrowDownRight, ArrowLeft, ArrowRight, Database, ExternalLink, Layers3, ShieldAlert } from 'lucide-react'
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { integer, type Dataset, type Distribution, type Samples } from '../api'
import { useData } from '../hooks'
import { Card, ClassLabel, Feedback, PageTitle } from '../ui'

const PAGE_SIZE = 10
const rangeFormat = new Intl.NumberFormat('en-US', { maximumSignificantDigits: 4 })

export function DatasetPage() {
  const [feature, setFeature] = useState('URLLength')
  const [label, setLabel] = useState('all')
  const [page, setPage] = useState(0)
  const overview = useData<Dataset>('/dataset')
  const distribution = useData<Distribution>(`/dataset/distribution?feature=${encodeURIComponent(feature)}&bins=20`)
  // Submit the class filter and page offset to the backend together.
  const sample = useData<Samples>(`/dataset/samples?limit=${PAGE_SIZE}&offset=${page * PAGE_SIZE}${label === 'all' ? '' : '&label=' + label}`)
  const dataset = overview.data
  const phishingShare = dataset?.rows ? dataset.class_counts.phishing / dataset.rows : 0
  // Keep both histogram boundaries for the tooltip.
  const chart = distribution.data?.bins.map(bin => ({
    start: rangeFormat.format(bin.start),
    range: `${rangeFormat.format(bin.start)} to ${rangeFormat.format(bin.end)}`,
    count: bin.count,
  }))
  const stats = dataset ? [
    { name: 'Total records', value: integer.format(dataset.rows), detail: 'Labeled website records', icon: Database },
    { name: 'Phishing records', value: integer.format(dataset.class_counts.phishing), detail: `${(phishingShare * 100).toFixed(1)}% of the dataset`, icon: ShieldAlert },
    { name: 'Training features', value: integer.format(dataset.training_features.length), detail: `Of ${dataset.feature_count} source features`, icon: Layers3 },
  ] : []
  return <>
    <PageTitle title="Dataset Manager" description="Explore the PhiUSIIL dataset before running a model comparison."
      action={<a className="button secondary" href="https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset" target="_blank" rel="noreferrer">UCI dataset <ExternalLink size={15} /></a>} />
    {!dataset ? <Feedback error={overview.error}>Loading dataset overview…</Feedback> : <>
      <div className="stats-grid">
        {stats.map(({ name, value, detail, icon: Icon }) => <div className="card stat" key={name}>
          <span className="stat-icon"><Icon size={19} /></span><p>{name}</p><strong>{value}</strong><small>{detail}</small>
        </div>)}
      </div>
      <div className="dataset-charts">
        <Card title="Feature distribution" description="Record counts across the selected numeric feature."
          action={<label className="sr-only" htmlFor="feature">Numeric feature</label>}>
          <select id="feature" className="select feature-select" value={feature} onChange={event => setFeature(event.target.value)}>
            {dataset.numeric_features.map(item => <option key={item}>{item}</option>)}
          </select>
          {chart ? <div className="chart" role="img" aria-label={`Histogram of ${feature}`}>
            <ResponsiveContainer width="100%" height="100%"><BarChart data={chart} margin={{ left: -4, right: 10 }}>
              <CartesianGrid vertical={false} stroke="var(--line)" />
              <XAxis dataKey="start" tickLine={false} minTickGap={24} />
              <YAxis tickLine={false} axisLine={false} tickFormatter={value => Intl.NumberFormat('en', { notation: 'compact' }).format(value)} />
              <Tooltip labelFormatter={(_, points) => points[0]?.payload.range ?? ''} formatter={value => [integer.format(Number(value)), 'Records']} cursor={{ fill: '#edf4ee' }} />
              <Bar dataKey="count" fill="var(--teal)" radius={[4, 4, 0, 0]} isAnimationActive={false} />
            </BarChart></ResponsiveContainer>
          </div> : <Feedback error={distribution.error}>Loading distribution…</Feedback>}
          {distribution.data && <p className="field-note">{integer.format(distribution.data.missing)} missing or non-finite values</p>}
        </Card>
        <Card title="Class balance" description="The label mix in the original dataset.">
          <div className="balance-chart">
            <div className="donut" role="img" aria-label={`${(phishingShare * 100).toFixed(1)} percent phishing`}
              style={{ background: `conic-gradient(var(--teal) 0% ${(1 - phishingShare) * 100}%, var(--coral) 0%)` }}>
              <div><strong>{integer.format(dataset.rows)}</strong><small>Total records</small></div>
            </div>
          </div>
          <div className="legend-row"><span><i className="swatch teal" />Legitimate</span><strong>{integer.format(dataset.class_counts.legitimate)}</strong></div>
          <div className="legend-row"><span><i className="swatch coral" />Phishing</span><strong>{integer.format(dataset.class_counts.phishing)}</strong></div>
        </Card>
      </div>
      <Card title="Dataset samples" description="Browse records locally. URLs are shown as plain text."
        action={<label className="control-label">Class <select aria-label="Class" className="select" value={label}
          onChange={event => { setLabel(event.target.value); setPage(0) }}>
          <option value="all">All classes</option><option value="0">Phishing</option><option value="1">Legitimate</option>
        </select></label>}>
        {!sample.data ? <Feedback error={sample.error}>Loading records…</Feedback> : <>
          <div className="table-scroll"><table><thead><tr><th>Row</th><th>URL</th><th>Domain</th><th>Length</th><th>HTTPS</th><th>Label</th></tr></thead>
            <tbody>{sample.data.rows.map(row => <tr key={row.source_row}><td className="mono">{row.source_row}</td>
              <td className="url-cell"><span title={row.URL}>{row.URL}</span></td><td>{row.Domain}</td><td>{row.URLLength}</td>
              <td>{Number(row.IsHTTPS) === 1 ? 'Yes' : 'No'}</td><td><ClassLabel value={row.label} /></td></tr>)}</tbody></table></div>
          <div className="table-footer"><span>{sample.data.total ? `${integer.format(sample.data.offset + 1)}–${integer.format(sample.data.offset + sample.data.rows.length)} of ${integer.format(sample.data.total)}` : 'No matching rows'}</span>
            <div className="inline"><button className="button icon-button secondary" aria-label="Previous page" disabled={!page} onClick={() => setPage(page - 1)}><ArrowLeft size={17} /></button>
              <button className="button icon-button secondary" aria-label="Next page" disabled={(page + 1) * PAGE_SIZE >= sample.data.total} onClick={() => setPage(page + 1)}><ArrowRight size={17} /></button></div></div>
        </>}
      </Card>
    </>}
    <div className="page-end"><a href="#workflow">Go to Workflow Runner <ArrowDownRight size={16} /></a></div>
  </>
}
