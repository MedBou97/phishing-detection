import { useRef, useState } from 'react'
import { ArrowRight, Download, Gauge } from 'lucide-react'
import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { integer, modelNames, percent, type ModelResult, type Prediction, type Results, type Run } from '../api'
import { useData } from '../hooks'
import { Card, ClassLabel, Feedback, PageTitle } from '../ui'

const metrics = [
  ['f1', 'F1 score'], ['accuracy', 'Accuracy'], ['precision', 'Precision'], ['recall', 'Recall'],
  ['runtime_seconds', 'Runtime'], ['peak_rss_mib', 'Peak memory'],
] as const
type Metric = typeof metrics[number][0]
const colors = ['#13856c', '#e79273', '#627bba']
const shortNames: Record<string, string> = { gaussian_nb: 'Naive Bayes', decision_tree: 'Decision Tree', linear_svm: 'Linear SVM' }
const rate = (metric: Metric) => metric !== 'runtime_seconds' && metric !== 'peak_rss_mib'
const format = (value: number, metric: Metric) => rate(metric) ? percent(value) : value.toFixed(2) + (metric === 'runtime_seconds' ? ' s' : ' MiB')

function Matrix({ result, labels }: { result: ModelResult; labels: number[] }) {
  return <table className="matrix"><thead><tr><th>Actual / predicted</th>{labels.map(label => <th key={label}>{label === 0 ? 'Phishing' : 'Legitimate'}</th>)}</tr></thead>
    <tbody>{result.confusion_matrix.map((row, index) => <tr key={labels[index]}><th>{labels[index] === 0 ? 'Phishing' : 'Legitimate'}</th>
      {row.map((value, column) => <td key={labels[column]} className={index === column ? 'matrix-correct' : 'matrix-error'}>{integer.format(value)}</td>)}
    </tr>)}</tbody></table>
}

export function ResultsPage({ id }: { id?: string }) {
  const list = useData<Run[]>('/runs')
  const completed = list.data?.filter(run => run.status === 'completed') ?? []
  // A deep link selects an explicit run. Otherwise show the latest completed run.
  const runId = id || completed[0]?.run_id
  const results = useData<Results>(runId && `/runs/${runId}/results`)
  const predictions = useData<Prediction[]>(runId && `/runs/${runId}/results/predictions?limit=10`)
  const [metric, setMetric] = useState<Metric>('f1')
  const [matrixModel, setMatrixModel] = useState('linear_svm')
  const chartRef = useRef<HTMLDivElement>(null)
  const data = results.data
  const models = data ? Object.entries(data.models) : []
  const selectedMatrix = data?.models[matrixModel] || models[0]?.[1]

  function downloadChart() {
    // Serialize the rendered SVG so the chart can be included in the final report.
    const chart = chartRef.current?.querySelector('svg')
    if (!chart) return
    const copy = chart.cloneNode(true) as SVGSVGElement
    copy.setAttribute('style', 'background: #ffffff')
    const title = document.createElementNS('http://www.w3.org/2000/svg', 'title')
    title.textContent = metrics.find(([key]) => key === metric)?.[1] ?? metric
    copy.prepend(title)
    const url = URL.createObjectURL(new Blob([new XMLSerializer().serializeToString(copy)], { type: 'image/svg+xml' }))
    const link = document.createElement('a')
    link.href = url
    link.download = `${runId}-${metric}.svg`
    link.click()
    window.setTimeout(() => URL.revokeObjectURL(url), 1000)
  }

  return <>
    <PageTitle title="Results & Analysis" description="Compare model quality, runtime, and memory on the shared holdout."
      action={runId && <a className="button secondary" href={`#workflow/${runId}`}>View run <ArrowRight size={16} /></a>} />
    {list.error && <Feedback error={list.error} />}
    {!runId && !list.data && !list.error && <Feedback>Loading completed runs…</Feedback>}
    {!runId && list.data && <div className="card empty"><Gauge size={34} /><h2>No completed comparisons yet</h2>
      <p>Run a workflow to compare the three classifiers.</p><a className="button primary" href="#workflow">Go to Workflow Runner <ArrowRight size={16} /></a></div>}
    {runId && <div className="result-toolbar">
      <label className="control-label">Completed run
        <select aria-label="Completed run" className="select" value={runId} onChange={event => { window.location.hash = `results/${event.target.value}` }}>
          {!completed.some(run => run.run_id === runId) && <option value={runId}>{runId}</option>}
          {completed.map(run => <option key={run.run_id} value={run.run_id}>{run.run_id}</option>)}
        </select>
      </label>
      {data && <div className="inline wrap">
        <a className="button secondary" href={`/api/runs/${runId}/exports/metrics.csv`}><Download size={15} /> Metrics CSV</a>
        <a className="button secondary" href={`/api/runs/${runId}/exports/predictions.csv`}><Download size={15} /> Predictions CSV</a>
        <a className="button secondary" href={`/api/runs/${runId}/exports/results.json`}><Download size={15} /> Report JSON</a>
      </div>}
    </div>}
    {runId && !data && <Feedback error={results.error}>Loading comparison…</Feedback>}
    {data && <>
      <Card title="Model comparison" description={`${integer.format(data.holdout_rows)} holdout records · phishing is the positive class`}>
        <div className="table-scroll"><table><thead><tr><th>Model</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1 score</th><th>Runtime</th><th>Peak memory</th></tr></thead>
          <tbody>{models.map(([model, score]) => <tr key={model}><th scope="row">{modelNames[model] ?? model}</th><td>{percent(score.accuracy)}</td>
            <td>{percent(score.precision)}</td><td>{percent(score.recall)}</td><td className="emphasis">{percent(score.f1)}</td>
            <td>{format(score.runtime_seconds, 'runtime_seconds')}</td><td>{format(score.peak_rss_mib, 'peak_rss_mib')}</td>
          </tr>)}</tbody></table></div>
      </Card>
      <div className="results-grid">
        <Card title="Metric chart" description="Compare one metric across all classifiers."
          action={<button className="button icon-button secondary" onClick={downloadChart} aria-label="Download chart as SVG" title="Download chart as SVG"><Download size={16} /></button>}>
          <label className="control-label">Metric <select aria-label="Metric" className="select" value={metric} onChange={event => setMetric(event.target.value as Metric)}>
            {metrics.map(([key, label]) => <option key={key} value={key}>{label}</option>)}
          </select></label>
          <div className="chart" ref={chartRef} role="img" aria-label={`Model comparison for ${metric}`}>
            <ResponsiveContainer width="100%" height="100%"><BarChart data={models.map(([name, scores]) => ({ model: shortNames[name] ?? name, value: scores[metric] }))}
              margin={{ left: 4, right: 12 }} barSize={48}>
              <CartesianGrid vertical={false} stroke="#e0e8e3" />
              <XAxis dataKey="model" tickLine={false} />
              <YAxis domain={rate(metric) ? [0, 1] : [0, 'auto']} tickLine={false} axisLine={false}
                tickFormatter={value => rate(metric) ? Math.round(value * 100) + '%'
                  : metric === 'runtime_seconds' ? value.toFixed(3) + ' s' : integer.format(value)} />
              <Tooltip formatter={value => [format(Number(value), metric), metrics.find(([key]) => key === metric)?.[1]]} />
              <Bar dataKey="value" radius={[6, 6, 0, 0]} isAnimationActive={false}>{models.map(([model], index) => <Cell key={model} fill={colors[index % colors.length]} />)}</Bar>
            </BarChart></ResponsiveContainer>
          </div>
        </Card>
        <Card title="Confusion matrix" description="Correct classifications are highlighted in green.">
          <label className="control-label">Classifier <select aria-label="Classifier" className="select" value={matrixModel} onChange={event => setMatrixModel(event.target.value)}>
            {models.map(([name]) => <option key={name} value={name}>{modelNames[name] ?? name}</option>)}
          </select></label>
          {selectedMatrix && <div className="table-scroll"><Matrix result={selectedMatrix} labels={data.confusion_matrix_label_order} /></div>}
          {selectedMatrix && <details className="plan-details"><summary>Model parameters</summary><pre>{JSON.stringify(selectedMatrix.parameters, null, 2)}</pre></details>}
        </Card>
      </div>
      <Card title="Prediction examples" description="Compare predicted classes with each holdout row’s actual label.">
        {predictions.data ? <div className="table-scroll"><table><thead><tr><th>Source row</th><th>Actual</th>
          {models.map(([name]) => <th key={name}>{modelNames[name] ?? name}</th>)}</tr></thead>
          <tbody>{predictions.data.map(row => <tr key={row.source_row}><td className="mono">{row.source_row}</td><td><ClassLabel value={row.actual_label} /></td>
            {models.map(([name]) => <td key={name}><ClassLabel value={row[name]} /></td>)}
          </tr>)}</tbody></table></div> : <Feedback error={predictions.error}>Loading prediction examples…</Feedback>}
      </Card>
    </>}
  </>
}
