import { useEffect, useState } from 'react'
import { api, terminal, type Run, type RunEvent } from './api'

export function useData<T>(path?: string) {
  const [result, setResult] = useState<{ path?: string; data?: T; error?: string }>({})
  useEffect(() => {
    if (!path) return
    // Cancel stale requests when the selected feature, page or run changes.
    const abort = new AbortController()
    api<T>(path, abort.signal)
      .then(data => { if (!abort.signal.aborted) setResult({ path, data }) })
      .catch((error: Error) => { if (!abort.signal.aborted) setResult({ path, error: error.message }) })
    return () => abort.abort()
  }, [path])
  return result.path === path ? result : {}
}

export function useRun(id?: string) {
  const [state, setState] = useState<{ id: string; run?: Run; error?: string }>()
  const [history, setHistory] = useState<{ id: string; events: RunEvent[] }>()
  const [connection, setConnection] = useState<{ id: string; label: string }>()
  useEffect(() => {
    if (!id) return
    const abort = new AbortController()
    const stream = new EventSource(`/api/runs/${id}/events`)
    let generation = 0
    let highest = 0
    setHistory({ id, events: [] })
    let finished = false
    const refresh = async () => {
      // Ignore older snapshots that arrive after a newer request.
      const current = ++generation
      try {
        const run = await api<Run>(`/runs/${id}`, abort.signal)
        if (abort.signal.aborted || current !== generation) return
        setState({ id, run })
        finished = terminal.has(run.status) && !run.busy
        if (finished) setConnection({ id, label: 'Saved run' })
      } catch (error) {
        if (!abort.signal.aborted && current === generation) {
          const message = (error as Error).message
          if (message === 'Run not found.') stream.close()
          setState(previous => ({ id, run: previous?.id === id ? previous.run : undefined, error: message }))
        }
      }
    }
    stream.onopen = () => setConnection({ id, label: finished ? 'Saved run' : 'Live updates' })
    stream.onmessage = message => {
      // Reconnecting can replay events the browser has already rendered.
      const sequence = Number(message.lastEventId)
      if (!Number.isInteger(sequence) || sequence <= highest) return
      highest = sequence
      const event = { ...JSON.parse(message.data), id: sequence } as RunEvent
      setHistory(previous => ({ id, events: [...(previous?.id === id ? previous.events : []), event] }))
      void refresh()
    }
    stream.onerror = () => {
      if (!finished) setConnection({ id, label: 'Reconnecting' })
      void refresh()
    }
    // Snapshots also cover queued operations and a server shutdown between events.
    const timer = window.setInterval(() => { if (!finished) void refresh() }, 3000)
    void refresh()
    return () => {
      abort.abort()
      stream.close()
      window.clearInterval(timer)
    }
  }, [id])
  return {
    run: state?.id === id ? state?.run : undefined,
    error: state?.id === id ? state?.error : undefined,
    events: history?.id === id ? history?.events ?? [] : [],
    connection: connection?.id === id ? connection?.label : undefined,
  }
}
