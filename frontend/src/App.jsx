import { useEffect, useState } from 'react'
import {
  AlertTriangle,
  ArrowRight,
  BarChart3,
  CheckCircle2,
  Clock3,
  Cpu,
  RefreshCw,
  Route,
  Search,
  Send,
  Sparkles,
  TableProperties,
  Zap,
} from 'lucide-react'

const pipelineNames = [
  'always_small',
  'always_large_fallback',
  'always_medium',
  'always_large',
  'always_rag_medium',
  'always_everything',
  'neuroroute',
]

const presetLabels = {
  demo_fact_001: 'Trivia: Shaking Palsy',
  demo_fact_002: 'Trivia: Chinese Zodiac',
  demo_math_001: 'Math: Magic Cards',
  demo_math_002: 'Math: Attic Wages',
  demo_doc_001: 'Doc QA: Brownlee',
  demo_risk_001: 'High Risk: Peanut Allergy',
}

function formatTier(tier) {
  const labels = {
    small: 'GPT-OSS 20B',
    large_fallback: 'GPT-OSS 120B',
    medium: 'Gemini 2.5 Flash',
    large: 'Qwen 3.8 27B',
  }
  return labels[tier] || tier
}

function formatStopReason(reason) {
  const labels = {
    confidence_met: 'Confidence Met',
    budget_exhausted: 'Budget Cap Reached',
    no_higher_tier: 'No Higher Tier',
    max_escalations: 'Max Escalations',
  }
  return labels[reason] || reason
}

function cn(...classes) {
  return classes.filter(Boolean).join(' ')
}

function Header({ healthy }) {
  return (
    <header className="border-b border-[#27272A] bg-[#09090B]">
      <div className="mx-auto flex max-w-[1500px] flex-col gap-5 px-6 py-5 lg:flex-row lg:items-center lg:justify-between">
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-lg border border-[#BEF264]/60 bg-[rgba(190,242,100,0.10)] text-[#BEF264] shadow-[0_0_24px_rgba(190,242,100,.12)]">
            <Cpu size={20} />
          </div>
          <h1 className="text-lg font-semibold tracking-tight text-[#FAFAFA]">
            NeuroRoute <span className="text-zinc-600">—</span>{' '}
            <span className="font-medium text-zinc-400">Self-Optimizing AI Inference Gateway</span>
          </h1>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <div className="flex items-center gap-2 rounded-lg border border-[#BEF264]/50 bg-[rgba(190,242,100,0.10)] px-3 py-2">
            <span className={cn('h-2 w-2 rounded-full', healthy ? 'bg-[#BEF264] shadow-[0_0_10px_#BEF264]' : 'bg-rose-400')} />
            <span className="text-xs font-medium text-[#BEF264]">{healthy ? 'Backend Live' : 'Backend Offline'}</span>
          </div>
          {[
            ['87.5%', 'HELD-OUT ACCURACY'],
            ['73.4%', 'COST SAVED VS ORACLE'],
            ['0.50', 'OPTIMAL THRESHOLD'],
          ].map(([value, label]) => (
            <div key={label} className="rounded-lg border border-[#27272A] bg-[#09090B] px-4 py-2 text-right">
              <div className="font-telemetry text-xl font-bold text-[#BEF264]">{value}</div>
              <div className="text-[10px] uppercase tracking-wider text-zinc-400">{label}</div>
            </div>
          ))}
        </div>
      </div>
    </header>
  )
}

function TabButton({ active, icon: Icon, label, onClick }) {
  return (
    <button
      onClick={onClick}
      className={cn(
        'flex items-center gap-2 rounded-lg border px-4 py-2.5 text-sm font-medium transition',
        active
          ? 'border-[#BEF264] bg-[#BEF264] font-bold text-[#09090B]'
          : 'border-[#27272A] bg-[#111114] text-zinc-400 hover:border-[#3F3F46] hover:text-[#FAFAFA]',
      )}
    >
      <Icon size={16} />
      {label}
    </button>
  )
}

function ExecutionPathway({ result }) {
  if (!result) return null
  const nodes = result.plan_nodes || []
  const steps = result.steps || []
  const findStep = (node) => steps.find((step) => step.node === node)
  const estimateStep = findStep('estimate')
  const cards = [{
    label: 'Estimate',
    detail: result.estimate?.query_type || 'query',
    latency: estimateStep?.latency_s,
    cost: estimateStep?.cost_usd,
  }]
  if (nodes.some((node) => node === 'retrieve')) {
    const step = findStep('retrieve')
    cards.push({ label: 'Retrieve', detail: 'Top 3 docs', latency: step?.latency_s, cost: step?.cost_usd })
  }
  if (nodes.some((node) => node === 'calculator')) {
    const step = findStep('calculator')
    cards.push({ label: 'Calculator', detail: 'Arithmetic tool', latency: step?.latency_s, cost: step?.cost_usd })
  }
  if (result.tiers_used?.length) {
    const llmSteps = steps.filter((step) => step.node === 'llm' || step.node === 'verify')
    cards.push({
      label: 'Model Tier',
      detail: result.tiers_used.map(formatTier).join(' → '),
      latency: llmSteps.reduce((sum, step) => sum + (step.latency_s || 0), 0),
      cost: llmSteps.reduce((sum, step) => sum + (step.cost_usd || 0), 0),
    })
  }
  cards.push({
    label: 'Confidence Check',
    detail: `${Math.round((result.confidence || 0) * 100)}%`,
    latency: 0,
    cost: 0,
  })
  if (result.escalated) {
    const escalationSteps = steps.filter((step) => String(step.node).startsWith('escalate'))
    cards.push({
      label: 'Escalate',
      detail: 'Higher tier retry',
      latency: escalationSteps.reduce((sum, step) => sum + (step.latency_s || 0), 0),
      cost: escalationSteps.reduce((sum, step) => sum + (step.cost_usd || 0), 0),
    })
  }

  const stageTone = (label) => {
    if (label === 'Confidence Check') return {
      header: 'bg-[#FBBF24] text-[#09090B]',
      border: 'border-[#FBBF24]',
    }
    if (label === 'Escalate') return {
      header: 'bg-[#FB923C] text-[#09090B]',
      border: 'border-[#FB923C]',
    }
    return {
      header: 'bg-[#BEF264] text-[#09090B]',
      border: 'border-[#BEF264]',
    }
  }

  return (
    <div className="bg-dot-grid overflow-x-auto rounded-lg border border-[#27272A] p-5">
      <div className="mb-4 flex items-center justify-between">
        <h3 className="font-telemetry text-sm font-semibold uppercase text-[#FAFAFA]">Visual Execution Pathway</h3>
        <span className="font-telemetry text-xs text-zinc-500">{cards.length} pipeline stages</span>
      </div>
      <div className="flex min-w-max items-stretch">
        {cards.map((card, index) => (
          <div key={`${card.label}-${index}`} className="flex items-stretch">
            <div className={cn('flex h-full w-40 flex-col overflow-hidden rounded-lg border bg-[#0D0D10]', stageTone(card.label).border)}>
              <div className={cn('flex items-center justify-between px-3 py-2', stageTone(card.label).header)}>
                <span className="font-telemetry text-xs font-bold">[{card.label}]</span>
                {index === cards.length - 1
                  ? <CheckCircle2 size={14} />
                  : <Zap size={13} />}
              </div>
              <div className="flex flex-1 flex-col p-3">
                <div className="min-h-8 text-xs leading-5 text-zinc-300">{card.detail}</div>
                <div className="mt-auto flex flex-wrap gap-2 border-t border-[#27272A] pt-2 font-telemetry text-[10px] text-zinc-400">
                  <span>{Math.round((card.latency || 0) * 1000)} ms</span>
                  <span>·</span>
                  <span>${(card.cost || 0).toFixed(6)}</span>
                </div>
              </div>
            </div>
            {index < cards.length - 1 && <ArrowRight size={16} className="mx-2 self-center text-[#BEF264]" />}
          </div>
        ))}
      </div>
    </div>
  )
}

function LiveRouter() {
  const [demos, setDemos] = useState([])
  const [query, setQuery] = useState('')
  const [threshold, setThreshold] = useState(0.50)
  const [loading, setLoading] = useState(false)
  const [comparing, setComparing] = useState(false)
  const [error, setError] = useState('')
  const [result, setResult] = useState(null)
  const [comparison, setComparison] = useState(null)

  useEffect(() => {
    fetch('/api/demo-queries')
      .then((response) => response.json())
      .then(setDemos)
      .catch(() => setDemos([]))
  }, [])

  async function submit(event) {
    event.preventDefault()
    if (!query.trim()) return
    setLoading(true)
    setError('')
    try {
      const response = await fetch('/api/route', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query, conf_threshold: threshold, use_llm_judge: false }),
      })
      if (!response.ok) throw new Error(`Route request failed (${response.status})`)
      setResult(await response.json())
    } catch (caught) {
      setError(caught.message)
      setResult(null)
    } finally {
      setLoading(false)
    }
  }

  async function compare() {
    if (!query.trim()) return
    setComparing(true)
    setError('')
    try {
      const response = await fetch('/api/compare', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query, conf_threshold: threshold }),
      })
      if (!response.ok) throw new Error(`Compare request failed (${response.status})`)
      setComparison(await response.json())
    } catch (caught) {
      setError(caught.message)
      setComparison(null)
    } finally {
      setComparing(false)
    }
  }

  return (
    <div className="grid gap-5 xl:grid-cols-[380px_minmax(0,1fr)]">
      <aside className="rounded-lg border border-[#27272A] bg-[#111114] p-5">
        <div className="mb-4 flex items-center gap-2">
          <Search size={16} className="text-[#BEF264]" />
          <h2 className="font-telemetry text-sm font-semibold uppercase text-[#FAFAFA]">Route Playground</h2>
        </div>
        <form onSubmit={submit}>
          <label className="mb-2 block font-telemetry text-xs uppercase text-zinc-400">Query</label>
          <textarea
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            rows={6}
            maxLength={2000}
            placeholder="Ask NeuroRoute anything..."
            className="w-full resize-none rounded-lg border border-[#27272A] bg-[#09090B] px-4 py-3 text-sm leading-6 text-[#FAFAFA] outline-none placeholder:text-zinc-600 focus:border-[#BEF264]"
          />
          <div className="mt-4">
            <div className="mb-2 flex justify-between text-xs">
            <span className="font-telemetry text-zinc-400">Confidence threshold</span>
            <span className="font-telemetry text-[#BEF264]">{threshold.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min="0.50"
              max="0.95"
              step="0.05"
              value={threshold}
              onChange={(event) => setThreshold(Number(event.target.value))}
              className="w-full"
            />
          </div>
          <div className="mt-5 grid grid-cols-2 gap-2">
            <button
              type="submit"
              disabled={loading || !query.trim()}
              className="font-telemetry flex items-center justify-center gap-2 rounded-lg bg-[#BEF264] px-3 py-3 text-xs font-bold uppercase text-[#09090B] transition hover:bg-[#D9F99D] disabled:cursor-not-allowed disabled:opacity-50"
            >
              {loading ? <RefreshCw size={16} className="animate-spin" /> : <Send size={16} />}
              Run Query
            </button>
            <button
              type="button"
              onClick={compare}
              disabled={comparing || !query.trim()}
              className="font-telemetry flex items-center justify-center gap-2 rounded-lg border border-[#3F3F46] bg-[#18181B] px-3 py-3 text-xs font-semibold uppercase text-[#E4E4E7] transition hover:border-[#BEF264] disabled:cursor-not-allowed disabled:opacity-50"
            >
              {comparing ? <RefreshCw size={16} className="animate-spin" /> : <BarChart3 size={16} />}
              Compare vs. Large
            </button>
          </div>
        </form>
        <div className="mt-5">
          <div className="mb-2 font-telemetry text-xs uppercase text-zinc-500">Presets</div>
          <div className="flex flex-wrap gap-2">
            {demos.map((item) => (
              <button
                key={item.id}
                type="button"
                onClick={() => setQuery(item.query)}
                className="rounded-lg border border-[#27272A] bg-[#18181B] px-3 py-1.5 text-left text-[11px] text-zinc-300 transition hover:border-[#BEF264] hover:text-[#BEF264]"
                title={item.category}
              >
                {presetLabels[item.id] || item.category.replace('_', ' ')}
              </button>
            ))}
          </div>
        </div>
      </aside>

      <main className="min-w-0 space-y-5">
        {error && (
          <div className="rounded-lg border border-rose-400/30 bg-rose-400/10 px-4 py-3 text-sm text-rose-200">{error}</div>
        )}
        {!result && (
          <div className="flex min-h-[410px] items-center justify-center rounded-lg border border-dashed border-[#3F3F46] bg-[#111114]">
            <div className="text-center">
              <Route size={28} className="mx-auto mb-3 text-zinc-600" />
              <p className="text-sm text-zinc-500">Submit a query to inspect its execution pathway.</p>
            </div>
          </div>
        )}
        {result && (
          <>
            <ExecutionPathway result={result} />
            {result.escalated && (
              <div className="flex items-center gap-3 rounded-lg border border-[#FB923C]/50 bg-[#FB923C]/10 px-4 py-3 text-sm text-[#FDBA74]">
                <AlertTriangle size={17} />
                Automatic escalation fired during routing.
              </div>
            )}
            <div className="grid gap-5 lg:grid-cols-2">
              <section className="rounded-lg border border-[#27272A] bg-[#111114] p-5">
                <h3 className="font-telemetry mb-4 text-sm font-semibold uppercase text-[#FAFAFA]">Decision &amp; Confidence</h3>
                <p className="mb-5 text-sm leading-6 text-zinc-400">{result.reason}</p>
                <div className="mb-2 flex items-center justify-between text-xs">
                  <span className="text-zinc-500">Confidence</span>
                  <span className="font-telemetry font-semibold text-[#BEF264]">{Math.round(result.confidence * 100)}%</span>
                </div>
                <div className="h-2 overflow-hidden rounded-full bg-[#27272A]">
                  <div
                    className="h-full rounded-full bg-[#BEF264]"
                    style={{ width: `${Math.round(result.confidence * 100)}%` }}
                  />
                </div>
                <div className="mt-4">
                  <span className="rounded-md border border-[#FBBF24]/30 bg-[#FBBF24]/10 px-3 py-1 text-xs text-[#FBBF24]">
                    {formatStopReason(result.stop_reason)}
                  </span>
                </div>
              </section>
              <section className="rounded-lg border border-[#27272A] bg-[#111114] p-5">
                <div className="mb-4 flex items-center justify-between">
                  <h3 className="font-telemetry text-sm font-semibold uppercase text-[#FAFAFA]">Final Answer</h3>
                  <CheckCircle2 size={16} className="text-[#BEF264]" />
                </div>
                <p className="min-h-20 whitespace-pre-wrap text-base leading-7 text-zinc-100">{result.answer_text}</p>
                <div className="font-telemetry mt-5 flex gap-3 border-t border-[#27272A] pt-4 text-xs text-zinc-500">
                  <span className="flex items-center gap-1"><Clock3 size={13} /> {result.total_latency_s.toFixed(3)} s</span>
                  <span>${result.total_cost_usd.toFixed(6)}</span>
                </div>
              </section>
            </div>
          </>
        )}
        {comparison && (
          <section className="rounded-lg border border-[#27272A] bg-[#111114] p-5">
            <h3 className="font-telemetry mb-4 text-sm font-semibold uppercase text-[#FAFAFA]">Adaptive vs. Fixed-Large Comparison</h3>
            <div className="grid gap-4 lg:grid-cols-2">
              {[
                ['NeuroRoute Adaptive', comparison.neuroroute],
                ['Always-Large Fixed', {
                  plan_nodes: ['llm:large'],
                  answer_text: comparison.always_large.text,
                  total_latency_s: comparison.always_large.latency_s,
                  total_cost_usd: comparison.always_large.cost_usd,
                }],
              ].map(([title, value]) => (
                <div key={title} className="rounded-lg border border-[#27272A] bg-[#09090B] p-4">
                  <div className="mb-3 flex items-center justify-between">
                    <span className="text-sm font-semibold text-[#BEF264]">{title}</span>
                    <span className="font-telemetry text-xs text-zinc-500">{(value.plan_nodes || []).join(' → ')}</span>
                  </div>
                  <p className="min-h-20 whitespace-pre-wrap text-sm leading-6 text-zinc-200">{value.answer_text}</p>
                  <div className="font-telemetry mt-4 flex gap-4 border-t border-[#27272A] pt-3 text-xs text-zinc-500">
                    <span>{Number(value.total_latency_s).toFixed(3)} s</span>
                    <span>${Number(value.total_cost_usd).toFixed(6)}</span>
                  </div>
                </div>
              ))}
            </div>
          </section>
        )}
      </main>
    </div>
  )
}

function AccuracyBar({ label, value, cost = false }) {
  const width = cost ? `${Math.min(100, value * 2500)}%` : `${value}%`
  return (
    <div>
      <div className="mb-1.5 flex justify-between text-xs">
        <span className="truncate text-zinc-400">{label}</span>
        <span className="font-telemetry ml-3 text-zinc-200">{cost ? `$${value.toFixed(6)}` : `${value.toFixed(1)}%`}</span>
      </div>
      <div className="h-2 rounded-full bg-[#27272A]">
        <div className={cn('h-full rounded-full', label === 'neuroroute' ? 'bg-[#BEF264]' : 'bg-zinc-600')} style={{ width }} />
      </div>
    </div>
  )
}

function BenchmarkAnalytics() {
  const [data, setData] = useState(null)
  useEffect(() => {
    fetch('/api/benchmarks')
      .then((response) => response.json())
      .then(setData)
      .catch(() => setData(null))
  }, [])

  if (!data) {
    return <div className="rounded-lg border border-[#27272A] bg-[#111114] p-8 text-sm text-zinc-500">Loading benchmark analytics...</div>
  }

  const rows = data.heldout_comparison || []
  const neuro = data.heldout_neuroroute
  const sweep = data.tuning_sweep || []

  return (
    <div className="space-y-5">
      <div className="grid gap-4 md:grid-cols-4">
        {[
          ['Easy Fact', neuro.by_category.easy_fact.accuracy_pct],
          ['Math', neuro.by_category.math.accuracy_pct],
          ['Doc QA', neuro.by_category.doc_qa.accuracy_pct],
          ['High Risk', neuro.by_category.high_risk.accuracy_pct],
        ].map(([label, value]) => (
          <div key={label} className="rounded-lg border border-[#27272A] bg-[#111114] p-5">
            <div className="font-telemetry text-xs uppercase tracking-wider text-zinc-400">{label}</div>
            <div className="font-telemetry mt-2 text-2xl font-bold text-[#BEF264]">{value.toFixed(1)}%</div>
          </div>
        ))}
      </div>
      <section className="overflow-hidden rounded-lg border border-[#27272A] bg-[#111114]">
        <div className="border-b border-[#27272A] px-5 py-4">
          <h3 className="font-telemetry text-sm font-semibold uppercase text-[#FAFAFA]">40-Question Held-Out Comparison</h3>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead className="bg-[#0D0D10] font-telemetry text-xs uppercase tracking-wider text-zinc-500">
              <tr>
                <th className="px-5 py-3">Pipeline</th>
                <th className="px-5 py-3">Overall</th>
                <th className="px-5 py-3">Easy Fact</th>
                <th className="px-5 py-3">Math</th>
                <th className="px-5 py-3">Doc QA</th>
                <th className="px-5 py-3">High Risk</th>
                <th className="px-5 py-3">Avg Latency</th>
                <th className="px-5 py-3">Total Cost</th>
                <th className="px-5 py-3">Escalation</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((row) => (
                <tr key={row.name} className={cn('border-t border-[#27272A]', row.name === 'neuroroute' && 'bg-[#BEF264]/[0.08]')}>
                  <td className={cn('px-5 py-3 font-telemetry font-medium', row.name === 'neuroroute' ? 'text-[#BEF264]' : 'text-zinc-300')}>
                    {row.name === 'always_everything' ? 'always_everything (oracle)' : row.name}
                  </td>
                  <td className="font-telemetry px-5 py-3 text-[#FAFAFA]">{row.accuracy_pct.toFixed(1)}%</td>
                  <td className="font-telemetry px-5 py-3 text-zinc-400">{row.by_category.easy_fact.accuracy_pct.toFixed(1)}%</td>
                  <td className="font-telemetry px-5 py-3 text-zinc-400">{row.by_category.math.accuracy_pct.toFixed(1)}%</td>
                  <td className="font-telemetry px-5 py-3 text-zinc-400">{row.by_category.doc_qa.accuracy_pct.toFixed(1)}%</td>
                  <td className="font-telemetry px-5 py-3 text-zinc-400">{row.by_category.high_risk.accuracy_pct.toFixed(1)}%</td>
                  <td className="font-telemetry px-5 py-3 text-zinc-400">{row.avg_latency_s.toFixed(3)}s</td>
                  <td className="font-telemetry px-5 py-3 text-zinc-400">${row.total_cost_usd.toFixed(6)}</td>
                  <td className="font-telemetry px-5 py-3 text-zinc-400">{row.escalation_rate_pct.toFixed(1)}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
      <section className="rounded-lg border border-[#27272A] bg-[#111114] p-5">
        <h3 className="font-telemetry mb-4 text-sm font-semibold uppercase text-[#FAFAFA]">60-Question Tuning Sweep</h3>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead className="bg-[#0D0D10] font-telemetry text-xs uppercase tracking-wider text-zinc-500">
              <tr>
                <th className="px-4 py-2">Threshold</th>
                <th className="px-4 py-2">Accuracy</th>
                <th className="px-4 py-2">Cost</th>
                <th className="px-4 py-2">Avg Latency</th>
                <th className="px-4 py-2">Escalation</th>
                <th className="px-4 py-2">Utility</th>
              </tr>
            </thead>
            <tbody>
              {sweep.map((row) => (
                <tr key={row.conf_threshold} className={cn('border-t border-[#27272A]', row.conf_threshold === data.best_threshold && 'bg-[#BEF264]/[0.08]')}>
                  <td className="font-telemetry px-4 py-2 text-[#BEF264]">t = {row.conf_threshold.toFixed(2)}</td>
                  <td className="font-telemetry px-4 py-2 text-[#FAFAFA]">{row.accuracy_pct.toFixed(1)}%</td>
                  <td className="font-telemetry px-4 py-2 text-zinc-400">${row.total_cost_usd.toFixed(6)}</td>
                  <td className="font-telemetry px-4 py-2 text-zinc-400">{row.avg_latency_s.toFixed(3)}s</td>
                  <td className="font-telemetry px-4 py-2 text-zinc-400">{row.escalation_rate_pct.toFixed(1)}%</td>
                  <td className="font-telemetry px-4 py-2 text-zinc-400">{row.utility.toFixed(3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
      <div className="grid gap-5 md:grid-cols-2">
        {[
          ['cost_vs_accuracy.png', 'Cost vs Accuracy'],
          ['path_distribution.png', 'Path Distribution'],
          ['latency_by_path.png', 'Latency by Path'],
          ['escalation_outcomes.png', 'Escalation Outcomes'],
        ].map(([file, title]) => (
          <figure key={file} className="overflow-hidden rounded-lg border border-[#27272A] bg-[#111114] p-3">
            <img src={`/charts/${file}`} alt={title} className="w-full rounded-lg" />
          </figure>
        ))}
      </div>
      <section className="rounded-lg border border-[#27272A] bg-[#111114] p-5">
        <h3 className="font-telemetry mb-4 text-sm font-semibold uppercase text-[#FAFAFA]">Route Distribution</h3>
        <div className="grid gap-3 md:grid-cols-2">
          {Object.entries(data.route_distribution || {}).map(([route, count]) => (
            <div key={route} className="flex items-center justify-between rounded-lg border border-[#27272A] bg-[#09090B] px-4 py-3">
              <span className="font-telemetry text-xs text-zinc-400">{route}</span>
              <span className="font-telemetry text-sm font-semibold text-[#BEF264]">{count}</span>
            </div>
          ))}
        </div>
      </section>
    </div>
  )
}

function RequestLogs() {
  const [logs, setLogs] = useState([])
  const [loading, setLoading] = useState(false)
  async function loadLogs() {
    setLoading(true)
    try {
      const response = await fetch('/api/logs')
      setLogs(await response.json())
    } finally {
      setLoading(false)
    }
  }
  useEffect(() => { loadLogs() }, [])

  return (
    <section className="overflow-hidden rounded-lg border border-[#27272A] bg-[#111114]">
      <div className="flex items-center justify-between border-b border-[#27272A] px-5 py-4">
        <div>
          <h3 className="font-telemetry text-sm font-semibold uppercase text-[#FAFAFA]">Live SQLite Request Logs</h3>
          <p className="mt-1 text-xs text-zinc-500">Most recent routed requests</p>
        </div>
        <button onClick={loadLogs} className="flex items-center gap-2 rounded-lg border border-[#27272A] bg-[#18181B] px-3 py-2 text-xs text-zinc-300 hover:border-[#BEF264]">
          <RefreshCw size={14} className={loading ? 'animate-spin' : ''} />
          Refresh
        </button>
      </div>
      <div className="overflow-x-auto">
        <table className="w-full text-left text-sm">
          <thead className="bg-[#0D0D10] font-telemetry text-xs uppercase tracking-wider text-zinc-500">
            <tr>
              <th className="px-5 py-3">Timestamp</th>
              <th className="px-5 py-3">Query</th>
              <th className="px-5 py-3">Plan</th>
              <th className="px-5 py-3">Confidence</th>
              <th className="px-5 py-3">Escalated</th>
              <th className="px-5 py-3">Latency</th>
              <th className="px-5 py-3">Cost</th>
            </tr>
          </thead>
          <tbody>
            {logs.map((log) => (
              <tr key={log.id} className="border-t border-[#27272A] font-telemetry">
                <td className="whitespace-nowrap px-5 py-3 text-xs text-zinc-500">{new Date(log.created_at).toLocaleString()}</td>
                <td className="max-w-[360px] px-5 py-3 text-zinc-300">{log.query}</td>
                <td className="px-5 py-3 text-xs text-[#BEF264]">{(log.plan_nodes || []).join(' → ')}</td>
                <td className="px-5 py-3 text-zinc-300">{Math.round(log.confidence * 100)}%</td>
                <td className="px-5 py-3">
                  <span className={cn('rounded-md px-2 py-1 text-xs', log.escalated ? 'bg-[#FB923C]/10 text-[#FB923C]' : 'bg-[#BEF264]/10 text-[#BEF264]')}>
                    {log.escalated ? 'Yes' : 'No'}
                  </span>
                </td>
                <td className="px-5 py-3 text-zinc-400">{log.total_latency_s.toFixed(3)}s</td>
                <td className="px-5 py-3 text-zinc-400">${log.total_cost_usd.toFixed(6)}</td>
              </tr>
            ))}
            {!logs.length && (
              <tr><td colSpan={7} className="px-5 py-10 text-center text-sm text-zinc-500">No routed requests logged yet.</td></tr>
            )}
          </tbody>
        </table>
      </div>
    </section>
  )
}

export default function App() {
  const [tab, setTab] = useState('router')
  const [healthy, setHealthy] = useState(false)
  useEffect(() => {
    fetch('/api/health')
      .then((response) => setHealthy(response.ok))
      .catch(() => setHealthy(false))
  }, [])

  return (
    <div className="min-h-screen bg-[#09090B] text-[#FAFAFA]">
      <Header healthy={healthy} />
      <nav className="border-b border-[#27272A] bg-[#09090B]">
        <div className="mx-auto flex max-w-[1500px] gap-2 px-6 py-3">
          <TabButton active={tab === 'router'} icon={Sparkles} label="Live Router" onClick={() => setTab('router')} />
          <TabButton active={tab === 'benchmark'} icon={BarChart3} label="Benchmark Analytics" onClick={() => setTab('benchmark')} />
          <TabButton active={tab === 'logs'} icon={TableProperties} label="Request Logs" onClick={() => setTab('logs')} />
        </div>
      </nav>
      <main className="mx-auto max-w-[1500px] px-6 py-6">
        {tab === 'router' && <LiveRouter />}
        {tab === 'benchmark' && <BenchmarkAnalytics />}
        {tab === 'logs' && <RequestLogs />}
      </main>
    </div>
  )
}
