import { useEffect, useState } from "react";
import { TraceDelivery, type Delivery } from "./TraceDelivery";
import { TraceGateways } from "./TraceGateways";
import { TraceOptions, type BatchOptions } from "./TraceOptions";
import { api } from "./api";

const sourceKinds = { codex: "Codex", claude: "Claude", pi: "Pi", hermes: "Hermes", transcript: "Message transcript", langfuse: "Langfuse", otel: "OpenTelemetry", calls: "Model calls (JSON / JSONL)" };
type Recipe = { name: string; description: string; requires_base_draft: boolean; defaults?: BatchOptions };
type Kind = keyof typeof sourceKinds;
type Schedule = { enabled: boolean; interval_minutes: number; recipe: string; base_draft?: string | null; options?: BatchOptions };
type Run = Delivery & { id: string; status: string; started_at: number | null; finished_at: number | null;
    error: string | null; call_count: number | null; output: unknown; checkpoint?: string; sessions?: Record<string, number>; metrics?: {optimizer_steps?: number; train_loss?: number; eval_loss?: number} };
type Snapshot = { recipes: Recipe[]; sources: { id: string; kind: Kind; path: string; contributor?: string; managed?: boolean; project_cwd?: string; recent_sessions?: number }[]; schedule: Schedule; runs: Run[]; next_run_at: number | null };
const root = "/trace-training";
const time = (seconds: number | null) => seconds == null ? "—" : new Date(seconds * 1000).toLocaleString();
function ConnectionSetup({ kind }: { kind: Kind }) {
    return kind === "otel" ? <p className="muted">Send OTLP traces to <code>{window.location.origin}/v1/traces</code> or logs to <code>{window.location.origin}/v1/logs</code>.
        {" "}Set <code>DRAFTFIT_PRODUCER_TOKEN</code> on the workspace server and send its value as a Bearer token in the producer’s Authorization header.</p>
        : <p className="muted">Set <code>LANGFUSE_BASE_URL</code>, <code>LANGFUSE_PUBLIC_KEY</code> and <code>LANGFUSE_SECRET_KEY</code> in the workspace server environment.
            Draftfit pulls traces into the local spool before each batch.</p>;
}
const active = (run: Run) => ["queued", "running", "cancelling"].includes(run.status);

export function TraceTraining({ allowExecution }: { allowExecution: boolean }) {
    const [data, setData] = useState<Snapshot | null>(null);
    const [version, refresh] = useState(0);
    const [busy, setBusy] = useState(false);
    const [error, setError] = useState("");
    const [loadError, setLoadError] = useState("");
    const [kind, setKind] = useState<Kind>("codex");
    const [managed, setManaged] = useState(false);
    const supportsManaged = kind === "otel" || kind === "langfuse";
    const [path, setPath] = useState("");
    const [fieldMap, setFieldMap] = useState("");
    const [contributor, setContributor] = useState("");
    const [watch, setWatch] = useState(false);
    const projectWatch = kind === "codex" && watch;
    const [draft, setDraft] = useState<Schedule | null>(null);
    useEffect(() => {
        if (busy) return;
        let disposed = false;
        let timer: number;
        async function load() {
            try {
                const value = await api<Snapshot>(root);
                if (disposed) return;
                setData(value); setLoadError("");
                if (value.schedule.enabled || value.runs.some(active)) timer = window.setTimeout(load, 5000);
            } catch (err) { if (!disposed) setLoadError(err instanceof Error ? err.message : String(err)); }
        }
        void load();
        return () => { disposed = true; window.clearTimeout(timer); };
    }, [version, busy]);

    async function change(work: () => Promise<void>) {
        setBusy(true); setError("");
        try { await work(); }
        catch (err) { setError(err instanceof Error ? err.message : String(err)); }
        finally { refresh(v => v + 1); setBusy(false); }
    }
    const schedule = draft ?? data?.schedule;
    const recipeInfo = data?.recipes.find(r => r.name === schedule?.recipe);
    return <div className="trace-training">
        {(error || loadError) && <div className="notice error" role="alert">{error || loadError}</div>}
        <section className="card"><div className="trace-heading"><h2>Trace sources</h2>
            <button className="button secondary" disabled={busy} onClick={() => refresh(v => v + 1)}>Refresh</button></div>
            {!data ? <p>{loadError ? "Trace sources could not be loaded." : "Loading trace sources…"}</p> : <>
                {data.sources.length ? <ul className="trace-sources">{data.sources.map(source =>
                    <li key={source.id}><div><strong>{sourceKinds[source.kind]}</strong>{source.managed && <small> · Managed connection</small>}
                        {source.contributor && <small> · Contributor: {source.contributor}</small>}
                        {source.managed && <div>Local spool path</div>}<code>{source.project_cwd ?? source.path}</code>{source.project_cwd && <small>Watching the {source.recent_sessions} most recent Codex sessions in this project.</small>}
                        {source.managed && <details><summary>Connection setup</summary><ConnectionSetup kind={source.kind} /></details>}</div>
                        <button className="button secondary" disabled={busy} aria-label={`Remove ${source.path}`}
                            onClick={() => void change(async () => { await api(root + "/sources/" + encodeURIComponent(source.id), undefined, "DELETE"); })}>Remove</button></li>
                )}</ul> : <p>No sources yet. Add a local trace path to get started.</p>}
                <form onSubmit={e => { e.preventDefault(); void change(async () => {
                    const source = projectWatch ? {kind, project_cwd: path.trim(), recent_sessions: 4} : managed ? { kind, managed: true } : { kind, path: path.trim() };
                    let fields = {};
                    if (kind === "calls" && fieldMap.trim()) {
                        try {
                            const map = JSON.parse(fieldMap);
                            if (!map || typeof map !== "object" || Array.isArray(map)) throw new Error();
                            fields = {field_map: fieldMap};
                        } catch { throw new Error("Enter a JSON object of field paths or leave the map blank."); }
                    }
                    await api(root + "/sources", {...source, ...fields, ...(contributor ? {contributor} : {})});
                    setFieldMap("");
                    setPath(""); setContributor("");
                }); }}><div className="form-grid">
                    {kind === "codex" && <label className="trace-toggle"><input type="checkbox" checked={watch}
                        onChange={e => { setWatch(e.target.checked); setPath(""); }} />Watch recent sessions for a project</label>}
                    <label>Source type<select value={kind} disabled={busy} onChange={e => { setKind(e.target.value as Kind); setManaged(false); setFieldMap(""); }}>
                        {Object.entries(sourceKinds).map(([key, label]) => <option key={key} value={key}>{label}</option>)}</select></label>
                    {supportsManaged && <label>Connection<select value={managed ? "managed" : "local"} disabled={busy}
                        onChange={e => setManaged(e.target.value === "managed")}>
                        <option value="local">Local file or folder</option><option value="managed">Managed connection</option></select></label>}
                    {managed ? <div className="full"><ConnectionSetup kind={kind} /></div> : <label>{projectWatch ? "Project directory" : "Local trace path"}<input required value={path} disabled={busy} onChange={e => setPath(e.target.value)} /></label>}
                    {kind === "calls" && <div className="full"><label>Field map (optional)
                        <textarea rows={3} disabled={busy} value={fieldMap} onChange={e => setFieldMap(e.target.value)}
                            aria-describedby="trace-map-help" placeholder={'{"session_id":"session","call_id":"id","messages":"request.messages","response":"answer"}'} />
                    </label><small id="trace-map-help">One call per record. Map session_id, call_id, messages and response to JSON paths when names differ.</small></div>}
                    <label>Contributor ID (optional)<input value={contributor} disabled={busy} maxLength={64} pattern="[A-Za-z0-9_.\-]+" aria-describedby="contributor-help" onChange={e => setContributor(e.target.value)} /></label>
                    <p id="contributor-help" className="muted">For team training, give each person a separate folder and a stable ID. This keeps identical session IDs apart.</p>
                </div>
                    <button className="button secondary" disabled={busy || (!managed && !path.trim())}>Add source</button></form>
            </>}
        </section>
        <TraceGateways allowExecution={allowExecution} onChange={() => refresh(v => v + 1)} />
        {data && schedule && <>
            <section className="card"><h2>Training schedule</h2>
                <p>{data.schedule.enabled ? `Next run: ${time(data.next_run_at)}` : "Automatic runs are off."}</p>
                <form onSubmit={e => { e.preventDefault(); void change(async () => {
                    const { enabled, interval_minutes, recipe } = schedule;
                    await api(root + "/schedule", { enabled, interval_minutes, recipe: recipe.trim(), ...(schedule.options && Object.keys(schedule.options).length ? {options: schedule.options} : {}), ...(recipeInfo?.requires_base_draft ? { base_draft: schedule.base_draft?.trim() } : {}) }, "PUT"); setDraft(null);
                }); }}>
                    <label className="trace-toggle"><input type="checkbox" checked={schedule.enabled} disabled={busy || (!schedule.enabled && (!allowExecution || !data.sources.length))}
                        onChange={e => setDraft({ ...schedule, enabled: e.target.checked })} />Enable automatic runs</label>
                    <div className="form-grid"><label>Interval (minutes)<input type="number" min="1" max="525600" step="1" required disabled={busy}
                        value={schedule.interval_minutes || ""} onChange={e => setDraft({ ...schedule, interval_minutes: Number(e.target.value) })} /></label>
                    <div><label>Training recipe<select required aria-describedby="trace-recipe-description" value={schedule.recipe} disabled={busy} onChange={e => setDraft({ ...schedule, recipe: e.target.value, options: {} })}>
                        <option value="">Choose a recipe</option>
                        {[...new Set([...data.recipes.map(r => r.name), data.schedule.recipe].filter(Boolean))].map(recipe =>
                            <option key={recipe} value={recipe}>{recipe}</option>)}</select></label>
                        <small id="trace-recipe-description">{recipeInfo?.defaults && "Recipe defaults: "}{recipeInfo?.description ?? "Choose the recipe for manual and scheduled runs."}</small></div></div>
                    {recipeInfo?.requires_base_draft && <label>Base draft checkpoint directory<input required
                        value={schedule.base_draft ?? ""} onChange={e => setDraft({ ...schedule, base_draft: e.target.value })} /></label>}
                    {recipeInfo?.defaults && <TraceOptions key={recipeInfo.name} defaults={recipeInfo.defaults}
                        values={schedule.options ?? {}} disabled={busy} onChange={options => setDraft({...schedule, options})} />}
                    <button className="button secondary" disabled={busy || !draft || !schedule.recipe.trim()}>Save schedule</button></form>
            </section>
            <section className="card"><div className="trace-heading"><h2>Run history</h2>
                <button className="button" disabled={busy || Boolean(draft) || !allowExecution || !data.schedule.recipe.trim() || !data.sources.length || data.runs.some(active)} onClick={() => void change(async () => {
                    await api(root + "/run", undefined, "POST");
                })}>Run now</button></div>
                {!allowExecution ? <p className="muted">Start the workspace with --allow-local-execution to run training.</p> : (!data.sources.length || !data.schedule.recipe.trim()) && <p className="muted">Add a source and save a training recipe to run now.</p>}
                {!data.runs.length ? <p>No trace runs yet.</p> : data.runs.map(run =>
                    <details className="trace-run" key={run.id}><summary>{run.status === "unchanged" ? "Unchanged (duplicate skipped)" : run.status}
                        {" · "}{time(run.started_at)}{" · "}{run.call_count ?? "—"} calls</summary>
                        <dl><dt>Run ID</dt><dd>{run.id}</dd><dt>Finished</dt><dd>{time(run.finished_at)}</dd></dl>
                        {run.metrics?.optimizer_steps != null && <dl><dt>Optimizer steps</dt><dd>{run.metrics.optimizer_steps}</dd>
                            <dt>Training loss</dt><dd>{run.metrics.train_loss?.toFixed(4)}</dd><dt>Validation loss</dt><dd>{run.metrics.eval_loss?.toFixed(4)}</dd>
                            <dt>Sessions</dt><dd>{Object.entries(run.sessions ?? {}).map(([key,value]) => key+": "+value).join(" · ")}</dd></dl>}
                        {run.checkpoint && <p>Checkpoint: <code>{run.checkpoint}</code></p>}
                        <TraceDelivery run={run} />
                        <p><a href={"/api/jobs/" + encodeURIComponent(run.id) + "/log"} target="_blank" rel="noreferrer">Open job log</a></p>
                        {(run.status === "queued" || run.status === "running") && <button className="button secondary" disabled={busy}
                            onClick={() => void change(async () => { await api("/jobs/" + encodeURIComponent(run.id) + "/cancel", undefined, "POST"); })}>Stop this run</button>}
                        {run.error && <p className="notice error">{run.error}</p>}
                        {run.output != null && <pre aria-label="Run output">{typeof run.output === "string" ? run.output : JSON.stringify(run.output, null, 2)}</pre>}
                    </details>)}
            </section>
        </>}
    </div>;
}
