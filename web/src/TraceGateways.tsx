import { useEffect, useState } from "react";
import { api } from "./api";

const root = "/trace-gateway";
type Config = { client: string; session_id: string; upstream_port: number; port: number };
type Status = { running: boolean; config: Config | null; endpoint: string | null };

export function TraceGateways({ allowExecution, onChange }: { allowExecution: boolean; onChange: () => void }) {
    const [state, setState] = useState<Status | null>(null);
    const [form, setForm] = useState<Config>({client: "codex", session_id: "", upstream_port: 8000, port: 4319});
    const [busy, setBusy] = useState(false);
    const [error, setError] = useState("");
    useEffect(() => {
        let current = true;
        api<Status>(root).then(s => {
            if (current) { setState(s); if (s.config) setForm(s.config); }
        }).catch(e => { if (current) setError(e.message); });
        return () => { current = false; };
    }, []);
    async function change(method: "DELETE" | "PUT" | "POST") {
        setBusy(true); setError("");
        try {
            setState(await api<Status>(method === "POST" ? root + "/restart" : root, method === "PUT" ? form : undefined, method));
            onChange();
        } catch (e) {
            setError((e as Error).message);
            try { setState(await api<Status>(root)); } catch { setState(null); }
        } finally { setBusy(false); }
    }
    const locked = busy || !allowExecution || !state || state.running;
    return <section className="card"><h2>Live capture</h2>
        <p>Capture one conversation from a local model server. Only requests you send to this listener are saved.</p>
        {!allowExecution && <p>Start the workspace with <code>--allow-local-execution</code> to enable capture.</p>}
        {error && <p role="alert" className="notice error">{error}</p>}
        <form onSubmit={e => { e.preventDefault(); void change("PUT"); }}>
            <div className="form-grid"><label>Client<select disabled={locked} value={form.client} onChange={e => setForm({...form, client:e.target.value})}>
                {["Codex", "Claude", "Hermes", "OpenCode", "Pi"].map(name => <option key={name} value={name.toLowerCase()}>{name}</option>)}</select></label>
                <label>Capture session ID<input required disabled={locked} maxLength={128} value={form.session_id}
                    onChange={e => setForm({...form, session_id:e.target.value})} /></label>
                {(["upstream_port", "port"] as const).map(key => <label key={key}>{key === "port" ? "Listener port" : "Upstream port"}
                    <input type="number" min={1} max={65535} required disabled={locked} value={form[key] || ""}
                        onChange={e => setForm({...form, [key]:Number(e.target.value)})} /></label>)}</div>
            {!state?.running && <button className="button secondary" disabled={locked || !form.session_id.trim()}>Enable capture</button>}
        </form>
        {state?.running && <><p role="status">Listening at <code>{state.endpoint}</code></p>
            <p>Point this client session at the listener. Completed captures are registered for training.</p>
            <button className="button secondary" disabled={busy} onClick={() => void change("DELETE")}>Stop capture</button>{" "}
            <button className="button secondary" disabled={busy} onClick={() => void change("POST")}>Restart listener</button></>}
    </section>;
}
