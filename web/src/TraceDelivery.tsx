export type Delivery = {
    serve_command?: string;
    install_command?: string;
    bundle_command?: string;
    recipient_command?: string;
    draft_sha256?: string;
};

function LocalShortcuts({ command }: { command: string }) {
    return <details>
        <summary>Save shortcuts for this draft</summary>
        <p>Use an installed Draftfit environment. Choose a new folder and stop any server on port 8091 before starting this one.</p>
        <pre aria-label="Install shortcuts">{command + "\n./my-draft/serve"}</pre>
        <p>In a second terminal, start a conversation. Enter one message per line and type <code>/exit</code> to finish.</p>
        <pre>{'./my-draft/status\n./my-draft/chat pi'}</pre>
        <p>To ask about one UTF-8 file, stop the server and start <code>./my-draft/serve-read</code>. Recording stays off.</p>
        <pre>{'./my-draft/read pi notes.txt "Summarize these notes."'}</pre>
        <p>To collect new calls, start <code>./my-draft/serve-capture ./new-calls</code> instead. Use a separate ID for each conversation.</p>
        <pre>{'./my-draft/capture-chat pi example-1\ndraftfit trace inspect --source otel ./new-calls/otlp'}</pre>
    </details>;
}

function TeamDraft({ run }: { run: Delivery }) {
    if (!run.bundle_command || !run.recipient_command || !run.draft_sha256) return null;
    return <details>
        <summary>Share the draft with teammates</summary>
        <p>After evaluation, run this outside the training folder. Send only the new <code>team-draft</code> folder. Keep the weights private.</p>
        <pre aria-label="Prepare a team draft">{run.bundle_command}</pre>
        <p>Send this SHA-256 digest separately over a trusted channel. The installer checks the received files against it.</p>
        <pre aria-label="Draft digest">{run.draft_sha256}</pre>
        <p>On the receiving machine, use the same Draftfit build and cached Qwen3-4B target. Choose the device available there.</p>
        <pre aria-label="Install the received draft">{run.recipient_command + "\n./my-draft/serve"}</pre>
        <p>In a second terminal, run <code>./my-draft/chat pi</code>.</p>
    </details>;
}

export function TraceDelivery({ run }: { run: Delivery }) {
    if (!run.serve_command) return null;
    const pin = run.draft_sha256 ? " --expect-draft " + run.draft_sha256 : "";
    return <>
        <p>Start the draft on this machine in a terminal. Recording is off.</p>
        <pre aria-label="Start local draft">{run.serve_command}</pre>
        <p>In a second terminal, replace <code>pi</code> with your installed client: <code>hermes</code>, <code>codex</code>, <code>claude</code> or <code>opencode</code>.</p>
        <pre aria-label="Try the draft">{'draftfit trace ask pi "What is 12 + 7?"' + pin}</pre>
        {run.install_command && <LocalShortcuts command={run.install_command} />}
        <TeamDraft run={run} />
    </>;
}
