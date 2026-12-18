export type Delivery = {
    launch_command?: string;
    evaluate_command?: string;
    serve_command?: string;
    install_command?: string;
    bundle_command?: string;
    recipient_command?: string;
    draft_sha256?: string;
};

function LocalShortcuts({ command }: { command: string }) {
    return <details>
        <summary>Save shortcuts for this draft</summary>
        <p>Choose a new folder. If you change <code>my-draft</code>, change both paths. The chat starts after installation succeeds.</p>
        <pre aria-label="Install shortcuts">{command + " &&\n./my-draft/launch pi"}</pre>
        <p>For a UTF-8 file question, exit the chat, start <code>./my-draft/serve-read</code> and run this in another terminal:</p>
        <pre>{'./my-draft/read pi notes.txt "Summarize these notes."'}</pre>
        <p>To collect a conversation, stop any local server, then use a separate ID for each task.</p>
        <pre>{'./my-draft/launch-capture pi ./new-calls example-1 &&\ndraftfit trace inspect --source otel ./new-calls/otlp'}</pre>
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
        <p>Use a new folder. If <code>my-draft</code> exists, change both paths below.</p>
        <pre aria-label="Install the received draft">{run.recipient_command + " &&\n./my-draft/launch pi"}</pre>
    </details>;
}

export function TraceDelivery({ run }: { run: Delivery }) {
    if (!run.serve_command) return null;
    const pin = run.draft_sha256 ? " --expect-draft " + run.draft_sha256 : "";
    return <>
        {run.evaluate_command ? <details>
            <summary>Compare with the original draft and target</summary>
            <p>Run before deployment with the local server stopped. Check that parity equals requests for every model, then compare median decode tokens per second. Use a new output file each time.</p>
            <pre aria-label="Evaluate this draft">{run.evaluate_command}</pre>
        </details> : <p>No separate test set. Collect at least three independent sessions before comparing models.</p>}
        {run.launch_command && <>
            <p>Start a local conversation. Replace <code>pi</code> with your client. Recording is off. Type <code>/exit</code> to stop.</p>
            <pre aria-label="Chat with this draft">{run.launch_command}</pre>
        </>}
        <details><summary>Keep the model loaded for several clients</summary>
        <p>Start the server in a terminal. Recording is off.</p>
        <pre aria-label="Start local draft">{run.serve_command}</pre>
        <p>In a second terminal, replace <code>pi</code> with your installed client: <code>hermes</code>, <code>codex</code>, <code>claude</code> or <code>opencode</code>.</p>
        <pre aria-label="Try the draft">{'draftfit trace ask pi "What is 12 + 7?"' + pin}</pre>
        </details>
        {run.install_command && <LocalShortcuts command={run.install_command} />}
        <TeamDraft run={run} />
    </>;
}
