export type BatchOptions = Partial<{
    max_steps: number;
    max_eval_steps: number;
    max_length: number;
    num_anchors: number;
    accumulation_steps: number;
    learning_rate: number;
    trainable: "heads" | "all";
    device: "cpu" | "auto" | "cuda" | "mps";
}>;

const numeric = [
    ["max_steps", "Max optimizer updates"],
    ["max_eval_steps", "Max validation windows"],
    ["max_length", "Tokens per window"],
    ["num_anchors", "Anchor positions"],
    ["accumulation_steps", "Windows per update"],
    ["learning_rate", "Learning rate"],
] as const;

type Props = {
    defaults: BatchOptions;
    values: BatchOptions;
    disabled: boolean;
    onChange: (options: BatchOptions) => void;
};

export function TraceOptions({ defaults, values, disabled, onChange }: Props) {
    const count = Object.keys(values).length;
    function update(key: keyof BatchOptions, value: string | number) {
        const next = { ...values, [key]: value };
        if (value === "") delete next[key];
        onChange(next);
    }
    return <details className="trace-options">
        <summary>Batch settings{count > 0 && ` · ${count} customized`}</summary>
        <p className="muted">Leave fields blank to use the recipe defaults. Each window runs separately. The final update includes any remaining windows.</p>
        <div className="form-grid">
            {numeric.map(([key, label]) => {
                const rate = key === "learning_rate";
                const fallback = key === "max_eval_steps" ? values.max_steps ?? "All" : "All";
                return <label key={key}>{label}<input type="number" disabled={disabled}
                    min={rate ? 0 : key === "max_length" ? 4 : 1}
                    max={rate ? 0.001 : key === "accumulation_steps" ? 256 : undefined}
                    step={rate ? "any" : 1} value={values[key] ?? ""}
                    placeholder={String(defaults[key] ?? fallback)}
                    onChange={e => update(key, e.target.value === "" ? "" : Number(e.target.value))} /></label>;
            })}
            <label>Trainable weights<select disabled={disabled} value={values.trainable ?? ""}
                onChange={e => update("trainable", e.target.value)}>
                <option value="">Default ({defaults.trainable})</option>
                <option value="heads">Markov and confidence heads</option>
                <option value="all">Full draft</option>
            </select></label>
            <label>Training device<select disabled={disabled} value={values.device ?? ""}
                onChange={e => update("device", e.target.value)}>
                <option value="">Default ({defaults.device})</option>
                <option value="auto">Auto</option><option value="mps">Apple MPS</option>
                <option value="cuda">CUDA</option>
                {defaults.device === "cpu" && <option value="cpu">CPU</option>}
            </select></label>
        </div>
        {count > 0 && <button className="button secondary" type="button" disabled={disabled}
            onClick={() => onChange({})}>Reset to recipe defaults</button>}
    </details>;
}
