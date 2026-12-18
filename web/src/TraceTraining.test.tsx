// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { TraceTraining } from "./TraceTraining";

const recipes = [{ name: "tiny-cpu", description: "CPU recipe from the server", requires_base_draft: false }];

afterEach(() => { cleanup(); vi.unstubAllGlobals(); });

it("preserves schedule edits when registering a source and sends only writable schedule fields", async () => {
    const sources: { id: string; kind: string; path: string }[] = [];
    const schedule = { id: "schedule", next_run_at: null, enabled: false, interval_minutes: 60, recipe: "" };
    const fetcher = vi.fn(async (url: string, init?: RequestInit) => {
        if (url.endsWith("/sources")) sources.push({ id: "1", ...JSON.parse(String(init?.body)) });
        if (url.endsWith("/schedule")) Object.assign(schedule, JSON.parse(String(init?.body)));
        if (url.endsWith("/sources/1")) sources.pop();
        return Response.json({ recipes, schedule, sources, runs: [], next_run_at: null });
    });
    vi.stubGlobal("fetch", fetcher);
    render(<TraceTraining allowExecution />);
    fireEvent.change(await screen.findByLabelText("Training recipe"), { target: { value: "tiny-cpu" } });
    fireEvent.change(screen.getByLabelText("Local trace path"), { target: { value: "./traces" } });
    fireEvent.change(screen.getByLabelText("Contributor ID (optional)"), { target: { value: "alpha" } });
    fireEvent.click(screen.getByRole("button", { name: "Add source" }));
    await screen.findByRole("button", { name: "Remove ./traces" });
    expect(screen.getByText(/Contributor: alpha/)).toBeTruthy();
    fireEvent.click(screen.getByLabelText("Enable automatic runs"));
    fireEvent.click(screen.getByRole("button", { name: "Save schedule" }));
    await screen.findByText(/^Next run:/);
    expect(fetcher.mock.calls.find(([url]) => url.endsWith("/schedule"))?.[1]).toMatchObject({
        method: "PUT", body: JSON.stringify({ enabled: true, interval_minutes: 60, recipe: "tiny-cpu" }),
    });
    fireEvent.click(screen.getByRole("button", { name: "Remove ./traces" }));
    await screen.findByText(/No sources yet/);
});

it("shows the failed run and duplicate receipt while local execution is disabled", async () => {
    vi.stubGlobal("fetch", async () => Response.json({ recipes, sources: [{ id: "1", kind: "pi", path: "data" }],
        schedule: { enabled: false, interval_minutes: 60, recipe: "tiny" }, next_run_at: null,
        runs: [{ id: "r1", started_at: 1700000000, status: "unchanged", output: "previous", call_count: 5,
            serve_command: "draftfit trace serve --device mps --batch /tmp/example",
            install_command: "draftfit trace install --batch /tmp/example --output ./my-draft",
            bundle_command: "draftfit trace bundle --batch /tmp/example --output ./team-draft",
            recipient_command: "draftfit trace install --bundle ./team-draft --expect-draft abc --device mps --output ./my-draft",
            draft_sha256: "abc" },
            { id: "r2", started_at: null, status: "failed", error: "Invalid training recipe" }] }));
    render(<TraceTraining allowExecution={false} />);
    const receipt = await screen.findByText(/Unchanged \(duplicate skipped\)/);
    expect(receipt.textContent).toContain(new Date(1700000000000).toLocaleString());
    fireEvent.click(receipt);
    expect(screen.getByLabelText("Run output").textContent).toBe("previous");
    expect(screen.getByLabelText("Start local draft").textContent).toContain("--batch /tmp/example");
    expect(screen.getByLabelText("Try the draft").textContent).toContain("trace ask pi");
    fireEvent.click(screen.getByText("Share the draft with teammates"));
    expect(screen.getByLabelText("Prepare a team draft").textContent).toContain("--batch /tmp/example");
    const install = screen.getByLabelText("Install the received draft").textContent;
    expect(install).toContain("--expect-draft abc");
    expect(install).not.toContain("/tmp/example");
    for (const label of ["Install shortcuts", "Install the received draft"]) {
        expect(screen.getByLabelText(label).textContent).toMatch(/&&\s+\.\/my-draft\/launch pi$/);
    }
    expect(screen.getByText("Invalid training recipe")).toBeTruthy();
    expect((screen.getByRole("button", { name: "Run now" }) as HTMLButtonElement).disabled).toBe(true);
});

it("starts a manual run with the saved recipe and reads back its status", async () => {
    let launched = false;
    const fetcher = vi.fn(async (url: string, init?: RequestInit) => {
        if (url.endsWith("/run")) {
            expect(init?.method).toBe("POST");
            launched = true;
            return Response.json({ id: "r1" });
        }
        return Response.json({ recipes, sources: [{ id: "1", kind: "otel", path: "data" }],
            schedule: { enabled: false, interval_minutes: 60, recipe: "tiny-cpu" }, next_run_at: null,
            runs: launched ? [{ id: "r1", status: "queued", started_at: null }] : [] });
    });
    vi.stubGlobal("fetch", fetcher);
    render(<TraceTraining allowExecution />);
    fireEvent.click(await screen.findByRole("button", { name: "Run now" }));
    await screen.findByText(/^queued/);
    expect((screen.getByRole("button", { name: "Run now" }) as HTMLButtonElement).disabled).toBe(true);
});

it.each([["otel", "DRAFTFIT_PRODUCER_TOKEN"], ["langfuse", "LANGFUSE_PUBLIC_KEY"]])(
    "registers a managed %s connection without sending the local path", async (kind, variable) => {
        const sources: object[] = [];
        vi.stubGlobal("fetch", async (url: string, init?: RequestInit) => {
            if (url.endsWith("/sources")) {
                expect(JSON.parse(String(init?.body))).toEqual({ kind, managed: true });
                sources.push({ id: "managed", kind, managed: true, path: "/work/spool" });
            }
            return Response.json({ recipes, sources, runs: [], schedule: { enabled: false, interval_minutes: 60, recipe: "" }, next_run_at: null });
        });
        render(<TraceTraining allowExecution />);
        fireEvent.change(await screen.findByLabelText("Local trace path"), { target: { value: "old-path" } });
        fireEvent.change(screen.getByLabelText("Source type"), { target: { value: kind } });
        fireEvent.change(screen.getByLabelText("Connection"), { target: { value: "managed" } });
        expect(screen.queryByLabelText("Local trace path")).toBeNull();
        expect(screen.getByText(variable)).toBeTruthy();
        fireEvent.click(screen.getByRole("button", { name: "Add source" }));
        await screen.findByText("/work/spool");
        expect(screen.getByText("Local spool path")).toBeTruthy();
    }
);

it("uses server recipe metadata for the description, checkpoint field and saved payload", async () => {
    const extra = { name: "test-profile", description: "Requires a local checkpoint.", requires_base_draft: true };
    const fetcher = vi.fn(async () => Response.json({
        recipes: [...recipes, extra], sources: [], runs: [], next_run_at: null,
        schedule: { enabled: false, interval_minutes: 15, recipe: "tiny-cpu" },
    }));
    vi.stubGlobal("fetch", fetcher);
    render(<TraceTraining allowExecution />);
    const select = await screen.findByLabelText("Training recipe");
    expect(screen.getByText(recipes[0].description)).toBeTruthy();
    expect(screen.queryByLabelText("Base draft checkpoint directory")).toBeNull();
    fireEvent.change(select, { target: { value: extra.name } });
    expect(screen.getByText(extra.description)).toBeTruthy();
    fireEvent.change(screen.getByLabelText("Base draft checkpoint directory"), { target: { value: " base " } });
    fireEvent.click(screen.getByRole("button", { name: "Save schedule" }));
    expect(fetcher).toHaveBeenCalledWith("/api/trace-training/schedule", expect.objectContaining({
        method: "PUT", body: JSON.stringify({ enabled: false, interval_minutes: 15, recipe: extra.name, base_draft: "base" }),
    }));
    await screen.findByText(recipes[0].description);
});

it("corrects a call map, saves typed overrides and restores recipe defaults", async () => {
    const sources: object[] = [];
    let schedule = { enabled: false, interval_minutes: 30, recipe: "tiny-cpu", options: {} };
    const defaults = { device: "cpu", trainable: "all", accumulation_steps: 1 };
    vi.stubGlobal("fetch", async (url: string, init?: RequestInit) => {
        if (url.endsWith("/sources")) sources.push({ id: "1", ...JSON.parse(String(init?.body)) });
        if (url.endsWith("/schedule")) schedule = JSON.parse(String(init?.body));
        return Response.json({ recipes: [{ ...recipes[0], defaults }], schedule, sources, runs: [], next_run_at: null });
    });
    render(<TraceTraining allowExecution />);
    const change = (label: string, value: string) => fireEvent.change(screen.getByLabelText(label), { target: { value } });
    const click = (name: string) => fireEvent.click(screen.getByRole("button", { name }));
    await screen.findByLabelText("Source type");
    change("Source type", "calls");
    change("Local trace path", "./calls.jsonl");
    change("Field map (optional)", "[]");
    click("Add source");
    await screen.findByText(/Enter a JSON object/);
    expect(sources).toHaveLength(0);
    change("Field map (optional)", '{"messages":"input.prompt"}');
    click("Add source");
    await screen.findByText("./calls.jsonl");
    expect(sources[0]).toMatchObject({ kind: "calls", field_map: '{"messages":"input.prompt"}' });
    fireEvent.click(screen.getByText("Batch settings"));
    change("Windows per update", "3");
    change("Learning rate", "0.0002");
    change("Trainable weights", "heads");
    click("Save schedule");
    await waitFor(() => expect(schedule.options).toEqual({ accumulation_steps: 3, learning_rate: 0.0002, trainable: "heads" }));
    await screen.findByText(/3 customized/);
    click("Reset to recipe defaults");
    click("Save schedule");
    await waitFor(() => expect(schedule).not.toHaveProperty("options"));
});
