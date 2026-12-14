// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { TraceGateways } from "./TraceGateways";

afterEach(() => { cleanup(); vi.unstubAllGlobals(); });

it("keeps the selected session and port editable after a bind failure", async () => {
    const onChange = vi.fn();
    vi.stubGlobal("fetch", async (_url: string, options: RequestInit) => {
        if (options.method === "PUT") {
            expect(JSON.parse(String(options.body))).toEqual({
                client: "codex", session_id: "run-42", upstream_port: 8000, port: 4321,
            });
            return Response.json({detail: "Listener port already in use."}, {status: 409});
        }
        return Response.json({running: false, config: null, endpoint: null});
    });
    render(<TraceGateways allowExecution onChange={onChange} />);
    const session = screen.getByLabelText("Capture session ID") as HTMLInputElement;
    await vi.waitFor(() => expect(session.disabled).toBe(false));
    fireEvent.change(session, {target: {value: "run-42"}});
    fireEvent.change(screen.getByLabelText("Listener port"), {target: {value: "4321"}});
    fireEvent.click(screen.getByRole("button", {name: "Enable capture"}));
    expect((await screen.findByRole("alert")).textContent).toContain("port already in use");
    expect(session.value).toBe("run-42");
    expect(session.disabled).toBe(false);
    expect(onChange).not.toHaveBeenCalled();
});
