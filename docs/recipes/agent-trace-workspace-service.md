# Keep the trace workspace running

The browser can close after saving a schedule. The workspace process must
remain up. On a workstation with systemd, run the workspace as the same user
who owns the trace files and model cache. First build the frontend and run one
manual batch as described in [the workspace guide](../WEB_WORKSPACE.md).

Create `~/.config/systemd/user/draftfit-workspace.service` with absolute
paths to your checkout and provisioned interpreters:

```ini
[Unit]
Description=Local Draftfit training workspace
After=network.target

[Service]
Type=simple
WorkingDirectory=/absolute/path/to/Draftfit
Environment=DRAFTFIT_TRAINER_PYTHON=/absolute/path/to/trainer/bin/python
ExecStart=/absolute/path/to/web/bin/python -m draftfit.web.server --allow-local-execution --state-dir %h/.local/share/draftfit/workspace
Restart=on-failure
RestartSec=10
UMask=0077

[Install]
WantedBy=default.target
```

Run `systemctl --user daemon-reload` and
`systemctl --user enable --now draftfit-workspace`. To stop it and disable
autostart, use `systemctl --user disable --now draftfit-workspace`. Keep
producer credentials in the project dotenv or the service environment. The
server binds to loopback; keep the state directory private. Do not run a
second workspace process against the same state directory.

On macOS, generate and register a user LaunchAgent from the checkout. Use a
free port and stop any foreground server using the same state directory first.

```sh
plist="$HOME/Library/LaunchAgents/local.draftfit.trace-workspace.plist"
python3 scripts/workspace_launch_agent.py --web-python /path/to/web/bin/python \
  --trainer-python /path/to/trainer/bin/python --port 8080 \
  --state-dir "$HOME/Library/Application Support/Draftfit" --output "$plist" \
  --allow-local-execution
launchctl bootstrap "gui/$(id -u)" "$plist"
launchctl print "gui/$(id -u)/local.draftfit.trace-workspace"
```

The script refuses to overwrite an existing plist. The LaunchAgent inherits
only the interpreter selection and optional dotenv fallback path from the
setup process. Put producer settings in the project dotenv as usual. The
frontend controls the schedule. When the machine sleeps, no jobs start;
the server handles one overdue batch after waking. To stop managing the
workspace with launchd, boot out the service and remove its plist:

```sh
launchctl bootout "gui/$(id -u)/local.draftfit.trace-workspace"
rm "$HOME/Library/LaunchAgents/local.draftfit.trace-workspace.plist"
```
