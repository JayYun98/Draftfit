# Draftfit documentation

The maintained entry points are [environment setup](ENVIRONMENT.md),
[public workflow](PUBLIC_WORKFLOW.md) and [support boundaries](PUBLIC_SUPPORT.md).
Preserve upstream credits when editing inherited material; see
[source attribution](SOURCE_ATTRIBUTION.md).

## Platform guides

| Task | Guide |
| --- | --- |
| Install and migrate | [uv environments](ENVIRONMENT.md) |
| Prepare, train, fine-tune, resume, export | [Workflow](PUBLIC_WORKFLOW.md) |
| Personal and team agent calls | [From capture to local serving](AGENT_TRACE_QUICKSTART.md) · [Measured results](reports/agent-trace-local-serving.md) |
| Choose a method/model combination | [Support matrix](PUBLIC_SUPPORT.md) · [Validation evidence](MODEL_VALIDATION.md) |
| Adapt an official EAGLE4 checkpoint | [EAGLE4 training and evaluation](EAGLE4.md) |
| Add your target | [Configuration and adapters](TARGET_EXTENSION.md) |
| Select a backend environment | [Runtime profiles](RUNTIME_PROFILES.md) · [Model environments](MODEL_ENVIRONMENTS.md) |
| Measure inference performance | [Workload evaluation](PERFORMANCE_GATE.md) |
| Train compatible families together | [Family modes](DFLASH_FAMILY.md) · [Joint online setup](JOINT_ONLINE.md) |
| Understand shared capture and milestone verification | [Feature queue](SHARED_TARGET_FEATURE_QUEUE.md) |
| Run bounded automatic training | [Unattended controller](UNATTENDED_NATIVE.md) · [External campaigns](FAMILY_CAMPAIGN.md) |
| Choose an initial batch and estimate time/cost | [Measured calibration](CALIBRATION.md) |
| Screen options within one fixed validation objective | [Optional TPE controller](TRAINING_SEARCH.md) |
| Use a local quantized target or MLX feature preparation | [Quantized capture](specs/quantized-capture.md) |
| Inspect and launch from a local browser | [Optional web workspace](WEB_WORKSPACE.md) |
| Inspect metrics and preserve exports | [Monitoring](JOINT_MONITORING.md) · [HF publication](HF_PUBLICATION.md) |
| Contribute and validate | [Release checks](PUBLIC_RELEASE.md) · [Source tools](../tests/VALIDATION.md) |

## Research guides

Use the [research index](research/README.md#find-an-experiment) for paper implementations and [experimental platform features](research/experimental-platform.md) for opt-in backends and their limits.
The [roadmap](ROADMAP.md) lists upcoming target validation and personalization work.
ALR/IRA, Osprey, CAST, and Redline have a [separate method guide](specs/research-methods.md).
Research implementations are not production backends.

## Documentation languages

English is the canonical language for public documentation, examples and agent
guides. Private notes are exempt. The [Korean README](../README.ko.md) translates
the project overview; detailed guides currently remain in English.

To contribute another language, add `README.<language-code>.md` beside the English
README and add reciprocal language links only after the translation exists.
Keep commands, configuration keys, model IDs, support levels and validation
limitations consistent with the English source. Update affected translations
with the source, or clearly mark them as outdated; do not translate API names.

## Build and preview

Documentation is maintained in this repository; automatic GitHub Pages deployment
is not configured. The old upstream dashboard and deployment workflow are not
part of Draftfit. Use the uv environment below for local documentation builds.

Use a separate documentation environment so building the site does not replace
the CPU training lock or a custom GPU runtime. The current documentation
requirements are Sphinx, MyST, the book theme, copybutton and autobuild;
`requirements.txt` is not a hashed reproducibility lock.

```sh
uv venv --python 3.12 .venv-docs
uv pip install --python .venv-docs/bin/python -r docs/requirements.txt
uv run --no-project --python .venv-docs/bin/python python -m sphinx \
  -b html docs docs/_build/html
uv run --no-project --python .venv-docs/bin/python sphinx-autobuild \
  docs docs/_build/html --host 127.0.0.1 --port 8003
```

Documentation sources are Markdown and reStructuredText. Add maintained pages
to `index.rst` and use relative links between documentation pages. Links to
checkout-only scripts or configurations are not installed-package resources.

Inspect build warnings before publishing. Inherited reference pages may have
separate link or formatting debt; a successful HTML build alone does not
validate their runtime claims. Follow the repository's contributor environment
for formatting checks.
