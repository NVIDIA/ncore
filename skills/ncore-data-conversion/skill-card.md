## Description: <br>
Convert sensor datasets into NCore V4 stores using built-in or adapted converters, then inspect metadata, visualize sensors, and project lidar onto camera images to check the results. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
Apache 2.0 <br>
## Use Case: <br>
Developers and engineers use this skill to convert PAI, Waymo, COLMAP/ScanNet++, KITTI, nuScenes, and Argoverse 2 sensor data into NCore V4 stores, adapt converters for unsupported datasets, and inspect converted data before downstream consumption. It does not cover training reconstructions or extracting per-object 3D assets. <br>

### Deployment Geography for Use: <br>
Global <br>

## Requirements / Dependencies: <br>
**Requires API Key or External Credential:** [Yes] <br>
**Credential Type(s):** [API key] <br>

Do not include secrets in prompts/logs/output; use least-privilege credentials; rotate keys as appropriate. <br>

## Known Risks and Mitigations: <br>
Risk: Review before execution as proposals could introduce incorrect or misleading guidance into skills. <br>
Mitigation: Review and scan skill before deployment. <br>

## Reference(s): <br>
- [Adapting a converter](references/adapting-a-converter.md) <br>
- [V4 invariants](references/v4-invariants.md) <br>
- [Data conventions](../../docs/data/conventions.rst) <br>
- [Data formats](../../docs/data/formats.rst) <br>
- [Camera and lidar sensor models](../../docs/data/sensor_models.rst) <br>
- [Storage and access](../../docs/data/storage_and_access.rst) <br>
- [NCore viewer](../../docs/tools/ncore_vis.rst) <br>
- [Lidar model evaluation](../../docs/tools/lidar_model_eval.rst) <br>
- [Per-converter guides](../../docs/conversions/) <br>
- [Skill benchmark](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Shell commands, Configuration instructions, Code, Files, Analysis] <br>
**Output Format:** [Markdown guidance with bash code blocks; converter adaptations; NCore V4 stores, sequence JSON metadata, and inspection outputs] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Conversion is one-way; retain source data. Use fresh output paths because rerunning the same sequence into an existing itar store truncates it. Inspection checks do not establish every schema invariant.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
6 evaluation tasks (4 positive, 2 negative) <br>

## Evaluation Metrics Used: <br>
### Benchmark dimensions
- **Security:** Is it safe to use? Scored by `security` (100%).
- **Correctness:** Is the answer correct? Scored by `accuracy` (100%).
- **Discoverability:** Was the right skill loaded when needed? Scored by `skill_execution` (100%); not applicable to the no-skill baseline.
- **Effectiveness:** Did the skill help complete the task? Equal-weight mean of `goal_accuracy` (50%) and `behavior_check` (50%).
- **Efficiency:** Did it avoid wasted tool calls and token usage? Equal-weight mean of tool-call productivity, `skill_efficiency` (50%), and `token_efficiency` (50%). Positive-case routing is scored under Discoverability; a negative case without a routing target is N/A. N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial.
- **Overall:** The overall verdict is PASS only when every configured dimension passes for at least one supported agent. Overall Tier 3 lift is diagnostic: PASS at +5 points or more, FAIL at -10 points or less, and NEUTRAL between those bands; it does not override the verdict gate.

### Underlying evaluation signals
- `security` (Security): checks unsafe operations, secret leakage, and unauthorized access.
- `skill_execution` (Skill Execution): checks expected skill selection, avoidance of decoys, and workflow execution.
- `skill_efficiency` (Tool Productivity): measures tool-call productivity; this legacy wire id does not measure routing.
- `accuracy` (Accuracy): checks final-answer correctness against the reference answer.
- `goal_accuracy` (Goal Accuracy): checks whether the user's goal was achieved.
- `behavior_check` (Behavior Check): checks whether expected workflow behavior was followed.
- `token_efficiency` (Token Efficiency): uses actual uncached prompt plus completion usage, `(prompt - cached) + completion`, and supplies 50% of Efficiency.

### Thresholds and usage measures
Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. The 50% attempt pass threshold is a separate per-task gate. Baseline means the same task attempted without the target skill; uplift is the difference between displayed scores in percentage points. Token Usage reports prompt plus completion tokens, including cached reads without counting them twice; Delta is with-skill minus without-skill usage, and Change is `100 * (with - without) / without`. Negative Change means fewer tokens. Coverage records observed attempts and is never estimated. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 82.7% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) |
| Correctness | 70.0% → 86.7% (+16.7 points) |
| Discoverability | 94.5% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 46.9% → 60.8% (+13.9 points) |
| Efficiency | 71.6% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 84.4% → 85.7% (+1.3 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
0.3.2 (source: SKILL.md frontmatter metadata.version) <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
