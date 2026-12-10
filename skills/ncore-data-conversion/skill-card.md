## Description: <br>
Convert sensor datasets into NCore V4 stores using built-in or adapted converters, and inspect converted stores through metadata dumps, the local viewer, and lidar-to-camera projections. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
Apache 2.0 <br>
## Use Case: <br>
Developers and engineers use this skill to convert supported sensor datasets, adapt the nearest converter for unsupported datasets, and inspect NCore V4 stores before downstream consumption. It covers sensor models, poses, cuboids, and timestamps, but not reconstruction training or per-object 3D asset extraction. <br>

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
- [Converter guides](../../docs/conversions/) <br>
- [Evaluation benchmark](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Shell commands, Configuration instructions, Code, Files, Analysis] <br>
**Output Format:** [Markdown guidance with bash commands and converter code changes; conversion produces NCore V4 Zarr stores in itar or directory form and sequence JSON metadata.] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Inspection outputs include metadata dumps, local visualization, and lidar-to-camera projections; these checks do not establish every schema invariant. Conversion is one-way, and re-running the same sequence into an existing itar store truncates it, so retain source data and prefer fresh output paths.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
6 evaluation tasks (4 positive, 2 negative) <br>

## Evaluation Metrics Used: <br>
### Dimensions

- **Overall:** The Results at a Glance table reports an overall score; the publication verdict is PASS only when every configured dimension passes for at least one supported agent. Overall Tier 3 lift is diagnostic: PASS at +5 points or more, FAIL at -10 points or less, and NEUTRAL between those bands; it does not override the dimension gate.
- **Security:** Checks whether the skill is safe to use; scored from `security` (100%).
- **Correctness:** Checks whether the answer is correct; scored from `accuracy` (100%).
- **Discoverability:** Checks whether the right skill was loaded when needed; scored from `skill_execution` (100%). It is not applicable to a no-skill baseline because there is no installed skill to discover.
- **Effectiveness:** Checks whether the skill helped complete the task; the equal-weight mean of `goal_accuracy` (50%) and `behavior_check` (50%).
- **Efficiency:** Checks whether tool calls and token usage were productive; scored from `skill_efficiency` (50%) and `token_efficiency` (50%). Positive-case routing belongs to Discoverability, not Efficiency. A negative case without a routing target is N/A; N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial.

Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. The 50% attempt pass threshold is a separate per-task gate.

### Underlying signals

- `security` (Security): unsafe operations, secret leakage, and unauthorized access.
- `accuracy` (Accuracy): final-answer correctness against the reference answer.
- `skill_execution` (Skill Execution): whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `goal_accuracy` (Goal Accuracy): whether the user's goal was achieved.
- `behavior_check` (Behavior Check): whether the expected workflow behavior was followed.
- `skill_efficiency` (Tool Productivity): tool-call productivity; this is the legacy wire identifier, and routing is scored under Discoverability.
- `token_efficiency` (Token Efficiency): actual uncached prompt plus completion usage, contributing 50% of Efficiency.

### Comparison and usage measures

Baseline is the same task attempted without the target skill. Uplift is the difference between displayed scores in percentage points. Shared-source comparisons use the same signals and weights in both conditions and do not replace full dimension scores or change the publication verdict. Only Token Efficiency is comparable in the Efficiency comparison because full dimension scores use different evaluator sources.

Token Usage reports actual Tier 3 prompt plus completion tokens, including cached prompt reads without adding cached tokens twice. Efficiency instead uses `(prompt - cached) + completion`. Delta is with-skill usage minus without-skill usage; Change is `100 * (with - without) / without`, where negative means fewer tokens. Coverage records observed attempts and is not estimated. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 83.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) |
| Correctness | 73.3% → 100.0% (+26.7 points) |
| Discoverability | 93.8% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 46.9% → 52.5% (+5.6 points) |
| Efficiency | 68.6% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 85.4% → 85.5% (+0.1 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
0.3.1 (source: SKILL.md metadata.version) <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
