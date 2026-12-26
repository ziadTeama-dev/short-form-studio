# Initial Beachhead Scorecard

**Decision date:** 19 October 2026. **Evidence status:** hypotheses for validation, not customer research results. Scores below are engineering/product judgment based on the repository's current workflow and typical use pattern; they are not measured market sizes, conversion rates, or willingness-to-pay observations.

## Criteria and scoring

Score each criterion from 1 (unfavorable) to 5 (favorable). “Incumbent opportunity” is scored in the favorable direction: 5 means there appears to be a specific workflow gap worth testing, not that competitors are weak. All scores are provisional and should be revised after interviews and observed pilot usage.

| Segment | Pain frequency / severity | Willingness-to-pay hypothesis | Reachability | Repeat usage | Fit with current code | Value visible in 30 days | Incumbent opportunity | Total / 35 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Podcast / interview creators | 5 | 3 | 4 | 5 | 5 | 5 | 2 | 29 |
| Education / tutorial creators | 4 | 3 | 3 | 4 | 4 | 4 | 3 | 25 |
| Video agencies / podcast production shops | 5 | 5 | 3 | 5 | 3 | 4 | 2 | 27 |
| Gaming / reaction streamers | 5 | 3 | 3 | 5 | 2 | 4 | 2 | 24 |
| Marketing / product-demo teams | 4 | 4 | 3 | 4 | 3 | 3 | 2 | 23 |

### Recommendation: podcast and interview creators first

Begin with recurring podcast/interview creators as the **first beachhead to test**, not as a permanent product niche. This segment is the closest fit to the existing transcript-based discovery, complete-story constraints, talking-head reframing, captioning, and batch export workflow. It also creates a repeatable test: the same creator can process multiple episodes while the team measures candidate acceptance and manual repair time.

The score is a prioritization hypothesis only. The official competitor pages reviewed for this release show that generic AI clipping, captions, and reframing are widely advertised; the unproven opportunity is not “no competitor has clips,” but whether the tool can reduce rejected candidates and repair work for this segment. A small pilot must validate this.

Agencies could have stronger willingness to pay, but multi-client presets, job ownership, quotas, team review, and hosted tenant isolation are not ready. Do not sell the local app as a secure multi-tenant SaaS.

## Fastest experiment (two to four weeks of actual observation)

Recruit **3–5 consenting podcast/interview creators or small producers**, each using content they own or are authorized to repurpose. Prefer varied source styles (solo explanation, two-person interview, and at least one mixed-language recording only if the actual transcription stack supports it). Ask each creator to process one episode using their current manual workflow as the baseline and one comparable episode using the app. Do not ask them to publish a clip they would not otherwise approve.

For every episode, record:

- Manual baseline hands-on minutes and tool-assisted hands-on minutes, with the timing method stated.
- Number of candidates surfaced, kept, rejected, boundary-edited, caption-corrected, and rendered successfully.
- Human keep rate among the top-ranked candidates and whether each accepted clip preserves setup/context/payoff.
- Time from upload/source selection to first usable export; technical render/QC failures and warnings.
- Runtime, Gemini call counts, response token/usage information only when the provider actually returns it, and cost where the billable rate is known. Mark unknown costs as unknown.
- Whether the creator posts each clip; if so, optionally import actual views, reach/impressions, average watch time/retention, likes, comments, shares, saves, and follows at a consistent post age. Missing metrics remain missing, not zero.
- Whether the creator returns for a second episode and whether they will pay for a second clip pack at a stated real price.

Do not report an aggregate quality or performance improvement from a handful of sources without showing counts, uncertainty, and the selection process. A few clips can help reveal workflow failures, but cannot establish calibration or causal effects on views.

## Interview script

1. “Walk me through the last time you turned an episode into shorts. Which steps took the most hands-on time?”
2. “How many suggested clips usually get rejected, and what makes them unusable: unclear context, weak opening, missed payoff, framing, captions, or something else?”
3. “Show me one clip you would publish and one you would reject from your own source video. What is different?”
4. “What do you currently pay in money and editing time per finished short? What would make switching not worth it?”
5. “Would you pay for a pilot pack from this workflow? At what price and volume would you decide yes/no? Please distinguish stated interest from an actual paid order.”
6. “What proof would convince you to use it every week: faster first export, fewer corrections, higher approval rate, brand consistency, or post results?”

## Pass/fail discipline

Set thresholds after observing the manual baseline. Do not preselect a threshold just to produce a positive result. If creators approve few clips, revise discovery/ranking and story integrity before adding more templates or publishing integrations. If they approve clips but require substantial rework, focus on boundary correction, caption/transcript fixes, and post-render QA. If they do not return or pay, revisit segment/pain/value rather than assuming another score field will solve it.
