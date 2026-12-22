# Notes on "On Agentic Manipulation Policies" (arXiv 2611.09892)

Bagherieh et al., Apple, v4 of 24 Nov 2026. Read from the HTML version; the
supplementary tables S1–S3 and references 54–59 were not read verbatim. Project
page: https://apple-aiml-research.github.io/ml-amp/

The paper is about tabletop and bimanual manipulation with exact simulated
sensing. Nothing in it covers outdoor vehicles, terrain or odometry. What
transfers is harness design and evaluation practice.

## What they built

AMP1 lets a frontier model drive a manipulator through code in a persistent
Python interpreter. Four parts: an SDK, a robot server (images, depth, state,
point-cloud segmentation into tracked objects, motion checking and execution),
a route policy, and SDK reference docs in the system prompt. Actions are timed
tool-centre waypoints; the harness interpolates, solves IK per step and refuses
a trajectory that breaks pose or speed limits, saying why and at which steps.
There are no grasp or place primitives in the basic harness.

## Results worth remembering

| Finding | Numbers |
|---|---|
| Zero-shot against specialist policies, RoboLab-120 | 85.6% (Gemini 4 Argon), 82.8% (Opus 5.5) vs 49.2% and 42.9% for the best VLA and WAM |
| Real Franka, 108 trials | 96.3% with error recovery, 87.0% without; π0.5 27.8%, FLUX 45.4% |
| Time to success, real | 280 s, of which about 69 s executing and 211 s reasoning |
| Model choice | 12.8% to 85.6% across 13 models on the same harness |
| Assistive routines (grasp/place planners) | Top four models lose up to 7.5 points; the weakest gains 17.6 |
| Text descriptions instead of images | Opus 5.5 falls from 82.8% to 36.8% |
| Sensing ladder, Opus 5.5 | Full 82.8%, no depth 81.1%, no depth or calibration 75.8%; model calls rise from 34.8 to 53.5 |
| File memory after practice, RoboDojo | 26.4% to 84.1%; model calls roughly halve |
| Memory written by Opus 5.5, used by others | Haiku 5.5 19.8% to 42.7%, Sonnet 5.5 47.2% to 69.5% |
| Benchmark artifacts | About two-thirds of RoboLab failures: ungraspable objects and a verifier that rejects valid end states |
| Cost | $1.39 per RoboLab episode with Opus 5.5 |

On LIBERO-Goal the agent ended most failed episodes believing it had succeeded,
because the instruction did not state the verifier's geometric conventions.

## For the eval suite (applied or planned)

- Classify every failure as policy, eval artifact, infrastructure or provider,
  and audit verifiers. Applied: `failure_class`, `audit.json`.
- Record the agent's own verdict and compare it with ground truth. Applied:
  `mission_report`, `claim_correct`.
- Report executing and reasoning time, model calls and tokens separately, with
  one stated time convention for all arms. Applied.
- Instruction phrasing triad (default, vague, specific) and its spread.
  Applied as mission variants; not yet run.
- Run harness ablations on at least two model strengths, since the sign can
  flip. Planned with the ablation arms.
- Sensing ladder with noise and calibration error; their simulator is exact
  and their real-world failures were calibration-sensitive. Planned in the
  Isaac task base (depth clip, noise, odometry drift).
- Separate the seeds used to choose from the seeds reported. Applied: dev and
  held-out seeds.
- Move to harder tasks when zero-shot saturates. Applied: difficulty bands in
  the report.

## For the harness (next iteration)

1. **Skill graphs must show their failures.** Routines that retry internally
   and report only success hid failures from strong models. A graph node should
   return the failing step, the reason and the observed state, and the model
   should be able to step in between nodes. This matches what we saw: a
   plain-text refusal from `move` did not stop the FetchReach graph, and
   `haul-spot` reported clearance its own footprint numbers contradicted.
2. **Keep a raw path beside every graph**, and test graphs on and off per
   model. Our graph-forced FetchReach arm scored worst.
3. **Refuse a motion with the reason and the affected part**, and offer a
   reachability check and a preview before execution.
4. **Enforce limits in the harness, not the prompt.**
5. **Give the model images, not captions.** Check every place a VLM summary
   stands between the camera and the model (Gemini descriptions, Jev).
6. **Manage image context explicitly**: older images become file pointers the
   model can reload. Our Messages path keeps the last three and drops the rest.
7. **Persistent object identity with change reports**, plus tools to add,
   remove and redefine objects, and a prompt warning that perception can be
   wrong. Applies to working-memory marks.
8. **Failed actions are measurements.** They inferred an unseen shelf from the
   gap between commanded and reached pose. Commanded-versus-achieved motion can
   flag slip and unseen obstacles for a vehicle the same way.
9. **Expose recovery as tools** instead of ending the episode: nine points of
   real-world success came from it.
10. **Reflect offline, with a separate reflector.** The actor sees only memory;
    the reflector sees outcomes and transcripts and writes the next memory.
    Our node saved no lesson between FetchReach targets.
11. **Write memory with the strongest model, run on the cheaper one.**
12. **Do not restrict memory format after the fact**: that cost about 20 points.
13. **Latency is the main weakness.** The robot idles while the model reasons
    and cannot revise a trajectory mid-execution. Plan the next leg while the
    current one runs (the node already does this for driving), reuse code or
    procedures across episodes, and wake on slip or contact.

## Related work they cite that may be useful

RoboLab (RSS 2026), CaP-X / CaP-Gym (2603.22435), RoboDojo (2607.04434),
LIBERO-PRO (2510.03827), BEHAVIOR-1K (2403.09227), HarnessPAI (2609.29166),
ASPIRE (2607.00272), Harness VLA (2607.08448), EmbodiedSWE (2609.27308),
RAX online exploration (2610.22496), Guava distillation (2606.18363). None is
about off-road or outdoor navigation.
