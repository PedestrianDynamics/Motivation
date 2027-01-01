# Does pushing change with position? Plan for the rating data

Written 2027-01-01, before any relation between rating and position was
computed from these data. Until then, only the file structure, the number of persons,
the durations and the number of entries per category were looked at.

**Question.** EVP assumes that motivation rises when a person gets closer
to the goal and further to the front. The CROMA replica cannot test this
assumption (comment R3.6). The rating data can, as far as motivation
shows in visible pushing.

**Data.** doi:10.34735/ped.2022.4 (Lügering, Üsten, Sieben): forward
motion of every person in 14 runs of the corridor-width experiments
(7 geometries, each with high, h0, and low, h-, motivation), rated as
1 falling behind, 2 just walking, 3 mild pushing, 4 strong pushing, with
trajectories. Ratings are sampled once per second, from the first frame
until the person passes the entrance (y <= -0.17 m, as in the published
script). Pushing means a rating of 3 or 4. Distance is measured to
(0, -0.17) m; rank counts the persons still in front of the entrance.

**Tests.** One value per run; exact Wilcoxon signed-rank test over the 7
runs of each condition, two-sided, 5 %.
1. *Position raises pushing.* Per person: share of pushing in the nearer
   half of their own distance range minus the share in the farther half;
   mean over persons. Persons with at least 6 s and 1 m of distance range.
   Every person is compared with themselves, so stable differences
   between persons cannot produce the effect.
2. *Motivated persons are at the front from the start.* Spearman
   correlation between initial distance and the share of pushing in the
   first 3 s, for persons present at frame 0. Negative: front persons
   push more from the start.
3. *Peak just behind the front.* Share of pushing for ranks 6-15 minus
   ranks 1-5, over the seconds with at least 15 persons waiting.
   Positive: the peak is behind the front, against the EVP payoff.

**Exploratory.** Share of pushing by rank group. Linear regression of
pushing per run with one intercept per person, on distance, relative
rank, elapsed time and number of neighbours within 0.8 m, because a
person who moves forward also waits longer and stands in a denser crowd.

**Limits known in advance.** The rating is visible behaviour, not
motivation, and a dense crowd makes pushing both easier and more visible.
The raters saw the position of the persons. Runs are small (42-75
persons) and the geometry differs from CROMA. Nothing is fitted to these
data, and no model parameter is changed because of them.

**Already known.** Üsten et al. (2023) report from these data that the
intensity of forward motion increases towards the bottleneck. Xu et al.
report that pushing tendency falls with initial distance in low-motivation
runs and shows no clear dependence in high-motivation runs.

**Use.** All three outcomes are reported to the authors. If test 1 fails
in a condition, the paper must not cite these data as support for the
assumption in that condition.

**Expectation.** Test 1 positive in both conditions, test 2 weak, test 3
without a peak behind the front.

## Result (2027-01-01)

Code `93db1b3`, output in `build/pushing_ratings`. Mean over 7 runs, exact
Wilcoxon test over runs.

| Test | high motivation | low motivation |
|---|---|---|
| 1. own change, nearer minus farther half | +0.21, 7 of 7 runs positive, p = 0.016 | +0.08, 6 of 7, p = 0.031 |
| 2. initial distance and initial pushing, ρ | −0.14, 5 of 7 negative, p = 0.16 | −0.29, 7 of 7 negative, p = 0.016 |
| 3. ranks 6–15 minus ranks 1–5 | −0.18, 7 of 7 negative, p = 0.016 | −0.06, 5 of 7 negative, p = 0.078 |

Share of pushing by rank (1–5, 6–10, 11–15, 16–25, 26 and more): high
0.67, 0.59, 0.51, 0.45, 0.34; low 0.23, 0.22, 0.17, 0.12, 0.06.

- **Test 1 holds in both conditions**: the same persons push more when
  they are nearer to the entrance.
- **Test 2**: in low motivation, persons at the front also push more from
  the start. Selection therefore contributes there. In high motivation it
  is not shown.
- **Test 3**: no peak behind the front. Pushing falls with rank, as the
  EVP payoff assumes.

Exploratory regression, not corrected for the number of tests: with
elapsed time, rank and neighbours included, distance keeps a negative
coefficient in high motivation (−0.04 per metre, 6 of 7 runs, p = 0.047)
and has none that is clear in low motivation (−0.01, p = 0.47). In high
motivation, pushing also rises with the number of neighbours (p = 0.031).
Distance and rank are strongly related, so the two cannot be separated.
