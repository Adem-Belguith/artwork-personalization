# The power of the picture: which image makes *you* press play?

**Choosing a film's image per viewer, tested on real tastes, real images and real clicks.**

Streaming services don't show everyone the same picture for a film. Netflix has
[described](https://netflixtechblog.com/artwork-personalization-c589f074ad76) choosing the artwork for each
viewer: a romance fan may see the two leads together, an action fan sees the chase. This project rebuilds that
idea from public data and asks:

1. **Does choosing the image per person beat finding one best image?** When does it not?
2. **Can you know before risking a live test?** Off-policy evaluation scores a new policy from the old one's logs.
3. **Does it hold on real behaviour?** It's checked against 26 million real impressions from a fashion site.

![Play rate while each policy learns](figures/learning.png)

## Findings

| Movies, moderate image effect | Play rate | vs random |
|---|---|---|
| Random image | 7.0% | |
| One best image per film | 8.1% | +15% |
| **Personalised image** | **9.0%** | **+28%** |
| Ceiling (knows the truth) | 10.1% | +44% |

*(Simulated viewers with real MovieLens tastes, real TMDB images read by CLIP. Mean of 3 runs, which agree within 0.3 points.)*

- **Personalising beats one best image, and the gain grows with how much the image matters.** The image's
  effect on each viewer is an assumption, so it's a dial. At zero, personalising costs nothing (7.29% vs
  7.28%). At moderate it gives 12% more plays than one best image, at strong 31% ([chart](figures/dial.png)).
- **It's what makes new titles work.** On 60 films the policies had never shown, one best image is exactly as
  good as random (6.99%). It learned which *files* worked. The personalised policy learned which *kinds*
  of image work for whom, and gets 8.68%, **+24%** ([chart](figures/cold_start.png)).
- **On real clicks, personalising did *not* pay.** On ZOZOTOWN's real data, per-person picks got fewer clicks
  than the best items for everyone (0.52% vs 0.63%; the gain's 95% interval is −0.21 to −0.01 points). In a
  second campaign they tied. The site knows only four anonymised user categories and almost no click
  history. Eight simpler per-segment variants didn't win either ([chart](figures/zozo_policies.png)).
- **Offline testing worked on real data.** From the random policy's log alone, the learning policy's click rate
  was estimated at **0.504%; it really got 0.495%**. Women: 0.642% vs 0.638%. Men: 7% low, just outside the
  interval ([chart](figures/zozo_ope_check.png)).
- **Don't trust a click model on its own.** In the simulation, where the truth is known, the model-only estimate
  was confidently wrong in all three runs. The weighted estimates (IPS, doubly robust) contained the truth every
  time, though they ran a little low ([chart](figures/sim_ope_check.png)).

**Together:** the right image is worth real plays, but personalising it only pays when you actually know the
viewer's taste. That's the case with viewing histories like Netflix's, and not with thin anonymised signals.

**What I'd tell a product team:** keep a little random exploration in every image slot, because it's what makes
offline testing possible. Personalise where taste signals are strong, and use the trait-based model for new
releases, where one best image can't help. Confirm the winner with a short live A/B test.

## How it works

**Movies (real tastes and images, simulated clicks)**
1. **Viewers' tastes** come from the 100,836 MovieLens ratings of 610 people. Each person gets a score for eight
   themes (romance, action, comedy, dark, family, sci-fi, drama, epic). The score says how much more than their own
   average they rate films of the matching genres.
2. **Images** are six text-free backdrops per film for the 300 most-rated films (1,800 in all), from TMDB.
   **CLIP** reads what each one shows by comparing it with eight descriptions ("a romantic couple close
   together", "an explosion, a fight or a chase", ...). The labels check out. Each theme is 1.6–7× stronger in
   films of the matching genre. In Pulp Fiction, the hitmen with guns read as *action* and Vincent and Mia
   as *romance*. 89% of films offer images with different main themes.
3. **A simulated viewer presses play** with a chance set by the film's popularity, how well its genres suit the
   viewer, the image's general appeal, and *s* × (viewer's tastes · image's traits). *s* is the assumption, run
   from 0 to 1.
4. **Policies learn the way a live system would.** They show a random image 10% of the time, retrain a click model
   every 10,000 impressions, and otherwise show the model's top image. "One best image" may use only which image it is.
   "Personalised" also sees the viewer's tastes crossed with the image's traits.
5. **Off-policy evaluation** scores the personalised policy using the one-best-image policy's log, weighting each
   impression by how much more or less likely the new policy was to show that image. It's the same idea as
   propensity weighting in causal studies. Estimators: IPS, self-normalised IPS, the click model alone (DM) and
   doubly robust (DR), with bootstrap 95% intervals.

**Real clicks ([Open Bandit Dataset](https://research.zozo.com/data.html), ZOZOTOWN, CC BY 4.0)**
6. In November 2019, ZOZOTOWN ran two policies side by side for a week to pick which item to show in three slots.
   One was uniform random. The other was Bernoulli Thompson sampling, which learns but ignores who the user is.
   Every row records the true chance of the item shown.
7. The random log is reweighted to estimate the learning policy's click rate. That estimate is checked against
   the click rate it really got.
8. Policies are trained on the first five days and scored offline on the last two. Each one picks among its top 5,
   because a single fixed pick matches too few logged rows to measure. The Men campaign is left out of this step,
   because its item click rates barely carry over from one part of the week to the next (correlation 0.37).

## Limits

- The movie clicks are simulated, and the size of the image effect is an assumption. That's why every result is
  shown across the dial, including zero.
- CLIP's eight themes are a coarse reading of an image. A real system would also use faces, colour and text.
- The real-click data is fashion items, not film artwork, and its user signals are thin. It tests the method and the
  "do you know enough about the user?" question, not artwork itself.
- Off-policy estimates for a policy that rarely agrees with the logged one are noisy. Read them as ranges.

## Run it

```bash
python -m venv .venv && .venv/Scripts/activate    # Windows; source .venv/bin/activate elsewhere
pip install -r requirements.txt
```

Data (not in the repo, about 12 GB once unzipped):
- **MovieLens** `ml-latest-small` → `data/raw/ml-latest-small/` from [GroupLens](https://grouplens.org/datasets/movielens/).
- **Open Bandit Dataset** → unzip [open_bandit_dataset.zip](https://research.zozo.com/data_release/open_bandit_dataset.zip) into `data/raw/`.
- **TMDB images**: put a free [TMDB API key](https://www.themoviedb.org/settings/api) in `.env` as `TMDB_API_KEY=...`, then
  `python scripts/fetch_images.py` and `python scripts/tag_images.py`. The CLIP labels are already committed in
  `data/derived/image_traits.csv`, so this step is optional.

Then `python scripts/run_experiments.py movies` (about 15 min) and `python scripts/run_experiments.py zozo` (about 8 min)
write `results/`. Open [notebooks/analysis.ipynb](notebooks/analysis.ipynb) for the full walk-through.

```
src/simulate.py      viewers' tastes, image themes, the play model
src/policies.py      explore / learn / serve loop, one best image vs personalised
src/ope.py           IPS, SNIPS, DM, DR + bootstrap intervals
src/obd.py           the real-click analyses
src/experiments.py   one function per movie experiment
src/figures.py       the charts
```

## Credits

- Movie and image data from [TMDB](https://www.themoviedb.org/). *This product uses the TMDB API but is not
  endorsed or certified by TMDB.* Images are not redistributed. Only the eight CLIP scores per image are committed.
- F. Maxwell Harper and Joseph A. Konstan. 2015. *The MovieLens Datasets: History and Context.* ACM TiiS 5(4).
- Yuta Saito, Shunsuke Aihara, Megumi Matsutani, Yusuke Narita. 2020. *A Large-scale Open Dataset for Bandit
  Algorithms.* [arXiv:2008.07146](https://arxiv.org/abs/2008.07146).
- CLIP model: OpenCLIP ViT-B/32 trained on LAION-2B.
- Inspired by Netflix's public write-ups on artwork personalisation. This is an independent project and is not
  affiliated with Netflix or ZOZO.
