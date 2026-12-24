# Salivary pH and life satisfaction: analysis code

Analysis and figure code for a study asking whether salivary pH is related to
life satisfaction once sleep quality and perceived stress are taken into account.

**Status:** the paper is under review. Results are not reported here until it is published.

**My role:** co-author and lead data analyst, responsible for the statistics and figures.

## The question

Life satisfaction, sleep and stress tend to move together. If pH and life
satisfaction look related, is that a real association, or is it just sleep and
stress showing up in both?

## The data

111 complete cases, four variables per person:

| Variable | Measure | Range |
|---|---|---|
| Salivary pH | Saliva sample | continuous |
| Life satisfaction | Satisfaction With Life Scale (SWLS) | 5 to 35 |
| Sleep quality | Pittsburgh Sleep Quality Index (PSQI), higher is worse | 0 to 21 |
| Perceived stress | Perceived Stress Scale (PSS-10) | 0 to 40 |

**Participant data is not in this repo.** `sample_data/synthetic.csv` holds random,
made-up values with the same columns, so the scripts can be run and checked. Any
number you get from it is meaningless as a finding.

## The method

The main test is a **partial Spearman correlation** between pH and life
satisfaction, controlling for sleep and stress.

- **Why Spearman:** questionnaire totals are ordinal, and rank correlation does not assume normality or a straight line.
- **Why partial:** it removes the part of the relationship that sleep and stress explain.
- **How:** rank each variable, build the rank correlation matrix, invert it, and read the partial correlation from the result. The p-value uses a t distribution with n − k − 2 degrees of freedom, where k is the number of controls.

The tests check this against a second method, which regresses the control ranks
out of both variables and correlates what is left. The two agree to 10 decimal places.

## What each file does

| File | Purpose |
|---|---|
| `PartialSpearman.py` | Main analysis: plain and partial rank correlation, side by side |
| `VariableHistograms.py` | Distribution of each variable |
| `PHSWLSScatter.py` | pH against life satisfaction with a trend line |
| `CorrelationHeatmap.py` | Pairwise Pearson correlations |
| `PLOSExport.py` | All three manuscript figures as print-ready TIFFs, plus a check on the lowest pH value |
| `make_sample_data.py` | Creates the made-up sample file |

## Run it

```bash
pip install -r requirements.txt
python PartialSpearman.py --csv sample_data/synthetic.csv
python PLOSExport.py --csv sample_data/synthetic.csv
```

To run the tests: `pip install pytest`, then `pytest`.

## Limits

- This is a correlation analysis, so it can show association but not cause.
- Sleep, stress and life satisfaction are self-reported.
- Only sleep and stress are controlled for. Other influences on saliva pH, such as recent food or drink, are not modeled in this code.
