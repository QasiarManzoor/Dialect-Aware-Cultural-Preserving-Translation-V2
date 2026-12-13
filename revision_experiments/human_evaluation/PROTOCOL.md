# Human evaluation protocol — DACTS (Reviewer 2, comment 6)

## Design

- **Sample:** 200 test sentences from Dial2MSA-Verified, 50 per dialect (EGY, GLF, LEV, MGR), drawn with seed 42. Within each dialect, 15 sentences contain at least one cultural marker from the 32-entry lexicon and 35 do not, so 60 items (30%) can be judged for marker preservation.
- **Systems:** DACTS (the reported configuration) and source copy (no normalisation) as the reference condition. In each row the two outputs appear as A and B in random order (DACTS is A in 96 rows and B in 104). Annotators are not told which is which.
- **Annotators:** three native speakers of Arabic with good command of MSA, ideally with familiarity across the four regional varieties. Each annotator rates all 200 items independently, in their own copy of the sheet (`Annotation_sheet_A1/A2/A3.xlsx`).
- **Judgements per output:** adequacy (1–5), fluency (1–5), and markers preserved (Yes / No / N/A). The definitions are in the Instructions tab of each sheet.
- **Effort:** about 30–40 seconds per row, i.e., 2–3 hours per annotator, in sessions of at most one hour.

## Files

| File | Who uses it |
| --- | --- |
| `Annotation_sheet_A1.xlsx`, `_A2`, `_A3` | One per annotator. Fill only the yellow cells. |
| `Key_DO_NOT_SHARE.xlsx` | Authors only: maps each item to the blinded systems, its test-set line and whether it contains a marker. |
| `analyze_human_eval.py` | Authors: computes the results once the three sheets are back. |

## Running the analysis

```
pip install pandas openpyxl scipy
python analyze_human_eval.py Key_DO_NOT_SHARE.xlsx Annotation_sheet_A1.xlsx Annotation_sheet_A2.xlsx Annotation_sheet_A3.xlsx
```

It prints and saves `human_eval_results.csv` with, per system and per dialect, mean adequacy and fluency with 95% bootstrap intervals, a two-sided Wilcoxon signed-rank test of DACTS against source copy on item means, the share of marker-bearing items judged "preserved", and Krippendorff's alpha (ordinal for the 1–5 scales, nominal for markers).

## Reporting in the manuscript

Once the results exist, add a subsection "Human Evaluation" to Section 4 that states: the sample design above; the annotators' profile and that they were not told which system produced which output; mean adequacy and fluency for DACTS and source copy, overall and per dialect, with intervals and Wilcoxon p-values; the marker-preservation share on the 60 marker items; and Krippendorff's alpha. Then remove the sentence in Section 5.1 that says the results include no human evaluation, and update the Ethics declaration if your institution requires approval for annotation work.
