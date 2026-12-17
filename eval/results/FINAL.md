# Audio Q&A: final held-out evaluation

**Qwen top 5 was fastest on the laptop and gave the most answers supported by their citations. It no longer led on correctness.** Ministral top 5 led on judge-scored correctness, but fewer of its answers were fully supported by their citations. No configuration refused more than half of the questions labeled unanswerable.

## What was tested

The library contained 60 AMI meetings. The final set contained 1,037 questions: 827 answerable and 210 unanswerable. It excluded the four development meetings and the IDs in the Stage 4 model-selection sample. Search used the reference recording selection where available, not automatic recording discovery across the entire library. The three configurations each answered the same questions on Kaggle T4 hardware with Ollama 0.40.22. The model digests matched the laptop's; the runtime versions differed. The laptop re-ran the same fixed 150-question subset for each configuration, for latency only. The final ranking uses Kaggle outputs only.

GPT-6.3 Astra scored 2,673 non-refused system outputs across the three configurations. System refusals on answerable questions score zero. Invalid JSON and outputs without a valid citation can also trigger a system refusal. Correctness gives half credit for a partly correct answer. Faithfulness is the share of answered, answerable questions for which all claims were supported by the cited passages. Citation measurements use overlap with mapped reference evidence; they do not establish claim support. Percentages in brackets are 95% intervals.

## Answer quality

| Configuration | Correctness, n=827 | Fully correct, n=827 | Faithfulness, n varies | Citation precision / recall, n varies |
|---|---:|---:|---:|---:|
| Qwen 3.5 9B, top 5 | 51.0 [48.5–53.4] | 23.5 [20.4–26.7] | 59.3 [54.2–64.2], n=767 | 69.3 [65.8–72.8] / 82.0 [78.6–85.3], n=756 |
| Qwen 3.5 9B, top 8 | 53.4 [51.3–55.5] | 25.5 [22.7–28.5] | 55.5 [50.8–60.1], n=791 | 69.4 [66.2–72.5] / 85.5 [83.1–88.1], n=779 |
| Ministral 3 8B, top 5 | 55.6 [52.6–58.5] | 27.9 [24.0–31.9] | 37.2 [34.0–40.4], n=782 | 66.0 [62.7–69.0] / 88.0 [85.3–90.7], n=772 |

Compared on the same 827 answerable questions, Qwen top 5 scored **2.4 points below** Qwen top 8 (95% interval 0.8–4.0 points below) and **4.5 points below** Ministral (2.0–6.9 points below). Among questions both systems answered, Qwen top 5's faithfulness was **3.7 points higher** than Qwen top 8 (0.7–6.6, n=758) and **22.7 points higher** than Ministral (18.8–26.4, n=737). These are comparisons under the selected judge, not a human-scored ranking across all three models.

## Retrieval and error analysis

| Ranked passages | At least one reference place found, n=815 | All required places found on multi-place questions, n=58 |
|---|---:|---:|
| 1 | 61.8 [57.8–65.8] | 3.4 [0.0–10.0] |
| 5 | 94.7 [92.6–96.7] | 62.1 [49.5–79.5] |
| 8 | 99.0 [98.2–99.7] | 81.0 [70.1–96.1] |
| 10 | 99.5 [99.0–99.9] | 86.2 [73.3–100.0] |

Twelve answerable questions without aligned timestamps are excluded from retrieval and citation overlap metrics, but not from correctness. A hit is at least 0.3 s of overlap; this is an evidence-location test, not proof that the transcript or passage contains enough information to answer. For Qwen top 5, **582 of 622** aligned questions with imperfect answers still had at least one location hit. Merely retrieving one matching passage is not enough. The gap between one hit and all required places is especially important for multi-place questions.

| Configuration | Refusal precision | Refusal recall, n=210 | Answerable questions wrongly refused, of 827 | Unanswerable questions given an answer, of 210 |
|---|---:|---:|---:|---:|
| Qwen top 5 | 63.4 [55.6–71.3], n=164 | 49.5 [42.0–57.1] | 60 | 106 |
| Qwen top 8 | 71.4 [61.6–81.7], n=126 | 42.9 [36.8–49.7] | 36 | 120 |
| Ministral top 5 | 69.6 [62.4–77.5], n=148 | 49.0 [41.8–56.2] | 45 | 107 |

The main measure counts verified system refusals, not answers that sound like a refusal. On Qwen top 5, GPT found that 5 additional outputs conveyed a refusal, giving 51.9% on that separate measure. GPT marked 70 of its 106 false answers unsupported by their citations. Of the 106, 105 were MISeD items and one was an original item: **105/176 vs 1/34**. The combined rate depends on the dataset mix. Spot-check public labels before assuming all 105 are model failures.

**Refusal follow-up, not applied:** On a new tuning split grouped by meeting, review public false answers against the transcript. Separate wrong gold labels, missing evidence, incomplete evidence, and answers that overstate the cited text. Then compare the existing answerable flag against a requirement to cite a specific supporting turn, and against a second-pass verifier for uncertain answers. Do not use a global reranker floor as the default: the development test showed it rejected legitimate answers. Select an acceptable trade-off with the owner before testing on new held-out meetings. Report refusal recall, refusal precision, lost correct answers, and added p95 latency together. Do not tune on the final set above.

## Latency

| Configuration | Laptop generation median / p95, n=150 | T4 generation median / p95, n=1,037 | Laptop retrieval + generation median / p95, n=150 |
|---|---:|---:|---:|
| Qwen top 5 | 3.43 [3.18–3.57] / 6.28 [5.57–7.96] s | 6.33 [6.17–6.46] / 10.54 [10.17–10.93] s | 4.13 / 7.27 s |
| Qwen top 8 | 4.10 [3.90–4.30] / 7.56 [6.15–8.24] s | 8.51 [8.28–8.66] / 13.38 [13.04–13.89] s | 4.84 / 8.50 s |
| Ministral top 5 | 4.60 [4.33–4.98] / 11.62 [8.60–12.95] s | 8.16 [7.85–8.40] / 19.96 [17.41–22.66] s | 5.25 / 12.48 s |

The laptop totals sum recorded retrieval and generation timings by question from separate runs. They do not include every overhead in a live app. Across the full laptop retrieval run (n=1,037), median embedding was **125 ms**, search **2 ms**, and reranking **620 ms**.

From adding an 11–31 minute recording, the laptop prototype reached a complete first answer in **26.1 s median [24.2–30.2]** in 12 subsequent trials (*small sample*). Transcript ready: 13.4 s median; search ready: 14.9 s; first token: 24.4 s. The separate first-process trial took 22.1 s (n=1). Models were switched between stages; subsequent does not mean the answer model was already resident. One trial took **71.3 s**; service logs showed an unusually slow model weight load. The test does not establish a typical p95 for new recordings.

## Judge calibration

The owner labeled 100 cases selected by answerability and system behavior. GPT judged the same 70 non-refused laptop Qwen top-5 answers; Gemma 4 31B scored all 100 cases. The table excludes outcomes fixed by rule to avoid inflating independent agreement. Agreement intervals are Wilson; Cohen's kappa adjusts for chance. This sample does not measure agreement on Ministral or Qwen top 8.

| Metric | GPT vs human: exact agreement; kappa | Gemma vs human: exact agreement; kappa |
|---|---:|---:|
| Correctness (n=50) | 74.0% [60.4–84.1]; 0.52 | 78.0% [64.8–87.2]; 0.63 |
| Faithfulness (n=70) | 82.9% [72.4–89.9]; 0.66 | 67.1% [55.5–77.0]; 0.12 |
| Refusal wording (n=20, *small sample*) | 100% [83.9–100]; undefined | 95.0% [76.4–99.1]; 0.00 |

GPT agreed more often on faithfulness in this sample. Neither judge is a substitute for human labels, and broad correctness intervals do not support choosing a better correctness judge here. The human refusal labels had no variation on the 20 independently judged cases, so agreement is not evidence that the judges can recognize both classes. GPT and Gemma agreed on 72.0% of correctness and 52.9% of faithfulness cases.

## Recommendation and reproducibility

Keep **Qwen top 5 as the recommended working default** if cited support and laptop speed matter most. Choose Qwen top 8 if covering more evidence is more important and the higher missed-refusal rate is acceptable. Ministral is the correctness leader under GPT scoring, but its lower faithfulness is a material trade-off. The final app default is an owner decision; this report does not change it.

The offline scoring script is `eval/final_score.py`; full results with denominators, intervals, paired comparisons, timing splits and question-type results are in the local `eval/results/final/stage5_scores.json`. Quality intervals use 2,000 bootstrap resamples grouped by meeting, with multi-meeting or unscoped items pooled as a separate cluster. Latency uses question or trial bootstrap intervals; subgroup results with fewer than 30 observations are flagged. Intervals describe variation within the available benchmark; they do not account for judge bias or incomplete gold evidence. Earlier speech results, including the Whisper baseline, remain in `eval/results/SPEECH.md`. This stage reused those measurements rather than repeating speech runs.
