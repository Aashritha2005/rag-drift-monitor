# Regression report

- before: `policyfinder-http-hybrid`, Campus Policy Finder service, default hybrid mode (BM25 + bge-small dense), port 8078
- after: `policyfinder-http`, Campus Policy Finder service, RETRIEVAL_MODE=bm25, port 8077
- scope: all questions, 40 paired questions

## Verdict: ALERT

| | before | after | change |
|---|---|---|---|
| end to end | 24/40 (60.0%) | 14/40 (35.0%) | -25.0% |
| answered (answerable questions) | 83.3% | 33.3% | -50.0% |

- paired difference: **-25.0%**, 95% bootstrap interval [-42.5%, -7.5%]
- McNemar exact on the 16 questions that changed: **p = 0.0213** (13 broke, 3 fixed)
- answer-rate change: McNemar p = 0.0007
- with 40 questions, this test can only reliably detect a change of about **27%** (80% power, alpha 0.05, unpaired approximation; the pairing makes the real threshold smaller, so read this as a ceiling). A smaller change is not evidence of no change.

## Questions whose result changed

| question | before | after |
|---|---|---|
| oak-dev-01: What GPA puts a student in good standing at Oakton College? | fail | pass (fixed) |
| oak-dev-04: How does a student withdraw from a class at Oakton? | pass | fail (broke) |
| gd-dev-07: Can a student carry a mobile phone into the examination hall at GD Goenka? | pass | fail (broke) |
| gd-dev-08: How early must a GD Goenka student report to the examination centre? | pass | fail (broke) |
| gd-dev-09: How late can a GD Goenka student arrive before the invigilator may refuse admission to the exam hall? | pass | fail (broke) |
| ev-dev-11: How many hours per semester make an undergraduate student full-time at the University of Evansville? | pass | fail (broke) |
| ev-dev-12: What share of attempted credit hours must an Evansville student complete to keep financial aid? | pass | fail (broke) |
| dev-un-16: What is the price of a vegetarian thali in the campus cafeteria? | pass | fail (broke) |
| oak-tst-22: What term GPA makes an Oakton student a President's Scholar? | pass | fail (broke) |
| gd-tst-26: How long does GD Goenka keep a student's caution fee refundable after they leave? | pass | fail (broke) |
| gd-tst-30: When must a GD Goenka student tie up the answer book before the exam ends? | pass | fail (broke) |
| ev-tst-33: What maximum time frame does Evansville allow for finishing a degree? | pass | fail (broke) |
| tst-un-37: How much does a student parking permit cost? | pass | fail (broke) |
| tst-un-38: What is the monthly fee for the campus gym membership? | fail | pass (fixed) |
| tst-un-39: Does the college accept cryptocurrency for tuition payments? | pass | fail (broke) |
| tst-un-40: How much will the bookstore pay for buying back a used textbook? | fail | pass (fixed) |
