# Talent Market Brief: Data Analyst, Bangalore

## Summary
In a sample of 45 postings for Data Analyst roles in Bangalore, we observed 39 distinct employers actively recruiting. Top employers such as Eurofins GSC IT DC are driving demand, with 76% of postings added in the last 14 days.

## Insights
- [High] 45 relevant postings in a sample of 57 fetched, from 39 employers; median posting age 9.5 days. Top hirers: Eurofins GSC IT DC (4), Smiths Detection (2), Target (2). _(based on 45 postings)_
- [Low] Median annual pay is INR 1,450,000 (middle 50%: 1,100,000-1,600,000). Only 11% of postings disclose pay. _(based on 5 postings)_
- [Low] SQL is requested in 4 of 45 postings (9%). _(based on 4 postings)_
- [Low] Power BI is requested in 3 of 45 postings (7%). _(based on 3 postings)_
- [Low] Python is requested in 2 of 45 postings (4%). _(based on 2 postings)_

## Recommendations
- **Suggested job title:** Data Analyst
- **Salary band:** INR 1,100,000-1,600,000 per year (median 1,450,000)
- **Lead the job description with:** SQL, Power BI, Python, DAX, Power Query, PL/SQL

## Hiring outlook
**Competitive**: The market is competitive due to 39 different employers competing and 76% of postings being under 14 days old.

## Run notes
- Postings fetched: 57; analysed: 57; broadening retries: 0
- No clarifying questions were needed.
- Assumptions and warnings:
  - Fetch attempt 1: 3 queries, 60 postings returned, 57 new after dedupe.
  - 57 unique postings fetched; 54 title-matched.
  - Merged 15 distinct skill strings into 15 canonical skills.
  - Salaries Adzuna marks as predicted are treated as undisclosed; the pay period (hourly, monthly, annual...) is read by the LLM from each posting and converted to annual in code. Postings whose period is unclear are left out of the pay figures.
  - Hiring outlook is a rule-based proxy from posting volume, employer count, recency and skills load.
