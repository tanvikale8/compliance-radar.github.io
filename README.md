# Compliance Lead Radar (Maharashtra)

Finds active companies whose profile resembles that of struck-off companies, to help decide whom to check first.

**Live app:** https://tanvikale8appio-tm9meiuw997lgz7hnmbzu3.streamlit.app/

## Data
MCA Company Master Data from data.gov.in. This repository holds a random sample of 100,000 Maharashtra records with names and CINs removed. The app uses 95,253 Active or Struck Off records.

## Method
Random forest on company age, paid-up and authorised capital, sector, RoC office and company class. 80% training, 20% testing.

## Findings
- Test ROC AUC: 0.89.
- Strike-off rate falls as capital rises: 35.6% for up to ₹1 lakh, 4.3% above ₹1 crore.
- Median age today: 19 years for struck-off companies, 6 years for active ones.

## Limitations
- About 83% of records with ₹0 paid-up capital are struck off, compared with 20% of the others. This may be a data recording issue. Without those records, test ROC AUC is 0.87.
- Age is counted up to today, not to the strike-off date.
- No filing history. A score is not a probability or proof of non-compliance.
