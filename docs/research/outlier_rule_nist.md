# Outlier rule: modified z-score (Iglewicz and Hoaglin), via NIST/SEMATECH e-Handbook

Source: NIST/SEMATECH e-Handbook of Statistical Methods, section 1.3.5.17 "Detection of Outliers", https://www.itl.nist.gov/div898/handbook/eda/section3/eda35h.htm (READ 2026-10-26). The Iglewicz and Hoaglin book itself was not read (UNREAD).

Quotes:
> "Although it is common practice to use Z-scores to identify possible outliers, this can be misleading (particularly for small sample sizes)."
> "Iglewicz and Hoaglin recommend using the modified Z-score" M_i = 0.6745 (x_i - median) / MAD, "with MAD denoting the median absolute deviation and x~ denoting the median."
> "These authors recommend that modified Z-scores with an absolute value of greater than 3.5 be labeled as potential outliers."
> "Identifying an observation as an outlier depends on the underlying distribution of the data."
> "it is recommended that you generate a normal probability plot of the data before applying an outlier test."
> For lognormal data, "you can transform the data to normality by taking the logarithms of the data" before applying the outlier tests.

Use in advantage-race: step 2 glitch flag (docs/decisions.md D23).
