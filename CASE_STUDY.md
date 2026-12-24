# Case study: does portfolio insurance raise geometric return?

Mark Spitznagel's test for a safe haven is simple: hold it only if adding it raises the compound growth rate (CAGR) of the whole portfolio. This case study runs that test, and the critics' tests, on every safe-haven candidate in InsurePort's catalog, on three portfolios, over 36.8 years of daily data. It asks four questions: does insurance raise geometric return, for which sleeves, at what size, and how robust is the answer?

Every number below is copied from [`figures/case_study_tables.md`](figures/case_study_tables.md), which `python scripts/case_study.py` writes in the same run that draws the figures. Option prices are **model-priced** (Black-Scholes-Merton on a VIX / SKEW volatility surface, `src/insureport/pricing.py`), not traded quotes, so every option result is conditional on that pricer. Cboe index levels before each index's launch are Cboe back-tests. Universa figures are self-reported, hypothetical and window-dependent. This is research, not investment advice; InsurePort is not affiliated with Universa Investments, Cboe or Cambria.

## Summary of findings

Under model prices, giving part of a portfolio to index puts did not raise its compound growth. (Puts bought with leverage on top of a full core are a separate test: section 5.) All six model-priced option presets (the Universa-style 96.67/3.33 portfolio and its 98/2 variant, the *Dao of Capital* ch. 9 prototype, a 10/25 put spread, a 5% protective put and a 95-110 collar), the TAIL proxy and the real Cboe PPUT and CLL index levels have w* = 0.00%: the CAGR-maximizing weight is none, and the verdict is "not cost-effective" on the S&P 500, 60/40 and concentrated-tech cores alike. What the hedge costs depends on when its puts are sold. At 3.33% of the S&P 500 core the Universa-style sleeve costs 163 bp a year when they are never sold early, 113 bp with the preset's crash sales and 87 bp when all are sold at the strike (table t08b). From March 2008 to March 2020, the window of Universa's April 2020 letter, the preset compounds at 9.14% a year against 7.92% for the S&P 500 and a self-reported 11.50% (table t09b). The positive weights on the S&P 500 core come from gold (w* 35.00%, +35 bp a year, cost-effective but fragile), trend following (65.00%, +23 bp, not cost-effective because its 25-year bootstrap median is negative) and the Cboe VXTH index (10.00%, +1 bp, fragile). On the 60/40 core, trend, gold, VXTH and PPUT3M reach w* = 100.00%: they beat the 60/40 by replacing it, and their volatility tax rises rather than falls (table t03c), so that gain is more equity-like return over this sample, not insurance. Nothing carved out of the concentrated-tech core raises its CAGR. The far-out-of-the-money results depend on the pricer: one assumption at a time, the Universa-style sleeve's dCAGR at 3.33% runs from -168 bp to +523 bp and the Dao preset's at 0.50% from -373 bp to +431 bp (table t08). They hold under model prices only, and the far wing of the smile decides them.

**Table t00_summary: w*, dCAGR at w* and the verdict per candidate and core.**

w* = the CAGR-maximizing sleeve weight (no cap); dCAGR = CAGR at w* minus the core's; the verdict is catalog.evaluate's.

| candidate | archetype | spx: w_star | spx: d_cagr_bp | spx: verdict | 6040: w_star | 6040: d_cagr_bp | 6040: verdict | tech: w_star | tech: d_cagr_bp | tech: verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| universa_model | insurance | 0.00% | +0 | not cost-effective | 0.00% | +0 | not cost-effective | 0.00% | +0 | not cost-effective |
| universa_2023 | insurance | 0.00% | +0 | not cost-effective | 0.00% | +0 | not cost-effective | 0.00% | +0 | not cost-effective |
| dao_ch9 | insurance | 0.00% | +0 | not cost-effective | 0.00% | +0 | not cost-effective | 0.00% | +0 | not cost-effective |
| put_spread | insurance | 0.00% | +0 | not cost-effective | 0.00% | +0 | not cost-effective | 0.00% | +0 | not cost-effective |
| prot_put | insurance | 0.00% | +0 | not cost-effective | 0.00% | +0 | not cost-effective | 0.00% | +0 | not cost-effective |
| collar | insurance | 0.00% | +0 | not cost-effective | 0.00% | +0 | not cost-effective | 0.00% | +0 | not cost-effective |
| pput_idx | insurance | 0.00% | +0 | not cost-effective | 0.00% | +0 | not cost-effective | 0.00% | +0 | not cost-effective |
| pput3m_idx | insurance | 0.00% | +0 | not cost-effective | 100.00% | +73 | cost-effective (robust) | 0.00% | +0 | not cost-effective |
| cll_idx | insurance | 0.00% | +0 | not cost-effective | 0.00% | +0 | not cost-effective | 0.00% | +0 | not cost-effective |
| vxth_idx | insurance | 10.00% | +1 | cost-effective (fragile) | 100.00% | +180 | cost-effective (fragile) | 0.00% | +0 | not cost-effective |
| tail | insurance | 0.00% | +0 | insufficient history | 0.00% | +0 | insufficient history | 0.00% | +0 | insufficient history |
| tail_proxy | insurance | 0.00% | +0 | not cost-effective | 0.00% | +0 | not cost-effective | 0.00% | +0 | not cost-effective |
| tbills | store_of_value | 0.00% | +0 | not cost-effective | 0.00% | +0 | not cost-effective | 0.00% | +0 | not cost-effective |
| ust10 | store_of_value | 0.00% | +0 | not cost-effective | 0.00% | +0 | not cost-effective | 0.00% | +0 | not cost-effective |
| tlt | store_of_value | 0.00% | +0 | not cost-effective | 0.00% | +0 | not cost-effective | 0.00% | +0 | not cost-effective |
| ief | store_of_value | 0.00% | +0 | not cost-effective | 0.00% | +0 | not cost-effective | 0.00% | +0 | not cost-effective |
| gold | insurance | 35.00% | +35 | cost-effective (fragile) | 100.00% | +240 | cost-effective (fragile) | 0.00% | +0 | not cost-effective |
| trend | alpha | 65.00% | +23 | not cost-effective | 100.00% | +231 | cost-effective (robust) | 0.00% | +0 | not cost-effective |
| dbmf | alpha | 0.00% | +0 | insufficient history | 60.00% | +62 | insufficient history | 0.00% | +0 | insufficient history |
| sixty_forty | baseline | 0.00% | +0 | not cost-effective | 0.00% | +0 | not cost-effective | 0.00% | +0 | not cost-effective |

How to read it: w* is the sleeve weight that maximizes historical CAGR on the candidate's grid (no drawdown cap); dCAGR is the CAGR at w* minus the core's, in basis points a year; at w* = 0 every hedged-minus-unhedged statistic is 0 by construction. A w* of 0 is not an artefact of the grid: a tenth of each candidate's smallest weight was tried too (the note to table t03). A verdict of "cost-effective (robust)" needs a positive historical dCAGR, a positive median 25-year dCAGR in the book-style annual bootstrap and every robustness check passing (rolling 10-year windows, the sample since 2015, the sample without the best crash year, two other crash-year thresholds and, for option sleeves, other purchase days, crash sales a day late, mid fills and dearer far puts); "fragile" means at least one check failed; under 10 years of history is "insufficient history" (`catalog.evaluate`).

## Setup

**Data and run parameters** (the tables file's header, verbatim): Generated by `python scripts/case_study.py` on 2026-12-23: market panel 1990-01-02 .. 2026-10-09 (9261 trading days), seed 0, drawdown cap 30%, 2 bp per trade on each leg, 2000 block-bootstrap and 10000 book-bootstrap paths, pricing at the catalog defaults (m 1, beta 0.25, nu 1, h 0.04, z_cap inf). Cores: spx = S&P 500 TR; 6040 = 60/40 (S&P 500 TR / 10-year Treasury proxy, monthly); tech = concentrated tech sample (proxy-filled). Proxy-filled with the S&P 500 TR before their first price: NVDA, AMZN, GOOGL. First prices: AGG 2003-09-29, DBMF 2019-05-08, GLD 2004-11-18, IEF 2002-07-30, TAIL 2017-04-06, TLT 2002-07-30, AAPL 1980-12-12, MSFT 1986-03-13, NVDA 1999-01-22, AMZN 1997-05-15, GOOGL 2004-08-19, DGS10 1962-01-02, pput3m 2004-03-19. w_eval = w* when positive, else the preset's own weight (universa_model 3.33%, universa_2023 2%, dao_ch9 0.5%), else the smallest grid weight. Rates in %, bp = basis points a year. Panel coverage notes (data.load_market; the VIX9D, VIX3M, VIX6M and VIX1Y pillars are regression-filled before their first date): vix9d: 5296 of 9261 rows missing (data from 2011-01-04); vix3m: 4170 of 9261 rows missing (data from 2006-07-17); vix6m: 4538 of 9261 rows missing (data from 2008-01-02); vix1y: 4287 of 9261 rows missing (data from 2007-01-03); skew: 3 of 9261 rows missing (data from 1990-01-02); cll: 4703 of 9261 rows missing (data from 2008-08-26); vxth: 4097 of 9261 rows missing (data from 2006-03-31).

**Cores.** Three portfolios, each a daily return series from the first trading day of 1990:
- `spx`: the S&P 500 total return index (Yahoo ^SP500TR);
- `6040`: 60% S&P 500 TR and 40% a constant-maturity 10-year Treasury par bond priced off FRED DGS10, rebalanced at every month-end;
- `tech`: the sample portfolio `samples/tech_concentrated.csv` (AAPL, MSFT, NVDA, AMZN, GOOGL by share count, weighted at their last prices), with each ticker holding the S&P 500 TR before its first price (proxy fill). This core is chosen with hindsight from today's winners, so its growth is survivorship-biased; it is here to test a concentrated, high-beta book, not to forecast one.

**Candidates.** Every entry of `catalog.CANDIDATES`: option sleeves priced by the model (`universa_model`, `universa_2023`, `dao_ch9`, `put_spread`, `prot_put`, `collar`), real Cboe strategy indices (`pput_idx`, `pput3m_idx`, `cll_idx`, `vxth_idx`), Cambria's TAIL ETF and a TAIL proxy rebuilt from its filings, T-bills (AQR's "hold less equity" baseline), Treasuries (`ust10`, `tlt`, `ief`), gold, S&P 500 trend following, a managed-futures ETF (`dbmf`) and a 60/40 reference row. Each one runs on each core over the dates both have; table t02 gives every sample window.

**Engine.** The portfolio holds (1 - w) of the core and w of the sleeve and resets to those weights on the candidate's calendar (year-end for most, quarter-end for `universa_2023`, the option sleeve's own roll dates for `dao_ch9`, `prot_put` and `collar`), paying the per-trade cost above on both legs. The sleeve is a daily return series per unit of sleeve capital; a premium sleeve that is wiped out is refilled at the next reset. The option presets buy a quarter of a month's options each week, the Dao preset all of them once a month. In a crash the two Universa presets sell each put in fifths, from half-way to its strike down to the strike, and hold the core with the money until the next reset (METHODOLOGY section 4.3). Sizing: w* is the uncapped CAGR maximum (empirical Kelly), w_cap the CAGR maximum among weights whose maximum drawdown stays within the 30% cap. The robustness and dice experiments read each candidate at w_eval, as the header defines it, because at w* = 0 there is nothing left to measure. The sensitivity sweep and the crisis windows hold the Universa and Dao presets at their published weights, 3.33% and 0.50%.

<details>
<summary>Table t02_candidates: candidates and their sample windows (click to expand)</summary>

| core | candidate | archetype | kind | model_priced | sample_start | sample_end | years | n_crashes_in_sample |
|---|---|---|---|---|---|---|---|---|
| spx | universa_model | insurance | option | yes | 1990-01-02 | 2026-10-09 | 36.8 | 10 |
| spx | universa_2023 | insurance | option | yes | 1990-01-02 | 2026-10-09 | 36.8 | 10 |
| spx | dao_ch9 | insurance | option | yes | 1990-01-02 | 2026-10-09 | 36.8 | 10 |
| spx | put_spread | insurance | option | yes | 1990-01-02 | 2026-10-09 | 36.8 | 10 |
| spx | prot_put | insurance | option | yes | 1990-01-02 | 2026-10-09 | 36.8 | 10 |
| spx | collar | insurance | option | yes | 1990-01-02 | 2026-10-09 | 36.8 | 10 |
| spx | pput_idx | insurance | index | no | 1990-01-02 | 2026-10-09 | 36.8 | 10 |
| spx | pput3m_idx | insurance | index | no | 2004-03-19 | 2026-10-09 | 22.6 | 7 |
| spx | cll_idx | insurance | index | no | 2009-10-16 | 2026-10-09 | 17 | 6 |
| spx | vxth_idx | insurance | index | no | 2006-03-31 | 2026-10-09 | 20.5 | 7 |
| spx | tail | insurance | etf | no | 2017-04-06 | 2026-10-09 | 9.51 | 4 |
| spx | tail_proxy | insurance | composite | yes | 1990-01-02 | 2026-10-09 | 36.8 | 10 |
| spx | tbills | store_of_value | series | no | 1990-01-02 | 2026-10-09 | 36.8 | 10 |
| spx | ust10 | store_of_value | series | no | 1990-01-02 | 2026-10-09 | 36.8 | 10 |
| spx | tlt | store_of_value | etf | no | 2002-07-30 | 2026-10-09 | 24.2 | 7 |
| spx | ief | store_of_value | etf | no | 2002-07-30 | 2026-10-09 | 24.2 | 7 |
| spx | gold | insurance | etf | no | 2004-11-18 | 2026-10-09 | 21.9 | 7 |
| spx | trend | alpha | series | no | 1990-01-02 | 2026-10-09 | 36.8 | 10 |
| spx | dbmf | alpha | etf | no | 2019-05-08 | 2026-10-09 | 7.42 | 3 |
| spx | sixty_forty | baseline | composite | no | 1990-01-02 | 2026-10-09 | 36.8 | 10 |
| 6040 | universa_model | insurance | option | yes | 1990-01-02 | 2026-10-09 | 36.8 | 10 |
| 6040 | universa_2023 | insurance | option | yes | 1990-01-02 | 2026-10-09 | 36.8 | 10 |
| 6040 | dao_ch9 | insurance | option | yes | 1990-01-02 | 2026-10-09 | 36.8 | 10 |
| 6040 | put_spread | insurance | option | yes | 1990-01-02 | 2026-10-09 | 36.8 | 10 |
| 6040 | prot_put | insurance | option | yes | 1990-01-02 | 2026-10-09 | 36.8 | 10 |
| 6040 | collar | insurance | option | yes | 1990-01-02 | 2026-10-09 | 36.8 | 10 |
| 6040 | pput_idx | insurance | index | no | 1990-01-02 | 2026-10-09 | 36.8 | 10 |
| 6040 | pput3m_idx | insurance | index | no | 2004-03-19 | 2026-10-09 | 22.6 | 7 |
| 6040 | cll_idx | insurance | index | no | 2009-10-16 | 2026-10-09 | 17 | 6 |
| 6040 | vxth_idx | insurance | index | no | 2006-03-31 | 2026-10-09 | 20.5 | 7 |
| 6040 | tail | insurance | etf | no | 2017-04-06 | 2026-10-09 | 9.51 | 4 |
| 6040 | tail_proxy | insurance | composite | yes | 1990-01-02 | 2026-10-09 | 36.8 | 10 |
| 6040 | tbills | store_of_value | series | no | 1990-01-02 | 2026-10-09 | 36.8 | 10 |
| 6040 | ust10 | store_of_value | series | no | 1990-01-02 | 2026-10-09 | 36.8 | 10 |
| 6040 | tlt | store_of_value | etf | no | 2002-07-30 | 2026-10-09 | 24.2 | 7 |
| 6040 | ief | store_of_value | etf | no | 2002-07-30 | 2026-10-09 | 24.2 | 7 |
| 6040 | gold | insurance | etf | no | 2004-11-18 | 2026-10-09 | 21.9 | 7 |
| 6040 | trend | alpha | series | no | 1990-01-02 | 2026-10-09 | 36.8 | 10 |
| 6040 | dbmf | alpha | etf | no | 2019-05-08 | 2026-10-09 | 7.42 | 3 |
| 6040 | sixty_forty | baseline | composite | no | 1990-01-02 | 2026-10-09 | 36.8 | 10 |
| tech | universa_model | insurance | option | yes | 1990-01-02 | 2026-10-09 | 36.8 | 10 |
| tech | universa_2023 | insurance | option | yes | 1990-01-02 | 2026-10-09 | 36.8 | 10 |
| tech | dao_ch9 | insurance | option | yes | 1990-01-02 | 2026-10-09 | 36.8 | 10 |
| tech | put_spread | insurance | option | yes | 1990-01-02 | 2026-10-09 | 36.8 | 10 |
| tech | prot_put | insurance | option | yes | 1990-01-02 | 2026-10-09 | 36.8 | 10 |
| tech | collar | insurance | option | yes | 1990-01-02 | 2026-10-09 | 36.8 | 10 |
| tech | pput_idx | insurance | index | no | 1990-01-02 | 2026-10-09 | 36.8 | 10 |
| tech | pput3m_idx | insurance | index | no | 2004-03-19 | 2026-10-09 | 22.6 | 7 |
| tech | cll_idx | insurance | index | no | 2009-10-16 | 2026-10-09 | 17 | 6 |
| tech | vxth_idx | insurance | index | no | 2006-03-31 | 2026-10-09 | 20.5 | 7 |
| tech | tail | insurance | etf | no | 2017-04-06 | 2026-10-09 | 9.51 | 4 |
| tech | tail_proxy | insurance | composite | yes | 1990-01-02 | 2026-10-09 | 36.8 | 10 |
| tech | tbills | store_of_value | series | no | 1990-01-02 | 2026-10-09 | 36.8 | 10 |
| tech | ust10 | store_of_value | series | no | 1990-01-02 | 2026-10-09 | 36.8 | 10 |
| tech | tlt | store_of_value | etf | no | 2002-07-30 | 2026-10-09 | 24.2 | 7 |
| tech | ief | store_of_value | etf | no | 2002-07-30 | 2026-10-09 | 24.2 | 7 |
| tech | gold | insurance | etf | no | 2004-11-18 | 2026-10-09 | 21.9 | 7 |
| tech | trend | alpha | series | no | 1990-01-02 | 2026-10-09 | 36.8 | 10 |
| tech | dbmf | alpha | etf | no | 2019-05-08 | 2026-10-09 | 7.42 | 3 |
| tech | sixty_forty | baseline | composite | no | 1990-01-02 | 2026-10-09 | 36.8 | 10 |

</details>

## Results by experiment

### 1. The three cores

![Growth of $1 in the three cores](figures/cs_01_cores_growth.png)

**Table t01_cores: the three cores.**

vol_tax = arithmetic mean - geometric mean of the full calendar years; vol_tax_approx = their variance / 2.

| core | start | end | years | cagr | arith_mean | vol_tax | vol_tax_approx | ann_vol | max_dd | worst_year | tuw | downside_beta |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| spx | 1990-01-02 | 2026-10-09 | 36.8 | 10.93% | 12.71% | 1.49% | 1.47% | 17.96% | -55.25% | -37.00% | 89.42% | 1 |
| 6040 | 1990-01-02 | 2026-10-09 | 36.8 | 8.80% | 9.61% | 0.56% | 0.59% | 10.49% | -32.54% | -17.38% | 87.10% | 0.538 |
| tech | 1990-01-02 | 2026-10-09 | 36.8 | 29.62% | 38.01% | 7.85% | 9.81% | 28.35% | -64.23% | -54.76% | 88.03% | 1.16 |

**Table t01b_core_crashes: the cores over each crash window.**

| core | crash:1990 Gulf War | crash:1998 LTCM | crash:2000-02 Dot-com | crash:2007-09 GFC | crash:2010 Flash crash | crash:2011 Debt ceiling | crash:2018 Q4 | crash:2020 COVID | crash:2022 Rates | crash:2025 Tariff shock |
|---|---|---|---|---|---|---|---|---|---|---|
| spx | -19.18% | -18.84% | -47.38% | -55.25% | -15.63% | -18.64% | -19.36% | -33.79% | -24.49% | -18.75% |
| 6040 | -12.29% | -8.29% | -20.93% | -32.28% | -6.66% | -6.09% | -10.42% | -18.45% | -21.16% | -10.54% |
| tech | -24.79% | -19.17% | -53.73% | -51.90% | -23.19% | -9.82% | -30.81% | -27.46% | -37.65% | -24.24% |

The S&P 500 TR compounded at 10.93% a year against an arithmetic mean of 12.71% across full calendar years: a volatility tax of 1.49 points, close to its variance-over-two approximation of 1.47. The 60/40 compounded at 8.80% with a 0.56-point tax and a maximum drawdown of -32.54%, against -55.25% for the S&P 500. The tech sample compounded at 29.62% with a 7.85-point tax, a -64.23% drawdown and a downside beta of 1.16 to the S&P 500. The crash table shows the hedging problem in one line: the S&P 500 lost -55.25% in the 2007-09 window and -33.79% in the 2020 COVID window, and the 60/40 lost -21.16% in 2022, when its bonds fell with its stocks. Underwater charts: [S&P 500](figures/cs_02_underwater_spx.png), [60/40](figures/cs_02_underwater_6040.png), [tech](figures/cs_02_underwater_tech.png).

### 2. Candidates and their samples

Table t02 (in the setup) lists every (core, candidate) sample. The model-priced sleeves, PPUT, T-bills, the 10-year proxy and trend cover the full 36.8 years; the other Cboe indices and the ETFs start later, from 2002-07-30 for TLT and IEF to 2019-05-08 for DBMF. TAIL (9.51 years) and DBMF (7.42 years) are reported as "insufficient history" on every core, whatever their frontier says: DBMF's 60/40 frontier peaks at w* 60.00% (+62 bp) on 7.42 years that hold three crash windows. Every candidate stays in every table that applies to it; nothing is dropped for losing.

### 3. Frontiers and the cost-effectiveness plane

![Universa model frontier, S&P 500 core](figures/cs_03_frontier_spx_universa_model.png)

![Cost-effectiveness plane at w_eval, S&P 500 core](figures/cs_04_ce_plane_weval_spx.png)

<details>
<summary>Table t03_frontiers: frontiers at w* (and w_cap under the 30% drawdown cap) (click to expand)</summary>

Every w* of 0 was checked at a tenth of the candidate's smallest grid weight too. CAGR rises there for: none.

| core | candidate | archetype | years | w_star | w_cap | cagr_unhedged | cagr_star | d_cagr_bp | arith_cost_bp | vol_tax_saved_bp | maxdd_unhedged | maxdd_star | d_cagr_p50_bp | verdict | robustness |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| spx | universa_model | insurance | 36.8 | 0.00% | n/a | 10.93% | 10.93% | +0 | +0 | +0 | -55.25% | -55.25% | +0 | not cost-effective | not run |
| spx | universa_2023 | insurance | 36.8 | 0.00% | n/a | 10.93% | 10.93% | +0 | +0 | +0 | -55.25% | -55.25% | +0 | not cost-effective | not run |
| spx | dao_ch9 | insurance | 36.8 | 0.00% | n/a | 10.93% | 10.93% | +0 | +0 | +0 | -55.25% | -55.25% | +0 | not cost-effective | not run |
| spx | put_spread | insurance | 36.8 | 0.00% | n/a | 10.93% | 10.93% | +0 | +0 | +0 | -55.25% | -55.25% | +0 | not cost-effective | not run |
| spx | prot_put | insurance | 36.8 | 0.00% | n/a | 10.93% | 10.93% | +0 | +0 | +0 | -55.25% | -55.25% | +0 | not cost-effective | not run |
| spx | collar | insurance | 36.8 | 0.00% | n/a | 10.93% | 10.93% | +0 | +0 | +0 | -55.25% | -55.25% | +0 | not cost-effective | not run |
| spx | pput_idx | insurance | 36.8 | 0.00% | n/a | 10.93% | 10.93% | +0 | +0 | +0 | -55.25% | -55.25% | +0 | not cost-effective | not run |
| spx | pput3m_idx | insurance | 22.6 | 0.00% | n/a | 11.12% | 11.12% | +0 | +0 | +0 | -55.25% | -55.25% | +0 | not cost-effective | not run |
| spx | cll_idx | insurance | 17 | 0.00% | 25.00% | 14.40% | 14.40% | +0 | +0 | +0 | -33.79% | -33.79% | +0 | not cost-effective | not run |
| spx | vxth_idx | insurance | 20.5 | 10.00% | n/a | 11.24% | 11.26% | +1 | -4 | +5 | -55.25% | -54.04% | +1 | cost-effective (fragile) | rolling10 pass, since2015 fail, ex_best_crash_year fail, crash_edge_-10% pass, crash_edge_-20% pass |
| spx | tail | insurance | 9.51 | 0.00% | 10.00% | 15.29% | 15.29% | +0 | +0 | +0 | -33.79% | -33.79% | +0 | insufficient history | not run |
| spx | tail_proxy | insurance | 36.8 | 0.00% | 25.00% | 10.93% | 10.93% | +0 | +0 | +0 | -55.25% | -55.25% | +0 | not cost-effective | not run |
| spx | tbills | store_of_value | 36.8 | 0.00% | 50.00% | 10.93% | 10.93% | +0 | +0 | +0 | -55.25% | -55.25% | +0 | not cost-effective | not run |
| spx | ust10 | store_of_value | 36.8 | 0.00% | 40.00% | 10.93% | 10.93% | +0 | +0 | +0 | -55.25% | -55.25% | +0 | not cost-effective | not run |
| spx | tlt | store_of_value | 24.2 | 0.00% | 40.00% | 11.41% | 11.41% | +0 | +0 | +0 | -55.25% | -55.25% | +0 | not cost-effective | not run |
| spx | ief | store_of_value | 24.2 | 0.00% | 40.00% | 11.41% | 11.41% | +0 | +0 | +0 | -55.25% | -55.25% | +0 | not cost-effective | not run |
| spx | gold | insurance | 21.9 | 35.00% | 75.00% | 11.09% | 11.44% | +35 | -21 | +54 | -55.25% | -35.89% | +69 | cost-effective (fragile) | rolling10 fail, since2015 fail, ex_best_crash_year fail, crash_edge_-10% pass, crash_edge_-20% pass |
| spx | trend | alpha | 36.8 | 65.00% | n/a | 10.93% | 11.16% | +23 | -40 | +63 | -55.25% | -33.79% | -8 | not cost-effective | not run |
| spx | dbmf | alpha | 7.42 | 0.00% | 15.00% | 16.17% | 16.17% | +0 | +0 | +0 | -33.79% | -33.79% | +0 | insufficient history | not run |
| spx | sixty_forty | baseline | 36.8 | 0.00% | n/a | 10.93% | 10.93% | +0 | +0 | +0 | -55.25% | -55.25% | +0 | not cost-effective | not run |
| 6040 | universa_model | insurance | 36.8 | 0.00% | 1.25% | 8.80% | 8.80% | +0 | +0 | +0 | -32.54% | -32.54% | +0 | not cost-effective | not run |
| 6040 | universa_2023 | insurance | 36.8 | 0.00% | n/a | 8.80% | 8.80% | +0 | +0 | +0 | -32.54% | -32.54% | +0 | not cost-effective | not run |
| 6040 | dao_ch9 | insurance | 36.8 | 0.00% | n/a | 8.80% | 8.80% | +0 | +0 | +0 | -32.54% | -32.54% | +0 | not cost-effective | not run |
| 6040 | put_spread | insurance | 36.8 | 0.00% | 2.25% | 8.80% | 8.80% | +0 | +0 | +0 | -32.54% | -32.54% | +0 | not cost-effective | not run |
| 6040 | prot_put | insurance | 36.8 | 0.00% | 35.00% | 8.80% | 8.80% | +0 | +0 | +0 | -32.54% | -32.54% | +0 | not cost-effective | not run |
| 6040 | collar | insurance | 36.8 | 0.00% | 20.00% | 8.80% | 8.80% | +0 | +0 | +0 | -32.54% | -32.54% | +0 | not cost-effective | not run |
| 6040 | pput_idx | insurance | 36.8 | 0.00% | n/a | 8.80% | 8.80% | +0 | +0 | +0 | -32.54% | -32.54% | +0 | not cost-effective | not run |
| 6040 | pput3m_idx | insurance | 22.6 | 100.00% | n/a | 7.95% | 8.68% | +73 | +113 | -41 | -32.54% | -39.86% | +53 | cost-effective (robust) | rolling10 pass, since2015 pass, ex_best_crash_year pass, crash_edge_-10% pass, crash_edge_-20% pass |
| 6040 | cll_idx | insurance | 17 | 0.00% | 0.00% | 9.52% | 9.52% | +0 | +0 | +0 | -21.66% | -21.66% | +0 | not cost-effective | not run |
| 6040 | vxth_idx | insurance | 20.5 | 100.00% | n/a | 8.15% | 9.94% | +180 | +360 | -185 | -32.54% | -43.30% | +160 | cost-effective (fragile) | rolling10 pass, since2015 pass, ex_best_crash_year fail, crash_edge_-10% pass, crash_edge_-20% pass |
| 6040 | tail | insurance | 9.51 | 0.00% | 0.00% | 9.40% | 9.40% | +0 | +0 | +0 | -21.66% | -21.66% | +0 | insufficient history | not run |
| 6040 | tail_proxy | insurance | 36.8 | 0.00% | 5.00% | 8.80% | 8.80% | +0 | +0 | +0 | -32.54% | -32.54% | +0 | not cost-effective | not run |
| 6040 | tbills | store_of_value | 36.8 | 0.00% | 10.00% | 8.80% | 8.80% | +0 | +0 | +0 | -32.54% | -32.54% | +0 | not cost-effective | not run |
| 6040 | ust10 | store_of_value | 36.8 | 0.00% | 10.00% | 8.80% | 8.80% | +0 | +0 | +0 | -32.54% | -32.54% | +0 | not cost-effective | not run |
| 6040 | tlt | store_of_value | 24.2 | 0.00% | 10.00% | 8.30% | 8.30% | +0 | +0 | +0 | -32.54% | -32.54% | +0 | not cost-effective | not run |
| 6040 | ief | store_of_value | 24.2 | 0.00% | 10.00% | 8.30% | 8.30% | +0 | +0 | +0 | -32.54% | -32.54% | +0 | not cost-effective | not run |
| 6040 | gold | insurance | 21.9 | 100.00% | 75.00% | 7.97% | 10.37% | +240 | +324 | -97 | -32.54% | -45.56% | +315 | cost-effective (fragile) | rolling10 fail, since2015 pass, ex_best_crash_year pass, crash_edge_-10% pass, crash_edge_-20% pass |
| 6040 | trend | alpha | 36.8 | 100.00% | 75.00% | 8.80% | 11.11% | +231 | +240 | -11 | -32.54% | -33.79% | +204 | cost-effective (robust) | rolling10 pass, since2015 pass, ex_best_crash_year pass, crash_edge_-10% pass, crash_edge_-20% pass |
| 6040 | dbmf | alpha | 7.42 | 60.00% | 60.00% | 9.71% | 10.33% | +62 | +7 | +50 | -21.66% | -12.97% | -52 | insufficient history | not run |
| 6040 | sixty_forty | baseline | 36.8 | 0.00% | 40.00% | 8.80% | 8.80% | +0 | +0 | +0 | -32.54% | -32.54% | +0 | not cost-effective | not run |
| tech | universa_model | insurance | 36.8 | 0.00% | n/a | 29.62% | 29.62% | +0 | +0 | +0 | -64.23% | -64.23% | +0 | not cost-effective | not run |
| tech | universa_2023 | insurance | 36.8 | 0.00% | n/a | 29.62% | 29.62% | +0 | +0 | +0 | -64.23% | -64.23% | +0 | not cost-effective | not run |
| tech | dao_ch9 | insurance | 36.8 | 0.00% | n/a | 29.62% | 29.62% | +0 | +0 | +0 | -64.23% | -64.23% | +0 | not cost-effective | not run |
| tech | put_spread | insurance | 36.8 | 0.00% | n/a | 29.62% | 29.62% | +0 | +0 | +0 | -64.23% | -64.23% | +0 | not cost-effective | not run |
| tech | prot_put | insurance | 36.8 | 0.00% | n/a | 29.62% | 29.62% | +0 | +0 | +0 | -64.23% | -64.23% | +0 | not cost-effective | not run |
| tech | collar | insurance | 36.8 | 0.00% | n/a | 29.62% | 29.62% | +0 | +0 | +0 | -64.23% | -64.23% | +0 | not cost-effective | not run |
| tech | pput_idx | insurance | 36.8 | 0.00% | n/a | 29.62% | 29.62% | +0 | +0 | +0 | -64.23% | -64.23% | +0 | not cost-effective | not run |
| tech | pput3m_idx | insurance | 22.6 | 0.00% | n/a | 31.41% | 31.41% | +0 | +0 | +0 | -64.23% | -64.23% | +0 | not cost-effective | not run |
| tech | cll_idx | insurance | 17 | 0.00% | 50.00% | 31.57% | 31.57% | +0 | +0 | +0 | -41.38% | -41.38% | +0 | not cost-effective | not run |
| tech | vxth_idx | insurance | 20.5 | 0.00% | n/a | 28.98% | 28.98% | +0 | +0 | +0 | -64.23% | -64.23% | +0 | not cost-effective | not run |
| tech | tail | insurance | 9.51 | 0.00% | 45.00% | 34.89% | 34.89% | +0 | +0 | +0 | -41.38% | -41.38% | +0 | insufficient history | not run |
| tech | tail_proxy | insurance | 36.8 | 0.00% | 45.00% | 29.62% | 29.62% | +0 | +0 | +0 | -64.23% | -64.23% | +0 | not cost-effective | not run |
| tech | tbills | store_of_value | 36.8 | 0.00% | 55.00% | 29.62% | 29.62% | +0 | +0 | +0 | -64.23% | -64.23% | +0 | not cost-effective | not run |
| tech | ust10 | store_of_value | 36.8 | 0.00% | 55.00% | 29.62% | 29.62% | +0 | +0 | +0 | -64.23% | -64.23% | +0 | not cost-effective | not run |
| tech | tlt | store_of_value | 24.2 | 0.00% | n/a | 31.73% | 31.73% | +0 | +0 | +0 | -64.23% | -64.23% | +0 | not cost-effective | not run |
| tech | ief | store_of_value | 24.2 | 0.00% | 50.00% | 31.73% | 31.73% | +0 | +0 | +0 | -64.23% | -64.23% | +0 | not cost-effective | not run |
| tech | gold | insurance | 21.9 | 0.00% | 85.00% | 30.64% | 30.64% | +0 | +0 | +0 | -64.23% | -64.23% | +0 | not cost-effective | not run |
| tech | trend | alpha | 36.8 | 0.00% | n/a | 29.62% | 29.62% | +0 | +0 | +0 | -64.23% | -64.23% | +0 | not cost-effective | not run |
| tech | dbmf | alpha | 7.42 | 0.00% | 20.00% | 36.00% | 36.00% | +0 | +0 | +0 | -41.38% | -41.38% | +0 | insufficient history | not run |
| tech | sixty_forty | baseline | 36.8 | 0.00% | n/a | 29.62% | 29.62% | +0 | +0 | +0 | -64.23% | -64.23% | +0 | not cost-effective | not run |

</details>

<details>
<summary>Table t03c_ce_plane: the cost-effectiveness plane at w_eval: arithmetic cost, volatility tax saved, dCAGR (click to expand)</summary>

| core | candidate | verdict | w_eval | arith_cost_bp | vol_tax_saved_bp | d_cagr_bp |
|---|---|---|---|---|---|---|
| spx | universa_model | not cost-effective | 3.33% | -124 | +11 | -113 |
| spx | universa_2023 | not cost-effective | 2.00% | -76 | +3 | -74 |
| spx | dao_ch9 | not cost-effective | 0.50% | -276 | -25 | -303 |
| spx | put_spread | not cost-effective | 0.25% | -12 | +2 | -11 |
| spx | prot_put | not cost-effective | 5.00% | -27 | +3 | -24 |
| spx | collar | not cost-effective | 5.00% | -31 | +4 | -27 |
| spx | pput_idx | not cost-effective | 5.00% | -19 | +4 | -15 |
| spx | pput3m_idx | not cost-effective | 5.00% | -14 | +3 | -11 |
| spx | cll_idx | not cost-effective | 5.00% | -27 | +2 | -27 |
| spx | vxth_idx | cost-effective (fragile) | 10.00% | -4 | +5 | +1 |
| spx | tail | insufficient history | 5.00% | -113 | +10 | -108 |
| spx | tail_proxy | not cost-effective | 5.00% | -79 | +23 | -56 |
| spx | tbills | not cost-effective | 5.00% | -47 | +14 | -33 |
| spx | ust10 | not cost-effective | 5.00% | -36 | +16 | -20 |
| spx | tlt | not cost-effective | 5.00% | -40 | +17 | -24 |
| spx | ief | not cost-effective | 5.00% | -44 | +15 | -30 |
| spx | gold | cost-effective (fragile) | 35.00% | -21 | +54 | +35 |
| spx | trend | not cost-effective | 65.00% | -40 | +63 | +23 |
| spx | dbmf | insufficient history | 5.00% | -31 | +14 | -19 |
| spx | sixty_forty | not cost-effective | 40.00% | -284 | +87 | -198 |
| 6040 | universa_model | not cost-effective | 3.33% | -125 | -1 | -127 |
| 6040 | universa_2023 | not cost-effective | 2.00% | -76 | -1 | -78 |
| 6040 | dao_ch9 | not cost-effective | 0.50% | -294 | -27 | -323 |
| 6040 | put_spread | not cost-effective | 0.25% | -12 | +1 | -11 |
| 6040 | prot_put | not cost-effective | 5.00% | -14 | +1 | -14 |
| 6040 | collar | not cost-effective | 5.00% | -16 | +1 | -15 |
| 6040 | pput_idx | not cost-effective | 5.00% | -4 | -1 | -5 |
| 6040 | pput3m_idx | cost-effective (robust) | 100.00% | +113 | -41 | +73 |
| 6040 | cll_idx | not cost-effective | 5.00% | -2 | +0 | -2 |
| 6040 | vxth_idx | cost-effective (fragile) | 100.00% | +360 | -185 | +180 |
| 6040 | tail | insufficient history | 5.00% | -83 | +5 | -82 |
| 6040 | tail_proxy | not cost-effective | 5.00% | -63 | +8 | -56 |
| 6040 | tbills | not cost-effective | 5.00% | -32 | +5 | -27 |
| 6040 | ust10 | not cost-effective | 5.00% | -21 | +4 | -16 |
| 6040 | tlt | not cost-effective | 5.00% | -21 | +4 | -18 |
| 6040 | ief | not cost-effective | 5.00% | -25 | +4 | -22 |
| 6040 | gold | cost-effective (fragile) | 100.00% | +324 | -97 | +240 |
| 6040 | trend | cost-effective (robust) | 100.00% | +240 | -11 | +231 |
| 6040 | dbmf | insufficient history | 60.00% | +7 | +50 | +62 |
| 6040 | sixty_forty | not cost-effective | 40.00% | -163 | +23 | -141 |
| tech | universa_model | not cost-effective | 3.33% | -185 | +43 | -144 |
| tech | universa_2023 | not cost-effective | 2.00% | -136 | +19 | -119 |
| tech | dao_ch9 | not cost-effective | 0.50% | -317 | -45 | -365 |
| tech | put_spread | not cost-effective | 0.25% | -18 | +5 | -14 |
| tech | prot_put | not cost-effective | 5.00% | -41 | +9 | -33 |
| tech | collar | not cost-effective | 5.00% | -48 | +13 | -36 |
| tech | pput_idx | not cost-effective | 5.00% | -142 | +53 | -89 |
| tech | pput3m_idx | not cost-effective | 5.00% | -140 | +46 | -96 |
| tech | cll_idx | not cost-effective | 5.00% | -121 | +24 | -105 |
| tech | vxth_idx | not cost-effective | 5.00% | -116 | +45 | -74 |
| tech | tail | insufficient history | 5.00% | -228 | +51 | -188 |
| tech | tail_proxy | not cost-effective | 5.00% | -201 | +88 | -114 |
| tech | tbills | not cost-effective | 5.00% | -170 | +72 | -100 |
| tech | ust10 | not cost-effective | 5.00% | -159 | +77 | -82 |
| tech | tlt | not cost-effective | 5.00% | -164 | +71 | -96 |
| tech | ief | not cost-effective | 5.00% | -167 | +68 | -104 |
| tech | gold | not cost-effective | 5.00% | -122 | +61 | -65 |
| tech | trend | not cost-effective | 5.00% | -126 | +60 | -66 |
| tech | dbmf | insufficient history | 5.00% | -148 | +76 | -79 |
| tech | sixty_forty | not cost-effective | 40.00% | -1267 | +471 | -802 |

</details>

<details>
<summary>Table t03b_sleeve_scores: sleeve scores at w_scores (w*, or the smallest grid weight), portfolio points (click to expand)</summary>

shock20_pnl: an S&P 500 portfolio's P&L over a -20% month with VIX at 55 after it, whatever the core; at 3.33% where the grid holds it, else at w_scores. calm_year_bleed: the mean change in years with the S&P 500 above -15%; 2020 is one of them and can turn this mean by itself.

| core | candidate | w_scores | calm_year_bleed | crash_payoff_mean | crash_payoff_fast | crash_payoff_slow | avg_premium_yr | avg_coverage | attr_crash_bp | attr_noncrash_bp | shock20_pnl |
|---|---|---|---|---|---|---|---|---|---|---|---|
| spx | universa_model | 0.25% | -0.12% | 0.25% | 0.29% | 0.15% | 0.17% | 40.98% | +2 | -11 | -15.43% |
| spx | universa_2023 | 2.00% | -0.84% | 1.64% | 2.22% | 0.29% | 1.42% | 262.55% | +1 | -77 | -17.25% |
| spx | dao_ch9 | 0.05% | -0.30% | 0.46% | 0.70% | -0.09% | 0.60% | 145.18% | +0 | -27 | -19.58% |
| spx | put_spread | 0.25% | -0.15% | 0.22% | 0.24% | 0.18% | 0.17% | 4.39% | +1 | -14 | -15.00% |
| spx | prot_put | 5.00% | -0.32% | 0.30% | 0.32% | 0.26% | 0.44% | 4.96% | +2 | -29 | -19.46% |
| spx | collar | 5.00% | -0.38% | 0.50% | 0.52% | 0.45% | 0.38% | 4.93% | +3 | -34 | -19.42% |
| spx | pput_idx | 5.00% | -0.24% | 0.40% | 0.38% | 0.44% | n/a | 4.94% | +3 | -22 | n/a |
| spx | pput3m_idx | 5.00% | -0.19% | 0.34% | 0.29% | 0.49% | n/a | 4.95% | +3 | -17 | n/a |
| spx | cll_idx | 5.00% | -0.32% | 0.40% | 0.41% | 0.37% | n/a | 4.90% | +1 | -30 | n/a |
| spx | vxth_idx | 10.00% | -0.03% | 1.39% | 1.79% | 0.37% | n/a | 10.09% | +5 | -3 | n/a |
| spx | tail | 5.00% | -1.27% | 1.98% | 2.30% | 1.01% | n/a | 4.61% | +3 | -111 | n/a |
| spx | tail_proxy | 5.00% | -1.10% | 2.46% | 2.14% | 3.21% | 0.57% | 10.49% | +20 | -101 | -17.19% |
| spx | tbills | 5.00% | -0.68% | 1.27% | 0.99% | 1.94% | n/a | 4.88% | +12 | -62 | n/a |
| spx | ust10 | 5.00% | -0.55% | 1.54% | 1.26% | 2.18% | n/a | 4.91% | +14 | -51 | n/a |
| spx | tlt | 5.00% | -0.59% | 1.60% | 1.64% | 1.48% | n/a | 4.88% | +13 | -54 | n/a |
| spx | ief | 5.00% | -0.64% | 1.41% | 1.32% | 1.66% | n/a | 4.89% | +13 | -58 | n/a |
| spx | gold | 35.00% | -0.94% | 9.91% | 8.22% | 14.13% | n/a | 35.44% | +99 | -85 | n/a |
| spx | trend | 65.00% | -1.79% | 6.72% | 1.60% | 18.67% | n/a | 64.91% | +105 | -164 | n/a |
| spx | dbmf | 5.00% | -0.91% | 1.58% | 0.97% | 2.81% | n/a | 5.10% | +33 | -76 | n/a |
| spx | sixty_forty | 40.00% | -4.31% | 11.61% | 8.82% | 18.10% | n/a | 39.40% | +100 | -394 | n/a |
| 6040 | universa_model | 0.25% | -0.12% | 0.24% | 0.29% | 0.13% | 0.17% | 41.67% | +1 | -11 | -15.43% |
| 6040 | universa_2023 | 2.00% | -0.82% | 1.45% | 2.10% | -0.07% | 1.43% | 264.34% | -1 | -75 | -17.25% |
| 6040 | dao_ch9 | 0.05% | -0.32% | 0.45% | 0.71% | -0.16% | 0.60% | 145.26% | +0 | -29 | -19.58% |
| 6040 | put_spread | 0.25% | -0.14% | 0.21% | 0.22% | 0.17% | 0.17% | 4.46% | +1 | -13 | -15.00% |
| 6040 | prot_put | 5.00% | -0.17% | 0.17% | 0.18% | 0.16% | 0.24% | 2.68% | +1 | -15 | -19.46% |
| 6040 | collar | 5.00% | -0.20% | 0.29% | 0.29% | 0.29% | 0.20% | 2.67% | +2 | -18 | -19.42% |
| 6040 | pput_idx | 5.00% | -0.01% | -0.22% | -0.12% | -0.44% | n/a | 4.98% | -2 | -1 | n/a |
| 6040 | pput3m_idx | 100.00% | 1.49% | -4.37% | -5.02% | -2.77% | n/a | 100.00% | -38 | +135 | n/a |
| 6040 | cll_idx | 5.00% | -0.05% | -0.07% | -0.12% | 0.21% | n/a | 4.97% | +1 | -5 | n/a |
| 6040 | vxth_idx | 100.00% | 5.19% | 2.45% | 7.24% | -9.53% | n/a | 100.00% | -57 | +465 | n/a |
| 6040 | tail | 5.00% | -0.93% | 1.59% | 1.84% | 0.85% | n/a | 4.68% | +2 | -82 | n/a |
| 6040 | tail_proxy | 5.00% | -0.88% | 2.08% | 1.73% | 2.91% | 0.57% | 10.59% | +15 | -80 | -17.19% |
| 6040 | tbills | 5.00% | -0.45% | 0.77% | 0.53% | 1.35% | n/a | 4.90% | +7 | -41 | n/a |
| 6040 | ust10 | 5.00% | -0.33% | 1.07% | 0.81% | 1.69% | n/a | 4.93% | +9 | -30 | n/a |
| 6040 | tlt | 5.00% | -0.32% | 1.14% | 1.16% | 1.08% | n/a | 4.91% | +8 | -29 | n/a |
| 6040 | ief | 5.00% | -0.37% | 0.95% | 0.82% | 1.26% | n/a | 4.92% | +8 | -34 | n/a |
| 6040 | gold | 100.00% | 2.56% | 19.36% | 13.10% | 35.01% | n/a | 100.00% | +184 | +231 | n/a |
| 6040 | trend | 100.00% | 1.73% | -1.69% | -7.74% | 12.42% | n/a | 100.00% | +62 | +158 | n/a |
| 6040 | dbmf | 60.00% | -6.02% | 13.63% | 4.57% | 31.73% | n/a | 60.58% | +387 | -502 | n/a |
| 6040 | sixty_forty | 40.00% | -2.52% | 7.41% | 5.01% | 13.02% | n/a | 39.59% | +60 | -230 | n/a |
| tech | universa_model | 0.25% | -0.17% | 0.27% | 0.28% | 0.24% | 0.16% | 38.74% | +2 | -16 | -15.43% |
| tech | universa_2023 | 2.00% | -1.55% | 1.68% | 2.16% | 0.55% | 1.39% | 255.96% | +3 | -141 | -17.25% |
| tech | dao_ch9 | 0.05% | -0.34% | 0.47% | 0.70% | -0.05% | 0.60% | 144.26% | +0 | -31 | -19.58% |
| tech | put_spread | 0.25% | -0.22% | 0.22% | 0.22% | 0.23% | 0.16% | 4.11% | +1 | -20 | -15.00% |
| tech | prot_put | 5.00% | -0.48% | 0.35% | 0.36% | 0.32% | 0.51% | 5.74% | +2 | -44 | -19.46% |
| tech | collar | 5.00% | -0.57% | 0.58% | 0.59% | 0.56% | 0.44% | 5.63% | +3 | -52 | -19.42% |
| tech | pput_idx | 5.00% | -1.69% | 0.63% | 0.46% | 1.02% | n/a | 4.63% | +9 | -155 | n/a |
| tech | pput3m_idx | 5.00% | -1.68% | 0.52% | 0.35% | 0.96% | n/a | 4.66% | +12 | -152 | n/a |
| tech | cll_idx | 5.00% | -1.43% | 0.55% | 0.46% | 1.02% | n/a | 4.61% | +7 | -134 | n/a |
| tech | vxth_idx | 5.00% | -1.48% | 0.87% | 0.92% | 0.73% | n/a | 4.75% | +12 | -133 | n/a |
| tech | tail | 5.00% | -2.84% | 2.09% | 2.24% | 1.65% | n/a | 4.25% | +15 | -249 | n/a |
| tech | tail_proxy | 5.00% | -2.56% | 2.67% | 2.02% | 4.19% | 0.54% | 9.85% | +27 | -234 | -17.19% |
| tech | tbills | 5.00% | -2.14% | 1.47% | 0.98% | 2.62% | n/a | 4.59% | +18 | -195 | n/a |
| tech | ust10 | 5.00% | -2.01% | 1.76% | 1.24% | 3.00% | n/a | 4.62% | +20 | -184 | n/a |
| tech | tlt | 5.00% | -2.13% | 1.87% | 1.66% | 2.40% | n/a | 4.61% | +21 | -195 | n/a |
| tech | ief | 5.00% | -2.18% | 1.65% | 1.34% | 2.43% | n/a | 4.62% | +21 | -199 | n/a |
| tech | gold | 5.00% | -1.63% | 1.55% | 1.19% | 2.45% | n/a | 4.84% | +23 | -147 | n/a |
| tech | trend | 5.00% | -1.59% | 0.73% | 0.21% | 1.95% | n/a | 4.69% | +15 | -146 | n/a |
| tech | dbmf | 5.00% | -2.81% | 1.75% | 0.90% | 3.45% | n/a | 4.81% | +49 | -234 | n/a |
| tech | sixty_forty | 40.00% | -15.97% | 13.21% | 8.91% | 23.26% | n/a | 37.58% | +153 | -1460 | n/a |

</details>

On the S&P 500 core every option sleeve lowers CAGR from the first grid step: at 3.33% the Universa sleeve gives up 124 bp of arithmetic return to save 11 bp of volatility tax, a dCAGR of -113 bp (table t03c). The real put indices say the same with real prices: PPUT at 5.00% costs 19 bp of arithmetic return for 4 bp of tax saved (-15 bp). The Dao preset loses on both counts: at 0.50% it gives up 276 bp and adds 25 bp of volatility tax (-303 bp), because its payoff is a lottery concentrated in one quarter (+29.90% for the hedged portfolio in Q1 2020, table t10). Gold (54 bp of tax saved for 21 bp of return at 35.00%), trend (63 bp for 40 bp at 65.00%) and, barely, VXTH (5 bp for 4 bp at 10.00%) are the only candidates above the line on this core. No option preset meets the 30% drawdown cap on the S&P 500 core (w_cap n/a in table t03), while T-bills, Treasuries, gold, the TAIL proxy and CLL do at weights of 25.00% to 75.00%. CLL's history starts in October 2009, after the 2007-09 crash that sets the core's worst drawdown; from that date every option preset meets the cap too.

The frontier chart of every candidate on every core (with the T-bill frontier, the cap and w*) and the planes at w* are listed in the [figure index](#figure-index).

### 4. The AQR tests: hold less equity instead

![PPUT frontier against the T-bill frontier, S&P 500 core](figures/cs_03_frontier_spx_pput_idx.png)

<details>
<summary>Table t04_aqr: the AQR tests: hold less equity at equal drawdown or equal CAGR; the critic's view (click to expand)</summary>

| core | candidate | w_star | w_cap | w_twin | d_cagr_vs_dd_matched_cash_bp | w_cash_twin | maxdd_cash_twin | dd_gap_vs_cagr_matched_cash | beats_deleverage | critic_sleeve_cagr | critic_sleeve_sharpe | critic_alpha | critic_beta |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| spx | universa_model | 0.00% | n/a | 3.33% | -22 | 16.49% | -47.54% | -1.49% | no | -52.64% | -0.898 | -39.88% | -2.06 |
| spx | universa_2023 | 0.00% | n/a | 2.00% | -60 | 10.38% | -50.85% | -3.61% | no | -36.36% | -0.805 | -24.81% | -1.46 |
| spx | dao_ch9 | 0.00% | n/a | 0.50% | n/a | 41.09% | -35.82% | -23.83% | no | -100.00% | -2.01 | n/a | n/a |
| spx | put_spread | 0.00% | n/a | 0.25% | -7 | 1.61% | -54.52% | -0.45% | no | -45.04% | -0.905 | -27.46% | -2.3 |
| spx | prot_put | 0.00% | n/a | 5.00% | -14 | 3.48% | -53.80% | -0.86% | no | 5.96% | 0.3 | -2.25% | 0.661 |
| spx | collar | 0.00% | n/a | 5.00% | -9 | 3.85% | -53.65% | -0.56% | no | 5.24% | 0.275 | -1.67% | 0.496 |
| spx | pput_idx | 0.00% | n/a | 5.00% | -6 | 2.33% | -54.20% | -0.38% | no | 7.64% | 0.41 | -0.76% | 0.677 |
| spx | pput3m_idx | 0.00% | n/a | 5.00% | +2 | 1.47% | -54.59% | 0.11% | yes | 8.68% | 0.548 | 0.86% | 0.629 |
| spx | cll_idx | 0.00% | 25.00% | 25.00% | +42 | 11.02% | -30.21% | 1.12% | yes | 8.92% | 0.669 | 0.08% | 0.57 |
| spx | vxth_idx | 10.00% | n/a | 10.00% | +22 | n/a | n/a | n/a | yes | 9.94% | 0.556 | 1.98% | 0.66 |
| spx | tail | 0.00% | 10.00% | 10.00% | +0 | 18.41% | -27.80% | 0.00% | yes | -7.72% | -0.654 | -1.28% | -0.619 |
| spx | tail_proxy | 0.00% | 25.00% | 25.00% | +70 | 42.18% | -34.19% | 4.88% | yes | -4.21% | -0.348 | 1.45% | -0.778 |
| spx | tbills | 0.00% | 50.00% | 50.00% | +0 | 50.00% | -29.79% | 0.00% | no | 2.81% | n/a | 0.00% | 0 |
| spx | ust10 | 0.00% | 40.00% | 40.00% | +179 | 27.71% | -41.91% | 12.43% | yes | 4.79% | 0.294 | 2.85% | -0.0741 |
| spx | tlt | 0.00% | 40.00% | 40.00% | +235 | 28.83% | -41.33% | 13.68% | yes | 3.32% | 0.178 | 5.05% | -0.232 |
| spx | ief | 0.00% | 40.00% | 40.00% | +173 | 31.66% | -39.86% | 10.07% | yes | 3.38% | 0.266 | 2.97% | -0.107 |
| spx | gold | 35.00% | 75.00% | 75.00% | +420 | 0.43% | -55.06% | 25.09% | yes | 10.37% | 0.534 | 9.06% | 0.0655 |
| spx | trend | 65.00% | n/a | 65.00% | +335 | n/a | n/a | n/a | yes | 11.11% | 0.625 | 3.15% | 0.608 |
| spx | dbmf | 0.00% | 15.00% | 15.00% | +96 | 4.91% | -32.20% | 2.51% | yes | 10.03% | 0.611 | 5.92% | 0.114 |
| spx | sixty_forty | 0.00% | n/a | 40.00% | +115 | 28.08% | -41.72% | 7.98% | yes | 4.99% | 0.382 | 2.26% | -0.00163 |
| 6040 | universa_model | 0.00% | 1.25% | 1.25% | +1 | 8.33% | -29.98% | 0.07% | yes | -52.90% | -0.902 | -39.68% | -2.13 |
| 6040 | universa_2023 | 0.00% | n/a | 2.00% | -65 | 13.56% | -28.48% | -3.41% | no | -36.40% | -0.801 | -24.59% | -1.48 |
| 6040 | dao_ch9 | 0.00% | n/a | 0.50% | -287 | 55.57% | -14.63% | -15.93% | no | -100.00% | -2.01 | n/a | n/a |
| 6040 | put_spread | 0.00% | 2.25% | 2.25% | -52 | 17.81% | -27.01% | -2.94% | no | -45.04% | -0.905 | -27.46% | -2.3 |
| 6040 | prot_put | 0.00% | 35.00% | 35.00% | -43 | 16.98% | -27.43% | -2.31% | no | 6.01% | 0.422 | -0.16% | 0.385 |
| 6040 | collar | 0.00% | 20.00% | 20.00% | -4 | 10.93% | -29.29% | -0.22% | no | 5.63% | 0.425 | 0.16% | 0.302 |
| 6040 | pput_idx | 0.00% | n/a | 5.00% | n/a | 0.93% | -32.26% | -0.57% | no | 7.64% | 0.41 | -0.76% | 0.677 |
| 6040 | pput3m_idx | 100.00% | n/a | 100.00% | n/a | n/a | n/a | n/a | no | 8.68% | 0.548 | 0.86% | 0.629 |
| 6040 | cll_idx | 0.00% | 0.00% | 5.00% | +5 | 0.28% | -21.60% | 0.16% | yes | 8.92% | 0.669 | 0.08% | 0.57 |
| 6040 | vxth_idx | 100.00% | n/a | 100.00% | n/a | n/a | n/a | n/a | no | 9.94% | 0.556 | 1.98% | 0.66 |
| 6040 | tail | 0.00% | 0.00% | 5.00% | -61 | 13.09% | -18.69% | -2.21% | no | -7.72% | -0.654 | -1.28% | -0.619 |
| 6040 | tail_proxy | 0.00% | 5.00% | 5.00% | +19 | 10.13% | -29.42% | 1.07% | yes | -4.21% | -0.348 | 1.45% | -0.778 |
| 6040 | tbills | 0.00% | 10.00% | 10.00% | +0 | 10.00% | -29.46% | 0.00% | no | 2.81% | n/a | 0.00% | 0 |
| 6040 | ust10 | 0.00% | 10.00% | 10.00% | +42 | 6.08% | -30.68% | 2.37% | yes | 4.79% | 0.294 | 2.85% | -0.0741 |
| 6040 | tlt | 0.00% | 10.00% | 10.00% | +57 | 5.99% | -30.70% | 2.90% | yes | 3.32% | 0.178 | 5.05% | -0.232 |
| 6040 | ief | 0.00% | 10.00% | 10.00% | +39 | 7.12% | -30.36% | 1.99% | yes | 3.38% | 0.266 | 2.97% | -0.107 |
| 6040 | gold | 100.00% | 75.00% | 75.00% | +299 | n/a | n/a | n/a | yes | 10.37% | 0.534 | 9.06% | 0.0655 |
| 6040 | trend | 100.00% | 75.00% | 75.00% | +223 | n/a | n/a | n/a | yes | 11.11% | 0.625 | 3.15% | 0.608 |
| 6040 | dbmf | 60.00% | 60.00% | 60.00% | +310 | n/a | n/a | n/a | yes | 10.03% | 0.611 | 5.92% | 0.114 |
| 6040 | sixty_forty | 0.00% | 40.00% | 40.00% | +93 | 25.13% | -24.66% | 5.27% | yes | 4.99% | 0.382 | 2.26% | -0.00163 |
| tech | universa_model | 0.00% | n/a | 3.33% | +107 | 7.15% | -59.67% | 3.24% | yes | -52.06% | -0.878 | -38.75% | -2.05 |
| tech | universa_2023 | 0.00% | n/a | 2.00% | -60 | 5.05% | -61.87% | -1.19% | no | -36.28% | -0.803 | -24.70% | -1.46 |
| tech | dao_ch9 | 0.00% | n/a | 0.50% | -154 | 14.47% | -57.57% | -2.88% | no | -100.00% | -2.01 | n/a | n/a |
| tech | put_spread | 0.00% | n/a | 0.25% | -1 | 0.70% | -63.79% | -0.03% | no | -45.04% | -0.905 | -27.46% | -2.3 |
| tech | prot_put | 0.00% | n/a | 5.00% | +13 | 1.30% | -63.68% | 0.22% | yes | 22.85% | 0.861 | 13.06% | 0.832 |
| tech | collar | 0.00% | n/a | 5.00% | +26 | 1.41% | -63.64% | 0.43% | yes | 21.99% | 0.882 | 13.64% | 0.645 |
| tech | pput_idx | 0.00% | n/a | 5.00% | -36 | 4.49% | -61.37% | -1.13% | no | 7.64% | 0.41 | -0.76% | 0.677 |
| tech | pput3m_idx | 0.00% | n/a | 5.00% | -31 | 4.23% | -61.54% | -0.85% | no | 8.68% | 0.548 | 0.86% | 0.629 |
| tech | cll_idx | 0.00% | 50.00% | 50.00% | -261 | 38.82% | -25.29% | -3.80% | no | 8.92% | 0.669 | 0.08% | 0.57 |
| tech | vxth_idx | 0.00% | n/a | 5.00% | -27 | 3.69% | -61.88% | -0.87% | no | 9.94% | 0.556 | 1.98% | 0.66 |
| tech | tail | 0.00% | 45.00% | 45.00% | -946 | 59.38% | -16.48% | -12.73% | no | -7.72% | -0.654 | -1.28% | -0.619 |
| tech | tail_proxy | 0.00% | 45.00% | 45.00% | +12 | 53.69% | -29.64% | 0.30% | yes | -4.21% | -0.348 | 1.45% | -0.778 |
| tech | tbills | 0.00% | 55.00% | 55.00% | +0 | 55.00% | -28.78% | 0.00% | no | 2.81% | n/a | 0.00% | 0 |
| tech | ust10 | 0.00% | 55.00% | 55.00% | +123 | 49.82% | -32.17% | 2.97% | yes | 4.79% | 0.294 | 2.85% | -0.0741 |
| tech | tlt | 0.00% | n/a | 5.00% | +50 | 4.12% | -61.61% | 1.34% | yes | 3.32% | 0.178 | 5.05% | -0.232 |
| tech | ief | 0.00% | 50.00% | 50.00% | +207 | 46.68% | -34.22% | 4.50% | yes | 3.38% | 0.266 | 2.97% | -0.107 |
| tech | gold | 0.00% | 85.00% | 85.00% | -263 | 62.08% | -24.12% | -5.78% | no | 10.37% | 0.534 | 9.06% | 0.0655 |
| tech | trend | 0.00% | n/a | 5.00% | +23 | 3.34% | -62.10% | 0.72% | yes | 11.11% | 0.625 | 3.15% | 0.608 |
| tech | dbmf | 0.00% | 20.00% | 20.00% | +463 | 12.81% | -36.16% | 6.51% | yes | 10.03% | 0.611 | 5.92% | 0.114 |
| tech | sixty_forty | 0.00% | n/a | 40.00% | +88 | 35.98% | -41.17% | 2.28% | yes | 4.99% | 0.382 | 2.26% | -0.00163 |

</details>

AQR's test (Israelov 2019) asks whether a hedge beats simply holding less equity at the same drawdown. Each candidate is read at w_twin: w_cap, its best weight within the 30% cap, or the weight table t03c holds it at when no weight meets the cap or w_cap is 0. On the S&P 500 core no option preset meets the cap. At the weight held, none beats the drawdown-matched T-bill mix: the Universa sleeves trail it by 22 bp a year (at 3.33%) and 60 bp (at 2.00%), the protective put by 14 bp, the collar by 9 bp and the put spread by 7 bp, and the Dao preset's drawdown is deeper than the index's own, so no T-bill mix matches it. The other candidates that pass are mostly the statistical havens: at w_cap the 10-year Treasury proxy beats the drawdown-matched T-bill mix by +179 bp a year, TLT by +235 bp and gold by +420 bp, and trend, which no weight brings under the cap, by +335 bp at its w* of 65.00%. The TAIL proxy passes at 25.00% (+70 bp), carried by its Treasury bonds. DBMF (+96 bp at 15.00%) and TAIL (+0 bp at 10.00%) pass on under ten years of data. Three of the real Cboe indices pass by less: CLL at 25.00% (+42 bp), VXTH at 10.00% (+22 bp) and PPUT3M at 5.00% (+2 bp). CLL's pass comes from its dates, not from its prices being real: rerun from its first day, 2009-10-16 (a separate run, not in the tables; setting Start to that day in the app shows the same passes), all six presets meet the cap and pass as well, by +72 to +332 bp. The other two start late as well (PPUT3M on 2004-03-19, VXTH on 2006-03-31): from those days the Universa sleeve at 3.33% passes too, by +59 and +81 bp, more than either index. The collar breaks even from 2004, and the other four fail from both. TLT and gold start late too (2002-07-30 and 2004-11-18): from those days the Universa sleeve passes by +50 and +65 bp, far less than they do, and the other five fail. On growth, all six presets keep w* = 0 from every one of these dates. On the 60/40 core, PPUT read from PPUT3M's first day reaches w* = 100.00% as PPUT3M does, for less (+23 bp, fragile). There the Universa sleeve passes by a hair at 1.25% (+1 bp), while its 98/2 variant (-65 bp at 2.00%), the Dao preset (-287 bp at 0.50%), the put spread (-52 bp at 2.25%), the protective put (-43 bp at 35.00%) and the collar (-4 bp at 20.00%) fail. On the tech core, which falls furthest, three of the six presets pass at the weight held: the Universa sleeve (+107 bp at 3.33%), the collar (+26 bp) and the protective put (+13 bp). On their own, the premium sleeves look as bad as the critics say: the Universa sleeve compounds at -52.64% (Sharpe -0.898) and the Dao sleeve, which spends all its capital every month, at -100.00%; the protective put and PPUT keep positive sleeve CAGRs (5.96%, 7.64%). All have a negative alpha but the Dao sleeve, which has none to measure at -100.00%.

### 5. Hold more equity: the relever test

![Collar, relever funding, S&P 500 core](figures/cs_05_relever_spx_collar.png)

**Table t05_relever: hold more equity: relever (the sleeve bought on credit) vs carve-out, option sleeves.**

relever: 100% in the core at every rebalance and the sleeve on top, bought with a loan of w at rf + 50 bp (the overlays prot_put and collar hold the core themselves: 1 + w of equity); grid weights above 1/3 dropped.

| core | candidate | funding | w_star | gross_exposure | cagr_star | d_cagr_bp | maxdd_star | w_twin | d_cagr_vs_dd_matched_cash_bp | beats_deleverage | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| spx | universa_model | carve_out | 0.00% | 1 | 10.93% | +0 | -55.25% | 3.33% | -22 | no | not cost-effective |
| spx | universa_model | relever | 0.00% | 1 | 10.93% | +0 | -55.25% | 3.33% | -24 | no | not cost-effective |
| spx | universa_2023 | carve_out | 0.00% | 1 | 10.93% | +0 | -55.25% | 2.00% | -60 | no | not cost-effective |
| spx | universa_2023 | relever | 0.00% | 1 | 10.93% | +0 | -55.25% | 2.00% | n/a | no | not cost-effective |
| spx | dao_ch9 | carve_out | 0.00% | 1 | 10.93% | +0 | -55.25% | 0.50% | n/a | no | not cost-effective |
| spx | dao_ch9 | relever | 0.00% | 1 | 10.93% | +0 | -55.25% | 0.50% | n/a | no | not cost-effective |
| spx | put_spread | carve_out | 0.00% | 1 | 10.93% | +0 | -55.25% | 0.25% | -7 | no | not cost-effective |
| spx | put_spread | relever | 0.00% | 1 | 10.93% | +0 | -55.25% | 0.25% | -7 | no | not cost-effective |
| spx | prot_put | carve_out | 0.00% | 1 | 10.93% | +0 | -55.25% | 5.00% | -14 | no | not cost-effective |
| spx | prot_put | relever | 30.00% | 1.3 | 11.29% | +36 | -63.98% | 30.00% | n/a | no | cost-effective (fragile) |
| spx | collar | carve_out | 0.00% | 1 | 10.93% | +0 | -55.25% | 5.00% | -9 | no | not cost-effective |
| spx | collar | relever | 30.00% | 1.3 | 11.17% | +23 | -61.72% | 30.00% | n/a | no | cost-effective (fragile) |
| 6040 | universa_model | carve_out | 0.00% | 1 | 8.80% | +0 | -32.54% | 1.25% | +1 | yes | not cost-effective |
| 6040 | universa_model | relever | 0.00% | 1 | 8.80% | +0 | -32.54% | 1.50% | +0 | yes | not cost-effective |
| 6040 | universa_2023 | carve_out | 0.00% | 1 | 8.80% | +0 | -32.54% | 2.00% | -65 | no | not cost-effective |
| 6040 | universa_2023 | relever | 0.00% | 1 | 8.80% | +0 | -32.54% | 2.00% | -66 | no | not cost-effective |
| 6040 | dao_ch9 | carve_out | 0.00% | 1 | 8.80% | +0 | -32.54% | 0.50% | -287 | no | not cost-effective |
| 6040 | dao_ch9 | relever | 0.00% | 1 | 8.80% | +0 | -32.54% | 0.50% | -287 | no | not cost-effective |
| 6040 | put_spread | carve_out | 0.00% | 1 | 8.80% | +0 | -32.54% | 2.25% | -52 | no | not cost-effective |
| 6040 | put_spread | relever | 0.00% | 1 | 8.80% | +0 | -32.54% | 3.25% | -78 | no | not cost-effective |
| 6040 | prot_put | carve_out | 0.00% | 1 | 8.80% | +0 | -32.54% | 35.00% | -43 | no | not cost-effective |
| 6040 | prot_put | relever | 30.00% | 1.3 | 9.46% | +66 | -38.79% | 30.00% | n/a | no | cost-effective (robust) |
| 6040 | collar | carve_out | 0.00% | 1 | 8.80% | +0 | -32.54% | 20.00% | -4 | no | not cost-effective |
| 6040 | collar | relever | 30.00% | 1.3 | 9.37% | +57 | -36.84% | 30.00% | n/a | no | cost-effective (robust) |
| tech | universa_model | carve_out | 0.00% | 1 | 29.62% | +0 | -64.23% | 3.33% | +107 | yes | not cost-effective |
| tech | universa_model | relever | 0.00% | 1 | 29.62% | +0 | -64.23% | 3.33% | +101 | yes | not cost-effective |
| tech | universa_2023 | carve_out | 0.00% | 1 | 29.62% | +0 | -64.23% | 2.00% | -60 | no | not cost-effective |
| tech | universa_2023 | relever | 0.00% | 1 | 29.62% | +0 | -64.23% | 2.00% | -61 | no | not cost-effective |
| tech | dao_ch9 | carve_out | 0.00% | 1 | 29.62% | +0 | -64.23% | 0.50% | -154 | no | not cost-effective |
| tech | dao_ch9 | relever | 0.00% | 1 | 29.62% | +0 | -64.23% | 0.50% | -154 | no | not cost-effective |
| tech | put_spread | carve_out | 0.00% | 1 | 29.62% | +0 | -64.23% | 0.25% | -1 | no | not cost-effective |
| tech | put_spread | relever | 0.00% | 1 | 29.62% | +0 | -64.23% | 0.25% | -1 | no | not cost-effective |
| tech | prot_put | carve_out | 0.00% | 1 | 29.62% | +0 | -64.23% | 5.00% | +13 | yes | not cost-effective |
| tech | prot_put | relever | 30.00% | 1.3 | 34.76% | +514 | -71.53% | 30.00% | n/a | no | cost-effective (robust) |
| tech | collar | carve_out | 0.00% | 1 | 29.62% | +0 | -64.23% | 5.00% | +26 | yes | not cost-effective |
| tech | collar | relever | 30.00% | 1.3 | 34.64% | +503 | -70.32% | 30.00% | n/a | no | cost-effective (robust) |

Buying the hedge on credit, with the core kept whole, does not rescue the premium sleeves: the Universa sleeves, the put spread and the Dao preset keep w* = 0.00% under relever funding on all three cores. The overlays change sign: on the S&P 500 core the protective put reaches +36 bp and the collar +23 bp at 30.00% (gross exposure 1.3), with deeper drawdowns (-63.98% and -61.72%, against -55.25%). Those drawdowns lie outside the T-bill frontier's range, so the drawdown-matched gap is n/a: the test cannot be run. The overlay sleeve holds the core itself, so at 30.00% the portfolio holds 1.3 times the equity with puts on the levered part: the gain is leverage at work, as the tech core shows (+514 bp and +503 bp).

### 6. Robustness

![Rolling 10-year win rate at w_eval](figures/cs_06_rolling10.png)

![Roll-offset sweep, S&P 500 core](figures/cs_06_roll_offsets_spx.png)

<details>
<summary>Table t06_robustness: rolling 10-year win rate and block-bootstrap P(beat) at w_eval (click to expand)</summary>

| core | candidate | w_eval | rolling10_win_rate | p_beat_5y | p_beat_10y | p_beat_20y |
|---|---|---|---|---|---|---|
| spx | universa_model | 3.33% | 24.42% | 24.90% | 26.65% | 9.50% |
| spx | universa_2023 | 2.00% | 24.52% | 12.25% | 23.85% | 10.25% |
| spx | dao_ch9 | 0.50% | 24.52% | 13.55% | 22.65% | 10.70% |
| spx | put_spread | 0.25% | 0.00% | 6.10% | 0.45% | 0.05% |
| spx | prot_put | 5.00% | 0.00% | 7.50% | 2.75% | 0.25% |
| spx | collar | 5.00% | 0.04% | 10.40% | 3.90% | 1.00% |
| spx | pput_idx | 5.00% | 8.97% | 15.50% | 6.30% | 0.80% |
| spx | pput3m_idx | 5.00% | 0.00% | 16.05% | 5.00% | 0.70% |
| spx | cll_idx | 5.00% | 0.00% | 0.45% | 0.00% | 0.00% |
| spx | vxth_idx | 10.00% | 63.88% | 44.95% | 51.45% | 52.15% |
| spx | tail | 5.00% | n/a | 0.00% | 0.00% | 0.00% |
| spx | tail_proxy | 5.00% | 16.01% | 22.65% | 14.15% | 7.75% |
| spx | tbills | 5.00% | 15.65% | 23.30% | 11.85% | 4.90% |
| spx | ust10 | 5.00% | 46.28% | 28.45% | 31.85% | 24.25% |
| spx | tlt | 5.00% | 44.24% | 24.00% | 35.05% | 19.75% |
| spx | ief | 5.00% | 37.69% | 22.10% | 29.25% | 13.30% |
| spx | gold | 35.00% | 27.75% | 50.80% | 53.45% | 56.65% |
| spx | trend | 65.00% | 65.09% | 40.25% | 51.95% | 55.00% |
| spx | dbmf | 5.00% | n/a | 27.70% | 15.55% | 7.85% |
| spx | sixty_forty | 40.00% | 22.01% | 27.40% | 21.70% | 13.80% |
| 6040 | universa_model | 3.33% | 19.64% | 22.45% | 20.40% | 7.55% |
| 6040 | universa_2023 | 2.00% | 24.51% | 12.20% | 23.70% | 9.80% |
| 6040 | dao_ch9 | 0.50% | 22.98% | 13.40% | 11.55% | 6.10% |
| 6040 | put_spread | 0.25% | 0.00% | 1.35% | 0.00% | 0.00% |
| 6040 | prot_put | 5.00% | 0.00% | 4.70% | 1.20% | 0.10% |
| 6040 | collar | 5.00% | 0.00% | 7.80% | 2.50% | 0.30% |
| 6040 | pput_idx | 5.00% | 26.69% | 33.30% | 26.90% | 24.75% |
| 6040 | pput3m_idx | 100.00% | 52.61% | 61.40% | 60.35% | 67.90% |
| 6040 | cll_idx | 5.00% | 73.43% | 49.95% | 45.65% | 37.45% |
| 6040 | vxth_idx | 100.00% | 72.69% | 50.50% | 58.05% | 76.20% |
| 6040 | tail | 5.00% | n/a | 0.00% | 0.00% | 0.00% |
| 6040 | tail_proxy | 5.00% | 11.21% | 19.85% | 7.65% | 1.80% |
| 6040 | tbills | 5.00% | 7.25% | 13.25% | 4.10% | 0.40% |
| 6040 | ust10 | 5.00% | 21.69% | 25.35% | 20.25% | 13.20% |
| 6040 | tlt | 5.00% | 44.41% | 30.75% | 30.75% | 17.30% |
| 6040 | ief | 5.00% | 9.69% | 21.45% | 13.05% | 5.35% |
| 6040 | gold | 100.00% | 28.59% | 61.20% | 62.30% | 68.95% |
| 6040 | trend | 100.00% | 89.10% | 84.05% | 92.45% | 98.70% |
| 6040 | dbmf | 60.00% | n/a | 51.70% | 61.35% | 69.45% |
| 6040 | sixty_forty | 40.00% | 17.13% | 24.30% | 15.35% | 7.30% |
| tech | universa_model | 3.33% | 1.82% | 24.90% | 8.70% | 4.65% |
| tech | universa_2023 | 2.00% | 2.28% | 12.25% | 13.55% | 5.55% |
| tech | dao_ch9 | 0.50% | 24.51% | 13.55% | 18.40% | 9.20% |
| tech | put_spread | 0.25% | 0.01% | 13.30% | 2.35% | 0.25% |
| tech | prot_put | 5.00% | 0.00% | 7.65% | 2.50% | 0.30% |
| tech | collar | 5.00% | 0.09% | 10.95% | 4.35% | 1.20% |
| tech | pput_idx | 5.00% | 0.00% | 4.65% | 0.65% | 0.05% |
| tech | pput3m_idx | 5.00% | 0.00% | 1.85% | 0.35% | 0.00% |
| tech | cll_idx | 5.00% | 0.00% | 0.10% | 0.00% | 0.00% |
| tech | vxth_idx | 5.00% | 0.00% | 11.75% | 2.30% | 0.20% |
| tech | tail | 5.00% | n/a | 0.15% | 0.00% | 0.00% |
| tech | tail_proxy | 5.00% | 12.34% | 18.30% | 10.05% | 3.30% |
| tech | tbills | 5.00% | 0.49% | 9.60% | 2.50% | 0.25% |
| tech | ust10 | 5.00% | 9.17% | 19.00% | 10.55% | 2.95% |
| tech | tlt | 5.00% | 20.51% | 22.05% | 15.25% | 5.35% |
| tech | ief | 5.00% | 0.00% | 21.35% | 5.80% | 1.75% |
| tech | gold | 5.00% | 0.00% | 26.05% | 17.05% | 7.50% |
| tech | trend | 5.00% | 0.00% | 13.70% | 5.45% | 1.30% |
| tech | dbmf | 5.00% | n/a | 15.35% | 3.80% | 1.10% |
| tech | sixty_forty | 40.00% | 0.33% | 10.60% | 2.60% | 0.20% |

</details>

<details>
<summary>Table t06b_decades: dCAGR at w_eval by decade (bp/yr) (click to expand)</summary>

n/a: less than a year of the decade is in the sample.

| core | candidate | w_eval | d_1990s_bp | d_2000s_bp | d_2010s_bp | d_2020s_bp |
|---|---|---|---|---|---|---|
| spx | universa_model | 3.33% | -266 | -41 | -231 | +167 |
| spx | universa_2023 | 2.00% | -155 | -77 | -127 | +134 |
| spx | dao_ch9 | 0.50% | -606 | -305 | -450 | +393 |
| spx | put_spread | 0.25% | -17 | -3 | -15 | -8 |
| spx | prot_put | 5.00% | -38 | -14 | -25 | -20 |
| spx | collar | 5.00% | -38 | -11 | -32 | -30 |
| spx | pput_idx | 5.00% | -30 | +0 | -19 | -15 |
| spx | pput3m_idx | 5.00% | n/a | -1 | -19 | -10 |
| spx | cll_idx | 5.00% | n/a | n/a | -29 | -24 |
| spx | vxth_idx | 10.00% | n/a | +52 | -46 | +39 |
| spx | tail | 5.00% | n/a | n/a | -101 | -111 |
| spx | tail_proxy | 5.00% | -105 | +61 | -98 | -122 |
| spx | tbills | 5.00% | -61 | +30 | -62 | -58 |
| spx | ust10 | 5.00% | -47 | +59 | -43 | -81 |
| spx | tlt | 5.00% | n/a | +40 | -24 | -101 |
| spx | ief | 5.00% | n/a | +25 | -42 | -79 |
| spx | gold | 35.00% | n/a | +674 | -331 | +58 |
| spx | trend | 65.00% | -12 | +356 | -180 | -181 |
| spx | dbmf | 5.00% | n/a | n/a | n/a | -18 |
| spx | sixty_forty | 40.00% | -387 | +377 | -383 | -597 |
| 6040 | universa_model | 3.33% | -253 | -79 | -221 | +119 |
| 6040 | universa_2023 | 2.00% | -145 | -91 | -120 | +102 |
| 6040 | dao_ch9 | 0.50% | -588 | -335 | -441 | +262 |
| 6040 | put_spread | 0.25% | -17 | -6 | -14 | -6 |
| 6040 | prot_put | 5.00% | -20 | -10 | -14 | -12 |
| 6040 | collar | 5.00% | -20 | -9 | -17 | -17 |
| 6040 | pput_idx | 5.00% | -10 | -19 | -1 | +18 |
| 6040 | pput3m_idx | 100.00% | n/a | -164 | -33 | +452 |
| 6040 | cll_idx | 5.00% | n/a | n/a | -11 | +9 |
| 6040 | vxth_idx | 100.00% | n/a | +79 | -119 | +694 |
| 6040 | tail | 5.00% | n/a | n/a | -84 | -81 |
| 6040 | tail_proxy | 5.00% | -88 | +22 | -84 | -91 |
| 6040 | tbills | 5.00% | -43 | +4 | -46 | -27 |
| 6040 | ust10 | 5.00% | -30 | +28 | -28 | -50 |
| 6040 | tlt | 5.00% | n/a | +17 | -10 | -69 |
| 6040 | ief | 5.00% | n/a | +8 | -27 | -47 |
| 6040 | gold | 100.00% | n/a | +1606 | -711 | +675 |
| 6040 | trend | 100.00% | +370 | +162 | +75 | +376 |
| 6040 | dbmf | 60.00% | n/a | n/a | n/a | +71 |
| 6040 | sixty_forty | 40.00% | -241 | +186 | -251 | -339 |
| tech | universa_model | 3.33% | -331 | -8 | -274 | +116 |
| tech | universa_2023 | 2.00% | -211 | -118 | -163 | +87 |
| tech | dao_ch9 | 0.50% | -708 | -370 | -502 | +390 |
| tech | put_spread | 0.25% | -22 | -3 | -18 | -12 |
| tech | prot_put | 5.00% | -52 | -20 | -32 | -28 |
| tech | collar | 5.00% | -51 | -13 | -41 | -41 |
| tech | pput_idx | 5.00% | -108 | -71 | -82 | -103 |
| tech | pput3m_idx | 5.00% | n/a | -122 | -82 | -96 |
| tech | cll_idx | 5.00% | n/a | n/a | -92 | -108 |
| tech | vxth_idx | 5.00% | n/a | -37 | -84 | -80 |
| tech | tail | 5.00% | n/a | n/a | -190 | -188 |
| tech | tail_proxy | 5.00% | -185 | +46 | -160 | -199 |
| tech | tbills | 5.00% | -142 | -19 | -126 | -128 |
| tech | ust10 | 5.00% | -124 | +26 | -105 | -162 |
| tech | tlt | 5.00% | n/a | -26 | -85 | -191 |
| tech | ief | 5.00% | n/a | -55 | -103 | -159 |
| tech | gold | 5.00% | n/a | +17 | -106 | -63 |
| tech | trend | 5.00% | -81 | -30 | -74 | -91 |
| tech | dbmf | 5.00% | n/a | n/a | n/a | -75 |
| tech | sixty_forty | 40.00% | -1047 | -180 | -892 | -1289 |

</details>

**Table t06c_roll_offsets: dCAGR at w_eval with the options bought and sold on other days (bp/yr).**

days: how many trading days later the four runs trade: 0, then a quarter, a half and three quarters of the gap between two purchases.

| core | candidate | w_eval | days | d_cagr_off0_bp | d_cagr_off1_bp | d_cagr_off2_bp | d_cagr_off3_bp | spread_bp |
|---|---|---|---|---|---|---|---|---|
| spx | universa_model | 3.33% | 0/1/2/3 | -113 | -118 | -111 | -108 | +10 |
| spx | universa_2023 | 2.00% | 0/1/2/3 | -74 | -75 | -70 | -65 | +9 |
| spx | dao_ch9 | 0.50% | 0/5/10/15 | -303 | -446 | -474 | -294 | +180 |
| spx | put_spread | 0.25% | 0/1/2/3 | -11 | -11 | -11 | -11 | +0 |
| spx | prot_put | 5.00% | 0/1/2/3 | -24 | -26 | -28 | -27 | +3 |
| spx | collar | 5.00% | 0/1/2/3 | -27 | -27 | -26 | -26 | +1 |
| spx | tail_proxy | 5.00% | 0/5/10/15 | -56 | -57 | -57 | -57 | +1 |
| 6040 | universa_model | 3.33% | 0/1/2/3 | -127 | -132 | -126 | -122 | +10 |
| 6040 | universa_2023 | 2.00% | 0/1/2/3 | -78 | -78 | -74 | -70 | +8 |
| 6040 | dao_ch9 | 0.50% | 0/5/10/15 | -323 | -447 | -469 | -311 | +158 |
| 6040 | put_spread | 0.25% | 0/1/2/3 | -11 | -11 | -11 | -11 | +0 |
| 6040 | prot_put | 5.00% | 0/1/2/3 | -14 | -15 | -15 | -15 | +2 |
| 6040 | collar | 5.00% | 0/1/2/3 | -15 | -16 | -15 | -15 | +1 |
| 6040 | tail_proxy | 5.00% | 0/5/10/15 | -56 | -56 | -56 | -56 | +1 |
| tech | universa_model | 3.33% | 0/1/2/3 | -144 | -148 | -142 | -139 | +9 |
| tech | universa_2023 | 2.00% | 0/1/2/3 | -119 | -119 | -114 | -109 | +10 |
| tech | dao_ch9 | 0.50% | 0/5/10/15 | -365 | -521 | -553 | -346 | +207 |
| tech | put_spread | 0.25% | 0/1/2/3 | -14 | -14 | -14 | -14 | +0 |
| tech | prot_put | 5.00% | 0/1/2/3 | -33 | -36 | -37 | -36 | +4 |
| tech | collar | 5.00% | 0/1/2/3 | -36 | -36 | -35 | -35 | +1 |
| tech | tail_proxy | 5.00% | 0/5/10/15 | -114 | -114 | -115 | -114 | +1 |

<details>
<summary>Table t06d_book_bootstrap: book bootstrap, insurance archetype: 25-year median dCAGR and P(beat) by mode (click to expand)</summary>

| core | candidate | w_eval | years | joint_d_cagr_p50_bp | joint_p_beat | reshuffle_d_cagr_p50_bp | reshuffle_p_beat | no_crash_d_cagr_p50_bp | no_crash_p_beat |
|---|---|---|---|---|---|---|---|---|---|
| spx | universa_model | 3.33% | 35 | -125 | 14.05% | -136 | 11.43% | -152 | 4.37% |
| spx | universa_2023 | 2.00% | 35 | -76 | 14.35% | -78 | 13.46% | -80 | 11.26% |
| spx | dao_ch9 | 0.50% | 35 | -312 | 7.26% | -350 | 6.34% | -325 | 4.41% |
| spx | put_spread | 0.25% | 35 | -11 | 0.23% | -12 | 0.00% | -15 | 0.00% |
| spx | prot_put | 5.00% | 35 | -24 | 0.04% | -13 | 30.60% | -31 | 0.00% |
| spx | collar | 5.00% | 35 | -28 | 0.54% | -17 | 24.62% | -36 | 0.00% |
| spx | pput_idx | 5.00% | 35 | -15 | 4.25% | -5 | 42.86% | -22 | 0.00% |
| spx | pput3m_idx | 5.00% | 21 | -11 | 5.11% | +0 | 50.43% | -18 | 0.00% |
| spx | cll_idx | 5.00% | 16 | -27 | 0.00% | -21 | 14.58% | -31 | 0.00% |
| spx | vxth_idx | 10.00% | 19 | +3 | 52.56% | +28 | 65.77% | -10 | 43.66% |
| spx | tail | 5.00% | 8 | -95 | 0.00% | -97 | 0.00% | -119 | 0.00% |
| spx | tail_proxy | 5.00% | 35 | -61 | 7.06% | -68 | 0.60% | -102 | 0.00% |
| spx | gold | 35.00% | 21 | +66 | 65.83% | +75 | 65.01% | -83 | 28.33% |
| 6040 | universa_model | 3.33% | 35 | -135 | 9.58% | -138 | 7.74% | -151 | 4.07% |
| 6040 | universa_2023 | 2.00% | 35 | -78 | 7.04% | -77 | 9.15% | -79 | 4.60% |
| 6040 | dao_ch9 | 0.50% | 35 | -333 | 3.92% | -347 | 3.95% | -343 | 4.06% |
| 6040 | put_spread | 0.25% | 35 | -11 | 0.04% | -12 | 0.00% | -13 | 0.00% |
| 6040 | prot_put | 5.00% | 35 | -14 | 0.01% | -9 | 27.08% | -16 | 0.00% |
| 6040 | collar | 5.00% | 35 | -16 | 0.14% | -11 | 21.97% | -19 | 0.00% |
| 6040 | pput_idx | 5.00% | 35 | -4 | 21.65% | +2 | 54.58% | -4 | 26.56% |
| 6040 | pput3m_idx | 100.00% | 21 | +56 | 67.09% | +61 | 56.69% | +121 | 83.42% |
| 6040 | cll_idx | 5.00% | 16 | -4 | 26.44% | +0 | 49.20% | -5 | 20.94% |
| 6040 | vxth_idx | 100.00% | 19 | +164 | 70.71% | +188 | 64.94% | +286 | 81.96% |
| 6040 | tail | 5.00% | 8 | -73 | 0.00% | -73 | 0.00% | -90 | 0.00% |
| 6040 | tail_proxy | 5.00% | 35 | -59 | 1.84% | -61 | 0.12% | -76 | 0.00% |
| 6040 | gold | 100.00% | 21 | +318 | 80.72% | +312 | 76.60% | +120 | 62.77% |
| tech | universa_model | 3.33% | 35 | -163 | 16.29% | -182 | 12.06% | -241 | 3.92% |
| tech | universa_2023 | 2.00% | 35 | -125 | 4.01% | -140 | 8.95% | -162 | 3.15% |
| tech | dao_ch9 | 0.50% | 35 | -381 | 5.31% | -479 | 7.58% | -418 | 4.63% |
| tech | put_spread | 0.25% | 35 | -14 | 0.81% | -16 | 0.00% | -22 | 0.00% |
| tech | prot_put | 5.00% | 35 | -33 | 0.07% | +37 | 70.18% | -44 | 0.00% |
| tech | collar | 5.00% | 35 | -37 | 0.80% | +29 | 66.62% | -53 | 0.00% |
| tech | pput_idx | 5.00% | 35 | -90 | 0.84% | -70 | 10.80% | -147 | 0.00% |
| tech | pput3m_idx | 5.00% | 21 | -93 | 0.45% | -70 | 12.65% | -145 | 0.00% |
| tech | cll_idx | 5.00% | 16 | -101 | 0.01% | -89 | 1.68% | -128 | 0.00% |
| tech | vxth_idx | 5.00% | 19 | -73 | 3.48% | -43 | 26.21% | -128 | 0.00% |
| tech | tail | 5.00% | 8 | -172 | 0.01% | -172 | 0.03% | -258 | 0.00% |
| tech | tail_proxy | 5.00% | 35 | -120 | 6.32% | -137 | 0.72% | -237 | 0.00% |
| tech | gold | 5.00% | 21 | -62 | 13.61% | -54 | 20.16% | -139 | 0.00% |
| S&P 500 1928-latest (book cartoon) | insurance cartoon | 3.00% | 98 | +58 | 54.39% | -75 | 28.97% | -342 | 0.00% |

</details>

The Universa sleeve at 3.33% beats the unhedged S&P 500 in 24.42% of rolling 10-year windows and in 26.65% of 10-year block-bootstrap paths. It trails in the 1990s, 2000s and 2010s (-266, -41 and -231 bp) and leads in the 2020s (+167 bp). The Dao preset at 0.50% has the same shape and larger swings (-606, -305, -450 and +393 bp), so both records lean on 2020. Buying in four weekly parts takes most of the calendar out of the result: one to three trading days later the Universa sleeve costs 108 to 118 bp, while the Dao preset, which buys once a month, moves between -474 bp and -294 bp. The near-money sleeves move by 3 bp at most. The book bootstrap separates mechanism from luck: the book's insurance cartoon at 3% gains +58 bp with the crash link intact and loses -75 bp when its years are reshuffled, as a true insurance payoff should; the Universa sleeve loses in all three modes (-125, -136 and -152 bp), as does the Dao preset (-312, -350 and -325 bp), and gold's gain survives the reshuffle (+66 bp joint, +75 bp reshuffled), so it does not depend on gold's good years falling in the core's crash years. The reshuffle is no test of the sleeves that hold the index themselves (the protective put, the collar and Cboe's index levels): mixing two different stock years smooths returns with or without puts, which is why the protective put on the tech core goes from -33 to +37 bp. Gold's gain does depend on crash years being there: drawn without them it is a loss (-83 bp), and it disappears when gold's best crash year is left out (the failed `ex_best_crash_year` check in table t03). [P(beat) at 10 years by candidate](figures/cs_06_pbeat10.png).

### 7. Dice: regimes, cartoons and the breakeven crash frequency

![Regimes](figures/cs_07_regimes.png)

![Dice, the insurance cartoon](figures/cs_07_dice_cartoon.png)

**Table t07_regimes: S&P 500 calendar-year regimes 1928-2025.**

| label | count | freq | mean_ret |
|---|---|---|---|
| < -15% | 7 | 7.14% | -29.54% |
| -15%..0% | 19 | 19.39% | -7.58% |
| 0%..15% | 23 | 23.47% | 7.55% |
| > 15% | 49 | 50.00% | 27.32% |

**Table t07b_cartoons: the book's cartoon havens, reset annually: dCAGR over the S&P 500 (bp/yr).**

book_reported_bp: Universa, Safe Haven Investing Part One (2017), 1997-2016, as reported.

| haven | w | window | years | crash_years | d_cagr_bp | book_reported_bp |
|---|---|---|---|---|---|---|
| insurance | 3.00% | 1997-2016 | 20 | 2 | +66 | +67 |
| insurance | 10.00% | 1997-2016 | 20 | 2 | -112 | n/a |
| alpha | 3.00% | 1997-2016 | 20 | 2 | +6 | n/a |
| alpha | 10.00% | 1997-2016 | 20 | 2 | +18 | +18 |
| store of value (CPI + 2%) | 3.00% | 1997-2016 | 20 | 2 | -5 | n/a |
| store of value (CPI + 2%) | 10.00% | 1997-2016 | 20 | 2 | -18 | -17 |
| store of value (per-bin cartoon) | 3.00% | 1997-2016 | 20 | 2 | -2 | n/a |
| store of value (per-bin cartoon) | 10.00% | 1997-2016 | 20 | 2 | -9 | n/a |
| insurance | 3.00% | 1928-2025 | 98 | 7 | +45 | n/a |
| insurance | 10.00% | 1928-2025 | 98 | 7 | -235 | n/a |
| alpha | 3.00% | 1928-2025 | 98 | 7 | -1 | n/a |
| alpha | 10.00% | 1928-2025 | 98 | 7 | -5 | n/a |
| store of value (CPI + 2%) | 3.00% | 1928-2025 | 98 | 7 | -9 | n/a |
| store of value (CPI + 2%) | 10.00% | 1928-2025 | 98 | 7 | -32 | n/a |
| store of value (per-bin cartoon) | 3.00% | 1928-2025 | 98 | 7 | -9 | n/a |
| store of value (per-bin cartoon) | 10.00% | 1928-2025 | 98 | 7 | -32 | n/a |

<details>
<summary>Table t07c_dice: estimated-mode dice of the model-priced sleeves at w_eval (1928-latest regime frequencies) (click to expand)</summary>

| core | candidate | w_eval | years_per_regime | haven < -15% | haven -15%..0% | haven 0%..15% | haven > 15% | cost_effective | kelly_w | breakeven_pi | hist_pi | dice_d_cagr_bp |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| spx | universa_model | 3.33% | 3/3/11/18 | 45.92% | -45.40% | -60.94% | -8.65% | no | 0.00% | 28.92% | 7.14% | -109 |
| spx | universa_2023 | 2.00% | 3/3/11/18 | -19.63% | -25.76% | -54.97% | -7.58% | no | 0.00% | 80.00% | 7.14% | -66 |
| spx | dao_ch9 | 0.50% | 3/3/11/18 | -59.35% | -608.22% | -935.63% | -353.30% | no | 0.00% | n/a | 7.14% | -268 |
| spx | put_spread | 0.25% | 3/3/11/18 | 27.88% | -12.38% | -51.04% | -44.17% | no | 0.00% | 38.19% | 7.14% | -10 |
| spx | prot_put | 5.00% | 3/3/11/18 | -21.62% | -11.20% | 2.64% | 18.05% | no | 0.00% | 47.88% | 7.14% | -24 |
| spx | collar | 5.00% | 3/3/11/18 | -18.67% | -12.13% | 1.90% | 16.45% | no | 0.00% | 39.33% | 7.14% | -28 |
| spx | tail_proxy | 5.00% | 3/3/11/18 | 21.00% | 7.04% | -4.05% | -8.80% | no | 0.00% | 18.20% | 7.14% | -48 |
| 6040 | universa_model | 3.33% | 3/3/11/18 | 50.60% | -45.77% | -60.98% | -16.55% | no | 0.00% | 35.15% | 7.14% | -118 |
| 6040 | universa_2023 | 2.00% | 3/3/11/18 | -20.12% | -29.24% | -55.39% | -12.72% | no | 0.00% | n/a | 7.14% | -70 |
| 6040 | dao_ch9 | 0.50% | 3/3/11/18 | -57.71% | -672.71% | -939.54% | -422.38% | no | 0.00% | n/a | 7.14% | -289 |
| 6040 | put_spread | 0.25% | 3/3/11/18 | 27.89% | -12.38% | -51.04% | -44.17% | no | 0.00% | 47.43% | 7.14% | -10 |
| 6040 | prot_put | 5.00% | 3/3/11/18 | -12.04% | -3.84% | 4.47% | 12.98% | no | 0.00% | 54.49% | 7.14% | -14 |
| 6040 | collar | 5.00% | 3/3/11/18 | -10.11% | -4.42% | 4.05% | 12.12% | no | 0.00% | 42.96% | 7.14% | -16 |
| 6040 | tail_proxy | 5.00% | 3/3/11/18 | 21.01% | 7.04% | -4.05% | -8.80% | no | 0.00% | 23.56% | 7.14% | -48 |
| tech | universa_model | 3.33% | 3/3/11/18 | 44.93% | -43.35% | -60.98% | 3.63% | no | 0.00% | 24.28% | 7.14% | -148 |
| tech | universa_2023 | 2.00% | 3/3/11/18 | -21.10% | -11.48% | -65.97% | -14.35% | no | 0.00% | 58.34% | 7.14% | -112 |
| tech | dao_ch9 | 0.50% | 3/3/11/18 | -96.05% | -627.35% | -1082.23% | -368.58% | no | 0.00% | n/a | 7.14% | -301 |
| tech | put_spread | 0.25% | 3/3/11/18 | 27.88% | -12.38% | -51.04% | -44.19% | no | 0.00% | 31.96% | 7.14% | -14 |
| tech | prot_put | 5.00% | 3/3/11/18 | -37.13% | 8.49% | 22.41% | 48.76% | no | 0.00% | 45.66% | 7.14% | -33 |
| tech | collar | 5.00% | 3/3/11/18 | -33.99% | 5.50% | 21.51% | 46.40% | no | 0.00% | 37.55% | 7.14% | -40 |
| tech | tail_proxy | 5.00% | 3/3/11/18 | 21.00% | 7.03% | -4.06% | -8.81% | no | 0.00% | 22.41% | 7.14% | -140 |
| S&P 500 1928-latest (book cartoon) | insurance cartoon | 3.00% | 7/19/23/49 | 1300.00% | -100.00% | -100.00% | -100.00% | yes | 2.22% | 5.03% | 7.14% | +41 |

</details>

**Table t07d_crash_sweep: dice dCAGR by crash-year frequency pi.**

| pi | insurance cartoon at 3% | universa_model at 3.33% | universa_2023 at 2.00% | dao_ch9 at 0.50% | put_spread at 0.25% | prot_put at 5.00% | collar at 5.00% | tail_proxy at 5.00% |
|---|---|---|---|---|---|---|---|---|
| 0.00% | -3.42% | -1.48% | -0.75% | -2.95% | -0.13% | -0.29% | -0.35% | -0.80% |
| 2.50% | -2.06% | -1.34% | -0.71% | -2.86% | -0.12% | -0.27% | -0.32% | -0.68% |
| 5.00% | -0.72% | -1.20% | -0.68% | -2.76% | -0.11% | -0.25% | -0.30% | -0.57% |
| 7.50% | 0.60% | -1.07% | -0.65% | -2.67% | -0.10% | -0.24% | -0.27% | -0.46% |
| 10.00% | 1.91% | -0.94% | -0.63% | -2.58% | -0.09% | -0.22% | -0.25% | -0.35% |
| 15.00% | 4.49% | -0.68% | -0.57% | -2.40% | -0.07% | -0.19% | -0.20% | -0.14% |
| 20.00% | 7.00% | -0.44% | -0.51% | -2.22% | -0.06% | -0.15% | -0.16% | 0.06% |

Seven of the 98 calendar years from 1928 to 2025 were crash years (S&P 500 at or below -15%), 7.14%, averaging -29.54%. The book's cartoons reproduce Universa's Part One figures on 1997-2016: insurance at 3% adds +66 bp (reported +67), alpha at 10% +18 bp (reported +18) and a CPI + 2% store of value at 10% -18 bp (reported -17). On the full 1928-2025 table the zero-mean insurance cartoon still adds +45 bp at 3% but costs -235 bp at 10%; its Kelly weight is 2.22%, and a small position pays when crashes come more often than 5.03% of years (at 3% it takes about 6.4%), against 7.14% in history. The real sleeves do not have the cartoon's payoff: in estimated mode the Universa sleeve at 3.33% earns 45.92% in crash years and loses 8.65% to 60.94% in the others, so even a small position needs a crash frequency of 28.92% to break even. The Dao preset loses in every regime, crash years included (-59.35%), so no crash frequency breaks it even. These averages are thin: the sample since 1990 has three crash years (3/3/11/18), and 2020 counts as a good year for the S&P 500. The crash-frequency sweep makes the same point: the cartoon's dCAGR turns positive between a 5.00% and a 7.50% crash frequency, while the Universa sleeve stays negative at 20.00% (-0.44%). [Crash-frequency sweep chart](figures/cs_07_crash_freq_cartoon.png).

### 8. Pricing sensitivity

![Dao preset tornado](figures/cs_08_tornado_dao_ch9.png)

![Universa tornado](figures/cs_08_tornado_universa_model.png)

**Table t08_sensitivity_dao_ch9: dao_ch9 on the S&P 500 TR core: w* and dCAGR at w = 0.50% by pricing assumption.**

base: m 1, nu 1, h 0.04, beta 0.25.

| parameter | setting | w_star | d_cagr_bp |
|---|---|---|---|
| base | base | 0.00% | -303 |
| m | m x0.5 | 0.75% | +431 |
| m | m x0.75 | 0.20% | +2 |
| m | m x1 | 0.00% | -303 |
| m | m x1.25 | 0.00% | -360 |
| m | m x1.5 | 0.00% | -261 |
| nu | nu 0.8 | 0.25% | +118 |
| nu | nu 0.9 | 0.05% | -141 |
| nu | nu 1 | 0.00% | -303 |
| nu | nu 1.1 | 0.00% | -372 |
| nu | nu 1.2 | 0.00% | -373 |
| h | h 0 | 0.00% | -191 |
| h | h 0.05 | 0.00% | -305 |
| h | h 0.1 | 0.00% | -325 |
| h | h 0.2 | 0.00% | -373 |
| beta | beta 0 | 0.00% | -339 |
| beta | beta 0.25 | 0.00% | -303 |
| beta | beta 0.5 | 0.00% | -146 |

**Table t08_sensitivity_universa_model: universa_model on the S&P 500 TR core: w* and dCAGR at w = 3.33% by pricing assumption.**

base: m 1, nu 1, h 0.04, beta 0.25.

| parameter | setting | w_star | d_cagr_bp |
|---|---|---|---|
| base | base | 0.00% | -113 |
| m | m x0.5 | 6.00% | +523 |
| m | m x0.75 | 3.33% | +65 |
| m | m x1 | 0.00% | -113 |
| m | m x1.25 | 0.00% | -158 |
| m | m x1.5 | 0.00% | -168 |
| nu | nu 0.8 | 4.75% | +140 |
| nu | nu 0.9 | 0.25% | -31 |
| nu | nu 1 | 0.00% | -113 |
| nu | nu 1.1 | 0.00% | -150 |
| nu | nu 1.2 | 0.00% | -167 |
| h | h 0 | 0.00% | -91 |
| h | h 0.05 | 0.00% | -115 |
| h | h 0.1 | 0.00% | -129 |
| h | h 0.2 | 0.00% | -153 |
| beta | beta 0 | 0.00% | -149 |
| beta | beta 0.25 | 0.00% | -113 |
| beta | beta 0.5 | 0.50% | -20 |
| crash sales | 1 day late | 0.00% | -143 |
| crash sales | 2 days late | 0.00% | -118 |

The Universa sleeve's verdict turns on the slope of the smile: from a base of -113 bp at 3.33%, three quarters of the slope makes that weight pay (+65 bp) and half of it pays far more (+523 bp). Those settings put a put 30% out of the money at a third of the model's price or less, so they show what much cheaper puts would have been worth, not a likely error: the model's yearly medians against a second source's quotes stay within 20% (METHODOLOGY section 5.12). At 0.8 times the variance-swap volatility (nu 0.8) the weight pays +140 bp and at 0.9 it costs 31 bp; with a SKEW exponent of 0.5 instead of the fitted 0.25 it costs 20 bp. The spread moves it less (-91 bp at mid fills, -153 bp at h 0.2). The Dao preset moves the same way: from a base of -303 bp at 0.50%, m x0.75 brings it to +2 bp, m x0.5 to +431 bp and nu 0.8 to +118 bp, and every other setting leaves it between -146 and -373 bp but nu 0.9 (-141 bp).

**Table t08b_selling_rules: universa_model on the S&P 500 TR core at w = 3.33%, by when its puts are sold in a crash.**

in fifths: a fifth of each put at the first close at or below each of five levels, from that share of the way between the purchase-day index and the strike down to the strike; the rest at the scheduled sale. The preset starts at 50%. 2008, Q1 2020 and calm_years (the median year with the S&P 500 above -15%): the change in the portfolio's return.

| rule | d_cagr_bp | d_cagr_day_late_bp | 2008 | Q1 2020 | calm_years |
|---|---|---|---|---|---|
| never early | -163 | -163 | 7.88% | 15.66% | -2.64% |
| in fifths from 25% of the way | -118 | -146 | 6.63% | 17.43% | -2.58% |
| in fifths from 50% of the way | -113 | -143 | 8.00% | 22.38% | -2.60% |
| in fifths from 75% of the way | -98 | -126 | 10.88% | 26.59% | -2.64% |
| all at the strike | -87 | -115 | 14.06% | 27.43% | -2.64% |

When the puts are sold moves the result by 76 bp: more than the spread does (62 bp), less than the slope, the volatility level or the SKEW exponent. Never sold early they cost 163 bp a year, sold by the preset's rule 113 bp, and the later the sale starts the less they cost on this sample, down to 87 bp with everything sold at the strike. Calm years cost about the same under every rule (-2.58% to -2.64%). That ranking belongs to the crashes since 1990. On the crashes of 1929-2007, on which the rule was designed, the fifths beat a sale at the strike (-118 against -143 bp); on 19 other stock indices the two are close (-81 and -75 bp) and never selling early costs 142 bp ([`figures/selling_rules.md`](figures/selling_rules.md), METHODOLOGY section 5.11). The fifths' gain here is mostly 2020: in 2008 they add 0.1 points to holding every put, where waiting for the strike adds 6. A sale made a day after its signal gives back 30 of the preset's 50 bp.

### 9. Validation recap

![PPUT replica vs the Cboe index](figures/cs_09_replication_pput.png)

**Table t09_validation: pricer validation against Cboe PPUT, PPUT3M and CLL (indices it was not fitted to).**

| target | window_start | window_end | n_months | te | te_tol | te_ex_bad | dcagr | dcagr_tol | corr | corr_tol | dmaxdd | te_roll | te_nonroll | passed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| PPUT | 2015-12-31 | 2026-10-09 | 130 | 1.06% | 1.50% | 1.06% | -0.10% | 0.50% | 0.985 | 0.9 | 1.78% | 3.89% | 1.13% | yes |
| PPUT3M | 2015-12-31 | 2026-10-09 | 130 | 0.74% | 2.00% | 0.74% | -0.31% | 0.75% | 0.988 | 0.85 | -0.14% | 2.99% | 2.34% | yes |
| CLL | 2008-08-26 | 2026-10-09 | 218 | 3.19% | 2.50% | 2.42% | -0.06% | 1.00% | 0.959 | 0.85 | 5.10% | 5.65% | 3.73% | no |

**Table t09b_universa: Universa known-answer checks: the 96.67/3.33 model portfolio (informational).**

universa_reported: self-reported, hypothetical, window-dependent. ours: universa_model at 3.33% on the S&P 500 TR core.

| check | universa_reported | ours | gap | spx_reported | spx_ours | label |
|---|---|---|---|---|---|---|
| March 2020 | 0.40% | 8.62% | 8.22% | -12.40% | -12.35% | self-reported, hypothetical, window-dependent |
| Q1 2020 | -6.30% | 2.78% | 9.08% | -19.60% | -19.60% | self-reported, hypothetical, window-dependent |
| 2019 sleeve drag (portfolio points) | -1.69% | -2.14% | -0.45% | 31.50% | 31.49% | self-reported, hypothetical, window-dependent |
| Mar-Dec 2008 | 9.90% | -22.05% | -31.95% | -30.70% | -30.73% | self-reported, hypothetical, window-dependent |
| Mar 2008-Mar 2020, a year | 11.50% | 9.14% | -2.36% | 7.92% | 7.92% | self-reported, hypothetical, window-dependent |

On indices it was not fitted to, the pricer matches near-the-money protection: PPUT's tracking error is 1.06% a year (tolerance 1.50%) with a hedge-P&L correlation of 0.985 and a level gap of -0.10% a year (tolerance 0.50%), and PPUT3M passes too (0.74%, 0.988, -0.31%). CLL fails on tracking error (3.19%, 2.42% without the months of Cboe's two likely bad marks) with its level inside tolerance (-0.06%). The far wing where the Universa and Dao presets live is not covered by any of these indices; it rests on S&P 500 ETF option quotes of 2008-2025 and a second source (METHODOLOGY sections 3.3 and 5.12). The Universa known-answer checks are informational: our 96.67/3.33 portfolio does better than Universa's self-reported figures in early 2020 (+8.22 points in March) and far worse in March-December 2008 (-31.95 points). Over the twelve years to March 2020 it compounds 1.22 points a year above the S&P 500, a third of the reported 3.58. Replica charts: [PPUT](figures/cs_09_replication_pput.png), [PPUT3M](figures/cs_09_replication_pput3m.png), [CLL](figures/cs_09_replication_cll.png).

### 10. Crisis windows

![Crisis windows](figures/cs_10_scenarios.png)

**Table t10_scenarios: crisis windows: hedged vs unhedged vs 60/40 (S&P 500 TR core).**

| window | start | end | S&P 500 TR (unhedged) | 60/40 | dao_ch9 at 0.50% | universa_model at 3.33% |
|---|---|---|---|---|---|---|
| 2008 | 2007-12-31 | 2008-12-31 | -37.00% | -17.38% | -31.20% | -28.99% |
| Q1 2020 | 2019-12-31 | 2020-03-31 | -19.60% | -7.57% | 29.90% | 2.78% |
| March 2020 | 2020-02-28 | 2020-03-31 | -12.35% | -5.74% | 36.05% | 8.62% |
| 2022 | 2021-12-31 | 2022-12-30 | -18.11% | -17.10% | -21.60% | -19.41% |
| 2018 Q4 | 2018-09-28 | 2018-12-31 | -13.52% | -6.69% | -13.37% | -13.30% |
| 2011 debt ceiling | 2011-04-29 | 2011-10-03 | -18.64% | -6.09% | -17.77% | -17.64% |
| 1998 LTCM | 1998-07-17 | 1998-10-08 | -18.84% | -8.29% | -17.84% | -17.91% |
| 1990 Gulf War | 1990-07-16 | 1990-10-11 | -19.18% | -12.29% | -18.58% | -18.64% |

The Universa sleeve at 3.33% softens every window (2008: -28.99% against -37.00% unhedged; Q1 2020: +2.78% against -19.60%) but 2022, where it loses more than the index (-19.41% against -18.11%). The 60/40 falls less than it in every window but the two of 2020. The Dao preset at 0.50% turns Q1 2020 into +29.90% and cuts 2008 to -31.20%, but loses more than the unhedged index in 2022 (-21.60% against -18.11%), a slow decline that its short-dated, far out-of-the-money puts did not reach. Windows are measured from the close at the start date to the close at the end date; 2011, 1998 and 1990 use the peak-to-trough dates of `metrics.CRASHES`.

## What the critics' tests show

- **"Hold less equity instead" (Israelov 2019; Ilmanen et al. 2020).** Mostly supported. On the S&P 500 core none of the six option presets beats the drawdown-matched T-bill mix at the weight held (table t04), while Treasuries, gold, trend, the TAIL proxy and the real CLL, VXTH and PPUT3M indices beat it. Those indices start later than the presets: from CLL's first day (2009) all six presets beat it too, and from PPUT3M's (2004) and VXTH's (2006) the Universa sleeve does (section 4). On the tech core three of the six presets beat it. The two scorecards can disagree: there the Universa sleeve (+107 bp at 3.33%) and the collar (+26 bp at 5.00%) beat deleveraging without raising CAGR.
- **"Protection is path-dependent" (Israelov 2019; Verdad 2021).** Supported, and part of it can be managed. Other purchase days move the Dao preset, which buys once a month, across a 180 bp range; four weekly purchases cut the Universa sleeve's range to 10 bp (table t06c). When the puts are sold in a crash moves it by 76 bp (table t08b).
- **"A tiny sleeve pays many times its cost" (Spitznagel).** Seen in 2020 under model prices: the first quarter ends at +29.90% with the Dao preset at 0.50% and at +2.78% with the Universa sleeve at 3.33%, against -19.60% unhedged. 2008 is smaller (-31.20% and -28.99% against -37.00%), and over 36.8 years the premiums outweigh both (-303 and -113 bp a year). The reported 2008 payoff is not reproduced (March-December: -22.05% against +9.90% reported).
- **"The cartoon is priced fair by construction" (the critics' reply to Safe Haven's examples).** Supported: the cartoons reproduce Part One within 1 bp (table t07b), but the priced sleeves do not pay like it (table t07c): the best of them on the S&P 500 core earns 45.92% in crash years, against 1,300% for the cartoon, and the cartoon's own gain disappears when its years are reshuffled (+58 bp joint, -75 bp reshuffled).
- **"A hedge lets you hold more equity" (Spitznagel; AQR concedes it in principle).** Partly: the overlays turn positive under relever funding, with deeper drawdowns, and the premium sleeves gain nothing from the leverage (table t05).

## What the data cannot decide

- **Far-wing prices.** The Universa and Dao presets buy puts far out of the money. The pricer is fitted to S&P 500 ETF option quotes of 2008-2025, no option quotes stand behind 1990-2007, the validation indices cover only the near-money wing, and table t08 shows the result turning with the smile's slope. A purchased end-of-day chain (`src/insureport/chains.py`) is the way to settle it.
- **Settlement and fills.** Cboe fills its indices at an intraday VWAP and settles at the AM Special Opening Quotation; the model uses the daily open as a proxy and closing marks, and Cboe's pre-2015 back-history fill convention cannot be identified from closing data. On PPUT's 1990-2015 history the replica trails the index by half a point to a point a year (METHODOLOGY section 5.4).
- **The volatility risk premium.** The model prices at the variance-swap level (nu 1); a market that sells crash insurance cheaper or dearer than that moves the far out-of-the-money results: at nu 0.8 the Universa sleeve's best weight on the S&P 500 core is 4.75%, at nu 0.9 0.25% and from there on 0, and the Dao preset's runs from 0.25% to 0 (table t08). The put spread, the protective put and the collar keep w* = 0 at both ends.
- **The number of crashes.** The options-era sample holds three crash years (table t07c) and a handful of fast crashes, so the presets' gains in the 2020s and most of what the crash sales add rest on one quarter. The bootstraps resample the same few events; they cannot add new ones.
- **In-sample choices and hindsight.** w* is chosen on the history it is scored on, the crash-sale rule was fixed on crashes before 2008 but with 2008 and 2020 already known, the presets come from published descriptions written after the fact, and the tech sample is today's winners.
- **Universa's record.** It is self-reported and hypothetical, with undisclosed live rules; table t09b uses it for consistency checks only.
- **The objective.** CAGR, Sharpe ratio and drawdown at equal return are different preferences, and an investor's horizon is not in the price data. The tables show every scorecard and pick none.

## Reproduce

```bash
.venv/Scripts/python scripts/case_study.py     # Windows; python scripts/case_study.py elsewhere
```

It loads the market panel and the haven prices (Yahoo Finance, Cboe, FRED; cached under `data/`, refreshed after 20 hours), runs the ten experiments with seed 0, prints every table and writes `figures/case_study_tables.md` and the 88 figures `figures/cs_*.png` (`.html` if PNG export fails; this run wrote PNGs through kaleido). A run takes about five minutes. `pytest tests/test_case_study.py` runs the table builders offline on the 2018-2019 fixture panel. Numbers change when the data refresh; this document matches the run dated in the header above.

## Figure index

<details>
<summary>All 88 figures of this run (click to expand)</summary>

- [cs_01_cores_growth.png](figures/cs_01_cores_growth.png)
- [cs_02_underwater_spx.png](figures/cs_02_underwater_spx.png)
- [cs_02_underwater_6040.png](figures/cs_02_underwater_6040.png)
- [cs_02_underwater_tech.png](figures/cs_02_underwater_tech.png)
- [cs_03_frontier_spx_universa_model.png](figures/cs_03_frontier_spx_universa_model.png)
- [cs_03_frontier_spx_universa_2023.png](figures/cs_03_frontier_spx_universa_2023.png)
- [cs_03_frontier_spx_dao_ch9.png](figures/cs_03_frontier_spx_dao_ch9.png)
- [cs_03_frontier_spx_put_spread.png](figures/cs_03_frontier_spx_put_spread.png)
- [cs_03_frontier_spx_prot_put.png](figures/cs_03_frontier_spx_prot_put.png)
- [cs_03_frontier_spx_collar.png](figures/cs_03_frontier_spx_collar.png)
- [cs_03_frontier_spx_pput_idx.png](figures/cs_03_frontier_spx_pput_idx.png)
- [cs_03_frontier_spx_pput3m_idx.png](figures/cs_03_frontier_spx_pput3m_idx.png)
- [cs_03_frontier_spx_cll_idx.png](figures/cs_03_frontier_spx_cll_idx.png)
- [cs_03_frontier_spx_vxth_idx.png](figures/cs_03_frontier_spx_vxth_idx.png)
- [cs_03_frontier_spx_tail.png](figures/cs_03_frontier_spx_tail.png)
- [cs_03_frontier_spx_tail_proxy.png](figures/cs_03_frontier_spx_tail_proxy.png)
- [cs_03_frontier_spx_tbills.png](figures/cs_03_frontier_spx_tbills.png)
- [cs_03_frontier_spx_ust10.png](figures/cs_03_frontier_spx_ust10.png)
- [cs_03_frontier_spx_tlt.png](figures/cs_03_frontier_spx_tlt.png)
- [cs_03_frontier_spx_ief.png](figures/cs_03_frontier_spx_ief.png)
- [cs_03_frontier_spx_gold.png](figures/cs_03_frontier_spx_gold.png)
- [cs_03_frontier_spx_trend.png](figures/cs_03_frontier_spx_trend.png)
- [cs_03_frontier_spx_dbmf.png](figures/cs_03_frontier_spx_dbmf.png)
- [cs_03_frontier_spx_sixty_forty.png](figures/cs_03_frontier_spx_sixty_forty.png)
- [cs_03_frontier_6040_universa_model.png](figures/cs_03_frontier_6040_universa_model.png)
- [cs_03_frontier_6040_universa_2023.png](figures/cs_03_frontier_6040_universa_2023.png)
- [cs_03_frontier_6040_dao_ch9.png](figures/cs_03_frontier_6040_dao_ch9.png)
- [cs_03_frontier_6040_put_spread.png](figures/cs_03_frontier_6040_put_spread.png)
- [cs_03_frontier_6040_prot_put.png](figures/cs_03_frontier_6040_prot_put.png)
- [cs_03_frontier_6040_collar.png](figures/cs_03_frontier_6040_collar.png)
- [cs_03_frontier_6040_pput_idx.png](figures/cs_03_frontier_6040_pput_idx.png)
- [cs_03_frontier_6040_pput3m_idx.png](figures/cs_03_frontier_6040_pput3m_idx.png)
- [cs_03_frontier_6040_cll_idx.png](figures/cs_03_frontier_6040_cll_idx.png)
- [cs_03_frontier_6040_vxth_idx.png](figures/cs_03_frontier_6040_vxth_idx.png)
- [cs_03_frontier_6040_tail.png](figures/cs_03_frontier_6040_tail.png)
- [cs_03_frontier_6040_tail_proxy.png](figures/cs_03_frontier_6040_tail_proxy.png)
- [cs_03_frontier_6040_tbills.png](figures/cs_03_frontier_6040_tbills.png)
- [cs_03_frontier_6040_ust10.png](figures/cs_03_frontier_6040_ust10.png)
- [cs_03_frontier_6040_tlt.png](figures/cs_03_frontier_6040_tlt.png)
- [cs_03_frontier_6040_ief.png](figures/cs_03_frontier_6040_ief.png)
- [cs_03_frontier_6040_gold.png](figures/cs_03_frontier_6040_gold.png)
- [cs_03_frontier_6040_trend.png](figures/cs_03_frontier_6040_trend.png)
- [cs_03_frontier_6040_dbmf.png](figures/cs_03_frontier_6040_dbmf.png)
- [cs_03_frontier_6040_sixty_forty.png](figures/cs_03_frontier_6040_sixty_forty.png)
- [cs_03_frontier_tech_universa_model.png](figures/cs_03_frontier_tech_universa_model.png)
- [cs_03_frontier_tech_universa_2023.png](figures/cs_03_frontier_tech_universa_2023.png)
- [cs_03_frontier_tech_dao_ch9.png](figures/cs_03_frontier_tech_dao_ch9.png)
- [cs_03_frontier_tech_put_spread.png](figures/cs_03_frontier_tech_put_spread.png)
- [cs_03_frontier_tech_prot_put.png](figures/cs_03_frontier_tech_prot_put.png)
- [cs_03_frontier_tech_collar.png](figures/cs_03_frontier_tech_collar.png)
- [cs_03_frontier_tech_pput_idx.png](figures/cs_03_frontier_tech_pput_idx.png)
- [cs_03_frontier_tech_pput3m_idx.png](figures/cs_03_frontier_tech_pput3m_idx.png)
- [cs_03_frontier_tech_cll_idx.png](figures/cs_03_frontier_tech_cll_idx.png)
- [cs_03_frontier_tech_vxth_idx.png](figures/cs_03_frontier_tech_vxth_idx.png)
- [cs_03_frontier_tech_tail.png](figures/cs_03_frontier_tech_tail.png)
- [cs_03_frontier_tech_tail_proxy.png](figures/cs_03_frontier_tech_tail_proxy.png)
- [cs_03_frontier_tech_tbills.png](figures/cs_03_frontier_tech_tbills.png)
- [cs_03_frontier_tech_ust10.png](figures/cs_03_frontier_tech_ust10.png)
- [cs_03_frontier_tech_tlt.png](figures/cs_03_frontier_tech_tlt.png)
- [cs_03_frontier_tech_ief.png](figures/cs_03_frontier_tech_ief.png)
- [cs_03_frontier_tech_gold.png](figures/cs_03_frontier_tech_gold.png)
- [cs_03_frontier_tech_trend.png](figures/cs_03_frontier_tech_trend.png)
- [cs_03_frontier_tech_dbmf.png](figures/cs_03_frontier_tech_dbmf.png)
- [cs_03_frontier_tech_sixty_forty.png](figures/cs_03_frontier_tech_sixty_forty.png)
- [cs_04_ce_plane_spx.png](figures/cs_04_ce_plane_spx.png)
- [cs_04_ce_plane_weval_spx.png](figures/cs_04_ce_plane_weval_spx.png)
- [cs_04_ce_plane_6040.png](figures/cs_04_ce_plane_6040.png)
- [cs_04_ce_plane_weval_6040.png](figures/cs_04_ce_plane_weval_6040.png)
- [cs_04_ce_plane_tech.png](figures/cs_04_ce_plane_tech.png)
- [cs_04_ce_plane_weval_tech.png](figures/cs_04_ce_plane_weval_tech.png)
- [cs_05_relever_spx_universa_model.png](figures/cs_05_relever_spx_universa_model.png)
- [cs_05_relever_spx_universa_2023.png](figures/cs_05_relever_spx_universa_2023.png)
- [cs_05_relever_spx_dao_ch9.png](figures/cs_05_relever_spx_dao_ch9.png)
- [cs_05_relever_spx_put_spread.png](figures/cs_05_relever_spx_put_spread.png)
- [cs_05_relever_spx_prot_put.png](figures/cs_05_relever_spx_prot_put.png)
- [cs_05_relever_spx_collar.png](figures/cs_05_relever_spx_collar.png)
- [cs_06_rolling10.png](figures/cs_06_rolling10.png)
- [cs_06_pbeat10.png](figures/cs_06_pbeat10.png)
- [cs_06_roll_offsets_spx.png](figures/cs_06_roll_offsets_spx.png)
- [cs_07_regimes.png](figures/cs_07_regimes.png)
- [cs_07_dice_cartoon.png](figures/cs_07_dice_cartoon.png)
- [cs_07_crash_freq_cartoon.png](figures/cs_07_crash_freq_cartoon.png)
- [cs_08_tornado_dao_ch9.png](figures/cs_08_tornado_dao_ch9.png)
- [cs_08_tornado_universa_model.png](figures/cs_08_tornado_universa_model.png)
- [cs_09_replication_pput.png](figures/cs_09_replication_pput.png)
- [cs_09_replication_pput3m.png](figures/cs_09_replication_pput3m.png)
- [cs_09_replication_cll.png](figures/cs_09_replication_cll.png)
- [cs_10_scenarios.png](figures/cs_10_scenarios.png)

</details>

## References

- Spitznagel, M. (2021). *Safe Haven: Investing for Financial Storms*. Wiley.
- Spitznagel, M. (2013). *The Dao of Capital*. Wiley. Ch. 9 (the tail-hedge prototype behind `dao_ch9`).
- Spitznagel, M. / Universa Investments (2017). *Safe Haven Investing, Part One: Not All Risk Mitigation Is Created Equal*. https://lionscrestcapital.weebly.com/uploads/3/4/1/8/34182934/spitznagel_-_safe_haven_investing_-_p1_-_risk_mitigation.pdf
- Universa Investments (2020). Memo of 27 April 2020 (the 96.67/3.33 known answers). https://www.nakedcapitalism.com/wp-content/uploads/2020/05/00-UniversaLetter-4272020.pdf
- Israelov, R. (2019). "Pathetic Protection: The Elusive Benefits of Protective Puts." *Journal of Alternative Investments*. https://www.aqr.com/-/media/AQR/Documents/Journal-Articles/Pathetic-Protection-JAI-Wint19.pdf
- Ilmanen, A., Thapar, A., Tummala, H., Villalon, D. (2020). "Tail Risk Hedging: Contrasting Put and Trend Strategies." AQR. https://images.aqr.com/-/media/AQR/Documents/Insights/White-Papers/AQR-Tail-Risk-Hedging-Contrasting-Put-and-Trend-Strategies.pdf
- Israelov, R., Nielsen, L. (2015). "Still Not Cheap: Portfolio Protection in Calm Markets." *Journal of Portfolio Management*. https://www.aqr.com/-/media/AQR/Documents/Journal-Articles/JPM-Still-Not-Cheap.pdf
- Verdad Research (2021). "The Efficacy & Cost of Hedging with Options." https://verdadcap.com/archive/the-efficacy-amp-cost-of-hedging-with-options
- Cboe. S&P 500 Put Protection Indices methodology (PPUT, PPUT3M). https://cdn.cboe.com/api/global/us_indices/governance/PPUT_Methodology.pdf
- Cboe. S&P 500 95-110 Collar Index methodology (CLL). https://cdn.cboe.com/api/global/us_indices/governance/CLL_Methodology.pdf
- Damodaran, A. Historical returns on stocks, bonds and bills (the 1928-latest annual table). https://pages.stern.nyu.edu/~adamodar/New_Home_Page/datafile/histret.html
- Cambria Investments. Tail Risk ETF (TAIL) summary prospectus. https://www.cambriafunds.com/assets/docs/Cambria_TAIL_Summary.pdf
