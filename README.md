# Battery Dispatch Optimization: CAISO SP15

**How much money does a better price forecast make a battery?** This project
forecasts California day-ahead electricity prices, schedules a battery around each
forecast with a mixed-integer linear program, then pays every schedule at the prices
that actually happened. Forecasts are judged by the **profit they earn**, not only by
how close their prices were.

![Every forecast captures 90-92% of the possible profit](results/figures/07_percent_of_perfect.png)

## Results (2025, walk-forward, every day forecast from earlier data only)

| Forecast | Profit after wear | % of perfect | Revenue | Wear cost | Price MAE (\$/MWh) | Cycles/day | Losing days |
|---|---|---|---|---|---|---|---|
| Perfect foresight (ceiling) | \$25,972 | 100% | \$47,548 | \$21,575 | 0.00 | 0.80 | 0 |
| SARIMA | \$23,889 | **92.0%** | \$47,009 | \$23,120 | 5.97 | 0.86 | 42 |
| Naive (tomorrow = today) | \$23,429 | 90.2% | \$45,005 | \$21,575 | 6.21 | 0.80 | 34 |
| LightGBM | \$23,324 | 89.8% | \$46,278 | \$22,954 | 6.06 | 0.85 | 37 |

1 MW / 4 MWh battery, 85% round-trip efficiency, \$20/MWh wear cost, SP15 day-ahead
hourly prices. Full table: [`results/summary.csv`](results/summary.csv).

### What I found

1. **"Copy yesterday" is a hard baseline.** All three forecasts land within 2 points
   of each other. The battery mostly needs the *timing* of cheap and expensive hours,
   and California's duck curve (cheap solar middays, expensive evenings) repeats
   from one day to the next.
2. **Lower forecast error did not mean more profit.** LightGBM beat naive on MAE
   (\$6.06 vs \$6.21) but earned less. The model is trained to get every hour's price
   right; the battery only cares about which hours are cheapest and most expensive,
   and whether the spread pays for the wear.
3. **Wear cost changes the picture.** Without it, the ceiling is \$52,019 and naive
   and SARIMA capture 96-97%. With \$20/MWh of wear, profit roughly halves, the
   battery cycles 0.8 times a day instead of 1.3, and forecast mistakes become
   expensive: a cycle triggered by a wrong forecast pays the wear but not the revenue.
4. **Late autumn is where forecasting matters.** Spreads are thin (about \$20/day in
   December), so a small overestimate triggers a losing trade. SARIMA and LightGBM
   both lose money in December.
5. **Price-only features give a model little beyond naive.** Same-hour-yesterday
   accounts for 77-80% of LightGBM's split gain in the months I checked. It also
   trained largely on 2024, whose summer daily price spreads were 2-3 times wider
   than 2025's, and carried some of that into its forecasts.

![Monthly % of perfect-foresight profit](results/figures/08_monthly_percent_of_perfect.png)

The chart below shows a forecast's plan next to the best possible plan. On a typical
day (left), SARIMA's plan nearly matches perfect foresight. On its worst day (right),
it expected a midday solar dip that never came, cycled anyway, and lost \$78, while
the perfect plan stayed idle.

![SARIMA's plan vs the perfect plan](results/figures/09_dispatch_sarima_vs_perfect.png)

## Method

### Data

- CAISO day-ahead hourly prices (LMP) at the SP15 trading hub, via
  [`gridstatus`](https://github.com/gridstatus/gridstatus), Pacific time.
- **2025 is the test year;** every result is reported on it. **2024 is history
  only:** models learn from it but are never scored on it.
- Daylight saving is handled explicitly: 23-hour (March) and 25-hour (November) days
  keep their real length, and "same hour yesterday" is matched by clock hour rather
  than by shifting 24 rows.

### The optimizer: a mixed-integer linear program

Solved once per day with [cvxpy](https://www.cvxpy.org/) and the HiGHS solver.

**Sets and parameters**

| Symbol | Meaning | Value |
|---|---|---|
| $t \in \{0, \dots, n-1\}$ | hours of the day | $n \in \{23, 24, 25\}$ |
| $\hat{p}_t$ | forecast price in hour $t$ (\$/MWh) | from the forecast |
| $P$ | power limit (MW) | 1 |
| $E$ | energy capacity (MWh) | 4 |
| $\eta$ | one-way efficiency | $\sqrt{0.85} \approx 0.922$ |
| $w$ | wear cost per MWh discharged (\$/MWh) | 20 |

**Decision variables**

| Symbol | Meaning |
|---|---|
| $c_t \ge 0$ | power bought from the grid to charge in hour $t$ (MW) |
| $d_t \ge 0$ | power sold to the grid while discharging in hour $t$ (MW) |
| $u_t \in \{0, 1\}$ | 1 if the battery may charge in hour $t$, 0 if it may discharge |
| $s_t$ | energy stored at the start of hour $t$ (MWh), $t = 0, \dots, n$ |

**Objective:** maximize forecast revenue minus wear

$$
\max_{c,\,d,\,u,\,s} \;\; \sum_{t=0}^{n-1} \hat{p}_t \,(d_t - c_t) \;-\; w \sum_{t=0}^{n-1} d_t
$$

**Constraints**

$$
\begin{aligned}
c_t &\le P\,u_t && \text{charge only in charging hours} \\
d_t &\le P\,(1 - u_t) && \text{discharge only in discharging hours} \\
s_{t+1} &= s_t + \eta\, c_t - d_t / \eta && \text{energy balance, losses split evenly both ways} \\
0 \le s_t &\le E && \text{storage limits} \\
s_0 &= s_n = 0 && \text{start and end each day empty}
\end{aligned}
$$

Hours are one hour long, so MW and MWh are the same number per hour.

Why each piece is there:

- **The binary $u_t$ makes it a MILP.** Spring middays often have *negative*
  prices, and a plain LP can then "earn" money by charging and discharging in the
  same hour to burn energy. The yes/no switch rules that out.
- **Ending the day empty** stops the optimizer from selling energy it never paid for.
- **Wear sits in the objective, not in a constraint.** A cycle happens only if the
  spread pays for both the 15% round-trip loss and the wear. The \$20/MWh figure is an
  assumption fixed before seeing results: replacing cells costs about \$150k per MWh
  of capacity over about 6,000 cycles, roughly \$27/MWh; published studies use about
  \$10-40.

**Scoring.** The plan $(c^{\star}, d^{\star})$ is chosen with forecast prices $\hat{p}_t$, then
paid at **actual** prices $p_t$:

```math
\text{profit} = \sum_t p_t \,(d^{\star}_t - c^{\star}_t) \;-\; w \sum_t d^{\star}_t
```

```math
\text{percent of perfect} = \frac{\text{profit}_{\text{forecast}}}{\text{profit}_{\text{perfect foresight}}}
```

Perfect foresight solves the same problem with $\hat{p}_t = p_t$, so no plan can
beat it. It is the ceiling.

### The forecasts

All settings were fixed before seeing any 2025 results. There is no validation year
in this version, so nothing was tuned on the test year.

| Forecast | How it works |
|---|---|
| **Naive** | Each hour gets the same clock hour's price from the day before. |
| **SARIMA** | SARIMA(1,0,1)(1,1,1)<sub>24</sub> on the last 4 weeks of hourly prices, refit every day, forecasting the next day hour by hour. |
| **LightGBM** | Gradient-boosted trees on 11 features, retrained each month on the previous 365 days with library-default settings. |

LightGBM features: the same hour 1, 2 and 7 days earlier; the 7-day average for that
hour; the previous day's mean, minimum and maximum; hour of day, day of week, month,
and a US federal holiday flag.

### Guarding against leakage

The day-ahead market for day D clears on the morning of day D-1, so a forecast for D
may only use prices through D-1.

- The backtest hands each forecast **only the hours before the target day**, with
  the target day's prices removed.
- Tests check this directly: changing the target day's prices, or any later price,
  must leave its forecast inputs unchanged.
- LightGBM's model for month M is trained only on data before the 1st of M, and a
  test confirms it.
- All splits are by time (walk-forward), never random.

## Limitations and next steps

- **Day-ahead energy only.** Real batteries also earn in the real-time market and
  from ancillary services (regulation and reserves). These compete for the same MW
  and would be co-optimized.
- **No forecasts of tomorrow's conditions.** CAISO publishes day-ahead load, solar
  and wind forecasts; with natural gas prices, these are what could let a model see
  that tomorrow will differ from today.
- **A validation year.** Download 2023, tune on 2024, test on 2025. That allows
  model tuning, a shorter or weighted LightGBM window, and a training loss closer to
  the battery's decision (weighting the peak and trough hours).
- **Wear sensitivity.** Rerun at \$10 and \$30/MWh to show how the ranking depends
  on the wear assumption.
- **A fixed daily schedule** rather than price-dependent bids.

## Run it yourself

Requires Python 3.11.

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Then, from the project folder:

```bash
.venv/bin/python -m src.fetch_data --year 2024   # download history (CAISO is slow; retries built in)
.venv/bin/python -m src.fetch_data               # download 2025
.venv/bin/python -m src.clean_data --year 2024
.venv/bin/python -m src.clean_data
.venv/bin/python -m src.explore                  # price exploration charts 01-04
.venv/bin/python -m src.backtest                 # perfect foresight: run this first
.venv/bin/python -m src.backtest --method naive
.venv/bin/python -m src.backtest --method sarima    # about 5 minutes
.venv/bin/python -m src.backtest --method lightgbm
.venv/bin/python -m src.plots                    # perfect-foresight dispatch chart 06
.venv/bin/python -m src.compare                  # results table and charts 07-09
.venv/bin/python -m pytest                       # 50 tests
```

Raw and processed data are not committed; the scripts rebuild them.

## Project layout

```
src/
  config.py       battery, market and file settings in one place
  fetch_data.py   download CAISO prices (one file per month, with retries)
  clean_data.py   combine into one hourly table; check every hour appears once
  explore.py      duck curve, price heatmap, daily spreads
  optimizer.py    the MILP above
  forecasts.py    naive, SARIMA and LightGBM
  backtest.py     walk-forward engine: forecast, optimize, pay at actual prices
  compare.py      results table and comparison charts
  plots.py        dispatch charts
tests/            pytest tests for cleaning, the optimizer, forecasts and leakage
results/          backtest CSVs, summary table, figures
```
