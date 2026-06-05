# RSV_Europe

Code accompanying the paper *A continental-scale modelling framework for evaluating RSV immunisation strategies across Europe"* by [Viola et al.] (preprint, 2026).


## Abstract

**Background.** The recent licensure of long-acting monoclonal antibodies (la-mAbs) and a maternal vaccine (MV) in the EU enables universal RSV prevention in infants. Modelling studies are widely used to quantify the population-level impact of public health interventions. However, existing assessments of new RSV immunisation products focus only on national or sub-national settings. 

**Methods.** We developed an age-stratified, stochastic compartmental model of RSV transmission for 28 EU/EEA countries. It combines literature-based parameters on RSV natural history and product efficacy with country-specific demographic and contact patterns. After calibration against age-specific hospitalisation estimates, we designed scenarios for both immunisation products at four coverage levels, with and without catch-up for infants under six months at season onset. We then evaluated each scenario against a no-immunisation baseline.

**Results.** At $95\%$ coverage, the cross-country median reduction in hospitalisations in infants under 12 months is $29.9\%$ for la-mAbs (country median range: $27.7,33.9\%$) and $22.4\%$ for MV ($20.0,25.6\%$), scaling linearly with coverage. Out of all averted hospitalisations, $78.3\%$ ($90\%$ CI: $[67.3, 92.7]\%$) occur in infants aged $0-2$ months for la-mAbs and $72.7\%$ ($90\%$ CI: $[61.4, 88.6]\%$) for MV. A catch-up campaign nearly doubles the overall reduction.

**Conclusions.** Despite country-specific differences in the model, immunisation impact is comparable across settings and herd-immunity effects are negligible. This supports harmonised European guidelines on coverage targets. Seasonal catch-up campaigns emerge as an effective lever to maximise the impact of immunisation programmes.

## Repository structure

The code is organised into six scripts that together implement the age-stratified, stochastic compartmental model of RSV transmission and the machinery to simulate it. Input and output state arrays use a 3-layer treatment representation `[none, mAbs, MV]`; internally the model expands to `1 + 2*n_erlang` layers to implement Erlang-distributed waning of treatment-derived protection.

- **`age_groups_config.py`** — definitions of the two age partitions used throughout the model (the 10 model age groups and the 6 RespiCompass reporting bands), plus utilities to convert between the `(years, months)` and total-months representations.
- **`erlang.py`** — utilities to convert state arrays and vaccine efficacy between the external 3-layer representation and the internal multi-stage Erlang representation.
- **`steps.py`** — building blocks of one simulation day: recruitment (births), ageing, removal (deaths), infection, recovery, natural waning of immunity, in-step maternal vaccination, and waning of treatment-derived protection. Each function returns the delta `(dM, dS, dI, dR)` produced by a single process.
- **`interventions.py`** — one-shot interventions applied *before* the simulation loop: the seasonal mAbs catch-up campaign for infants under 6 months, and the placement of infants born to mothers vaccinated before the simulation start in the MV layer.
- **`hospitalisations.py`** — turn weekly recoveries into estimated weekly hospitalisations via age- and treatment-specific binomial sampling.
- **`simulation.py`** — full simulation drivers: compose the per-day building blocks of `steps.py` into one simulation step, iterate over the full date range with active immunisation, and (separately) run long burn-ins to build steady-state initial conditions.


## Data

All input data used in this study are publicly available from the original sources listed below. Due to file size and licensing, raw data are **not included** in this repository.

### Demographic data

Country-specific demographic inputs were obtained from **Eurostat** (accessed 2025-01-30):

- **Population on 1 January by age and sex** [`demo_pjan`] — [link](https://ec.europa.eu/eurostat/databrowser/view/demo_pjan/default/table). Used to define the age-stratified population structure for each of the 28 EU/EEA countries.
- **Live births by month** [`demo_fmonth`] — [link](https://ec.europa.eu/eurostat/databrowser/view/demo_fmonth/default/table). Used to model the monthly inflow of newborns into the susceptible population.
- **Deaths by month** [`demo_mmonth`] — [link](https://ec.europa.eu/eurostat/databrowser/view/demo_mmonth/default/table). Used to model age-specific mortality.
- **Deaths by age** [`demo_magec`] — [link](https://ec.europa.eu/eurostat/databrowser/view/demo_mmonth/default/table). Used to model age-specific mortality.

### Hospitalisation data

Age-specific cumulative burden and weekly estimates of RSV-associated hospitalisations used for model calibration were obtained from:

- **RespiCompass** — Collaborative Modelling Platform for Respiratory Pathogens, European Centre for Disease Prevention and Control (ECDC), 2025. [link](https://respicompass.ecdc.europa.eu)

### Contact matrices

Synthetic age-structured contact matrices were derived from the following published sources. 

- Mistry et al. (2021). *Inferring high-resolution human mixing patterns for disease modeling*. **Nature Communications**, 12(1), 323. [https://doi.org/10.1038/s41467-020-20544-y](https://doi.org/10.1038/s41467-020-20544-y)
- Prem et al. (2021). *Projecting contact matrices in 177 geographical regions: an update and comparison with empirical data for the COVID-19 era*. **PLOS Computational Biology**, 17(7), e1009098. [https://doi.org/10.1371/journal.pcbi.1009098](https://doi.org/10.1371/journal.pcbi.1009098)

### Model parameters

Epidemiological parameters (RSV natural history) and product efficacy estimates for la-mAbs and the maternal vaccine were taken from the published literature; full references are provided in the paper. 

## Citation

If you use this code, please cite the accompanying paper:

> Viola, E., et al. (2026). *A continental-scale modelling framework for evaluating RSV immunisation strategies across Europe*. Preprint.

BibTeX:

```@article{viola2026rsv,
  title   = {A continental-scale modelling framework for evaluating RSV immunisation strategies across Europe},
  author  = {Viola, Elisa and Mazzoli, Mattia and Paolotti, Daniela and Rizzo, Alessandro and Zino, Lorenzo and Gozzi, Nicolò},
  year    = {2026},
  note    = {Preprint}
}
```
