<div align="center">

# AI Water Allocation

**Agricultural decision-support system: ML-based irrigation requirement prediction, heuristic water allocation under a fixed budget, and YOLO11 instance segmentation for fruit freshness.**

![PYTHON](https://img.shields.io/badge/PYTHON-3776AB?style=for-the-badge&logo=python&logoColor=white) ![FLASK](https://img.shields.io/badge/FLASK-000000?style=for-the-badge&logo=flask&logoColor=white) ![SCIKIT--LEARN](https://img.shields.io/badge/SCIKIT--LEARN-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white) ![PANDAS](https://img.shields.io/badge/PANDAS-150458?style=for-the-badge&logo=pandas&logoColor=white) ![NUMPY](https://img.shields.io/badge/NUMPY-013243?style=for-the-badge&logo=numpy&logoColor=white)

![PYTORCH](https://img.shields.io/badge/PYTORCH-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white) ![YOLO11](https://img.shields.io/badge/YOLO11-00A8B5?style=for-the-badge) ![OPENCV](https://img.shields.io/badge/OPENCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white) ![JUPYTER](https://img.shields.io/badge/JUPYTER-F37626?style=for-the-badge&logo=jupyter&logoColor=white)

</div>

---

## Tech Stack

| Layer | Tools |
| ----- | ----- |
| Language / Web | Python, Flask |
| Data processing | Pandas, NumPy |
| Regression model | Scikit-learn (`ExtraTreesRegressor`), `joblib` serialization |
| Computer vision | Ultralytics YOLO11 (instance segmentation), PyTorch, OpenCV, Pillow |
| External data / methodology | NASA POWER (weather), FAO-56 (reference evapotranspiration) |
| Visualization / experimentation | Matplotlib, Seaborn, Jupyter Notebook |
| Asset management | Git LFS (model weights and image assets) |

---

## Table of Contents

- [Architecture](#architecture)
- [Module 1: Irrigation Requirement Prediction](#module-1-irrigation-requirement-prediction)
- [Module 2: Water Allocation](#module-2-water-allocation)
- [Module 3: Fruit Freshness (Computer Vision)](#module-3-fruit-freshness-computer-vision)
- [Dashboard](#dashboard)
- [Quick Start](#quick-start)
- [Development Workflow](#development-workflow)
- [Repository Structure](#repository-structure)
- [Limitations](#limitations)
- [Team](#team)

---

## Architecture

The application has two independent ML components (tabular regression and instance segmentation) and a rule-based allocation layer, all served through a single Flask dashboard.

```mermaid
flowchart LR
    A[NASA POWER API] --> B[Weather preprocessing]
    H[Prepared historical data<br/>2023-01-01 to 2024-10-11] --> D
    B --> C[FAO-56 ET0 computation]
    C --> D[Feature construction<br/>38 features]
    D --> E[ExtraTreesRegressor<br/>predicts IR_mm]
    E --> F[Allocation layer<br/>priority-based vs uniform]
    F --> G[Flask dashboard<br/>results, comparison, CSV export]
    I[Fruit image] --> J[YOLO11-seg<br/>best.pt]
    J --> G
```

The two environments are separate: the **root** environment covers data processing, training, prediction, optimization, and CV development, while `dashboard/` has its own `requirements.txt`.

---

## Module 1: Irrigation Requirement Prediction

**Model:** `ExtraTreesRegressor`, stored at `models/water_prediction/water_requirement_model.joblib`
**Input:** 38 features
**Target:** `IR_mm` (mm/day)

### Input modes

| Mode | Pipeline |
| ---- | -------- |
| **Historical** | Uses prepared dashboard data covering 2023-01-01 to 2024-10-11. |
| **Latest-day** | Fetches recent weather from NASA POWER, selects a sufficiently complete weather window, computes ET0 following FAO-56, then builds the 38-feature input vector. |

> [!NOTE]
> Latest-day mode requires internet access and depends on NASA POWER data availability.

### Target definition

`IR_mm` is a **formula-derived estimate**, not a measurement of water applied on a farm or of actual farm water demand. The target is computed as:

```text
ETc      = Kc × ET0
rain_eff = 0.8 × rain_mm    if rain_mm >= 5
         = 0                otherwise
IR_mm    = max(ETc - rain_eff, 0)
```

where `Kc` is the crop coefficient and `ET0` is the FAO-56 reference evapotranspiration. Since the label is a deterministic function of weather and crop parameters, the reported metrics measure how well the model approximates this calculated target, not real-world irrigation demand.

### Training data

Daily weather from NASA POWER for 10 sites in Egypt (2015 to 2024), combined with FAO-56 crop coefficients (Kc) and growth stages for 6 crops.

| Split | Rows |
| ----- | ---: |
| Training | 58,700 |
| Validation | 8,490 |
| Test | 16,520 |

### Performance

| Split | MAE | RMSE | R² |
| ----- | --- | ---- | -- |
| Validation | 0.5092 | 0.7308 | 0.9641 |
| Test | 0.5319 | 0.7627 | 0.9600 |

All errors are in mm/day.

---

## Module 2: Water Allocation

Both strategies take the same inputs: the predicted per-field requirement and a total water budget (predefined scenarios or a custom value in litres). This makes the comparison a pure measure of distribution behavior.

### Volume conversion

```text
1 mm over 1 m² = 1 L
Required water (L) = IR_mm × field_area (m²)
```

### Priority-Based Allocation

Each field is classified by its predicted irrigation intensity (mm/day), then water is distributed with **weighted progressive filling**.

| Predicted requirement | Priority | Weight |
| --------------------- | -------- | :----: |
| ≥ 6 mm/day | High | 3 |
| ≥ 4 and < 6 mm/day | Medium | 2 |
| < 4 mm/day | Low | 1 |

Allocation constraints:

- Total allocated water never exceeds the budget.
- Each field's allocation is capped at its own predicted requirement.
- Remaining budget is redistributed in proportion to weights among fields that are not yet satisfied.

```text
remaining = budget
unsatisfied = all fields
while remaining > 0 and unsatisfied is not empty:
    share_i = remaining × w_i / Σ w_j        for i in unsatisfied
    give_i  = min(share_i, requirement_i - allocated_i)
    allocated_i += give_i
    remaining   -= Σ give_i
    unsatisfied  = fields with allocated_i < requirement_i
```

### Traditional Uniform Allocation (Baseline)

Distributes water at an equal irrigation depth across fields, capped at each field's predicted requirement, and redistributes leftover water when possible.

### Output metrics (per field)

- Allocated volume (L)
- Requirement fulfilment (allocated / required)
- Remaining water deficit (required - allocated)

> [!IMPORTANT]
> The priority-based method is a **heuristic**, not a Linear Programming solver, and does not guarantee a globally optimal allocation.

### Economics module

The optimizer supports configurable pumping-cost estimation for electric, diesel, and gravity-fed supply, plus optional water purchase cost. The default configuration uses an unknown water source with no tariffs or pumping parameters, so EGP cost estimates are unavailable unless configured.

---

## Module 3: Fruit Freshness (Computer Vision)

**Model:** YOLO11n (nano) instance segmentation, stored at `models/computer_vision/best.pt`
**Task:** detect individual fruit instances and classify freshness

**Classes (6):** `fresh_apple`, `rotten_apple`, `fresh_banana`, `rotten_banana`, `fresh_orange`, `rotten_orange`

**Dataset:** Roboflow "Fruits Fresh and Rotten" v3 (CC BY 4.0)

**Scope:** the model is independent of the water pipeline. Its output is not used in irrigation prediction or allocation.

### Held-out test-set performance (deployed `best.pt`)

| Metric | Bounding boxes | Segmentation masks |
| ------ | :------------: | :----------------: |
| Precision | 96.50% | 94.06% |
| Recall | 88.14% | 85.86% |
| mAP50 | 92.44% | 88.24% |
| mAP50-95 | 86.70% | 83.19% |

> [!WARNING]
> Masks outline the **whole fruit instance**. They do not segment or measure the specific rotten or damaged regions.

Training and evaluation notebook: `src/computer_vision/computer_vision.ipynb`

---

## Dashboard

Flask app located in `dashboard/` (`app.py`, `core/`, `templates/`, `tests/`). The app is stateless: the scenario is encoded in URL query parameters, with no database and no user accounts.

```text
/?loc=<site_id>&a_crop=<crop>&a_area=<m2>&b_crop=<crop>&b_area=<m2>&c_crop=<crop>&c_area=<m2>&d_crop=<crop>&d_area=<m2>
```

Every scenario page reads the same parameters, so any result page can be bookmarked or shared as a link.

The sidebar exposes eight tabs. A typical session follows this order: **Fields & inputs** (define the scenario and get predicted requirements), then **Water allocation** and **Compare scenarios** (distribute a supply), then **Economics** (cost readiness and allocation summary).

| Tab | Purpose |
| --- | ------- |
| [Overview](#overview) | Scenario summary: KPIs, per-field chart, irrigation sequence |
| [Fields & inputs](#fields--inputs) | Location, date, crops, areas, predicted requirements, and explanation |
| [Water allocation](#water-allocation) | Distribute a supply scenario across fields, export the plan |
| [Compare scenarios](#compare-scenarios) | Priority-based vs uniform split across supply scenarios |
| [Economics](#economics) | Cost readiness check and per-field allocation comparison |
| [Image analysis](#image-analysis) | Fresh / rotten fruit detection with YOLO11n |
| [Model evaluation](#model-evaluation) | Metrics of the water model and the image model |
| [About](#about) | Methodology, data sources, assumptions, and next steps |

### Global UI elements

- **Language toggle** (top right): switches between English and Arabic. See [Arabic support](#arabic-support).
- **Breadcrumb** (top bar): shows the current page.
- **Location indicator** (sidebar): shows the selected site, or `Not selected` when no scenario has been defined (for example on Image analysis, Model evaluation, and About).
- **Context banner**: scenario pages show the active location, date, supply scenario, and field count in the page header.
- **Off-season notice**: when a crop is outside its usual season on the chosen date, a notice names the field and states that the estimate assumes a representative growth stage (with days after planting). It repeats on every scenario page.

### Overview

<p align="center">
  <img src="docs/overview.png" alt="Overview tab" width="100%">
</p>

Summary of the current scenario.

**KPI cards**

| Card | Meaning |
| ---- | ------- |
| Required water | Model prediction multiplied by field area (L/day) |
| Water available | Supply for the selected scenario, as a share of required |
| Allocated | Water assigned by the priority-based method, as a share of available |
| Water deficit | Required minus available, as a share of required |
| Pumping cost | Shows `Not configured` until cost inputs are provided |

**Water per Field:** bar chart of required vs allocated litres per field, with a fulfilment badge per field.

**Irrigation Sequence:** fields ordered by predicted need per m². Each card shows the crop, area, predicted mm/day, priority tag, allocated litres, start time, and fulfilment percentage.

### Fields & inputs

<p align="center">
  <img src="docs/fields-inputs.png" alt="Fields and inputs tab" width="100%">
</p>

Entry point of the workflow. It collects the scenario and runs the Extra Trees model.

**1. Location & Date**

| Input | Behavior |
| ----- | -------- |
| Location | Dropdown to select the site. |
| Day: Latest day | Uses live weather from NASA POWER. |
| Day: Past date | Date picker (`mm/dd/yyyy`) that uses the team's prepared data, valid from 2023-01-01 to 2024-10-11. |

**2. Fields**

Up to four fields (**A, B, C, D**), each with a crop dropdown and an area input in m². At least one field is required, and unused fields are left empty. The growth stage is not entered manually: it comes from the crop calendar for the chosen day and is shown under each field after the inputs are applied (stage and days after planting, plus an `Off season: assumed stage` flag when relevant).

**3. Predicted Daily Requirements**

Table of the model output per field.

| Column | Description |
| ------ | ----------- |
| Field / Stage | Crop, growth stage, and area |
| Kc | Crop coefficient for the stage |
| mm/day | Predicted `IR_mm` |
| L/day | `IR_mm × area (m²)` |

The total requirement across all fields is shown above the table.

**4. Why this requirement?**

Per-field explanation of the prediction. For each field, the panel lists the input factors (for example growth stage and Kc, wind speed, rainfall, relative humidity) and shows how much each one moves the prediction in mm/day, relative to the same crop's average training values.

### Water allocation

<p align="center">
  <img src="docs/water-allocation.png" alt="Water allocation tab" width="100%">
</p>

Distributes a supply across the fields using the priority-based method (weighted progressive filling).

**Supply selector**

| Scenario | Supply |
| -------- | ------ |
| Full (100%) | 100% of the total requirement |
| Normal (80%) | 80% of the total requirement |
| Drought (50%) | 50% of the total requirement |
| Custom | User-defined volume in litres, applied with the **Allocate** button |

**Outputs**

- KPI cards: required water, water available, allocated, water deficit, pumping cost.
- **Required vs Allocated Water:** per-field bars with the fulfilment percentage.
- **Detailed Allocation Plan:** table with field, crop and area, required litres, allocated litres, fulfilment, priority, and start time, plus an all-fields total row.
- **Download plan (CSV):** exports the plan.

### Compare scenarios

<p align="center">
  <img src="docs/compare-scenarios.png" alt="Compare scenarios tab" width="100%">
</p>

Runs the **priority-based** and **uniform split** methods on the same supply for each of the three predefined scenarios (Full, Normal, Drought).

**Charts**

| Chart | Metric |
| ----- | ------ |
| High-Priority Fields: Share of Need Met | Water given to High priority fields as a share of what they need. Shows a note when no field reaches 6 mm/day on the chosen date, since there is then no High priority field. |
| Worst-Off Field: Share of Need Met | The lowest fulfilment among all fields. |

**Scenario by Scenario** table (both methods receive the same supply):

| Column | Description |
| ------ | ----------- |
| Scenario / Supply (L) | Supply scenario and its volume |
| Method | Priority-based or Uniform split |
| High-priority met | Share of need met for High priority fields |
| Worst-off met | Lowest per-field fulfilment |
| Fields fully met | Count of fields at 100% fulfilment, out of the total |
| Water deficit (L) | Unmet requirement |

**Export CSV** downloads the table. Since both methods use the same supply, the comparison shows distribution behavior, not total water savings.

### Economics

<p align="center">
  <img src="docs/economics.png" alt="Economics tab" width="100%">
</p>

Cost readiness check and allocation summary.

- **KPI cards:** required water, available water, priority allocation (weighted progressive filling), and traditional allocation (uniform irrigation depth).
- **Monetary cost notice:** pumping cost is unavailable until the cost inputs are configured. A reliable EGP estimate requires the water source, pumping head, pump efficiency, and either the electricity tariff or the diesel price and consumption rate. Water purchase cost can also be configured where applicable.
- **Water Allocation by Field:** per field, the required litres, priority allocation and fulfilment, and traditional allocation and fulfilment, with a total row.

Both methods use the same available water budget. The page does not estimate yield, revenue, profit, or pumping cost.

### Image analysis

<p align="center">
  <img src="docs/image-analysis.png" alt="Image analysis tab" width="100%">
</p>

Fresh / rotten fruit detection with the YOLO11n model.

| Item | Detail |
| ---- | ------ |
| Input | JPG, PNG, or WEBP, up to 4 MB. The photo is not saved. |
| Classes | Apples, bananas, and oranges, each fresh or rotten |
| Confidence threshold | Detections with confidence of at least 25% are shown |
| Output | Annotated preview (bounding box, mask, label with confidence), fresh and rotten counts, and a confidence bar per detection |

The model does not measure crop water stress, and its result is not used in the water allocation.

### Model evaluation

<p align="center">
  <img src="docs/model-evaluation.png" alt="Model evaluation tab" width="100%">
</p>

Two sub-tabs: **Water Requirement Model** and **Image Model**.

**Water Requirement Model**

- Test MAE, RMSE, and R² cards.
- **Actual Model Details:** the deployed model (Extra Trees), the number of input features (38), and a validation vs test metric table.
- Dataset split sizes: training 58,700 rows, validation 8,490 rows, test 16,520 rows.
- Notice that the target is a formula-derived irrigation requirement estimate, not a direct measurement of field water demand.

**Image Model**

Detection and segmentation metrics of the deployed YOLO11n checkpoint on the held-out test set.

### About

Documentation page inside the app, available in both languages.

| Section | Content |
| ------- | ------- |
| At a glance | Headline figures: number of sites, crops, model inputs, and test metrics |
| Workflow | Four steps: weather and crops, demand forecast, water allocation, irrigation plan |
| Data and models | NASA POWER daily weather, FAO-56 crop coefficients and growth stages, Extra Trees (38 inputs), priority allocation, YOLO11n, and the fruit image dataset with its license |
| How the target is computed | `ETc`, effective rain, and `IR` formulas, plus an expandable FAO-56 Penman-Monteith reference ET note |
| Scope and assumptions | Intended use as decision support, not an irrigation controller, and NASA POWER data freshness |
| Next steps | Field validation against measurements and weather stations, and planned extensions |

### Arabic support

<p align="center">
  <img src="docs/about-ar.png" alt="About tab in Arabic (right-to-left layout)" width="100%">
</p>

The dashboard is fully localized in Arabic, not only the labels. Switching to **العربية** with the language toggle:

- Translates the sidebar, page headers, tables, notices, and the About page.
- Switches the layout to right-to-left, with the sidebar on the right.
- Keeps formulas in left-to-right monospace blocks.

---

## Quick Start

### Requirements

- Python 3.13 (recommended for the dashboard)
- Git and Git LFS
- Internet access (latest-day NASA POWER requests)
- Enough disk space and RAM for model files and inference

### 1. Clone

```bash
git clone https://github.com/seifmohamed1412/ai-water-allocation.git
cd ai-water-allocation
git lfs install
git lfs pull
```

Git LFS is required to pull the model weights and image assets.

### 2. Dashboard environment

Run from the project root.

**Windows (PowerShell)**

```powershell
cd dashboard
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**Linux / macOS**

```bash
cd dashboard
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Run

```bash
python app.py
```

Open **http://127.0.0.1:8000**

See [`dashboard/README.md`](dashboard/README.md) for dashboard-specific setup, tests, model details, and additional limitations.

---

## Development Workflow

Use the **root** environment (separate from the dashboard's).

```bash
# Train the water requirement model
python src/water_prediction/train.py

# Batch prediction
python src/water_prediction/predict.py --input <path_to_csv> --output <path_to_output>

# Run the optimizer (default input file)
python src/water_prediction/optimize.py

# Run the optimizer with a custom budget in litres
python src/water_prediction/optimize.py --budget 1500
```

---

## Repository Structure

```text
ai-water-allocation/
├── data/
│   ├── raw/
│   └── processed/
│       └── irrigation/
├── docs/
│   ├── datasets/
│   ├── Documentation.pdf
│   ├── Infographic.png
│   └── *.png                  (dashboard screenshots used in this README)
├── models/
│   ├── computer_vision/
│   │   └── best.pt
│   └── water_prediction/
│       └── water_requirement_model.joblib
├── reports/
│   ├── computer_vision/
│   └── results/
├── src/
│   ├── computer_vision/
│   └── water_prediction/
│       ├── train.py
│       ├── predict.py
│       └── optimize.py
├── dashboard/
│   ├── app.py
│   ├── core/
│   ├── data/
│   ├── models/
│   ├── templates/
│   ├── public/
│   ├── tests/
│   ├── requirements.txt
│   └── README.md
├── requirements.txt
└── README.md
```

Trained models live in the project root and are loaded by the dashboard. Large model and image assets are tracked with Git LFS.

---

## Limitations

- Predicts a formula-derived irrigation estimate, not measured farm water demand.
- Latest-day predictions depend on available weather data.
- May require crop-stage assumptions when planting dates are unavailable.
- Allocation is heuristic, not a globally optimal mathematical solver.
- Does not predict crop yield, revenue, profit, soil moisture, or pumping energy.
- Fruit model classifies condition but does not localize or quantify rotten regions.
- Does not establish that one strategy reduces total water requirements, since both use the same budget.

---

## Team

| Member | Responsibility |
| ------ | -------------- |
| [Ahmed Hamdy](https://github.com/ahmedhamdy-DS) | Data collection and preparation |
| Saeed | Computer vision |
| [Seif](https://github.com/seifmohamed1412) | Water requirement prediction |
| Ahmed Youssef | Irrigation optimization |
| Ziad Desoky | Dashboard development |

---

<div align="center">

Developed as a collaborative AI and machine learning project.

</div>
