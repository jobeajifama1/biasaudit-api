# ⚖️ BiasAudit API

> **Open-source AI bias auditing for NGOs, governments, and anyone who can't afford a data science team.**

Built for the **iSAFE Hackathon 2026** · WSIS Forum · Internet Safety & Digital Trust Innovation Challenge

[![CI](https://github.com/your-org/biasaudit-api/actions/workflows/ci.yml/badge.svg)](https://github.com/your-org/biasaudit-api/actions)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://python.org)

---

## The Problem

A small NGO in Nairobi procures a hiring algorithm. A municipal government in Vietnam deploys a loan scoring tool. A civil society group wants to audit a content moderation system. They all have one thing in common:

**No ML engineers. No bias auditing budget. No idea where to start.**

Meanwhile, the tools that exist (IBM AI Fairness 360, Microsoft Fairlearn) are built for data scientists — not procurement officers, policy analysts, or community advocates.

## The Solution

BiasAudit API lets anyone audit an AI system for demographic bias:

1. **Upload** your dataset (CSV, Excel, or JSON)
2. **Specify** which column is the AI's output, and which columns are sensitive attributes (gender, race, age, etc.)
3. **Get back** a plain-language report with risk level, flags, and actionable recommendations — in under 10 minutes

---

## Features

| Feature | Details |
|---|---|
| 📁 **File formats** | CSV, Excel (.xlsx/.xls), JSON |
| 📊 **Fairness metrics** | Disparate Impact (80% Rule), Demographic Parity, Statistical Significance (chi-square / Fisher's), Cramér's V effect size |
| 🔀 **Intersectional analysis** | Detects bias at intersections (e.g., Black women vs. white men) |
| 🌍 **Use case modes** | Hiring, lending, content moderation, general |
| 📝 **Plain-language reports** | Non-technical summaries, flags, and recommendations |
| ⚡ **Quick & async modes** | Synchronous for small datasets, async job queue for large ones |
| 🎨 **Web dashboard** | No-code UI for non-technical users |
| 🐳 **Docker ready** | One command deployment |
| 🔓 **100% open source** | MIT licensed, self-hostable |

---

## Quick Start

### Option 1: Run locally

```bash
# Clone
git clone https://github.com/your-org/biasaudit-api.git
cd biasaudit-api

# Install
pip install -r requirements.txt

# Configure (optional)
cp .env.example .env

# Run
uvicorn api.main:app --reload --port 8000
```

Open http://localhost:8000/dashboard for the web UI, or http://localhost:8000/docs for the API reference.

### Option 2: Docker

```bash
docker compose up
```

---

## API Usage

### Quick Audit (synchronous, small datasets)

```bash
curl -X POST http://localhost:8000/api/v1/audit/quick \
  -F "file=@hiring_data.csv" \
  -F "target_column=hired" \
  -F "sensitive_attributes=gender,race,age_group" \
  -F "use_case=hiring"
```

**Response:**
```json
{
  "risk_level": "HIGH",
  "overall_verdict": "Potential bias detected. This AI system warrants careful review.",
  "executive_summary": "This audit analyzed 500 records...",
  "bias_flags": [
    {
      "flag_type": "disparate_impact",
      "severity": "high",
      "attribute": "gender",
      "message": "Disparate Impact violation: the 'female' group receives positive outcomes only 51% as often as the 'male' group (33% vs 65%). The 80% Rule threshold is NOT met.",
      "standard": "EEOC 4/5ths Rule"
    }
  ],
  "recommendations": [...]
}
```

### Async Audit (large datasets)

```bash
# Start audit
curl -X POST http://localhost:8000/api/v1/audit/start \
  -F "file=@large_dataset.csv" \
  -F "target_column=loan_approved" \
  -F "sensitive_attributes=race,gender"

# → { "job_id": "abc-123", "check_status_url": "/api/v1/audit/status/abc-123" }

# Poll status
curl http://localhost:8000/api/v1/audit/status/abc-123

# Get report when complete
curl http://localhost:8000/api/v1/reports/{report_id}
```

### Python SDK

```python
import pandas as pd
from core.bias_engine import BiasAuditEngine
from core.report_generator import generate_report

df = pd.read_csv("hiring_data.csv")

engine = BiasAuditEngine(
    df=df,
    target_column="hired",
    sensitive_attributes=["gender", "race", "age_group"],
    use_case="hiring"
)

results = engine.run()
report = generate_report(results, organization_name="My NGO")

print(f"Risk level: {report['risk_level']}")
print(f"Verdict: {report['overall_verdict']}")

for flag in report['bias_flags']:
    print(f"[{flag['severity'].upper()}] {flag['message']}")
```

---

## Fairness Metrics Explained

| Metric | What it means | Threshold |
|---|---|---|
| **Disparate Impact** | How often the lowest-rate group receives a positive outcome relative to the highest-rate group | ≥ 0.80 (80% Rule) |
| **Demographic Parity Gap** | Raw difference in positive outcome rates between groups | ≤ 10 percentage points |
| **Statistical Significance** | Whether the observed difference is unlikely to be random chance | p < 0.05 |
| **Cramér's V** | Effect size — how strong the relationship is between attribute and outcome | < 0.1 negligible, ≥ 0.4 large |

---

## Example Output

```
📊 AUDIT REPORT — Demo Organization
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

🚨 RISK LEVEL: HIGH

VERDICT: Potential bias detected. This AI system warrants careful review 
and may require adjustment.

GENDER:
  male   → hired 65.2% of the time (n=273)
  female → hired 33.1% of the time (n=227)
  Disparate Impact: 0.51 ❌ FAILS 80% Rule
  p-value: 0.0000 (statistically significant)
  Effect size: large (Cramér's V = 0.32)

RACE:
  white    → hired 62.1% (n=142)
  asian    → hired 54.8% (n=113)
  hispanic → hired 46.3% (n=97)
  black    → hired 40.2% (n=148)
  Disparate Impact: 0.65 ❌ FAILS 80% Rule

RECOMMENDATIONS:
  [IMMEDIATE] Pause or restrict use of this AI system until bias concerns 
  are formally addressed by the vendor or your organization.
```

---

## Run Tests

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

---

## Project Structure

```
biasaudit-api/
├── api/
│   ├── main.py              # FastAPI app entry point
│   ├── config.py            # Settings & environment config
│   └── routes/
│       ├── audit.py         # Audit endpoints
│       ├── reports.py       # Report retrieval endpoints
│       └── health.py        # Health check
├── core/
│   ├── bias_engine.py       # Fairness metrics & bias detection
│   ├── data_loader.py       # CSV/Excel/JSON ingestion & cleaning
│   └── report_generator.py  # Report generation & plain-language output
├── frontend/
│   └── public/
│       └── index.html       # No-code web dashboard
├── tests/
│   └── test_bias_engine.py  # Unit tests
├── examples/
│   ├── example_usage.py     # Python SDK examples
│   └── generate_sample_data.py
├── .github/workflows/ci.yml # GitHub Actions CI
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

---

## Roadmap

- [ ] PDF report export
- [ ] Multilingual reports (French, Spanish, Arabic, Swahili)
- [ ] Pre-built connectors for common HR/lending platforms
- [ ] Longitudinal monitoring (track bias over time)
- [ ] Algorithmic recourse suggestions
- [ ] GDPR-compliant data handling mode

---

## Contributing

Pull requests are welcome. Please open an issue first to discuss what you'd like to change.

```bash
git clone https://github.com/your-org/biasaudit-api.git
cd biasaudit-api
pip install -r requirements.txt -r requirements-dev.txt
# make your changes
pytest tests/
```

---

## License

MIT — free for NGOs, governments, researchers, and anyone who needs it.

---

## Acknowledgments

Built for the **iSAFE (Inclusive & Secure AI For Everyone) Hackathon 2026** at the WSIS Forum.  
Advancing WSIS Action Lines C5 (building confidence and security) and C10 (ethical dimensions of the information society).

> *"AI bias auditing shouldn't require a PhD. It should require a spreadsheet."*
