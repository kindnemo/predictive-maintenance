# Predictive Maintenance | Fleet Operations

An end-to-end predictive maintenance pipeline for collecting hardware telemetry, estimating asset health, and reviewing maintenance risk in a web dashboard.

[Overview](#overview) · [Screenshots](#screenshots) · [Quick start](#quick-start) · [Architecture](#architecture) · [API](#api) · [Tests](#tests)

## Overview

PredictAI is organized as a three-stage Python pipeline:

1. **Ingestion** collects CPU, memory, thermal, storage, performance, and environment metrics and publishes validated telemetry to Kafka.
2. **Analytics** engineers features, estimates remaining useful life (RUL), detects anomalies, and publishes prediction events to Kafka.
3. **Fleet operations** stores predictions in PostgreSQL and serves them through a FastAPI service and Streamlit dashboard. The dashboard includes asset health, alerts, device trends, maintenance jobs, and operational charts.

The local Compose setup starts the complete pipeline, including Kafka, PostgreSQL, the ingestion worker, analytics engine, prediction bridge, API, and dashboard.

> [!IMPORTANT]
> The Compose configuration is intended for local development and demos. It uses single-node Kafka, default PostgreSQL credentials, and mocked CMMS and hypervisor calls. Replace these settings and secure the services before exposing them outside a trusted local environment.

## Screenshots

The screenshots below show the dashboard in sample-data mode. Planning and thermal charts are illustrative rather than live measurements.

![Fleet overview with asset health and risk distribution](docs/screenshots/fleet-overview.png)

![Component health, simulated maintenance outlook, and simulated thermal profile](docs/screenshots/operational-outlook.png)

<details>
<summary>View additional dashboard screens</summary>

![Priority alerts](docs/screenshots/priority-alerts.png)

![Device detail selector](docs/screenshots/device-selector.png)

![Device RUL trend and latest prediction](docs/screenshots/device-deep-dive.png)

![Active maintenance jobs](docs/screenshots/maintenance-jobs.png)

![24-hour event throughput](docs/screenshots/event-throughput-detail.png)

![Event throughput chart](docs/screenshots/event-throughput.png)

</details>

## Quick start

### Requirements

- Docker Engine or Docker Desktop with the Docker Compose plugin
- Network access for the initial image and Python dependency downloads
- Ports `8501`, `8001`, `9092`, and `5432` available on the host

### Start the stack

From the repository root, build and start all services:

```bash
docker compose up --build -d
```

Check service status and follow the pipeline logs:

```bash
docker compose ps
docker compose logs -f ingestion analytics bridge
```

Open the applications:

| Service | URL |
| --- | --- |
| Streamlit dashboard | [http://localhost:8501](http://localhost:8501) |
| FastAPI interactive docs | [http://localhost:8001/docs](http://localhost:8001/docs) |
| API health check | [http://localhost:8001/api/v1/health](http://localhost:8001/api/v1/health) |
| Kafka external listener | `localhost:9092` |
| PostgreSQL | `localhost:5432` |

Stop the services with:

```bash
docker compose down
```

The PostgreSQL volume is retained when the stack is stopped this way.

## Dashboard data modes

- **Live telemetry** is shown when an asset has reported within the last two minutes. The default Compose collector runs inside a container and may not have access to physical host sensors or storage devices.
- **Sample fleet** is shown automatically when live telemetry is missing or stale. Select **Preview sample data** in the sidebar to view the eight-asset sample fleet at any time.
- Sample alerts are read-only. They cannot create real maintenance jobs.
- The component health chart uses the displayed fleet data. Maintenance outlook, thermal profile, and fallback throughput values are simulated and labeled as such.
- Trained model checkpoints are not included. The analytics service uses its heuristic RUL and anomaly fallback until checkpoints are provided.

## Architecture

```mermaid
flowchart LR
    A[Stage 1: hardware collectors] -->|hardware-telemetry| B[(Kafka)]
    B --> C[Stage 2: feature engineering]
    C --> D[RUL and anomaly analysis]
    D -->|hardware-predictions| B
    B --> E[Stage 3: prediction bridge]
    E --> F[(PostgreSQL)]
    F --> G[FastAPI]
    F --> H[Streamlit dashboard]
    G --> H
    E -. optional mocked actions .-> I[CMMS / hypervisor]
```

### Repository layout

```text
stage_1_ingestion/    Hardware collectors, telemetry schema, and worker
stage_2_ai_engine/    Feature store, feature engineering, RUL and anomaly models
stage_3_dashboard/    Prediction bridge, PostgreSQL layer, API, and dashboard
docs/screenshots/     Dashboard screenshots used in this README
docker-compose.yml    Local end-to-end service configuration
```

## API

All endpoints are prefixed with `/api/v1`.

| Method | Route | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Check API availability |
| `GET` | `/fleet/summary` | Fleet health totals and averages |
| `GET` | `/fleet/inferences` | Latest predictions by asset |
| `GET` | `/fleet/alerts` | Critical and warning assets |
| `GET` | `/devices/{device_id}/history` | RUL and health history for an asset |
| `GET` | `/devices/{device_id}/jobs` | Maintenance jobs for an asset |
| `GET` | `/jobs` | Active maintenance jobs |
| `POST` | `/actions/work-order` | Create a maintenance work order |
| `POST` | `/actions/vm-migration` | Request a VM migration |
| `POST` | `/jobs/{job_id}/resolve` | Resolve a maintenance job |

Interactive request and response schemas are available at [http://localhost:8001/docs](http://localhost:8001/docs) when the stack is running.

## Configuration

Compose uses local demo defaults defined in `docker-compose.yml`. The example files document environment variables for direct stage runs or custom deployments; the application does not automatically load these files. Supply the values through your shell or deployment environment:

- `stage_1_ingestion/.env.example` for Kafka, collection interval, device identity, storage devices, and GPU count.
- `stage_3_dashboard/.env.example` for PostgreSQL, API, prediction topic, and external orchestration settings.

The main integration settings are `KAFKA_BROKER_HOST`, `KAFKA_BROKER_PORT`, `KAFKA_TOPIC`, `PREDICTIONS_TOPIC`, and `POSTGRES_*`. The API and dashboard share the same PostgreSQL database. Keep credentials and API keys out of source control.

## Tests

Run Stage 1 tests in a Python environment with its requirements installed:

```bash
python -m pip install -r stage_1_ingestion/requirements.txt
python -m pytest stage_1_ingestion/test_stage1.py -q
```

Stage 2 and Stage 3 dependencies are available in their running Compose services:

```bash
docker compose exec analytics python -m pytest stage_2_ai_engine/test_stage2.py -q
docker compose exec api python -m pytest test_stage3.py -q
```

## Troubleshooting

- **A service is still starting:** check `docker compose ps` and `docker compose logs <service>`; Kafka and PostgreSQL have health checks and dependent services wait for them.
- **The dashboard shows sample data:** the latest persisted telemetry is older than two minutes, or only the demo preview is selected. Check ingestion, analytics, and bridge logs.
- **The dashboard shows only a few assets:** the Compose collector monitors hardware visible inside its container. Configure device access and `STORAGE_DEVICES` for a host-specific setup.
- **A port is already in use:** free the port or change its host-side mapping in `docker-compose.yml`.
