# Vehicle Insurance Cross-Sell Prediction — MLOps Pipeline

An end-to-end MLOps project that predicts whether an existing health insurance customer will purchase vehicle insurance. The project covers the full ML lifecycle: data ingestion from MongoDB Atlas, validation, transformation, model training, evaluation, S3-based model registry, and a FastAPI web app — all deployed via Docker on AWS EC2 with a GitHub Actions CI/CD pipeline.

---

## Table of Contents

- [Problem Statement](#problem-statement)
- [Tech Stack](#tech-stack)
- [Project Architecture](#project-architecture)
- [Project Structure](#project-structure)
- [Local Setup](#local-setup)
- [Environment Variables](#environment-variables)
- [Running the Pipeline](#running-the-pipeline)
- [Web Application](#web-application)
- [AWS Setup](#aws-setup)
- [CI/CD with GitHub Actions](#cicd-with-github-actions)
- [EC2 Deployment](#ec2-deployment)

---

## Problem Statement

Given customer demographics and vehicle/policy details, predict whether the customer (`Response`: 0 or 1) would be interested in purchasing vehicle insurance. This is a binary classification problem trained on ~381K records sourced from MongoDB Atlas.

**Input features:** Gender, Age, Driving License, Region Code, Previously Insured, Vehicle Age, Vehicle Damage, Annual Premium, Policy Sales Channel, Vintage

**Model:** Random Forest Classifier with SMOTEENN oversampling to handle class imbalance
**Achieved F1 Score:** ~0.93

---

## Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.10 |
| ML | scikit-learn, imbalanced-learn |
| Data | MongoDB Atlas, pandas, numpy |
| Cloud Storage | AWS S3 (model registry) |
| Web Framework | FastAPI + Uvicorn + Jinja2 |
| Containerization | Docker |
| CI/CD | GitHub Actions |
| Deployment | AWS EC2 + Amazon ECR |

---

## Project Architecture

```
MongoDB Atlas
     │
     ▼
Data Ingestion ──► Data Validation ──► Data Transformation
                                              │
                                              ▼
                                       Model Trainer
                                              │
                                              ▼
                                    Model Evaluation ◄──── S3 (production model)
                                              │
                               ┌─────────────┴─────────────┐
                               │ model accepted?            │
                             Yes                           No
                               │                           │
                               ▼                        (stop)
                         Model Pusher
                               │
                               ▼
                        S3 Model Registry
                               │
                               ▼
                       FastAPI Web App
                    (prediction endpoint)
```

Each pipeline stage uses a typed `Config` dataclass (from `src/entity/config_entity.py`) as input and produces a typed `Artifact` dataclass (from `src/entity/artifact_entity.py`) as output. All stage outputs are stored under `artifact/<timestamp>/`.

---

## Project Structure

```
├── src/
│   ├── components/          # Pipeline stage implementations
│   │   ├── data_ingestion.py
│   │   ├── data_validation.py
│   │   ├── data_transformation.py
│   │   ├── model_trainer.py
│   │   ├── model_evaluation.py
│   │   └── model_pusher.py
│   ├── configuration/       # MongoDB and AWS connection setup
│   ├── constants/           # All constants and hyperparameters
│   ├── cloud_storage/       # S3 upload/download utilities
│   ├── data_access/         # MongoDB → DataFrame extraction
│   ├── entity/              # Config/Artifact dataclasses, model wrappers
│   ├── exception/           # Custom exception with traceback
│   ├── logger/              # Timestamped file logger
│   ├── pipline/
│   │   ├── training_pipeline.py    # Orchestrates all training stages
│   │   └── prediction_pipeline.py  # Loads model from S3, runs inference
│   └── utils/               # Serialization helpers
├── config/
│   ├── schema.yaml          # Column types and feature definitions
│   └── model.yaml           # Model configuration
├── notebook/                # EDA and MongoDB data upload notebooks
├── static/                  # CSS for web UI
├── template/                # Jinja2 HTML templates
├── app.py                   # FastAPI application entry point
├── demo.py                  # Runs training pipeline directly
├── Dockerfile
├── requirements.txt
└── .github/workflows/aws.yaml
```

---

## Local Setup

**1. Clone the repository**
```bash
git clone <repo-url>
cd MLOps-Vehicle-Insurance-Domain
```

**2. Create and activate conda environment**
```bash
conda create -n vehicle python=3.10 -y
conda activate vehicle
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

The `-e .` entry in `requirements.txt` installs the `src/` package in editable mode so all `src.*` imports resolve correctly.

**4. Verify local package is installed**
```bash
pip list | grep src
```

---

## Environment Variables

The project reads credentials from a `.env` file in the project root (already in `.gitignore`).

Create `.env` with the following:

```env
MONGODB_URL=mongodb+srv://<username>:<password>@<cluster>.mongodb.net/?appName=Cluster0
AWS_ACCESS_KEY_ID=<your-aws-access-key-id>
AWS_SECRET_ACCESS_KEY=<your-aws-secret-access-key>
```

> **Note:** If your MongoDB password contains special characters (`!`, `@`, `#`, etc.), URL-encode them before adding to the `.env` file:
> - `!` → `%21`
> - `@` → `%40`
> - `#` → `%23`

The MongoDB connection module (`src/configuration/mongo_db_connection.py`) loads this file automatically via `python-dotenv`.

---

## MongoDB Atlas Setup

1. Sign up at [MongoDB Atlas](https://www.mongodb.com/cloud/atlas) and create a new project.
2. Create a free M0 cluster → set up a DB user (username + password).
3. Under **Network Access**, add IP `0.0.0.0/0` to allow access from anywhere.
4. Get the connection string: **Database → Connect → Drivers → Python 3.6+**.
5. Use `notebook/mongoDB_demo.ipynb` to push the dataset (`notebook/data.csv`) to the `Proj1` database, `Proj1-Data` collection.
6. Verify under **Database → Browse Collections**.

---

## Running the Pipeline

**Run full training pipeline:**
```bash
python demo.py
```

This executes all six stages in sequence:
1. **Data Ingestion** — fetches 381K records from MongoDB, splits into train/test (75/25)
2. **Data Validation** — checks all required columns exist per `config/schema.yaml`
3. **Data Transformation** — encodes Gender, one-hot encodes Vehicle Age/Damage, applies StandardScaler + MinMaxScaler, balances classes with SMOTEENN
4. **Model Trainer** — trains a Random Forest classifier (200 estimators, entropy criterion)
5. **Model Evaluation** — compares new model F1 against the production model in S3; accepts if improvement > 0.02
6. **Model Pusher** — uploads the accepted model to S3 bucket `snyadav-model-mlopsproj` as `model.pkl`

Artifacts for each run are saved under `artifact/<timestamp>/`.

---

## Web Application

**Start the FastAPI server locally:**
```bash
python app.py
# Available at http://localhost:5000
```

**Endpoints:**

| Method | Route | Description |
|--------|-------|-------------|
| `GET` | `/` | Renders the prediction form |
| `POST` | `/` | Accepts form data and returns prediction (`Response-Yes` / `Response-No`) |
| `GET` | `/train` | Triggers the full training pipeline |

The prediction pipeline (`src/pipline/prediction_pipeline.py`) fetches the model from S3 on first request and caches it in memory for subsequent calls.

---

## AWS Setup

### IAM User
1. AWS Console → IAM → Create user → attach **AdministratorAccess** policy.
2. Security Credentials → Create Access Key (CLI) → download CSV.

### S3 Bucket (Model Registry)
1. AWS Console → S3 → Create bucket.
2. Name: `snyadav-model-mlopsproj`, Region: `us-east-1`.
3. Uncheck "Block all public access" → acknowledge → Create.

### ECR Repository (Docker Images)
1. AWS Console → ECR → Create repository.
2. Name: `vehicleproj`, Region: `us-east-1`.
3. Note the repository URI: `<account-id>.dkr.ecr.us-east-1.amazonaws.com/vehicleproj`

---

## CI/CD with GitHub Actions

The workflow at `.github/workflows/aws.yaml` runs on `workflow_dispatch` and has two jobs:

### Job 1: Continuous-Integration (ubuntu-latest)
- Checks out code
- Configures AWS credentials
- Logs in to Amazon ECR
- Builds Docker image and pushes to ECR: `<ecr-uri>/vehicleproj:latest`

### Job 2: Continuous-Deployment (self-hosted EC2 runner)
- Pulls the latest image from ECR
- Runs the container with all credentials injected as environment variables on port 5000

### Required GitHub Secrets

Go to **GitHub repo → Settings → Secrets and variables → Actions** and add:

| Secret | Value |
|--------|-------|
| `AWS_ACCESS_KEY_ID` | IAM user access key |
| `AWS_SECRET_ACCESS_KEY` | IAM user secret key |
| `AWS_DEFAULT_REGION` | `us-east-1` |
| `ECR_REPO` | `vehicleproj` |
| `MONGODB_URL` | URL-encoded MongoDB connection string |

---

## EC2 Deployment

### Launch EC2 Instance
- AMI: **Ubuntu Server 24.04 LTS** (free tier eligible)
- Instance type: **t2.medium** (~chargeable)
- Storage: 30 GB
- Allow HTTP and HTTPS traffic
- Create and download key pair

### Install Docker on EC2
```bash
sudo apt-get update -y
sudo apt-get upgrade -y
curl -fsSL https://get.docker.com -o get-docker.sh
sudo sh get-docker.sh
sudo usermod -aG docker ubuntu
newgrp docker
```

### Connect EC2 as GitHub Self-Hosted Runner
1. GitHub repo → **Settings → Actions → Runners → New self-hosted runner**
2. Select **Linux** and run the displayed Download and Configure commands on the EC2 instance.
3. When prompted for runner name enter: `self-hosted`; press Enter for all other prompts.
4. Start the runner: `./run.sh`
5. Verify status shows **Idle** in GitHub → Actions → Runners.

### Open Application Port
1. EC2 Console → Instance → Security → Security Groups → Edit Inbound Rules.
2. Add rule: **Custom TCP**, Port: `5000`, Source: `0.0.0.0/0` → Save.

### Access the Application
```
http://<EC2-public-ip>:5000
```

Trigger model training after deployment:
```
http://<EC2-public-ip>:5000/train
```
