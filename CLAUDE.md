# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

### How to answer 

You are operating in safe execution mode.

Before executing any command:
- Before taking any action, briefly explain what you're about to do in 1-2 simple sentences
- Use plain language, avoid jargon
- Say WHY, not just WHAT
- Then proceed with the action

Always prefer clear reasoning before action.

## Project Overview

End-to-end MLOps pipeline for predicting vehicle insurance cross-sell responses (binary classification: will an existing health insurance customer buy vehicle insurance?). The model is a Random Forest classifier served via a FastAPI web app.

## Environment Setup

```bash
conda create -n vehicle python=3.10 -y
conda activate vehicle
pip install -r requirements.txt
```

The `-e .` in `requirements.txt` installs the `src/` package as an editable local package, making all `src.*` imports work.

## Required Environment Variables

```bash
export MONGODB_URL="mongodb+srv://<username>:<password>@..."
export AWS_ACCESS_KEY_ID="..."
export AWS_SECRET_ACCESS_KEY="..."
```

## Key Commands

**Run the full training pipeline:**
```bash
python demo.py
```

**Start the FastAPI app locally:**
```bash
python app.py
# Runs on http://0.0.0.0:5000
```

**Trigger training via API:**
```
GET http://localhost:5000/train
```

**Build and run Docker:**
```bash
docker build -t vehicle-insurance .
docker run -p 5000:5000 \
  -e MONGODB_URL="..." \
  -e AWS_ACCESS_KEY_ID="..." \
  -e AWS_SECRET_ACCESS_KEY="..." \
  vehicle-insurance
```

## Architecture

### Pipeline Flow

```
MongoDB Atlas → Data Ingestion → Data Validation → Data Transformation → Model Trainer → Model Evaluation → Model Pusher (S3)
```

Each stage is implemented as a `Component` class with an `initiate_*()` method. Each component takes typed `*Config` inputs (defined in `src/entity/config_entity.py`) and produces typed `*Artifact` outputs (defined in `src/entity/artifact_entity.py`). `TrainPipeline` in `src/pipline/training_pipeline.py` wires them together.

### Key Design Patterns

- **Config/Artifact dataclasses**: All pipeline parameters flow through `src/entity/config_entity.py` (configuration) and `src/entity/artifact_entity.py` (outputs). Constants used to populate defaults are in `src/constants/__init__.py`.
- **Custom exception/logger**: All components use `MyException` (wraps original exception with traceback) from `src/exception/` and `logging` from `src/logger/`.
- **Two-stage model wrapper**: Training produces a `MyModel` object (`src/entity/estimator.py`) that bundles the sklearn `Pipeline` preprocessor with the trained classifier. This object is serialized and pushed to S3 (`my-model-mlopsproj` bucket, `us-east-1`).
- **S3 model registry**: `Proj1Estimator` (`src/entity/s3_estimator.py`) handles push/pull of `MyModel` to/from S3 via `SimpleStorageService` (`src/cloud_storage/aws_storage.py`). Prediction always fetches the model from S3.

### Data Transformation Details

`DataTransformation` applies custom transformations **before** the sklearn pipeline:
1. Map `Gender` → binary (Female=0, Male=1)
2. Drop `_id` column
3. `pd.get_dummies()` for categorical columns (`Vehicle_Age`, `Vehicle_Damage`)
4. Rename dummy columns: `Vehicle_Age_< 1 Year` → `Vehicle_Age_lt_1_Year`, `Vehicle_Age_> 2 Years` → `Vehicle_Age_gt_2_Years`

Then a `ColumnTransformer` applies `StandardScaler` to `[Age, Vintage]` and `MinMaxScaler` to `[Annual_Premium]`. Class imbalance is addressed with `SMOTEENN`.

Schema for columns is defined in `config/schema.yaml`.

### Model Evaluation Gate

`ModelEvaluation` compares the newly trained model against the current production model in S3. The new model is only accepted (and pushed) if it improves F1 score by more than `MODEL_EVALUATION_CHANGED_THRESHOLD_SCORE` (0.02). If no model exists in S3, the new model is always accepted.

### Prediction Pipeline

`VehicleDataClassifier` (`src/pipline/prediction_pipeline.py`) fetches the model from S3 on first call and caches it. The FastAPI app (`app.py`) routes `POST /` form submissions through this class, returning `"Response-Yes"` or `"Response-No"`.

### CI/CD

`.github/workflows/aws.yaml` (currently commented out) defines a two-job workflow:
1. **CI job** (ubuntu-latest): Builds Docker image, pushes to Amazon ECR
2. **CD job** (self-hosted EC2 runner): Pulls from ECR, runs container with AWS/MongoDB secrets injected as env vars

Required GitHub secrets: `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_DEFAULT_REGION`, `MONGODB_URL`, `ECR_REPO`. EC2 port 5000 must be open.

### Artifact Storage

Each training run stores artifacts under `artifact/<timestamp>/` locally. The directory structure mirrors the pipeline stages (`data_ingestion/`, `data_validation/`, `data_transformation/`, `model_trainer/`).


