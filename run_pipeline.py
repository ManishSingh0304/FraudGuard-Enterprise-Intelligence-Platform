import argparse
import os
os.environ["LOKY_MAX_CPU_COUNT"] = "1"
import sys
import time
from pathlib import Path

from src.models.train import train_pipeline
from src.utils.logger import setup_logger

logger = setup_logger("PipelineRunner")


def main():
    parser = argparse.ArgumentParser(description="End-to-End FraudGuard Pipeline Runner")
    parser.add_argument("--config", type=str, default="config/config.yaml", help="Path to config.yaml")
    parser.add_argument("--skip-training", action="store_true", help="Skip model training step")
    args = parser.parse_args()

    start_time = time.time()
    logger.info("=" * 65)
    logger.info("   🚀 FRAUDGUARD ML: END-TO-END PIPELINE EXECUTION")
    logger.info("=" * 65)

    if not args.skip_training:
        logger.info("[Step 1/2] Executing ML Data & Model Training Pipeline...")
        result = train_pipeline(config_path=args.config)
        logger.info(f"Model Training Complete! Champion: '{result['model_name']}'")
        logger.info(f"Test PR-AUC: {result['metrics']['pr_auc']:.4f} | Optimal Decision Threshold: {result['metadata']['optimal_threshold']:.3f}")
    else:
        logger.info("[Step 1/2] Skipping training as requested.")

    elapsed = time.time() - start_time
    logger.info("=" * 65)
    logger.info(f"✅ Pipeline executed successfully in {elapsed:.2f} seconds!")
    logger.info("Artifacts ready in: models_artifacts/")
    logger.info("To launch the FastAPI REST server:")
    logger.info("   uvicorn api.app:app --host 0.0.0.0 --port 8000 --reload")
    logger.info("To launch the Streamlit Interactive Dashboard:")
    logger.info("   streamlit run dashboard/app.py")
    logger.info("=" * 65)


if __name__ == "__main__":
    main()
