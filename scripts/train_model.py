"""Script to preprocess the dataset, train candidate classifiers, and save the best model."""

from src.classifier import train_models
from src.config import MODEL_METADATA_PATH, MODEL_PATH, PROCESSED_DATASET_PATH, RANDOM_SEED, RAW_DATASET_PATH


def main() -> None:
    """Train candidate models on train split, select on validation split, and save artifacts."""
    result = train_models(
        raw_path=RAW_DATASET_PATH,
        processed_path=PROCESSED_DATASET_PATH,
        model_path=MODEL_PATH,
        metadata_path=MODEL_METADATA_PATH,
        seed=RANDOM_SEED,
    )
    metadata = result["metadata"]

    print("Training complete.")
    print(f"Processed dataset saved to: {PROCESSED_DATASET_PATH}")
    print(
        f"Split sizes -> Train: {metadata['training_dataset_size']}, "
        f"Validation: {metadata['validation_dataset_size']}, "
        f"Test: {metadata['testing_dataset_size']}"
    )
    print("\nValidation comparison (used for model selection):")
    for algo, metrics in metadata["validation_metrics"].items():
        print(
            f"  - {algo}: accuracy={metrics['accuracy']:.4f}, "
            f"macro_f1={metrics['macro_f1']:.4f}"
        )
    print(f"\nSelected algorithm: {metadata['selected_algorithm']}")
    print(f"Saved model to: {MODEL_PATH}")
    print(f"Saved metadata to: {MODEL_METADATA_PATH}")


if __name__ == "__main__":
    main()
