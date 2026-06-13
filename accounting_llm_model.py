import argparse
from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments, TextDataset, DataCollatorForLanguageModeling


def get_dataset(file_path: str, tokenizer: AutoTokenizer, block_size: int = 128) -> TextDataset:
    """
    Load a text dataset for language modeling. The dataset should be a plain text file
    with accounting-related content.
    """
    return TextDataset(
        tokenizer=tokenizer,
        file_path=file_path,
        block_size=block_size,
        overwrite_cache=True,
    )


def main() -> None:
    """
    Fine‑tune a causal language model on an accounting dataset.

    Example usage:
        python accounting_llm_model.py \
            --dataset_path data/accounting_corpus.txt \
            --model_name gpt2 \
            --output_dir ./models/accounting-llm \
            --epochs 3 \
            --batch_size 4 \
            --learning_rate 5e-5
    """
    parser = argparse.ArgumentParser(description="Fine‑tune a language model on accounting text.")
    parser.add_argument("--dataset_path", type=str, required=True, help="Path to the training dataset (text file)")
    parser.add_argument("--model_name", type=str, default="gpt2", help="Pre‑trained model identifier from Hugging Face")
    parser.add_argument("--output_dir", type=str, default="./models/accounting-llm", help="Directory to save the fine‑tuned model")
    parser.add_argument("--epochs", type=int, default=1, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=2, help="Batch size per device")
    parser.add_argument("--learning_rate", type=float, default=5e-5, help="Learning rate")
    parser.add_argument("--block_size", type=int, default=128, help="Block size for text dataset")
    args = parser.parse_args()

    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForCausalLM.from_pretrained(args.model_name)

    # Prepare dataset
    dataset = get_dataset(args.dataset_path, tokenizer, block_size=args.block_size)
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    # Training arguments
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        overwrite_output_dir=True,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        save_steps=500,
        save_total_limit=2,
        logging_steps=100,
    )

    # Create Trainer and train
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=data_collator,
    )

    print("Starting training...")
    trainer.train()

    # Save the trained model and tokenizer
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Model saved to {args.output_dir}")


if __name__ == "__main__":
    main()
