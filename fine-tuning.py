from peft import LoraConfig, get_peft_model
from trl import SFTTrainer
from datasets import load_dataset
from transformers import TrainingArguments

class FineTuneRequest(BaseModel):
    model_id: str
    dataset_path: str  # e.g., "path/to/data.jsonl"
    epochs: int = 3
    new_model_id: str  # Name for fine-tuned model

@app.post("/models/finetune")
def fine_tune_model(request: FineTuneRequest):
    """Fine-tune a model with PEFT/LoRA."""
    model_path = os.path.join(MODELS_DIR, request.model_id)
    model = AutoModelForCausalLM.from_pretrained(model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    
    peft_config = LoraConfig(
        r=16,  # Rank
        lora_alpha=32,
        target_modules=["q_proj", "v_proj"],  # For transformers
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
    model = get_peft_model(model, peft_config)
    
    dataset = load_dataset("json", data_files=request.dataset_path, split="train")
    
    training_args = TrainingArguments(
        output_dir="./tmp",
        num_train_epochs=request.epochs,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        fp16=True,  # For GPU
        save_steps=100,
        logging_steps=10,
    )
    
    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        peft_config=peft_config,
        dataset_text_field="text",  # Assume formatted as {"text": "prompt ### completion"}
        tokenizer=tokenizer,
        args=training_args,
    )
    trainer.train()
    
    new_path = os.path.join(MODELS_DIR, request.new_model_id)
    trainer.model.save_pretrained(new_path)
    tokenizer.save_pretrained(new_path)
    return {"message": f"Fine-tuned model saved as {request.new_model_id}"}