# InstructABSA/utils.py
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import torch
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm
from transformers import (
    DataCollatorForSeq2Seq, AutoTokenizer, AutoModelForSeq2SeqLM,
    Seq2SeqTrainingArguments, Trainer, Seq2SeqTrainer
)

# Optional PEFT/LoRA imports
try:
    from peft import (
        LoraConfig,
        get_peft_model,
        prepare_model_for_kbit_training
    )
    _PEFT_AVAILABLE = True
except Exception:
    _PEFT_AVAILABLE = False


# -----------------------------------------------------------
# DEVICE MANAGEMENT
# -----------------------------------------------------------
def _get_device(preferred=None):
    """Auto device selection with safe override."""
    if preferred == "cuda" and torch.cuda.is_available():
        return "cuda"
    if preferred == "mps" and getattr(torch, "has_mps", False):
        return "mps"
    if preferred == "cpu":
        return "cpu"

    # Auto
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch, "has_mps", False):
        return "mps"
    return "cpu"


# -----------------------------------------------------------
# BASE SEQ2SEQ GENERATOR (ATE/ASPE tasks)
# -----------------------------------------------------------
class T5Generator:
    def __init__(
        self,
        model_checkpoint,
        device=None,
        use_lora=False,
        lora_r=16,
        lora_alpha=32,
        lora_dropout=0.1,
        lora_target_modules=None
    ):
        self.tokenizer = AutoTokenizer.from_pretrained(model_checkpoint)
        self.device = _get_device(device)

        # Load base
        base = AutoModelForSeq2SeqLM.from_pretrained(model_checkpoint)

        # Apply LoRA
        if use_lora:
            if not _PEFT_AVAILABLE:
                raise RuntimeError("Install PEFT to use LoRA.")

            # prepare model for Low-Rank training
            base = prepare_model_for_kbit_training(base)

            lora_cfg = LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                target_modules=lora_target_modules or ["q", "k", "v", "o"],
                task_type="SEQ_2_SEQ_LM"
            )
            self.model = get_peft_model(base, lora_cfg)
            self.model.print_trainable_parameters()
        else:
            self.model = base

        self.model.to(self.device)
        self.data_collator = DataCollatorForSeq2Seq(self.tokenizer)

    # -------------------------------------------------------
    def tokenize_function_inputs(self, sample):
        """Tokenization for datasets.map (batched safe)."""

        if isinstance(sample.get("text"), list):
            model_inputs = self.tokenizer(sample["text"], truncation=True, max_length=512)
            labels = self.tokenizer(sample["labels"], truncation=True, max_length=64)
            model_inputs["labels"] = labels["input_ids"]
            return model_inputs

        enc = self.tokenizer(sample["text"], truncation=True, max_length=512)
        lab = self.tokenizer(sample["labels"], truncation=True, max_length=64)
        enc["labels"] = lab["input_ids"]
        return enc

    # -------------------------------------------------------
    def train(self, tokenized_datasets, **kwargs):
        """LoRA or Full fine-tuning."""
        args = Seq2SeqTrainingArguments(**kwargs)

        trainer = Seq2SeqTrainer(
            model=self.model,
            args=args,
            train_dataset=tokenized_datasets.get("train"),
            eval_dataset=tokenized_datasets.get("validation"),
            tokenizer=self.tokenizer,
            data_collator=self.data_collator
        )

        print("\nStarting training...")
        trainer.train()
        trainer.save_model()
        return trainer

    # -------------------------------------------------------
    def get_labels(self, tokenized_dataset, sample_set="train", batch_size=8):
        """Generation for evaluation."""
        def collate_fn(batch):
            ids = [torch.tensor(x["input_ids"]) for x in batch]
            ids = pad_sequence(ids, batch_first=True, padding_value=self.tokenizer.pad_token_id)
            return ids

        ds = tokenized_dataset[sample_set]
        dl = DataLoader(ds, batch_size=batch_size, collate_fn=collate_fn)

        self.model.to(self.device)
        preds = []

        for batch in tqdm(dl):
            batch = batch.to(self.device)
            out_ids = self.model.generate(batch, max_length=64)
            texts = self.tokenizer.batch_decode(out_ids, skip_special_tokens=True)
            preds.extend([t.strip() for t in texts])

        return preds

    # -------------------------------------------------------
    def get_metrics(self, y_true, y_pred):
        """Span-level matching for extraction tasks."""
        total_pred = total_gt = tp = 0

        for gt, pr in zip(y_true, y_pred):
            gt_items = [a.strip() for a in gt.split(",") if a.strip()]
            pr_items = [a.strip() for a in pr.split(",") if a.strip()]

            total_pred += len(pr_items)
            total_gt += len(gt_items)

            for g in gt_items:
                for p in pr_items:
                    if p in g or g in p:
                        tp += 1
                        break

        p = tp / total_pred if total_pred else 0
        r = tp / total_gt if total_gt else 0
        f1 = 2*p*r / (p+r) if p+r else 0
        return p, r, f1, None


# -----------------------------------------------------------
# CLASSIFIER VERSION (ATSC)
# -----------------------------------------------------------
class T5Classifier:
    def __init__(
        self,
        model_checkpoint,
        device=None,
        use_lora=False,
        lora_r=16,
        lora_alpha=32,
        lora_dropout=0.1,
        lora_target_modules=None
    ):
        self.tokenizer = AutoTokenizer.from_pretrained(model_checkpoint)
        self.device = _get_device(device)

        # Load base
        base = AutoModelForSeq2SeqLM.from_pretrained(model_checkpoint)

        if use_lora:
            if not _PEFT_AVAILABLE:
                raise RuntimeError("Install PEFT to use LoRA.")

            base = prepare_model_for_kbit_training(base)

            lora_cfg = LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                target_modules=lora_target_modules or ["q", "k", "v", "o"],
                task_type="SEQ_2_SEQ_LM"
            )
            self.model = get_peft_model(base, lora_cfg)
            self.model.print_trainable_parameters()
        else:
            self.model = base

        self.model.to(self.device)
        self.data_collator = DataCollatorForSeq2Seq(self.tokenizer)

    # -------------------------------------------------------
    def tokenize_function_inputs(self, sample):
        if isinstance(sample.get("text"), list):
            inp = self.tokenizer(sample["text"], truncation=True, max_length=512)
            lab = self.tokenizer(sample["labels"], truncation=True, max_length=64)
            return {"input_ids": inp["input_ids"], "labels": lab["input_ids"]}

        enc = self.tokenizer(sample["text"], truncation=True, max_length=512)
        lab = self.tokenizer(sample["labels"], truncation=True, max_length=64)
        return {"input_ids": enc["input_ids"], "labels": lab["input_ids"]}

    # -------------------------------------------------------
    def train(self, tokenized_datasets, **kwargs):
        args = Seq2SeqTrainingArguments(**kwargs)

        trainer = Trainer(
            model=self.model,
            args=args,
            train_dataset=tokenized_datasets.get("train"),
            eval_dataset=tokenized_datasets.get("validation"),
            tokenizer=self.tokenizer,
            data_collator=self.data_collator
        )

        print("\nTraining classifier...")
        trainer.train()
        trainer.save_model()
        return trainer

    # -------------------------------------------------------
    def get_labels(self, tokenized_dataset, sample_set="train", batch_size=8):
        def collate_fn(batch):
            ids = [torch.tensor(x["input_ids"]) for x in batch]
            ids = pad_sequence(ids, batch_first=True, padding_value=self.tokenizer.pad_token_id)
            return ids

        ds = tokenized_dataset[sample_set]
        dl = DataLoader(ds, batch_size=batch_size, collate_fn=collate_fn)

        self.model.to(self.device)

        preds = []
        for batch in tqdm(dl):
            batch = batch.to(self.device)
            out_ids = self.model.generate(batch)
            texts = self.tokenizer.batch_decode(out_ids, skip_special_tokens=True)
            preds.extend([t.strip() for t in texts])

        return preds

    # -------------------------------------------------------
    def get_metrics(self, y_true, y_pred):
        yt = [str(x).strip() for x in y_true]
        yp = [str(x).strip() for x in y_pred]

        p = precision_score(yt, yp, average="macro", zero_division=0)
        r = recall_score(yt, yp, average="macro", zero_division=0)
        f1 = f1_score(yt, yp, average="macro", zero_division=0)
        acc = accuracy_score(yt, yp)

        return p, r, f1, acc
