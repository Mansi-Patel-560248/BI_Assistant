# Sentiment Classification with a Local Language Model (Ollama)

This folder contains an experiment that complements the RoBERTa sentiment model of the BI Assistant. Llama 3.2 3B was fine-tuned on Olist customer reviews and served locally with Ollama, and three versions of the model were compared with the original RoBERTa model on the same 600 balanced test reviews. The experiment does not change the main project files or the database.

## Results

| Model | Accuracy | Macro F1 | Negative recognized | Neutral recognized | Positive recognized |
|---|---|---|---|---|---|
| Original RoBERTa model | 62.3% | 60.1% | 78.0% | 28.5% | 80.5% |
| Base model (`llama3.2:3b`) | 62.2% | 61.6% | 88.0% | 45.0% | 53.5% |
| Prompt-tuned model (`sentiment-prompted`) | 63.2% | 63.1% | 83.5% | 52.0% | 54.0% |
| Fine-tuned model (`sentiment-finetuned`) | 70.2% | 68.3% | 88.5% | 39.0% | 83.0% |

The fine-tuned model recognized 88.5% of the negative test reviews (177 of 200), compared with 81.7% for the adapted RoBERTa model used in the BI Assistant (measured on 3,732 test reviews from the same partition), and fine-tuning raised the recognition of positive reviews from 53.5% to 83.0%. Neutral reviews remain the most difficult class.

## Files

| File | Content |
|---|---|
| `train.jsonl` / `train.csv` | 3,000 training reviews, in chat format and as a table |
| `validation.jsonl` / `validation.csv` | 300 validation reviews used to monitor fine-tuning |
| `test.csv` | 600 test reviews with the label from the star rating and the label of the original RoBERTa model |
| `train_input_output.json` / `validation_input_output.json` | The same examples as instruction, input and output records |
| `Modelfile_prompt_tuned` | Ollama model with classification rules and nine labelled example reviews |
| `Modelfile_finetuned` | Ollama model built from the fine-tuned GGUF file |
| `01_llm_finetuning_with_unsloth.ipynb` | LoRA fine-tuning in Google Colab and export to GGUF |
| `02_ollama_model_comparison.ipynb` | Comparison of the three Ollama models on the test reviews |
| `ollama_predictions.csv` | Predictions of the three Ollama models for the 600 test reviews |

## Data

- Labels are derived from star ratings: one or two stars are negative, three stars neutral, four or five stars positive.
- Every set is balanced across the three classes (training 1,000, validation 100 and test 200 reviews per class).
- The reviews come from the same training, validation and test partitions as the RoBERTa adaptation (random seed 42), so no test review appears in the training data.

## Models compared

| Model | Description | Training |
|---|---|---|
| Base model | `llama3.2:3b` as published, with the classification instruction | None |
| Prompt-tuned model | The base model with rules and nine example reviews in `Modelfile_prompt_tuned` | None |
| Fine-tuned model | Llama 3.2 3B Instruct fine-tuned with LoRA (rank 16, one epoch, 4-bit) using Unsloth | About 20 to 30 minutes on a Colab T4 GPU |

## Reproducing the experiment

1. **Prompt-tuned model:**

```
ollama pull llama3.2:3b
ollama create sentiment-prompted -f Modelfile_prompt_tuned
```

2. **Fine-tuning:** upload `train.jsonl`, `validation.jsonl` and `test.csv` to `MyDrive/ollama_sentiment/` in Google Drive, open `01_llm_finetuning_with_unsloth.ipynb` in Google Colab with a T4 GPU runtime, and run all cells. The notebook writes `sentiment-llama3.2-3b.Q4_K_M.gguf` (about 2 GB) to the same Drive folder. The GGUF file is not included in this repository because of its size.

3. **Fine-tuned model:** place the GGUF file in this folder and create the Ollama model:

```
ollama create sentiment-finetuned -f Modelfile_finetuned
```

4. **Comparison:** run `02_ollama_model_comparison.ipynb` with the Ollama server running. The predictions are saved to `ollama_predictions.csv`, so an interrupted run continues where it stopped.

## Limitations

- The test labels are derived from star ratings, which do not always agree with the review text.
- The balanced test set gives the rare neutral class the same weight as the other classes, so the scores are lower than on the natural distribution of reviews.
- The reviews were machine-translated from Portuguese, so translation errors affect all models equally.
