from transformers import AutoTokenizer, AutoModelForQuestionAnswering
import torch

_tokenizer = None
_model = None


def get_model():
    global _tokenizer, _model
    if _tokenizer is None or _model is None:
        model_name = "deepset/roberta-base-squad2"
        _tokenizer = AutoTokenizer.from_pretrained(model_name)
        _model = AutoModelForQuestionAnswering.from_pretrained(model_name)
    return _tokenizer, _model


def run_qa_on_chunk(tokenizer, model, question, chunk):
    inputs = tokenizer(
        question,
        chunk,
        return_tensors="pt",
        truncation=True,
        max_length=512,
        padding=True
    )

    with torch.no_grad():
        outputs = model(**inputs)

    start_idx = torch.argmax(outputs.start_logits).item()
    end_idx = torch.argmax(outputs.end_logits).item()

    if end_idx < start_idx:
        end_idx = start_idx + 5

    answer_tokens = inputs["input_ids"][0][start_idx: end_idx + 1]
    answer = tokenizer.decode(answer_tokens, skip_special_tokens=True).strip()

    # score = sum of best start and end logits
    score = (
        outputs.start_logits[0][start_idx].item() +
        outputs.end_logits[0][end_idx].item()
    )

    return answer, score


def find_answer(question, chunks):
    if not chunks:
        return {
            "answer": "No relevant content found in the document.",
            "score": 0.0,
            "context": ""
        }

    tokenizer, model = get_model()

    best_answer = ""
    best_score = -999
    best_context = ""

    for chunk in chunks:
        try:
            answer, score = run_qa_on_chunk(tokenizer, model, question, chunk)

            # skip empty or special token answers
            if not answer or answer.lower() in ["", "<s>", "</s>", "[cls]", "[sep]"]:
                continue

            if score > best_score:
                best_score = score
                best_answer = answer
                best_context = chunk

        except Exception:
            continue

    if not best_answer:
        return {
            "answer": "Could not find an answer. Try rephrasing your question.",
            "score": 0.0,
            "context": chunks[0] if chunks else ""
        }

    # convert raw logit score to a 0-1 percentage for display
    display_score = round(min(max((best_score + 10) / 25, 0.0), 1.0), 4)

    return {
        "answer": best_answer,
        "score": display_score,
        "context": best_context
    }
