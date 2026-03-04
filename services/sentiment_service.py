import torch
import torch.nn.functional as F

def predict_sentiment(text, tokenizer, model, label_map):
    device = next(model.parameters()).device

    inputs = tokenizer(
        text,
        truncation=True,
        padding=True,
        return_tensors="pt"
    ).to(device)

    with torch.no_grad():
        logits = model(**inputs).logits

    probs = F.softmax(logits, dim=1)[0]

    sentiment_id = torch.argmax(probs).item()
    sentiment = label_map[sentiment_id]

    pos_idx = label_map.index("positive")
    neg_idx = label_map.index("negative")

    score = probs[pos_idx] - probs[neg_idx]

    return sentiment, score.item()
