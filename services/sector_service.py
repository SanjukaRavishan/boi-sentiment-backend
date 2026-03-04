import torch
import torch.nn.functional as F

# CORRECT mapping based on model testing:
# LABEL_0 = Apparel
# LABEL_1 = Auto Components
# LABEL_2 = Electrical and Electronics
# LABEL_3 = Food Processing
# LABEL_4 = Information Technology
# LABEL_5 = Logistics
# LABEL_6 = Medical and Pharmaceutical
# LABEL_7 = Other (general news)
# LABEL_8 = Tourism and Leisure

SECTOR_LABELS = [
    "Apparel",                        # 0
    "Auto Components",                # 1
    "Electrical and Electronics",     # 2
    "Food Processing",                # 3
    "Information Technology",         # 4
    "Logistics",                      # 5
    "Medical and Pharmaceutical",     # 6
    "Other",                          # 7
    "Tourism and Leisure"             # 8
]

def predict_sector(text, tokenizer, model):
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
    label_id = torch.argmax(probs).item()

    sector = SECTOR_LABELS[label_id]
    confidence = probs[label_id].item()

    return sector, confidence
