from itertools import islice
import torch
from transformers import AutoModel, AutoTokenizer

name = "sentence-transformers/all-MiniLM-L6-v2"


class Encoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = AutoModel.from_pretrained(name, attn_implementation="eager")

    def forward(self, ids, mask):
        tokens = self.model(input_ids=ids, attention_mask=mask).last_hidden_state
        pooled = (tokens * mask.unsqueeze(-1)).sum(1)
        return torch.nn.functional.normalize(pooled, dim=1)


def encode():
    tokenizer = AutoTokenizer.from_pretrained(name)
    tokenizer.save_vocabulary("run")
    model = Encoder().eval()
    sample = torch.ones(1, 12, dtype=torch.long)
    axes = {0: "batch", 1: "length"}
    torch.onnx.export(model, (sample, sample), "run/encoder.onnx", opset_version=17,
                      input_names=["ids", "mask"], output_names=["embedding"],
                      dynamic_axes={"ids": axes, "mask": axes, "embedding": {0: "batch"}})
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    with open("run/docs.tsv", encoding="utf8") as docs, open("run/vectors.bin", "wb") as out:
        while True:
            batch = [line.split("\t", 1)[1] for line in islice(docs, 64)]
            if not batch:
                break
            inputs = tokenizer(batch, padding=True, truncation=True, max_length=256,
                               return_tensors="pt").to(device)
            with torch.no_grad():
                model(inputs.input_ids, inputs.attention_mask).cpu().numpy().tofile(out)


if __name__ == "__main__":
    encode()
