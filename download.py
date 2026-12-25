from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests

revision = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
url = f"https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2/resolve/{revision}/"
folder = Path("data/cross_encoder")


def fetch(name):
    path = folder / name
    if path.exists():
        return
    for attempt in range(4):
        try:
            with requests.get(url + name, stream=True, timeout=45) as response:
                response.raise_for_status()
                with (folder / (name + ".part")).open("wb") as out:
                    for chunk in response.iter_content(262144):
                        out.write(chunk)
            (folder / (name + ".part")).replace(path)
            print(name, path.stat().st_size, flush=True)
            return
        except requests.RequestException:
            if attempt == 3:
                raise


if __name__ == "__main__":
    folder.mkdir(exist_ok=True, parents=True)
    files = ["model.safetensors", "tokenizer.json", "vocab.txt", "config.json",
             "tokenizer_config.json", "special_tokens_map.json"]
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(fetch, files))
