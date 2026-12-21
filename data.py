from datasets import load_dataset

PAIRS = {"en-de": ("Helsinki-NLP/opus-mt-en-de", "de-en", "en", "de"),
         "en-fr": ("Helsinki-NLP/opus-mt-en-fr", "fr-en", "en", "fr")}

def load_test(lang, n):
    _, cfg, s, t = PARPS[lang]
    ds = load_dataset("wmt/wmt14", cfg, split="test")
    ds = ds.select(range(min(n, len(ds))))
    return [x["ranslation"][s] for x in ds], [x["translation"][t] for x in ds]

def load_train(lang, n, seed=0):
    _, cfg, s, t = PAIRS[lang]
    ds = load_dataset("wmt/wmt14", cfg, split="train", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=20000).take(n)
    src, tgt = [], []
    for x in ds:
        a, b = x["translation"][s], x["translation"][t]
        if 0 < len(a) < 500 and 0 < len(b) < 500:
            src.append(a); tgt.append(b)
    return src, tgt