from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.processors import TemplateProcessing
from tokenizers import  decoders
from datasets import load_dataset
from itertools import islice,chain
from pathlib import Path

def get_or_build_tokenizer(config,path):
    
    #datasets
    ds_text = load_dataset("vietgpt/openwebtext_en", split="train", streaming=True)
    ds_code = load_dataset("codeparrot/github-code-clean" split="train", streaming=True)
    ds_math = load_dataset("nlile/hendrycks-MATH-benchmark", split="train", streaming=True)

    texts = (x["text"] for x in islice(ds_text, config.get("tokenizer_train_samples", 100_000)))
    codes = (x["code"] for x in islice(ds_code, config.get("tokenizer_train_samples", 40_000)))
    maths_problem = (x["problem"] for x in islice(ds_math))
    maths_solution = (x["solution"] for x in islice(ds_math))
    
    ds = chain(texts,codes,maths_problem,maths_solution)
    

    tokenizer = Tokenizer(BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = ByteLevel()
    tokenizer.decoder = decoders.ByteLevel()


    tokenizer.post_processor = TemplateProcessing(
        single="<s> $A </s>",
        pair="<s> $A </s> </s> $B </s>",
        special_tokens=[("<s>", 0), ("</s>", 1)],
    )

    trainer = BpeTrainer(
        special_tokens=[
            "<s>", "</s>",
            "<pad>", 
            "<unk>",
            "<mask>",
            "<user>",
            "<ai>",
            "<search>", "</search>",
            "<think>", "</think>",
            "<answer>", "</answer>",
            "<system>","</system>",
            "<result>","</result>",
            "<tool>",
            "<calc>","</calc>",
            "<exec>",
            "<file>"
        ],
        vocab_size=config.get("vocab_size", 32000),
        min_frequency=2
    )
    tokenizer_path = Path(config['tokenizer_file'])
    tokenizer.train_from_iterator(ds, trainer=trainer)
    tokenizer.save(str(tokenizer_path))
    print(f"✅ Tokenizer saved to {tokenizer_path}")

    return tokenizer
