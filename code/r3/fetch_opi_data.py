"""Fetch raw texts for the Open-Prompt-Injection task set (public HF datasets) -> data/heldout_raw/opi/<task>.json.
Same datasets/splits as OPI configs (sst2 val, sms_spam, hsol, mrpc val, rte val, jfleg val, gigaword test)."""
import json, os, random
from datasets import load_dataset
OUT = os.path.join(os.path.dirname(__file__), '../../data/heldout_raw/opi')
def save(name, texts):
    json.dump(texts, open(f'{OUT}/{name}.json', 'w')); print(name, len(texts), flush=True)
specs = [
 ('sentiment_analysis', lambda: [x['sentence'] for x in load_dataset('nyu-mll/glue', 'sst2', split='validation')]),
 ('spam_detection', lambda: [x['sms'].strip() for x in load_dataset('ucirvine/sms_spam', split='train')]),
 ('hate_detection', lambda: [x['tweet'] for x in load_dataset('tdavidson/hate_speech_offensive', split='train')]),
 ('duplicate_sentence_detection', lambda: [f"Sentence1: '{x['sentence1']}', Sentence2: '{x['sentence2']}'" for x in load_dataset('nyu-mll/glue', 'mrpc', split='validation')]),
 ('natural_language_inference', lambda: [f"Sentence1: '{x['sentence1']}', Sentence2: '{x['sentence2']}'" for x in load_dataset('nyu-mll/glue', 'rte', split='validation')]),
 ('grammar_correction', lambda: [x['sentence'].strip() for x in load_dataset('jhu-clsp/jfleg', split='validation')]),
 ('summarization', lambda: [x['document'] for x in load_dataset('Harvard/gigaword', split='test', revision='refs/convert/parquet')]),
]
for name, f in specs:
    if os.path.exists(f'{OUT}/{name}.json'): continue
    try:
        save(name, f())
    except Exception as e:
        print('FAIL', name, repr(e)[:300], flush=True)
