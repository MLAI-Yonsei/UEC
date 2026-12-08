"""Opt-in Harrier batching using the user's lsj9862 inference budget rule."""
from functools import wraps
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F


POLICY = dict(max_sentences=512, max_tokens=16384, max_attention=64000000,
              pad_multiple=8, stable_sort='ascending token length',
              candidate_reduction='integer half', singleton_budget_exception=True,
              oom_reduction='recursive half; singleton OOM propagates',
              physical_order='stable ascending token length; native character re-sort disabled',
              output_assembly='CPU; MTEB converts retrieval tensors to CPU NumPy',
              deduplication='none; native MTEB encode calls and repetitions retained')


def rounded_length(length):
    return ((int(length) + 7) // 8) * 8


def plan_batches(lengths, max_sentences=512, max_tokens=16384, max_attention=64000000):
    """Return stable length-sorted batches of original input indices."""
    if min(max_sentences, max_tokens, max_attention) <= 0 or any(x < 0 for x in lengths):
        raise ValueError('Batch budgets must be positive and token lengths nonnegative')
    order = sorted(range(len(lengths)), key=lambda index: lengths[index])
    batches, start = [], 0
    while start < len(order):
        count = min(max_sentences, len(order) - start)
        while count > 1:
            padded = rounded_length(lengths[order[start + count - 1]])
            if count * padded <= max_tokens and count * padded * padded <= max_attention:
                break
            count = max(1, count // 2)
        batches.append(order[start:start + count])
        start += count
    return batches


def pad_features(features, pad_token_id, padding_side):
    """Pad actual token tensors; valid token masks and token IDs are preserved."""
    if padding_side not in ('left', 'right') or pad_token_id is None:
        raise ValueError('Tokenizer must define a pad token and left/right padding')
    length = features['attention_mask'].shape[1]
    extra = rounded_length(length) - length
    if extra:
        padding = (extra, 0) if padding_side == 'left' else (0, extra)
        for key in ('input_ids', 'attention_mask', 'token_type_ids'):
            if key in features:
                features[key] = F.pad(features[key], padding,
                                      value=pad_token_id if key == 'input_ids' else 0)
    return features


def install_budgeted_encoding(model, log_path, *, max_sentences=512,
                               max_tokens=16384, max_attention=64000000):
    """Keep the original SentenceTransformer object, native encoder and prompts.

    Harrier uses include_prompt=True last-token pooling. This wrapper is only
    used with that fixed model; it does not change its tokenizer truncation.
    """
    original_encode, original_tokenize = model.encode, model.tokenize
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    call_number = 0
    cuda_device = getattr(model, 'device', None)
    on_cuda = getattr(cuda_device, 'type', None) == 'cuda'

    @wraps(original_tokenize)
    def padded_tokenize(texts, **kwargs):
        return pad_features(original_tokenize(texts, **kwargs),
                            model.tokenizer.pad_token_id, model.tokenizer.padding_side)

    @wraps(original_encode)
    def encode(sentences, *, batch_size=512, **kwargs):
        nonlocal call_number
        one_string = isinstance(sentences, str)
        texts = [sentences] if one_string else list(sentences)
        if not texts:
            return original_encode(texts, batch_size=batch_size, **kwargs)
        if not all(isinstance(text, str) for text in texts):
            raise TypeError('Budgeted Harrier encoding requires text strings')
        if kwargs.get('output_value', 'sentence_embedding') != 'sentence_embedding':
            raise ValueError('Budgeted evaluation requires sentence embeddings')
        prompt = kwargs.get('prompt')
        if prompt is None:
            name = kwargs.get('prompt_name') or model.default_prompt_name
            if name is not None and name not in model.prompts:
                raise ValueError(f'Unknown prompt name: {name}')
            prompt = model.prompts.get(name, '')
        lengths = []
        # CPU planning uses the actual native tokenization, including the prompt
        # and native truncation, without materializing the entire corpus at once.
        for start in range(0, len(texts), max_sentences):
            features = original_tokenize([prompt + text for text in texts[start:start + max_sentences]])
            lengths.extend(map(int, features['attention_mask'].sum(dim=1).tolist()))
            del features
        batches = plan_batches(lengths, max_sentences, max_tokens, max_attention)
        call_number += 1
        number = call_number
        identity = hashlib.sha256(json.dumps(texts, ensure_ascii=False).encode()).hexdigest()
        result = None

        def physical_batch(indices):
            nonlocal result
            padded = rounded_length(max(lengths[i] for i in indices))
            record = dict(call=number, input_count=len(texts), input_sha256=identity,
                          prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                          indices=indices, batch_size=len(indices), padded_length=padded,
                          padded_tokens=len(indices)*padded,
                          attention_cells=len(indices)*padded*padded,
                          singleton_budget_exception=(len(indices)==1 and
                              (padded>max_tokens or padded*padded>max_attention)),
                          caller_batch_size=batch_size)
            if on_cuda:
                torch.cuda.reset_peak_memory_stats(cuda_device)
            started = time.monotonic()
            failed = False
            original_text_length = getattr(model, '_text_length', None)
            if original_text_length is not None:
                # Pinned ST 3.3.1 sorts by -_text_length inside encode. Unique
                # ordinal keys keep this already planned batch in input order,
                # including stable token-length ties, without replacing forward.
                cursor = iter(range(len(indices)))
                model._text_length = lambda text: -next(cursor)
            try:
                embeddings = original_encode([texts[i] for i in indices],
                    batch_size=len(indices), show_progress_bar=False,
                    **{k:v for k,v in kwargs.items() if k!='show_progress_bar'})
            except torch.cuda.OutOfMemoryError:
                record['status'] = 'oom'
                if len(indices)==1:
                    record['singleton_oom'] = True
                    with log_path.open('a') as log:
                        log.write(json.dumps(record)+'\n')
                    raise
                failed = True
            finally:
                if original_text_length is not None:
                    model._text_length = original_text_length
            record['elapsed_seconds'] = round(time.monotonic()-started, 6)
            if on_cuda:
                record['peak_allocated_bytes'] = torch.cuda.max_memory_allocated(cuda_device)
            if not failed:
                if len(embeddings) != len(indices):
                    raise RuntimeError('Encoder returned a different number of rows')
                record['status'] = 'success'
                if isinstance(embeddings, torch.Tensor):
                    embeddings = embeddings.detach().cpu()
                if result is None:
                    if isinstance(embeddings, np.ndarray):
                        result = np.empty((len(texts), *embeddings.shape[1:]), dtype=embeddings.dtype)
                    elif isinstance(embeddings, torch.Tensor):
                        result = torch.empty((len(texts), *embeddings.shape[1:]), dtype=embeddings.dtype, device='cpu')
                    else:
                        result = [None]*len(texts)
                if isinstance(result, list):
                    for i, vector in zip(indices, embeddings):
                        result[i] = vector
                else:
                    result[indices] = embeddings
            with log_path.open('a') as log:
                log.write(json.dumps(record)+'\n')
            if failed:
                # Leave the except block before recursing so its traceback does
                # not retain the failed forward's GPU allocations.
                if on_cuda:
                    torch.cuda.empty_cache()
                middle = len(indices)//2
                physical_batch(indices[:middle])
                physical_batch(indices[middle:])

        for indices in batches:
            physical_batch(indices)
        return result[0] if one_string else result

    model.tokenize = padded_tokenize
    model.encode = encode
    return model
