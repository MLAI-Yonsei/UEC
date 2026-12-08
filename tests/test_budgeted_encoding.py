"""Behavioral tests for the supplied token/attention batching policy."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch


SOURCE=Path(__file__).resolve().parents[1]/'exp_mteb/budgeted_encoding.py'


def implementation():
    assert SOURCE.exists(), 'Budgeted encoding is missing'
    spec=importlib.util.spec_from_file_location('budgeted_encoding',SOURCE)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_reference_182_sentences_split_into_two_91_sentence_batches():
    batches=implementation().plan_batches([48]*91+[104]*91)
    assert batches == [list(range(91)),list(range(91,182))]


def test_rounding_and_attention_limit_control_real_candidate_size():
    # 9 tokens rounds to16; 4*16^2=1024>600, halving yields2.
    batches=implementation().plan_batches([9]*4,max_tokens=1000,max_attention=600)
    assert batches == [[0,1],[2,3]]


def test_singleton_exception_stable_ties_and_original_indices():
    batches=implementation().plan_batches([100,5,5],max_tokens=16,max_attention=256)
    assert batches == [[1],[2],[0]]


class ToyEncoder:
    def __init__(self, oom_above=None):
        self.prompts={'query':'PP '}
        self.default_prompt_name=None
        self.tokenizer=type('Tokenizer',(),{'pad_token_id':0,'padding_side':'right'})()
        self.oom_above=oom_above
    def tokenize(self, texts):
        lengths=[len(s)+1 for s in texts]
        mask=torch.zeros((len(texts),max(lengths)),dtype=torch.long)
        for i,l in enumerate(lengths): mask[i,:l]=1
        return {'input_ids':mask.clone(),'attention_mask':mask}
    def encode(self,texts,*,batch_size=32,prompt_name=None,prompt=None,**kwargs):
        if self.oom_above is not None and len(texts)>self.oom_above:
            raise torch.cuda.OutOfMemoryError('simulated CUDA allocation failure')
        prefix=prompt if prompt is not None else self.prompts.get(prompt_name,'')
        features=self.tokenize([prefix+s for s in texts])
        assert features['attention_mask'].shape[1]%8==0
        assert batch_size==len(texts)
        return np.array([[ord(s[0]),len(prefix+s)] for s in texts],dtype=np.float32)


def test_actual_prompt_tokens_are_budgeted_and_outputs_restore_duplicates_and_order(tmp_path):
    model=ToyEncoder()
    implementation().install_budgeted_encoding(model,tmp_path/'batch.jsonl',max_tokens=16)
    actual=model.encode(['bbb','a','bbb','cccc'],prompt_name='query',batch_size=512)
    np.testing.assert_array_equal(actual,[[98,6],[97,4],[98,6],[99,7]])
    rows=[json.loads(s) for s in (tmp_path/'batch.jsonl').read_text().splitlines()]
    assert sum(r['batch_size'] for r in rows if r['status']=='success')==4
    assert all(r['batch_size']*r['padded_length']<=16 for r in rows if r['status']=='success')


def test_oom_retries_halves_without_omitting_or_reordering_inputs(tmp_path):
    model=ToyEncoder(oom_above=2)
    implementation().install_budgeted_encoding(model,tmp_path/'batch.jsonl')
    actual=model.encode(['ddd','a','cc','bbb'],batch_size=512)
    np.testing.assert_array_equal(actual,[[100,3],[97,1],[99,2],[98,3]])
    rows=[json.loads(s) for s in (tmp_path/'batch.jsonl').read_text().splitlines()]
    assert [r['batch_size'] for r in rows if r['status']=='oom']==[4]
    assert [r['batch_size'] for r in rows if r['status']=='success']==[2,2]


def test_singleton_oom_is_reported_instead_of_an_infinite_retry(tmp_path):
    model=ToyEncoder(oom_above=0)
    implementation().install_budgeted_encoding(model,tmp_path/'batch.jsonl')
    with pytest.raises(torch.cuda.OutOfMemoryError): model.encode(['a'])


def native_toy_model():
    from sentence_transformers import SentenceTransformer
    class Features(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale=torch.nn.Parameter(torch.ones(()))
            self.tokenizer=type('Tokenizer',(),{'pad_token_id':0,'padding_side':'right'})()
            self.forward_order=[]
        def tokenize(self,texts):
            info={'loooooong':(1,6),'s':(2,2),'sameA':(3,3),'sameB':(4,3)}
            values=[info[t] for t in texts]
            ids=torch.zeros((len(texts),max(n for _,n in values)),dtype=torch.long)
            mask=torch.zeros_like(ids)
            for i,(value,n) in enumerate(values): ids[i,:n]=value; mask[i,:n]=1
            return {'input_ids':ids,'attention_mask':mask}
        def forward(self,features):
            ids=features['input_ids'][:,0]
            self.forward_order.append(ids.detach().cpu().tolist())
            features['sentence_embedding']=torch.stack([ids,features['attention_mask'].sum(1)],dim=1).float()*self.scale
            return features
        def get_sentence_embedding_dimension(self): return 2
    return SentenceTransformer(modules=[Features()])


def test_real_native_forward_uses_stable_token_order_instead_of_character_resort(tmp_path):
    model=native_toy_model()
    implementation().install_budgeted_encoding(model,tmp_path/'batches.jsonl')
    actual=model.encode(['loooooong','s','sameA','sameB'])
    assert model[0].forward_order==[[2,3,4,1]]
    np.testing.assert_array_equal(actual,[[1,6],[2,2],[3,3],[4,3]])


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA allocation contract is verified separately on the free pilot GPU')
def test_retrieval_tensor_batches_are_assembled_on_cpu(tmp_path):
    model=native_toy_model().cuda()
    implementation().install_budgeted_encoding(model,tmp_path/'batches.jsonl')
    actual=model.encode(['loooooong','s','sameA','sameB'],convert_to_tensor=True)
    assert actual.device.type=='cpu'
    np.testing.assert_array_equal(actual.numpy(),[[1,6],[2,2],[3,3],[4,3]])
