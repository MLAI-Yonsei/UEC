import importlib.util
from pathlib import Path

import numpy as np
import pytest


SOURCE=Path(__file__).resolve().parents[1]/'exp_mteb/datasets_numpy_compat.py'


def implementation():
    assert SOURCE.exists(), 'Scoped datasets/NumPy compatibility handling is missing'
    spec=importlib.util.spec_from_file_location('datasets_numpy_compat',SOURCE)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def test_native_stratified_rows_and_seed_are_preserved_without_global_numpy_patch():
    from datasets import ClassLabel, Dataset, Features, Value
    from datasets.utils.stratify import stratified_shuffle_split_generate_indices
    labels=[0,1]*6
    ds=Dataset.from_dict({'id':list(range(12)),'label':labels},features=Features(
        {'id':Value('int64'),'label':ClassLabel(names=['dismissal','approval'])}))
    expected_train,expected_test=next(stratified_shuffle_split_generate_indices(
        np.asarray(labels),6,6,rng=np.random.default_rng(42)))
    with implementation().allow_dataset_array_copy() as audit:
        actual=ds.train_test_split(test_size=6,seed=42,stratify_by_column='label',load_from_cache_file=False)
        assert actual['train']['id']==expected_train.tolist()
        assert actual['test']['id']==expected_test.tolist()
        assert ds.with_format('numpy')['label'].tolist()==labels
        with pytest.raises(ValueError): np.array([0,1],copy=False)
        assert audit['copy_false_relaxed']>0
    with pytest.raises(ValueError): ds.with_format('numpy')['label']


def test_dataset_formatter_is_restored_after_error():
    from datasets import Dataset
    ds=Dataset.from_dict({'x':[1,2]})
    with pytest.raises(RuntimeError,match='stop'):
        with implementation().allow_dataset_array_copy():
            assert ds.with_format('numpy')['x'].tolist()==[1,2]
            raise RuntimeError('stop')
    with pytest.raises(ValueError): ds.with_format('numpy')['x']
