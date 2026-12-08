"""Scope NumPy 1.x copy=False compatibility to datasets 2.19 formatting."""
from contextlib import contextmanager
import importlib


@contextmanager
def allow_dataset_array_copy():
    """Allow a required copy without changing arrays, sampling, or global NumPy.

    datasets 2.19 converts Arrow columns to a Python list and passes copy=False
    to np.array. NumPy 1.x allowed a copy there; NumPy 2 requires copy=None for
    that behavior. Only this formatter's NumPy reference is replaced temporarily.
    """
    formatting=importlib.import_module('datasets.formatting.formatting')
    original=formatting.np
    audit={'copy_false_relaxed':0,'numpy_version':original.__version__,
           'scope':'datasets.formatting.formatting only; global numpy unchanged'}
    class FormatterNumpy:
        def __getattr__(self,name): return getattr(original,name)
        def array(self,*args,**kwargs):
            if int(original.__version__.split('.')[0])>=2 and kwargs.get('copy') is False:
                kwargs['copy']=None
                audit['copy_false_relaxed']+=1
            return original.array(*args,**kwargs)
    formatting.np=FormatterNumpy()
    try:
        yield audit
    finally:
        formatting.np=original
