import inspect
from types import SimpleNamespace

import pytest

from eegdash.features.decorators import channel_pairer_undirected, wraps


def test_bivariate_feature():
    """Test bivariate_feature creates BivariateFeature (not directed)."""
    from eegdash.features.decorators import bivariate_feature
    from eegdash.features.kinds import BivariateFeature

    def test_func(x, y):
        return x + y

    # Apply decorator with directed=False (line 132)
    decorated = bivariate_feature(test_func)

    # Check that the function has been decorated
    assert hasattr(decorated, "feature_kind")
    assert isinstance(decorated.feature_kind, BivariateFeature)


def test_feature_predecessor_empty():
    """Test FeaturePredecessor with no args."""
    from eegdash.features.decorators import feature_predecessor
    from eegdash.features.output_types import SignalOutputType

    @feature_predecessor()
    def my_func(x):
        return x

    from eegdash.features.base_utils import get_underlying_func

    assert get_underlying_func(my_func).parent_extractor_type == [SignalOutputType]


def test_feature_kind_decorator():
    """Test FeatureKind decorator."""
    from eegdash.features.decorators import feature_kind
    from eegdash.features.kinds import UnivariateFeature

    kind_instance = UnivariateFeature()

    @feature_kind(kind_instance)
    def my_feature(x):
        return x

    from eegdash.features.base_utils import get_underlying_func

    assert get_underlying_func(my_feature).feature_kind is kind_instance


def test_wraps_copies_metadata_from_underlying_function():
    """``wraps`` copies from the unwrapped function but keeps ``__wrapped__``."""
    import inspect
    from functools import partial

    from eegdash.features.decorators import univariate_feature, wraps

    @univariate_feature
    def feat(x, /, k=1):
        """Doc."""
        return x

    p = partial(feat, k=2)

    @wraps(p)
    def wrapper(*args, **kwargs):
        return p(*args, **kwargs)

    assert wrapper.__name__ == "feat" and wrapper.__doc__ == "Doc."
    assert wrapper.feature_kind is feat.feature_kind
    assert wrapper.__wrapped__ is p
    assert str(inspect.signature(wrapper)) == "(x, /, k=1)"


def test_preprocessor_output_type_rejects_non_concrete_output_types():
    """Only concrete BasePreprocessorOutputType subclasses are accepted."""
    import pytest

    from eegdash.features.decorators import preprocessor_output_type
    from eegdash.features.output_types import BasePreprocessorOutputType

    for bad in (int, BasePreprocessorOutputType, "signal"):
        with pytest.raises(ValueError, match="concrete subclass"):
            preprocessor_output_type(bad)


@pytest.mark.parametrize(
    ("func", "expected_params"),
    [
        (lambda x, _metadata: x, ["x", "_metadata", "pairs"]),
        (lambda x, _metadata, *args: x, ["x", "_metadata", "args", "pairs"]),
        (
            lambda pairs, x, *, _metadata: x,
            ["x", "_metadata", "pairs"],
        ),
        (
            lambda x, /, *, _metadata, eps=1e-15: x,
            ["x", "_metadata", "eps", "pairs"],
        ),
        (
            lambda x, /, *, _metadata, **kwargs: x,
            ["x", "_metadata", "pairs", "kwargs"],
        ),
    ],
)
def test_channel_pairer_signature_insertion(func, expected_params):
    """channel_pairer inserts keyword-only pairs without corrupting parameter order."""
    decorated = channel_pairer_undirected(func)
    sig = inspect.signature(decorated)
    assert list(sig.parameters) == expected_params
    assert sig.parameters["pairs"].kind is inspect.Parameter.KEYWORD_ONLY


def _sample_mixed(x, /, y, z=1, **kwargs):
    return x, y, z, kwargs


def _sample_empty():
    return None


def _sample_spectral(x, /, *, f_min, f_max, **kwargs):
    return x, f_min, f_max


def test_wraps_add_params_mixed_kinds_and_var_keyword():
    """wraps(new_args=...) places pos-only, pos-or-kw, and kw-only before **kwargs."""
    new_args = [
        {"signature": inspect.Parameter("p", inspect.Parameter.POSITIONAL_ONLY)},
        {
            "signature": inspect.Parameter(
                "req", inspect.Parameter.POSITIONAL_OR_KEYWORD
            )
        },
        {
            "signature": inspect.Parameter(
                "a", inspect.Parameter.POSITIONAL_OR_KEYWORD, default=2
            )
        },
        {
            "signature": inspect.Parameter(
                "k", inspect.Parameter.KEYWORD_ONLY, default=None
            )
        },
    ]
    wrapper = wraps(_sample_mixed, new_args=new_args)(
        lambda *args, **kwargs: _sample_mixed(*args, **kwargs)
    )
    sig = inspect.signature(wrapper)
    assert list(sig.parameters) == ["x", "p", "y", "req", "z", "a", "k", "kwargs"]
    assert sig.parameters["p"].kind is inspect.Parameter.POSITIONAL_ONLY
    assert sig.parameters["req"].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
    assert sig.parameters["a"].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
    assert sig.parameters["k"].kind is inspect.Parameter.KEYWORD_ONLY
    assert sig.parameters["kwargs"].kind is inspect.Parameter.VAR_KEYWORD


def test_wraps_add_params_empty_signature_and_same_kind_replacement():
    """wraps(new_args=...) preserves order on empty signatures and replaces in place."""
    new_args = [
        {
            "signature": inspect.Parameter(
                "first", inspect.Parameter.KEYWORD_ONLY, default=1
            )
        },
        {
            "signature": inspect.Parameter(
                "second", inspect.Parameter.KEYWORD_ONLY, default=2
            )
        },
    ]
    wrapper = wraps(_sample_empty, new_args=new_args)(
        lambda *args, **kwargs: _sample_empty()
    )
    assert list(inspect.signature(wrapper).parameters) == ["first", "second"]

    replaced = wraps(
        _sample_spectral,
        new_args=[
            {
                "signature": inspect.Parameter(
                    "f_min", inspect.Parameter.KEYWORD_ONLY, default=None
                )
            }
        ],
    )(lambda *args, **kwargs: _sample_spectral(*args, **kwargs))
    sig = inspect.signature(replaced)
    assert list(sig.parameters) == ["x", "f_min", "f_max", "kwargs"]
    assert sig.parameters["f_min"].default is None


def test_wraps_add_params_variadic_insertion():
    """wraps(new_args=...) inserts VAR_POSITIONAL and VAR_KEYWORD in valid order."""
    with_kw = wraps(
        lambda x: x,
        new_args=[
            {"signature": inspect.Parameter("kwargs", inspect.Parameter.VAR_KEYWORD)}
        ],
    )(lambda *args, **kwargs: None)
    sig_kw = inspect.signature(with_kw)
    assert list(sig_kw.parameters) == ["x", "kwargs"]
    assert sig_kw.parameters["kwargs"].kind is inspect.Parameter.VAR_KEYWORD

    with_both = wraps(
        lambda x, *, k=1: (x, k),
        new_args=[
            {"signature": inspect.Parameter("args", inspect.Parameter.VAR_POSITIONAL)},
            {"signature": inspect.Parameter("kwargs", inspect.Parameter.VAR_KEYWORD)},
        ],
    )(lambda *args, **kwargs: None)
    sig_both = inspect.signature(with_both)
    assert list(sig_both.parameters) == ["x", "args", "k", "kwargs"]
    assert sig_both.parameters["args"].kind is inspect.Parameter.VAR_POSITIONAL
    assert sig_both.parameters["kwargs"].kind is inspect.Parameter.VAR_KEYWORD


@pytest.mark.parametrize(
    ("func", "kind", "match"),
    [
        (
            lambda x, *args: x,
            inspect.Parameter.VAR_POSITIONAL,
            "multiple VAR_POSITIONAL",
        ),
        (
            lambda x, **kwargs: x,
            inspect.Parameter.VAR_KEYWORD,
            "multiple VAR_KEYWORD",
        ),
    ],
)
def test_wraps_add_params_rejects_duplicate_variadic(func, kind, match):
    """wraps(new_args=...) rejects adding a second *args or **kwargs parameter."""
    with pytest.raises(ValueError, match=match):
        wraps(func, new_args=[{"signature": inspect.Parameter("extra", kind)}])(
            lambda *args, **kwargs: None
        )


def test_wraps_add_params_rejects_unsupported_kind():
    """wraps(new_args=...) raises ValueError instead of silently dropping bad kinds."""
    with pytest.raises(ValueError, match="Unsupported parameter kind"):
        wraps(
            lambda x: x,
            new_args=[{"signature": SimpleNamespace(name="bad", kind="invalid")}],
        )(lambda *args, **kwargs: None)
