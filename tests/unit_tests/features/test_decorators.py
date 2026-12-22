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
