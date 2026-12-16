import pytest

from diffusionserve.models import REGISTRY
from diffusionserve.state import Options


def test_cache_boundaries():
    with pytest.raises(ValueError):
        Options(cache="exact").validate(REGISTRY["tiny-a2d-mdlm"])
    with pytest.raises(ValueError):
        Options(cache="approximate").validate(REGISTRY["tiny-a2d-bd3lm"])
    with pytest.raises(ValueError):
        Options(refresh=0).validate(REGISTRY["tiny-a2d-mdlm"])
