#  Copyright (c) 2024 zfit
import pytest

import zfit

# Both tests count how often the function body is *traced*; with graph mode off
# (ZFIT_DO_JIT=0) nothing is traced, so the counters stay at their eager values.
pytestmark = pytest.mark.skipif(
    zfit.run.get_graph_mode() is False,
    reason="DoNotCompile/force_eager only have an effect when graph mode is on.",
)


def test_donotjit():
    from zfit import z
    import zfit.z.numpy as znp
    nraises = 0

    @z.function()
    def jittedfunc(x):
        if not zfit.run.executing_eagerly():
            nonlocal nraises
            nraises += 1
            assert nraises == 1
            raise z.DoNotCompile
        else:
            _ = bool(x > 0)  # sanity check, this will raise an error if it's compiled!
            return x ** 2

    assert jittedfunc(znp.array(2)) == 2 ** 2
    assert nraises == 1

def test_donotjit_decorated():
    from zfit import z
    import zfit.z.numpy as znp
    nraises = 0

    @z.function(force_eager=True)
    def nonjitfunc(x):
        assert zfit.run.executing_eagerly()
        return x ** 3


    @z.function()
    def jittedfunc(x):
        nonlocal nraises
        nraises += 1
        return nonjitfunc(x)

    assert jittedfunc(znp.array(2)) == 2 ** 3
    assert nraises == 2
    assert jittedfunc(znp.array(4)) == 4 ** 3
    assert nraises == 3  # it has learnt that it should not jit
