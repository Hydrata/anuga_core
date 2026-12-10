"""Parallel_Inlet_operator tolerates a round-off negative inlet volume.

With culverts present, GPU mode (multiprocessor_mode 2) syncs device -> host
for the CPU-only operators, and the parallel inlet then measures about
-1e-15 m^3 of water at the first step. That used to fail the
'Volume of water in inlet negative!' assert. A clearly negative volume must
still fail.

Runs in one process: the factory builds a Parallel_Inlet_operator with
procs = [0] on a sequential domain.
"""

import unittest

import pytest

import anuga

try:
    import mpi4py  # noqa: F401
    from anuga.parallel.parallel_operator_factory import Inlet_operator
    from anuga.parallel.parallel_inlet_operator import Parallel_Inlet_operator
except ImportError:
    pytest.skip('mpi4py not available', allow_module_level=True)


Q = 2.0         # m^3/s
TIMESTEP = 1.0  # s


def _inlet_with_volume(volume):
    """Parallel inlet whose measured water volume is forced to ``volume``."""
    domain = anuga.rectangular_cross_domain(4, 4, len1=20.0, len2=20.0)
    domain.set_quantity('elevation', 0.0)
    domain.set_quantity('stage', 1.0)
    domain.set_store(False)

    op = Inlet_operator(domain, [[8.0, 5.0], [12.0, 5.0]], Q=Q)
    assert isinstance(op, Parallel_Inlet_operator)

    op.inlet.get_global_total_water_volume = lambda: volume
    domain.timestep = TIMESTEP
    return domain, op


class Test_parallel_inlet_roundoff(unittest.TestCase):

    def test_roundoff_negative_volume_is_clamped(self):
        domain, op = _inlet_with_volume(-6.3e-15)

        op()

        self.assertAlmostEqual(op.total_applied_volume, Q * TIMESTEP)

    def test_real_negative_volume_still_raises(self):
        domain, op = _inlet_with_volume(-1.0e-3)

        with self.assertRaises(AssertionError):
            op()


if __name__ == '__main__':
    unittest.main()
