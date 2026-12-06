"""A Measurement setup for one test: its channel limits for the tabs and, optionally, the drivers."""
import channel_limits as cl
import measurement_setup as ms
import sweep_variables as sv
from scanner_frame import ScannerCalibration

# The Dual-Gate matrix of the lab's sample as sweep variables (the Measurement setup's since 27 Nov 2026).
N0 = sv.Variable.define("n0", {"smu:1": 0.7111, "smu:2": 1.2889})
P0 = sv.Variable.define("p0", {"smu:1": 0.7111, "smu:2": -1.2889})


def use_setup(test, windows=None, *, differences=(), labels=None, sample_name="", data_folder="",
              guard=False, confirmed=cl.INSTRUMENTS, variables=(), magnet=None, scanner=None):
    """Apply a setup until the test ends and return its ChannelLimits. Outputs without a window
    get -1 V to +1 V, as in a new setup. guard=True makes the drivers enforce it too.
    ``variables``: its sweep variables (sweep_variables.Variable); ``magnet``: its MagnetSettings
    (the defaults when None); ``scanner``: the scanner's µm per V (scanner_frame.ScannerCalibration,
    none when None)."""
    limits = cl.ChannelLimits(windows or {}, labels or {}, differences)
    ms.apply(ms.MeasurementSetup(sample_name, data_folder, limits, sv.Variables(variables),
                                 magnet=magnet or ms.MagnetSettings(), scanner=scanner or ScannerCalibration()))
    test.addCleanup(ms.reset)
    if guard:
        cl.install(limits, confirmed)
        test.addCleanup(cl.uninstall)
    return limits


def wide_limits(**windows):
    """Every output at its instrument's full range, apart from the windows given (smu_1=(-2, 2))."""
    full = {output: (-cl.output_range(output), cl.output_range(output)) for output in cl.OUTPUTS}
    full.update({key.replace("_", ":"): window for key, window in windows.items()})
    return full
