"""The paper tests run in the environment of the number freeze: pigeonhole bands (95%, 1000 draws), relief80 population, flights cut at the departure.

    common/memguard.sh 3 uv run pytest analyses/motion/paper        (the variables are set here, before any test module imports the motion code)

Tests of the lab (uncut, 90%) outputs are marked as such and skip themselves under XC_FREEZE. Run this folder on its own: the variables are process-wide.

Bootstrap factors: the tests of the mechanics build small synthetic flight tables without take-off positions, so they run with the two-factor pigeonhole (XC_FREEZE_FACTORS=pilot,day, as the
production default is pilot,day,site); test_freeze.py tests the site factor itself (monkeypatching fz.FACTORS) and the default.
"""

import os

for key, value in (("XC_FREEZE", "1"), ("MOTION_POPULATION", "relief80"), ("MOTION_DEPARTURE", "dep3km"), ("XC_FREEZE_FACTORS", "pilot,day")):
    os.environ.setdefault(key, value)  # XC_FREEZE=0 runs the lab tests (the ones marked lab_only skip under the freeze)
