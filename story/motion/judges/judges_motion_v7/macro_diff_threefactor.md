# Macro changes after the three-factor freeze (pilot x day x site, 1000 draws, 95%)

Old: the story/motion_numbers.tex of the two-factor run (commit c6173ab)
New: story/motion_numbers.tex

2127 macros (value + Lo/Hi counted once); changed: 1055; added: 65; removed: 0; band-vs-0/1 crossings: 79.
Flags test whether the 95% band contains 0 or 1 (own scale of the macro; percent macros are on 0-100, so only 0 is meaningful there). The null value of a specific test must be judged from the macro name.

## Summary

- Point estimates are unchanged except 18 macros (LegPowerShare*, MirrorFraction*, DetSensOrder*, DetSensAirRatioBandMin); the change is in the bands.
- Of 1295 macros with a band, none got narrower; the median band is 1.75 times wider (third factor: take-off site, 95% instead of the old level).
- 65 macros are new (AirCal*: calibrated air-frame k* per terrain, rates and ratios; ThermalReuse* once the corridor null is in; see below).
- The flagged table lists every macro whose band changed in whether it contains 0 or 1 (79); all are band-now-includes (no band now excludes one). Whether 0 or 1 is the null depends on the macro (differences: 0; ratios and exponents of a rate: 1; correlations: 0).

## Band now differs in containing 0 or 1

| macro | old | new | flag |
|---|---|---|---|
| AlphaAbsBtwNineThreeFiveZeroLM | 0.175 [0.048, 0.288] | 0.175 [-0.038, 0.341] | band now includes 0 |
| AlphaBtwLagHM | -0.161 [-0.261, -0.069] | -0.161 [-0.363, 0.014] | band now includes 0 |
| AlphaBtwNineThreeFiveZeroLM | 0.175 [0.056, 0.279] | 0.175 [-0.044, 0.339] | band now includes 0 |
| AlphaFlightNineThreeFiveZeroPyr | 0.311 [0.168, 0.428] | 0.311 [-0.057, 0.556] | band now includes 0 |
| CPooledSixZeroKmPyr | -0.09 [-0.14, -0.05] | -0.09 [-0.22, 0.01] | band now includes 0 |
| CPooledThreeZeroKmAlps | -0.05 [-0.06, -0.04] | -0.05 [-0.1, 0.01] | band now includes 0 |
| CPooledThreeZeroKmHM | -0.06 [-0.07, -0.05] | -0.06 [-0.1, 0.0] | band now includes 0 |
| CfdOpenNotOpenLL | 2.0 [2.0, 3.0] | 2.0 [1.0, 3.0] | band now includes 1 |
| CrossTenDataOpenLM | -0.48 [-0.72, -0.18] | -0.48 [-0.82, 0.01] | band now includes 0 |
| CrossTenDiffAllLL | -0.27 [-0.52, -0.02] | -0.27 [-0.66, 0.11] | band now includes 0 |
| CrossTenNullAllLL | -0.25 [-0.44, -0.05] | -0.25 [-0.53, 0.05] | band now includes 0 |
| DetSensRateAirWSixZeroZeroZeroTOneTwoZeroLL | 1.14 [1.02, 1.25] | 1.14 [0.95, 1.33] | band now includes 1 |
| DetSensRateAirWThreeZeroZeroZeroTOneFourZeroLL | 1.2 [1.05, 1.34] | 1.2 [1.0, 1.43] | band now includes 1 |
| DetSensRateGroundWThreeZeroZeroZeroTOneFourZeroLM | 0.76 [0.66, 0.87] | 0.76 [0.54, 1.03] | band now includes 1 |
| DetSensRateGroundWThreeZeroZeroZeroTOneZeroZeroLM | 1.3 [1.16, 1.45] | 1.3 [0.97, 1.67] | band now includes 1 |
| LegCVAllLM | 0.94 [0.91, 0.98] | 0.94 [0.86, 1.05] | band now includes 1 |
| LegCVBtwHM | 1.07 [1.04, 1.1] | 1.07 [0.96, 1.16] | band now includes 1 |
| LegCVBtwLM | 0.87 [0.82, 0.93] | 0.87 [0.78, 1.0] | band now includes 1 |
| LegCVOpenLL | 1.62 [1.17, 1.92] | 1.62 [0.95, 2.02] | band now includes 1 |
| LegCorrLagOneAllLL | 0.19 [0.03, 0.33] | 0.19 [-0.04, 0.39] | band now includes 0 |
| LegCorrLagOneRetLL | 0.23 [0.05, 0.39] | 0.23 [-0.03, 0.44] | band now includes 0 |
| LegCorrLagTwoAllHM | -0.04 [-0.06, -0.01] | -0.04 [-0.09, 0.03] | band now includes 0 |
| LegCorrOutBackAllLL | 0.19 [0.04, 0.32] | 0.19 [-0.02, 0.38] | band now includes 0 |
| LegCorrOutBackOpenHM | 0.06 [0.01, 0.11] | 0.06 [-0.05, 0.18] | band now includes 0 |
| LegCorrPearsonLagTwoAllHM | 0.063 [0.031, 0.099] | 0.063 [-0.006, 0.143] | band now includes 0 |
| LegCorrPearsonLagTwoAllLM | 0.129 [0.03, 0.227] | 0.129 [-0.046, 0.249] | band now includes 0 |
| LegCorrPearsonLagTwoOpenHM | 0.105 [0.006, 0.237] | 0.105 [-0.033, 0.304] | band now includes 0 |
| RadAlphaNineThreeFiveZeroOneZeroKmRetLM | 0.13 [0.02, 0.21] | 0.13 [-0.16, 0.25] | band now includes 0 |
| RadAlphaNineThreeFiveZeroThreeKmRetLM | -0.13 [-0.26, -0.03] | -0.13 [-0.51, 0.01] | band now includes 0 |
| RadRateTbFiveKmOpenLM | 0.81 [0.66, 0.97] | 0.81 [0.54, 1.21] | band now includes 1 |
| RangeSlopeDTauRetLL | 0.31 [0.07, 0.66] | 0.31 [-0.02, 0.74] | band now includes 0 |
| RangeSlopeRTauOpenLM | 1.04 [1.02, 1.06] | 1.04 [1.0, 1.07] | band now includes 1 |
| RangeSlopeRTauRetLL | 0.88 [0.77, 0.99] | 0.88 [0.63, 1.02] | band now includes 1 |
| RateTbWholeLL | 0.78 [0.67, 0.91] | 0.78 [0.53, 1.07] | band now includes 1 |
| ReachMedianHOneZeroKmOpenHM | 0.9 [0.9, 0.9] | 0.9 [0.8, 1.0] | band now includes 1 |
| ReachShareFiveZeroKmRetLM | 0.02 [0.01, 0.03] | 0.02 [0.0, 0.03] | band now includes 0 |
| ReachShareOneZeroKmOpenLL | 0.99 [0.99, 0.99] | 0.99 [0.98, 1.0] | band now includes 1 |
| RetraceOneDiffAllLM | 0.07 [0.04, 0.1] | 0.07 [0.0, 0.12] | band now includes 0 |
| RetraceOneDiffAllPyr | 0.06 [0.02, 0.1] | 0.06 [0.0, 0.16] | band now includes 0 |
| RetraceOneDiffRetLL | -0.12 [-0.24, -0.01] | -0.12 [-0.29, 0.06] | band now includes 0 |
| RetraceOneDiffRetLM | 0.09 [0.05, 0.12] | 0.09 [-0.01, 0.15] | band now includes 0 |
| RetraceOneDiffRetPyr | 0.08 [0.03, 0.12] | 0.08 [0.0, 0.18] | band now includes 0 |
| RetraceSliceFifteenTwentyLL | -0.12 [-0.22, -0.01] | -0.12 [-0.3, 0.04] | band now includes 0 |
| RetraceSliceTenFifteenLM | 0.07 [0.03, 0.11] | 0.07 [-0.01, 0.14] | band now includes 0 |
| RetraceSliceTenFifteenPyr | 0.07 [0.01, 0.13] | 0.07 [-0.03, 0.21] | band now includes 0 |
| RetraceSliceZeroFiveLM | 0.05 [0.03, 0.08] | 0.05 [-0.03, 0.11] | band now includes 0 |
| RetraceSliceZeroFivePyr | 0.06 [0.02, 0.09] | 0.06 [0.0, 0.13] | band now includes 0 |
| RetraceThreeDataOpenPyr | 0.83 [0.65, 0.96] | 0.83 [0.57, 1.0] | band now includes 1 |
| RetraceThreeDiffOpenAlps | 0.06 [0.01, 0.12] | 0.06 [-0.03, 0.15] | band now includes 0 |
| RetraceThreeDiffOpenPyr | 0.22 [0.03, 0.38] | 0.22 [-0.07, 0.45] | band now includes 0 |
| RolledFactOwnOneZeroZeroZeroLL | 0.0011 [0.0002, 0.0021] | 0.0011 [-0.0003, 0.0029] | band now includes 0 |
| ShareOpenLandThreeKmLM | 0.09 [0.01, 0.22] | 0.09 [0.0, 0.39] | band now includes 0 |
| ShareRuleAbsBtwLL | 1.9 [1.4, 2.5] | 1.9 [1.0, 3.0] | band now includes 1 |
| TermBtwTopologyNineThreeFiveZeroHM | 1.104 [1.022, 1.199] | 1.104 [0.844, 1.584] | band now includes 1 |
| TermBtwTotalLnNineThreeFiveZeroHM | 1.103 [1.024, 1.193] | 1.103 [0.868, 1.552] | band now includes 1 |
| TermFactorizationNineThreeFiveZeroLL | 0.001 [0.001, 0.002] | 0.001 [0.0, 0.002] | band now includes 0 |
| TermOpenFactorizationNineThreeFiveZeroLM | 0.003 [0.001, 0.005] | 0.003 [-0.001, 0.007] | band now includes 0 |
| TermOpenIntermittencyNineThreeFiveZeroLM | 0.007 [0.002, 0.012] | 0.007 [-0.002, 0.014] | band now includes 0 |
| TermTopologyNineThreeFiveZeroHM | 1.092 [1.027, 1.164] | 1.092 [0.821, 1.345] | band now includes 1 |
| TermTotalLnNineThreeFiveZeroHM | 1.094 [1.03, 1.166] | 1.094 [0.831, 1.35] | band now includes 1 |
| ThermalOtherDayLL | 3.9 [1.3, 9.1] | 3.9 [0.7, 16.4] | band now includes 1 |
| ThermalOwnMinusOtherDayLM | 1.9 [0.7, 3.0] | 1.9 [-0.3, 3.6] | band now includes 0 |
| ThermalOwnMinusSameDayInAlps | 0.0 [-0.9, 0.9] | 0.0 [-1.5, 1.3] | band now includes 1 |
| ThermalOwnMinusSameDayInLM | -4.0 [-6.8, -1.0] | -4.0 [-11.1, 0.7] | band now includes 0 |
| ThermalOwnMinusSameDayLM | -2.3 [-3.7, -0.8] | -2.3 [-5.7, 0.0] | band now includes 0 |
| ThermalRotatedLL | 3.6 [0.5, 9.0] | 3.6 [0.0, 13.0] | band now includes 0 |
| ThermalSameDayInLL | 38.3 [14.3, 54.0] | 38.3 [0.0, 60.0] | band now includes 0; band now includes 1 |
| ThermalSameDayLL | 11.0 [2.1, 21.1] | 11.0 [0.0, 24.1] | band now includes 0; band now includes 1 |
| VCrossTenNullAllLL | -0.25 [-0.44, -0.05] | -0.25 [-0.53, 0.05] | band now includes 0 |
| VRetraceOneDiffAllLM | 0.07 [0.04, 0.1] | 0.07 [0.0, 0.12] | band now includes 0 |
| VRetraceOneDiffAllPyr | 0.06 [0.02, 0.1] | 0.06 [0.0, 0.16] | band now includes 0 |
| VRetraceOneDiffRetLL | -0.12 [-0.24, -0.01] | -0.12 [-0.29, 0.06] | band now includes 0 |
| VRetraceOneDiffRetLM | 0.09 [0.05, 0.12] | 0.09 [-0.01, 0.15] | band now includes 0 |
| VRetraceOneDiffRetPyr | 0.08 [0.03, 0.12] | 0.08 [0.0, 0.18] | band now includes 0 |
| WindGThreeLM | 0.69 [0.51, 0.89] | 0.69 [0.4, 1.03] | band now includes 1 |
| WindGroundThreeLM | 0.69 [0.51, 0.89] | 0.69 [0.4, 1.03] | band now includes 1 |
| WindNoiseCalmLL | 1.92 [1.2, 2.82] | 1.92 [0.83, 3.57] | band now includes 1 |
| WindScaleRateDownLL | 0.84 [0.72, 0.97] | 0.84 [0.67, 1.05] | band now includes 1 |
| WindScaleRatioUpHM | 0.9 [0.83, 0.97] | 0.9 [0.77, 1.06] | band now includes 1 |

## All other changes

| macro | old | new |
|---|---|---|
| AlphaAbsBtwNineThreeFiveZeroHM | 0.333 [0.304, 0.362] | 0.333 [0.206, 0.414] |
| AlphaAbsOpenNineThreeFiveZeroHM | 0.843 [0.826, 0.856] | 0.843 [0.803, 0.869] |
| AlphaAbsOpenNineThreeFiveZeroLL | 0.981 [0.977, 0.984] | 0.981 [0.975, 0.986] |
| AlphaAbsOpenNineThreeFiveZeroLM | 0.93 [0.915, 0.943] | 0.93 [0.902, 0.954] |
| AlphaAbsRetNineThreeFiveZeroHM | 0.156 [0.125, 0.184] | 0.156 [0.058, 0.243] |
| AlphaAbsRetNineThreeFiveZeroLM | -0.17 [-0.257, -0.099] | -0.17 [-0.424, -0.058] |
| AlphaBtwLagLL | 0.439 [0.312, 0.555] | 0.439 [0.249, 0.584] |
| AlphaBtwLagLM | 0.123 [-0.031, 0.252] | 0.123 [-0.144, 0.323] |
| AlphaBtwNineThreeFiveZeroHM | 0.332 [0.303, 0.359] | 0.332 [0.212, 0.42] |
| AlphaBtwOneZeroZeroZeroHM | 0.759 [0.753, 0.765] | 0.759 [0.734, 0.781] |
| AlphaBtwOneZeroZeroZeroLL | 0.734 [0.694, 0.774] | 0.734 [0.662, 0.792] |
| AlphaBtwOneZeroZeroZeroLM | 0.739 [0.725, 0.752] | 0.739 [0.713, 0.764] |
| AlphaBtwSixZeroHM | 0.918 [0.916, 0.92] | 0.918 [0.913, 0.923] |
| AlphaBtwSixZeroLL | 0.916 [0.904, 0.925] | 0.916 [0.899, 0.929] |
| AlphaBtwSixZeroLM | 0.916 [0.913, 0.92] | 0.916 [0.91, 0.922] |
| AlphaBtwTwoSevenSixZeroHM | 0.62 [0.61, 0.63] | 0.62 [0.57, 0.67] |
| AlphaBtwTwoSevenSixZeroLL | 0.63 [0.55, 0.69] | 0.63 [0.5, 0.72] |
| AlphaBtwTwoSevenSixZeroLM | 0.59 [0.56, 0.62] | 0.59 [0.52, 0.65] |
| AlphaChainedNineThreeFiveZeroHM | 0.335 [0.312, 0.357] | 0.335 [0.259, 0.436] |
| AlphaChainedNineThreeFiveZeroLL | 0.975 [0.97, 0.98] | 0.975 [0.965, 0.982] |
| AlphaChainedNineThreeFiveZeroLM | 0.656 [0.582, 0.716] | 0.656 [0.457, 0.816] |
| AlphaClockLagHM | 0.984 [0.979, 0.989] | 0.984 [0.974, 0.994] |
| AlphaClockLagLL | 0.994 [0.988, 1.0] | 0.994 [0.985, 1.003] |
| AlphaClockLagLM | 1.001 [0.991, 1.01] | 1.001 [0.976, 1.018] |
| AlphaClockNineThreeFiveZeroHM | 0.994 [0.993, 0.994] | 0.994 [0.992, 0.996] |
| AlphaClockNineThreeFiveZeroLL | 0.996 [0.994, 0.999] | 0.996 [0.993, 0.999] |
| AlphaClockNineThreeFiveZeroLM | 0.997 [0.994, 1.0] | 0.997 [0.992, 1.002] |
| AlphaClockOneZeroZeroZeroHM | 0.96 [0.959, 0.961] | 0.96 [0.957, 0.963] |
| AlphaClockOneZeroZeroZeroLL | 0.968 [0.966, 0.97] | 0.968 [0.965, 0.971] |
| AlphaClockOneZeroZeroZeroLM | 0.96 [0.959, 0.962] | 0.96 [0.959, 0.963] |
| AlphaClockSixZeroHM | 0.981 [0.98, 0.981] | 0.981 [0.979, 0.982] |
| AlphaClockSixZeroLM | 0.982 [0.981, 0.982] | 0.982 [0.98, 0.983] |
| AlphaFlightLagHM | -0.493 [-0.711, -0.265] | -0.493 [-0.863, -0.083] |
| AlphaFlightLagLL | 0.976 [0.967, 0.984] | 0.976 [0.963, 0.986] |
| AlphaFlightLagLM | 0.615 [0.404, 0.744] | 0.615 [0.16, 0.855] |
| AlphaFlightNineThreeFiveZeroAlps | 0.336 [0.313, 0.359] | 0.336 [0.251, 0.432] |
| AlphaFlightNineThreeFiveZeroHM | 0.335 [0.312, 0.357] | 0.335 [0.259, 0.436] |
| AlphaFlightNineThreeFiveZeroLL | 0.975 [0.97, 0.98] | 0.975 [0.965, 0.982] |
| AlphaFlightNineThreeFiveZeroLM | 0.656 [0.582, 0.716] | 0.656 [0.457, 0.816] |
| AlphaFlightOneZeroZeroZeroAlps | 0.815 [0.811, 0.819] | 0.815 [0.798, 0.831] |
| AlphaFlightOneZeroZeroZeroHM | 0.809 [0.806, 0.813] | 0.809 [0.789, 0.824] |
| AlphaFlightOneZeroZeroZeroLL | 0.943 [0.939, 0.946] | 0.943 [0.935, 0.949] |
| AlphaFlightOneZeroZeroZeroLM | 0.852 [0.846, 0.858] | 0.852 [0.833, 0.87] |
| AlphaFlightOneZeroZeroZeroPyr | 0.734 [0.72, 0.746] | 0.734 [0.706, 0.778] |
| AlphaFlightSixZeroAlps | 0.929 [0.928, 0.931] | 0.929 [0.925, 0.934] |
| AlphaFlightSixZeroHM | 0.928 [0.927, 0.93] | 0.928 [0.924, 0.932] |
| AlphaFlightSixZeroLL | 0.954 [0.951, 0.956] | 0.954 [0.949, 0.957] |
| AlphaFlightSixZeroLM | 0.933 [0.931, 0.935] | 0.933 [0.929, 0.937] |
| AlphaFlightSixZeroPyr | 0.916 [0.911, 0.92] | 0.916 [0.905, 0.929] |
| AlphaOpenLagHM | 0.863 [0.826, 0.891] | 0.863 [0.773, 0.911] |
| AlphaOpenLagLL | 0.979 [0.971, 0.986] | 0.979 [0.966, 0.99] |
| AlphaOpenLagLM | 0.929 [0.903, 0.95] | 0.929 [0.887, 0.969] |
| AlphaOpenNineThreeFiveZeroHM | 0.843 [0.827, 0.856] | 0.843 [0.801, 0.871] |
| AlphaOpenNineThreeFiveZeroLL | 0.981 [0.977, 0.984] | 0.981 [0.975, 0.986] |
| AlphaOpenNineThreeFiveZeroLM | 0.93 [0.915, 0.943] | 0.93 [0.903, 0.955] |
| AlphaOpenOneZeroZeroZeroHM | 0.85 [0.846, 0.855] | 0.85 [0.838, 0.863] |
| AlphaOpenOneZeroZeroZeroLL | 0.949 [0.947, 0.952] | 0.949 [0.944, 0.954] |
| AlphaOpenOneZeroZeroZeroLM | 0.908 [0.904, 0.912] | 0.908 [0.899, 0.916] |
| AlphaOpenSixZeroHM | 0.928 [0.926, 0.931] | 0.928 [0.923, 0.934] |
| AlphaOpenSixZeroLL | 0.956 [0.954, 0.958] | 0.956 [0.953, 0.959] |
| AlphaOpenSixZeroLM | 0.942 [0.94, 0.945] | 0.942 [0.938, 0.946] |
| AlphaOpenTwoSevenSixZeroHM | 0.86 [0.85, 0.86] | 0.86 [0.84, 0.87] |
| AlphaOpenTwoSevenSixZeroLL | 0.98 [0.98, 0.98] | 0.98 [0.97, 0.98] |
| AlphaOpenTwoSevenSixZeroLM | 0.93 [0.92, 0.93] | 0.93 [0.92, 0.94] |
| AlphaOutwardBtwTwoSevenSixZeroHM | 0.83 [0.82, 0.84] | 0.83 [0.8, 0.86] |
| AlphaOutwardBtwTwoSevenSixZeroLL | 0.89 [0.84, 0.92] | 0.89 [0.82, 0.94] |
| AlphaOutwardBtwTwoSevenSixZeroLM | 0.85 [0.83, 0.87] | 0.85 [0.81, 0.89] |
| AlphaOutwardOpenTwoSevenSixZeroHM | 0.88 [0.87, 0.89] | 0.88 [0.86, 0.9] |
| AlphaOutwardOpenTwoSevenSixZeroLL | 0.98 [0.98, 0.98] | 0.98 [0.97, 0.98] |
| AlphaOutwardOpenTwoSevenSixZeroLM | 0.93 [0.92, 0.94] | 0.93 [0.92, 0.95] |
| AlphaOutwardRetTwoSevenSixZeroHM | 0.87 [0.86, 0.88] | 0.87 [0.84, 0.9] |
| AlphaOutwardRetTwoSevenSixZeroLL | 0.82 [0.76, 0.86] | 0.82 [0.72, 0.88] |
| AlphaOutwardRetTwoSevenSixZeroLM | 0.85 [0.83, 0.86] | 0.85 [0.82, 0.87] |
| AlphaPooledNineThreeFiveZeroHM | 0.758 [0.732, 0.786] | 0.758 [0.663, 0.885] |
| AlphaPooledNineThreeFiveZeroLL | 1.151 [1.105, 1.201] | 1.151 [1.064, 1.222] |
| AlphaPooledNineThreeFiveZeroLM | 0.862 [0.708, 1.005] | 0.862 [0.585, 1.141] |
| AlphaRetLagHM | -1.038 [-1.136, -0.944] | -1.038 [-1.235, -0.866] |
| AlphaRetLagLL | 0.125 [-0.087, 0.295] | 0.125 [-0.18, 0.364] |
| AlphaRetLagLM | -0.607 [-0.795, -0.449] | -0.607 [-1.14, -0.368] |
| AlphaRetNineThreeFiveZeroHM | 0.157 [0.126, 0.187] | 0.157 [0.062, 0.248] |
| AlphaRetNineThreeFiveZeroLM | -0.17 [-0.255, -0.097] | -0.17 [-0.414, -0.055] |
| AlphaRetOneZeroZeroZeroHM | 0.825 [0.821, 0.829] | 0.825 [0.809, 0.839] |
| AlphaRetOneZeroZeroZeroLL | 0.676 [0.64, 0.708] | 0.676 [0.616, 0.725] |
| AlphaRetOneZeroZeroZeroLM | 0.783 [0.771, 0.793] | 0.783 [0.749, 0.804] |
| AlphaRetSixZeroHM | 0.936 [0.934, 0.937] | 0.936 [0.932, 0.94] |
| AlphaRetSixZeroLL | 0.902 [0.895, 0.911] | 0.902 [0.889, 0.914] |
| AlphaRetSixZeroLM | 0.927 [0.923, 0.931] | 0.927 [0.917, 0.934] |
| AlphaRetTwoSevenSixZeroHM | 0.7 [0.69, 0.71] | 0.7 [0.66, 0.74] |
| AlphaRetTwoSevenSixZeroLL | 0.5 [0.41, 0.58] | 0.5 [0.37, 0.61] |
| AlphaRetTwoSevenSixZeroLM | 0.61 [0.58, 0.63] | 0.61 [0.54, 0.65] |
| AlphaRouteLagHM | -0.489 [-0.698, -0.275] | -0.489 [-0.836, -0.1] |
| AlphaRouteLagLL | 0.983 [0.978, 0.987] | 0.983 [0.974, 0.989] |
| AlphaRouteLagLM | 0.618 [0.396, 0.748] | 0.618 [0.158, 0.864] |
| AlphaRouteNineThreeFiveZeroHM | 0.336 [0.312, 0.358] | 0.336 [0.26, 0.44] |
| AlphaRouteNineThreeFiveZeroLL | 0.98 [0.976, 0.984] | 0.98 [0.97, 0.986] |
| AlphaRouteNineThreeFiveZeroLM | 0.656 [0.58, 0.719] | 0.656 [0.452, 0.821] |
| AlphaRouteOneZeroZeroZeroHM | 0.864 [0.86, 0.867] | 0.864 [0.846, 0.877] |
| AlphaRouteOneZeroZeroZeroLL | 0.977 [0.976, 0.979] | 0.977 [0.973, 0.982] |
| AlphaRouteOneZeroZeroZeroLM | 0.902 [0.896, 0.907] | 0.902 [0.884, 0.919] |
| AlphaRouteSixZeroHM | 0.967 [0.966, 0.968] | 0.967 [0.964, 0.969] |
| AlphaRouteSixZeroLL | 0.982 [0.981, 0.983] | 0.982 [0.98, 0.984] |
| AlphaRouteSixZeroLM | 0.968 [0.967, 0.969] | 0.968 [0.965, 0.971] |
| AlphaSelWholeBtwTwoSevenSixZeroHM | 0.62 [0.6, 0.64] | 0.62 [0.56, 0.67] |
| AlphaSelWholeBtwTwoSevenSixZeroLL | 0.63 [0.55, 0.69] | 0.63 [0.5, 0.72] |
| AlphaSelWholeBtwTwoSevenSixZeroLM | 0.59 [0.56, 0.62] | 0.59 [0.52, 0.65] |
| AlphaSelWholeOpenTwoSevenSixZeroHM | 0.87 [0.85, 0.88] | 0.87 [0.84, 0.89] |
| AlphaSelWholeRetTwoSevenSixZeroHM | 0.71 [0.69, 0.72] | 0.71 [0.66, 0.75] |
| AlphaSelWholeRetTwoSevenSixZeroLL | 0.5 [0.41, 0.58] | 0.5 [0.37, 0.61] |
| AlphaSelWholeRetTwoSevenSixZeroLM | 0.61 [0.58, 0.63] | 0.61 [0.54, 0.65] |
| CPooledOneKmAlps | 0.66 [0.66, 0.67] | 0.66 [0.64, 0.68] |
| CPooledOneKmHM | 0.66 [0.65, 0.66] | 0.66 [0.63, 0.67] |
| CPooledOneKmLL | 0.81 [0.8, 0.82] | 0.81 [0.78, 0.83] |
| CPooledOneKmLM | 0.67 [0.66, 0.68] | 0.67 [0.65, 0.69] |
| CPooledOneKmPyr | 0.58 [0.56, 0.59] | 0.58 [0.53, 0.64] |
| CPooledOneZeroKmAlps | 0.19 [0.17, 0.2] | 0.19 [0.14, 0.24] |
| CPooledOneZeroKmHM | 0.17 [0.16, 0.18] | 0.17 [0.12, 0.21] |
| CPooledOneZeroKmLL | 0.69 [0.67, 0.71] | 0.69 [0.64, 0.74] |
| CPooledOneZeroKmLM | 0.28 [0.26, 0.3] | 0.28 [0.23, 0.35] |
| CPooledOneZeroKmPyr | 0.02 [0.0, 0.04] | 0.02 [-0.02, 0.11] |
| CPooledSixZeroKmAlps | -0.17 [-0.18, -0.16] | -0.17 [-0.21, -0.13] |
| CPooledSixZeroKmHM | -0.17 [-0.18, -0.16] | -0.17 [-0.21, -0.12] |
| CPooledSixZeroKmLL | 0.72 [0.7, 0.74] | 0.72 [0.67, 0.77] |
| CPooledSixZeroKmLM | 0.04 [0.0, 0.09] | 0.04 [-0.06, 0.22] |
| CPooledThreeZeroKmLL | 0.69 [0.67, 0.71] | 0.69 [0.64, 0.74] |
| CPooledThreeZeroKmLM | 0.11 [0.08, 0.14] | 0.11 [0.01, 0.23] |
| CPooledThreeZeroKmPyr | -0.1 [-0.12, -0.08] | -0.1 [-0.15, -0.03] |
| CfdClosedNotRetHM | 39.0 [37.0, 40.0] | 39.0 [30.0, 49.0] |
| CfdClosedNotRetLL | 19.0 [15.0, 23.0] | 19.0 [13.0, 26.0] |
| CfdClosedNotRetLM | 41.0 [38.0, 44.0] | 41.0 [35.0, 52.0] |
| CfdOpenNotOpenHM | 49.0 [48.0, 51.0] | 49.0 [44.0, 54.0] |
| CfdOpenNotOpenLM | 20.0 [18.0, 22.0] | 20.0 [15.0, 26.0] |
| ClimbsPerHourHM | 6.4 [6.3, 6.4] | 6.4 [6.2, 6.5] |
| ClimbsPerHourLL | 6.8 [6.7, 6.9] | 6.8 [6.7, 7.0] |
| ClimbsPerHourLM | 6.5 [6.4, 6.6] | 6.5 [6.3, 6.7] |
| CohortAlphaOpenNineThreeFiveZeroHM | 0.84 [0.83, 0.86] | 0.84 [0.8, 0.87] |
| CohortAlphaOpenNineThreeFiveZeroLL | 0.98 [0.98, 0.98] | 0.98 [0.97, 0.99] |
| CohortAlphaOpenNineThreeFiveZeroLM | 0.93 [0.91, 0.94] | 0.93 [0.9, 0.95] |
| CohortAlphaOpenOneZeroZeroZeroHM | 0.88 [0.87, 0.88] | 0.88 [0.87, 0.89] |
| CohortAlphaOpenOneZeroZeroZeroLM | 0.92 [0.91, 0.92] | 0.92 [0.9, 0.93] |
| CohortAlphaOpenTwoSevenSixZeroHM | 0.88 [0.88, 0.89] | 0.88 [0.87, 0.9] |
| CohortAlphaOpenTwoSevenSixZeroLL | 0.98 [0.98, 0.98] | 0.98 [0.97, 0.98] |
| CohortAlphaRetNineThreeFiveZeroHM | 0.17 [0.13, 0.19] | 0.17 [0.07, 0.26] |
| CohortAlphaRetNineThreeFiveZeroLM | -0.16 [-0.25, -0.09] | -0.16 [-0.39, -0.05] |
| CohortAlphaRetOneZeroZeroZeroHM | 0.85 [0.85, 0.86] | 0.85 [0.84, 0.86] |
| CohortAlphaRetOneZeroZeroZeroLL | 0.82 [0.78, 0.85] | 0.82 [0.75, 0.86] |
| CohortAlphaRetOneZeroZeroZeroLM | 0.83 [0.83, 0.84] | 0.83 [0.82, 0.85] |
| CohortAlphaRetTwoSevenSixZeroHM | 0.78 [0.78, 0.79] | 0.78 [0.76, 0.81] |
| CohortAlphaRetTwoSevenSixZeroLL | 0.75 [0.68, 0.8] | 0.75 [0.66, 0.82] |
| CohortAlphaRetTwoSevenSixZeroLM | 0.73 [0.71, 0.74] | 0.73 [0.7, 0.76] |
| CohortTerrainCTenKmHM | 0.17 [0.16, 0.18] | 0.17 [0.14, 0.21] |
| CohortTerrainCTenKmLL | 0.73 [0.71, 0.75] | 0.73 [0.69, 0.77] |
| CohortTerrainCTenKmLM | 0.33 [0.31, 0.35] | 0.33 [0.27, 0.42] |
| CohortTerrainCTwoZeroKmHM | -0.09 [-0.1, -0.08] | -0.09 [-0.14, -0.03] |
| CohortTerrainCTwoZeroKmLL | 0.69 [0.66, 0.71] | 0.69 [0.63, 0.75] |
| CohortTerrainCTwoZeroKmLM | 0.15 [0.12, 0.18] | 0.15 [0.06, 0.26] |
| CrestCOpenOneKm | 0.66 [0.65, 0.67] | 0.66 [0.64, 0.68] |
| CrestCOpenTenKm | 0.33 [0.32, 0.35] | 0.33 [0.3, 0.37] |
| CrestCOpenThreeKm | 0.51 [0.5, 0.52] | 0.51 [0.48, 0.54] |
| CrestCOpenTwoOneFiveKm | 0.26 [0.25, 0.28] | 0.26 [0.23, 0.3] |
| CrestCRouteOneKm | 0.66 [0.65, 0.66] | 0.66 [0.63, 0.68] |
| CrestCRouteTenKm | 0.17 [0.16, 0.18] | 0.17 [0.13, 0.22] |
| CrestCRouteThreeKm | 0.47 [0.46, 0.48] | 0.47 [0.43, 0.5] |
| CrestCRouteTwoOneFiveKm | 0.0 [-0.01, 0.01] | 0.0 [-0.05, 0.05] |
| CrestMatchExcessMoved | 18.8 [17.6, 19.9] | 18.8 [17.5, 19.9] |
| CrestMatchExcessRot | 17.0 [15.3, 18.6] | 17.0 [15.2, 18.6] |
| CrestMatchNullRot | 39.6 [38.5, 40.7] | 39.6 [38.5, 40.6] |
| CrestMatchReal | 56.6 [55.3, 57.8] | 56.6 [55.2, 57.7] |
| CrestMatchRouteDiffPyrThreeKm | -0.09 [-0.13, -0.04] | -0.09 [-0.15, -0.02] |
| CrestShareNull | 37.8 [37.7, 37.9] | 37.8 [37.6, 38.0] |
| CrestShareOpenNull | 37.8 [37.6, 38.0] | 37.8 [37.5, 38.2] |
| CrestShareOpenReal | 56.6 [56.3, 57.0] | 56.6 [55.2, 57.7] |
| CrestShareReal | 58.3 [58.0, 58.5] | 58.3 [56.9, 59.2] |
| CrossTenDataAllAlps | -0.62 [-0.64, -0.61] | -0.62 [-0.66, -0.58] |
| CrossTenDataAllLL | -0.52 [-0.69, -0.34] | -0.52 [-0.76, -0.25] |
| CrossTenDataAllLM | -0.6 [-0.64, -0.55] | -0.6 [-0.68, -0.52] |
| CrossTenDataAllPyr | -0.56 [-0.62, -0.49] | -0.56 [-0.71, -0.43] |
| CrossTenDataOpenAlps | -0.34 [-0.47, -0.2] | -0.34 [-0.54, -0.1] |
| CrossTenDataOpenPyr | -0.53 [-0.91, 0.0] | -0.53 [-0.99, 0.38] |
| CrossTenDataRetAlps | -0.63 [-0.65, -0.62] | -0.63 [-0.67, -0.58] |
| CrossTenDataRetLL | -0.45 [-0.68, -0.22] | -0.45 [-0.79, -0.07] |
| CrossTenDataRetLM | -0.6 [-0.65, -0.55] | -0.6 [-0.69, -0.5] |
| CrossTenDataRetPyr | -0.59 [-0.66, -0.51] | -0.59 [-0.75, -0.46] |
| CrossTenDiffAllAlps | -0.21 [-0.23, -0.19] | -0.21 [-0.25, -0.16] |
| CrossTenDiffAllLM | -0.17 [-0.24, -0.1] | -0.17 [-0.3, -0.07] |
| CrossTenDiffAllPyr | -0.24 [-0.32, -0.16] | -0.24 [-0.41, -0.11] |
| CrossTenDiffOpenAlps | -0.15 [-0.29, 0.0] | -0.15 [-0.36, 0.09] |
| CrossTenDiffOpenLL | -0.39 [-1.13, 1.15] | -0.39 [-1.32, 1.38] |
| CrossTenDiffOpenLM | -0.3 [-0.63, 0.03] | -0.3 [-0.77, 0.23] |
| CrossTenDiffOpenPyr | -0.41 [-0.85, 0.22] | -0.41 [-1.01, 0.64] |
| CrossTenDiffRetAlps | -0.18 [-0.2, -0.16] | -0.18 [-0.22, -0.14] |
| CrossTenDiffRetLL | -0.11 [-0.41, 0.16] | -0.11 [-0.6, 0.31] |
| CrossTenDiffRetLM | -0.14 [-0.23, -0.06] | -0.14 [-0.28, -0.01] |
| CrossTenDiffRetPyr | -0.2 [-0.3, -0.11] | -0.2 [-0.4, -0.05] |
| CrossTenNullAllAlps | -0.42 [-0.44, -0.4] | -0.42 [-0.46, -0.37] |
| CrossTenNullAllLM | -0.43 [-0.49, -0.37] | -0.43 [-0.52, -0.3] |
| CrossTenNullAllPyr | -0.32 [-0.39, -0.26] | -0.32 [-0.42, -0.21] |
| CrossTenNullOpenAlps | -0.19 [-0.27, -0.12] | -0.19 [-0.33, -0.06] |
| CrossTenNullOpenLL | -0.14 [-0.49, 0.24] | -0.14 [-0.64, 0.39] |
| CrossTenNullOpenLM | -0.17 [-0.38, 0.02] | -0.17 [-0.47, 0.15] |
| CrossTenNullOpenPyr | -0.13 [-0.37, 0.12] | -0.13 [-0.55, 0.23] |
| CrossTenNullRetAlps | -0.45 [-0.47, -0.43] | -0.45 [-0.49, -0.4] |
| CrossTenNullRetLL | -0.35 [-0.57, -0.12] | -0.35 [-0.67, -0.02] |
| CrossTenNullRetLM | -0.46 [-0.53, -0.39] | -0.46 [-0.57, -0.33] |
| CrossTenNullRetPyr | -0.39 [-0.47, -0.31] | -0.39 [-0.5, -0.25] |
| DetSensAirRatioBandMin | 1.37  | 1.29  |
| DetSensOrderAirWOneFiveZeroZeroTOneTwoZero | 99.8  | 96.3  |
| DetSensOrderAirWSixZeroZeroZeroTOneTwoZero | 99.8  | 95.3  |
| DetSensOrderAirWThreeZeroZeroZeroTOneFourZero | 100.0  | 97.9  |
| DetSensOrderAirWThreeZeroZeroZeroTOneTwoZero | 100.0  | 98.9  |
| DetSensOrderAirWThreeZeroZeroZeroTOneZeroZero | 100.0  | 99.1  |
| DetSensOrderMin | 99.8  | 95.3  |
| DetSensRateAirWOneFiveZeroZeroTOneTwoZeroHM | 4.82 [4.63, 4.99] | 4.82 [4.48, 5.17] |
| DetSensRateAirWOneFiveZeroZeroTOneTwoZeroLL | 3.2 [2.94, 3.47] | 3.2 [2.8, 3.62] |
| DetSensRateAirWOneFiveZeroZeroTOneTwoZeroLM | 3.76 [3.52, 4.0] | 3.76 [3.32, 4.17] |
| DetSensRateAirWSixZeroZeroZeroTOneTwoZeroHM | 2.05 [1.95, 2.14] | 2.05 [1.79, 2.26] |
| DetSensRateAirWSixZeroZeroZeroTOneTwoZeroLM | 1.42 [1.3, 1.56] | 1.42 [1.17, 1.7] |
| DetSensRateAirWThreeZeroZeroZeroTOneFourZeroHM | 2.28 [2.17, 2.4] | 2.28 [2.03, 2.52] |
| DetSensRateAirWThreeZeroZeroZeroTOneFourZeroLM | 1.57 [1.42, 1.7] | 1.57 [1.3, 1.84] |
| DetSensRateAirWThreeZeroZeroZeroTOneTwoZeroHM | 3.14 [3.0, 3.27] | 3.14 [2.84, 3.4] |
| DetSensRateAirWThreeZeroZeroZeroTOneTwoZeroLL | 1.73 [1.56, 1.91] | 1.73 [1.5, 2.02] |
| DetSensRateAirWThreeZeroZeroZeroTOneTwoZeroLM | 2.29 [2.11, 2.46] | 2.29 [1.94, 2.59] |
| DetSensRateAirWThreeZeroZeroZeroTOneZeroZeroHM | 4.2 [4.04, 4.35] | 4.2 [3.87, 4.54] |
| DetSensRateAirWThreeZeroZeroZeroTOneZeroZeroLL | 2.59 [2.38, 2.8] | 2.59 [2.29, 2.92] |
| DetSensRateAirWThreeZeroZeroZeroTOneZeroZeroLM | 3.25 [3.04, 3.46] | 3.25 [2.82, 3.63] |
| DetSensRateGroundWOneFiveZeroZeroTOneTwoZeroHM | 3.82 [3.64, 3.99] | 3.82 [3.43, 4.18] |
| DetSensRateGroundWOneFiveZeroZeroTOneTwoZeroLL | 0.3 [0.23, 0.37] | 0.3 [0.19, 0.44] |
| DetSensRateGroundWOneFiveZeroZeroTOneTwoZeroLM | 1.62 [1.43, 1.8] | 1.62 [1.22, 2.06] |
| DetSensRateGroundWSixZeroZeroZeroTOneTwoZeroHM | 1.65 [1.56, 1.73] | 1.65 [1.38, 1.86] |
| DetSensRateGroundWSixZeroZeroZeroTOneTwoZeroLL | 0.07 [0.05, 0.11] | 0.07 [0.04, 0.13] |
| DetSensRateGroundWSixZeroZeroZeroTOneTwoZeroLM | 0.61 [0.52, 0.7] | 0.61 [0.41, 0.83] |
| DetSensRateGroundWThreeZeroZeroZeroTOneFourZeroHM | 1.96 [1.85, 2.07] | 1.96 [1.69, 2.2] |
| DetSensRateGroundWThreeZeroZeroZeroTOneFourZeroLL | 0.11 [0.07, 0.15] | 0.11 [0.06, 0.17] |
| DetSensRateGroundWThreeZeroZeroZeroTOneTwoZeroHM | 2.46 [2.33, 2.58] | 2.46 [2.16, 2.74] |
| DetSensRateGroundWThreeZeroZeroZeroTOneTwoZeroLL | 0.15 [0.11, 0.2] | 0.15 [0.08, 0.23] |
| DetSensRateGroundWThreeZeroZeroZeroTOneTwoZeroLM | 0.98 [0.86, 1.1] | 0.98 [0.71, 1.29] |
| DetSensRateGroundWThreeZeroZeroZeroTOneZeroZeroHM | 3.11 [2.97, 3.26] | 3.11 [2.8, 3.45] |
| DetSensRateGroundWThreeZeroZeroZeroTOneZeroZeroLL | 0.22 [0.16, 0.27] | 0.22 [0.13, 0.33] |
| DetSensRatioAirWOneFiveZeroZeroTOneTwoZero | 1.51 [1.37, 1.65] | 1.51 [1.29, 1.73] |
| DetSensRatioAirWSixZeroZeroZeroTOneTwoZero | 1.8 [1.61, 2.01] | 1.8 [1.45, 2.24] |
| DetSensRatioAirWThreeZeroZeroZeroTOneFourZero | 1.91 [1.69, 2.18] | 1.91 [1.54, 2.34] |
| DetSensRatioAirWThreeZeroZeroZeroTOneTwoZero | 1.81 [1.62, 2.02] | 1.81 [1.51, 2.15] |
| DetSensRatioAirWThreeZeroZeroZeroTOneZeroZero | 1.62 [1.48, 1.77] | 1.62 [1.4, 1.88] |
| DetSensRatioGroundWOneFiveZeroZeroTOneTwoZero | 12.8 [10.3, 16.1] | 12.8 [8.6, 19.9] |
| DetSensRatioGroundWSixZeroZeroZeroTOneTwoZero | 22.3 [15.3, 33.2] | 22.3 [13.0, 47.1] |
| DetSensRatioGroundWThreeZeroZeroZeroTOneFourZero | 18.5 [13.5, 26.5] | 18.5 [11.3, 35.4] |
| DetSensRatioGroundWThreeZeroZeroZeroTOneTwoZero | 16.5 [12.4, 22.4] | 16.5 [10.1, 29.4] |
| DetSensRatioGroundWThreeZeroZeroZeroTOneZeroZero | 14.5 [11.3, 19.2] | 14.5 [9.3, 25.3] |
| DiagMinusOffDataAlps | -0.019 [-0.023, -0.016] | -0.019 [-0.029, -0.012] |
| DiagMinusOffDiffAlps | -0.002 [-0.006, 0.002] | -0.002 [-0.01, 0.005] |
| DiagMinusOffDiffLL | 0.006 [-0.079, 0.086] | 0.006 [-0.132, 0.121] |
| DiagMinusOffDiffLM | -0.004 [-0.019, 0.009] | -0.004 [-0.027, 0.02] |
| DiagMinusOffDiffPyr | 0.007 [-0.015, 0.031] | 0.007 [-0.032, 0.043] |
| DiagMinusOffNullAlps | -0.017 [-0.02, -0.014] | -0.017 [-0.025, -0.011] |
| DmaxBtwLandThreeMedianKmHM | 6.7 [6.5, 6.8] | 6.7 [6.1, 7.6] |
| DmaxBtwLandThreeMedianKmLL | 4.9 [4.4, 5.9] | 4.9 [4.0, 6.3] |
| DmaxBtwLandThreeMedianKmLM | 5.8 [5.6, 6.1] | 5.8 [5.4, 6.2] |
| GlidesPerHourHM | 7.4 [7.3, 7.4] | 7.4 [7.2, 7.5] |
| GlidesPerHourLM | 7.1 [7.0, 7.2] | 7.1 [6.9, 7.3] |
| HeadAlphaRetTwoSevenSixZeroHM | 0.7 [0.69, 0.71] | 0.7 [0.66, 0.74] |
| HeadAlphaRetTwoSevenSixZeroLL | 0.5 [0.41, 0.58] | 0.5 [0.37, 0.61] |
| HeadAlphaRetTwoSevenSixZeroLM | 0.61 [0.58, 0.63] | 0.61 [0.54, 0.65] |
| LegCVAllHM | 1.02 [1.0, 1.04] | 1.02 [0.94, 1.11] |
| LegCVAllLL | 1.06 [0.85, 1.32] | 1.06 [0.76, 1.45] |
| LegCVBtwLL | 0.94 [0.75, 1.06] | 0.94 [0.62, 1.09] |
| LegCVOpenHM | 1.3 [1.22, 1.38] | 1.3 [1.15, 1.45] |
| LegCVOpenLM | 1.29 [1.11, 1.56] | 1.29 [1.04, 1.7] |
| LegCVRetHM | 0.9 [0.88, 0.92] | 0.9 [0.84, 0.99] |
| LegCVRetLL | 0.75 [0.65, 0.85] | 0.75 [0.6, 0.91] |
| LegCVRetLM | 0.87 [0.83, 0.91] | 0.87 [0.77, 0.99] |
| LegCorrLagOneAllHM | 0.25 [0.24, 0.27] | 0.25 [0.19, 0.31] |
| LegCorrLagOneAllLM | 0.37 [0.33, 0.42] | 0.37 [0.2, 0.45] |
| LegCorrLagOneBtwHM | 0.23 [0.2, 0.26] | 0.23 [0.15, 0.3] |
| LegCorrLagOneBtwLL | 0.13 [-0.33, 0.5] | 0.13 [-0.51, 0.63] |
| LegCorrLagOneBtwLM | 0.31 [0.24, 0.39] | 0.31 [0.15, 0.42] |
| LegCorrLagOneOpenHM | -0.01 [-0.07, 0.05] | -0.01 [-0.12, 0.11] |
| LegCorrLagOneOpenLL | 0.01 [-0.37, 0.38] | 0.01 [-0.55, 0.57] |
| LegCorrLagOneOpenLM | 0.05 [-0.13, 0.21] | 0.05 [-0.24, 0.27] |
| LegCorrLagOneRetHM | 0.26 [0.24, 0.28] | 0.26 [0.19, 0.32] |
| LegCorrLagOneRetLM | 0.41 [0.35, 0.47] | 0.41 [0.22, 0.5] |
| LegCorrLagTwoAllLL | -0.1 [-0.33, 0.11] | -0.1 [-0.4, 0.19] |
| LegCorrLagTwoAllLM | 0.08 [0.0, 0.16] | 0.08 [-0.1, 0.2] |
| LegCorrLagTwoBtwHM | 0.01 [-0.03, 0.05] | 0.01 [-0.06, 0.09] |
| LegCorrLagTwoBtwLL | -0.04 [-0.74, 0.55] | -0.04 [-1.0, 0.81] |
| LegCorrLagTwoBtwLM | 0.07 [-0.04, 0.18] | 0.07 [-0.16, 0.23] |
| LegCorrLagTwoOpenHM | 0.08 [-0.02, 0.18] | 0.08 [-0.07, 0.23] |
| LegCorrLagTwoOpenLM | 0.01 [-0.31, 0.3] | 0.01 [-0.43, 0.44] |
| LegCorrLagTwoRetHM | -0.14 [-0.17, -0.1] | -0.14 [-0.21, -0.06] |
| LegCorrLagTwoRetLL | -0.1 [-0.35, 0.13] | -0.1 [-0.44, 0.22] |
| LegCorrLagTwoRetLM | 0.07 [-0.04, 0.17] | 0.07 [-0.17, 0.22] |
| LegCorrOutBackAllHM | 0.39 [0.38, 0.41] | 0.39 [0.32, 0.45] |
| LegCorrOutBackAllLM | 0.41 [0.36, 0.46] | 0.41 [0.29, 0.49] |
| LegCorrOutBackBtwHM | 0.34 [0.32, 0.37] | 0.34 [0.26, 0.44] |
| LegCorrOutBackBtwLL | 0.27 [-0.01, 0.52] | 0.27 [-0.16, 0.63] |
| LegCorrOutBackBtwLM | 0.33 [0.27, 0.4] | 0.33 [0.21, 0.43] |
| LegCorrOutBackOpenLL | -0.13 [-0.37, 0.15] | -0.13 [-0.46, 0.28] |
| LegCorrOutBackOpenLM | -0.04 [-0.15, 0.08] | -0.04 [-0.2, 0.14] |
| LegCorrOutBackRetHM | 0.4 [0.38, 0.42] | 0.4 [0.33, 0.47] |
| LegCorrOutBackRetLL | 0.42 [0.27, 0.56] | 0.42 [0.19, 0.6] |
| LegCorrOutBackRetLM | 0.55 [0.5, 0.6] | 0.55 [0.46, 0.62] |
| LegCorrPearsonLagTwoAllLL | -0.041 [-0.226, 0.155] | -0.041 [-0.308, 0.252] |
| LegCorrPearsonLagTwoBtwHM | 0.122 [0.067, 0.185] | 0.122 [0.035, 0.217] |
| LegCorrPearsonLagTwoBtwLL | -0.041 [-0.52, 0.491] | -0.041 [-0.869, 0.88] |
| LegCorrPearsonLagTwoBtwLM | 0.087 [-0.033, 0.241] | 0.087 [-0.118, 0.305] |
| LegCorrPearsonLagTwoOpenLM | -0.04 [-0.224, 0.219] | -0.04 [-0.308, 0.373] |
| LegCorrPearsonLagTwoRetHM | -0.018 [-0.06, 0.027] | -0.018 [-0.108, 0.073] |
| LegCorrPearsonLagTwoRetLL | -0.042 [-0.266, 0.198] | -0.042 [-0.351, 0.288] |
| LegCorrPearsonLagTwoRetLM | 0.11 [-0.01, 0.227] | 0.11 [-0.083, 0.278] |
| LegIAxisIndepAllHM | 12.2 [11.5, 12.9] | 12.2 [10.0, 14.5] |
| LegIAxisIndepAllLL | 6.1 [3.6, 10.1] | 6.1 [2.9, 12.1] |
| LegIAxisIndepAllLM | 7.6 [6.9, 8.4] | 7.6 [6.0, 8.6] |
| LegIAxisIndepBtwHM | 10.0 [9.2, 10.8] | 10.0 [7.0, 12.6] |
| LegIAxisIndepBtwLL | 5.0 [2.7, 7.3] | 5.0 [1.6, 8.0] |
| LegIAxisIndepBtwLM | 5.2 [4.4, 6.0] | 5.2 [4.0, 6.6] |
| LegIAxisIndepOpenHM | 15.8 [13.5, 18.6] | 15.8 [10.9, 21.5] |
| LegIAxisIndepOpenLL | 17.4 [7.1, 29.2] | 17.4 [3.6, 33.9] |
| LegIAxisIndepOpenLM | 10.2 [6.9, 16.0] | 10.2 [5.9, 19.4] |
| LegIAxisIndepRetHM | 11.8 [11.1, 12.5] | 11.8 [9.6, 14.2] |
| LegIAxisIndepRetLL | 2.8 [2.0, 3.9] | 2.8 [1.6, 4.7] |
| LegIAxisIndepRetLM | 7.8 [7.1, 8.5] | 7.8 [5.9, 8.8] |
| LegIInfIndepAllHM | 12.7 [12.0, 13.4] | 12.7 [10.5, 15.1] |
| LegIInfIndepAllLL | 6.4 [3.9, 10.5] | 6.4 [3.2, 12.5] |
| LegIInfIndepAllLM | 8.1 [7.3, 8.8] | 8.1 [6.4, 9.0] |
| LegIInfIndepBtwHM | 10.4 [9.6, 11.2] | 10.4 [7.4, 13.0] |
| LegIInfIndepBtwLL | 5.4 [3.0, 7.7] | 5.4 [1.9, 8.5] |
| LegIInfIndepBtwLM | 5.5 [4.7, 6.4] | 5.5 [4.2, 7.0] |
| LegIInfIndepOpenHM | 16.3 [14.0, 19.1] | 16.3 [11.3, 22.0] |
| LegIInfIndepOpenLL | 17.9 [7.4, 29.7] | 17.9 [3.9, 34.5] |
| LegIInfIndepOpenLM | 10.6 [7.3, 16.3] | 10.6 [6.3, 19.7] |
| LegIInfIndepRetHM | 12.4 [11.7, 13.1] | 12.4 [10.1, 14.9] |
| LegIInfIndepRetLL | 3.2 [2.3, 4.3] | 3.2 [1.9, 5.1] |
| LegIInfIndepRetLM | 8.4 [7.6, 9.1] | 8.4 [6.3, 9.3] |
| LegPowerShareAllHM | 0.0  | 2.0  |
| LegPowerShareAllLM | 100.0  | 98.0  |
| LegPowerShareBtwHM | 0.0  | 1.0  |
| LegPowerShareBtwLL | 26.0  | 32.0  |
| LegPowerShareBtwLM | 2.0  | 14.0  |
| LegPowerShareOpenHM | 61.0  | 54.0  |
| LegPowerShareOpenLL | 44.0  | 45.0  |
| LegPowerShareOpenLM | 42.0  | 44.0  |
| LegPowerShareRetLL | 91.0  | 81.0  |
| LegRevMeanCosAllHM | -0.91 [-0.91, -0.91] | -0.91 [-0.92, -0.9] |
| LegRevMeanCosAllLL | -0.87 [-0.88, -0.86] | -0.87 [-0.89, -0.85] |
| LegRevMeanCosAllLM | -0.9 [-0.91, -0.9] | -0.9 [-0.91, -0.89] |
| LegRevMeanCosBtwHM | -0.91 [-0.91, -0.91] | -0.91 [-0.92, -0.9] |
| LegRevMeanCosBtwLL | -0.87 [-0.89, -0.85] | -0.87 [-0.9, -0.83] |
| LegRevMeanCosBtwLM | -0.91 [-0.91, -0.9] | -0.91 [-0.92, -0.89] |
| LegRevMeanCosOpenHM | -0.9 [-0.9, -0.89] | -0.9 [-0.91, -0.89] |
| LegRevMeanCosOpenLL | -0.86 [-0.88, -0.84] | -0.86 [-0.89, -0.83] |
| LegRevMeanCosOpenLM | -0.89 [-0.9, -0.88] | -0.89 [-0.91, -0.87] |
| LegRevMeanCosRetHM | -0.92 [-0.92, -0.92] | -0.92 [-0.93, -0.91] |
| LegRevMeanCosRetLL | -0.88 [-0.89, -0.86] | -0.88 [-0.9, -0.86] |
| LegRevMeanCosRetLM | -0.9 [-0.91, -0.9] | -0.9 [-0.92, -0.89] |
| LegRevShareNearAllHM | 57.0 [56.0, 57.0] | 57.0 [52.0, 61.0] |
| LegRevShareNearAllLL | 37.0 [34.0, 40.0] | 37.0 [31.0, 44.0] |
| LegRevShareNearAllLM | 48.0 [47.0, 50.0] | 48.0 [45.0, 53.0] |
| LegRevShareNearBtwHM | 55.0 [55.0, 56.0] | 55.0 [51.0, 59.0] |
| LegRevShareNearBtwLL | 35.0 [28.0, 42.0] | 35.0 [25.0, 46.0] |
| LegRevShareNearBtwLM | 50.0 [48.0, 52.0] | 50.0 [45.0, 56.0] |
| LegRevShareNearOpenHM | 51.0 [49.0, 52.0] | 51.0 [47.0, 55.0] |
| LegRevShareNearOpenLL | 36.0 [29.0, 42.0] | 36.0 [26.0, 46.0] |
| LegRevShareNearOpenLM | 46.0 [43.0, 50.0] | 46.0 [39.0, 56.0] |
| LegRevShareNearRetHM | 59.0 [58.0, 60.0] | 59.0 [53.0, 63.0] |
| LegRevShareNearRetLL | 38.0 [33.0, 42.0] | 38.0 [31.0, 46.0] |
| LegRevShareNearRetLM | 48.0 [46.0, 50.0] | 48.0 [44.0, 52.0] |
| MirrorFractionmirror | 3.0  | 5.0  |
| MirrorFractionmirrorlat | 3.0  | 5.0  |
| RadAlphaNineThreeFiveZeroFiveKmOpenHM | 0.87 [0.85, 0.89] | 0.87 [0.83, 0.91] |
| RadAlphaNineThreeFiveZeroFiveKmOpenLL | 0.98 [0.98, 0.99] | 0.98 [0.97, 0.99] |
| RadAlphaNineThreeFiveZeroFiveKmOpenLM | 0.93 [0.9, 0.95] | 0.93 [0.89, 0.97] |
| RadAlphaNineThreeFiveZeroFiveKmRetHM | 0.15 [0.1, 0.21] | 0.15 [0.03, 0.27] |
| RadAlphaNineThreeFiveZeroFiveKmRetLL | 0.6 [0.49, 0.7] | 0.6 [0.44, 0.72] |
| RadAlphaNineThreeFiveZeroFiveKmRetLM | -0.01 [-0.12, 0.09] | -0.01 [-0.31, 0.14] |
| RadAlphaNineThreeFiveZeroOneZeroKmOpenHM | 0.89 [0.86, 0.91] | 0.89 [0.83, 0.92] |
| RadAlphaNineThreeFiveZeroOneZeroKmOpenLM | 0.93 [0.9, 0.95] | 0.93 [0.88, 0.97] |
| RadAlphaNineThreeFiveZeroOneZeroKmRetHM | 0.18 [0.13, 0.24] | 0.18 [0.07, 0.31] |
| RadAlphaNineThreeFiveZeroThreeKmOpenHM | 0.87 [0.84, 0.89] | 0.87 [0.81, 0.9] |
| RadAlphaNineThreeFiveZeroThreeKmOpenLM | 0.93 [0.9, 0.95] | 0.93 [0.89, 0.97] |
| RadAlphaNineThreeFiveZeroThreeKmRetHM | 0.15 [0.09, 0.2] | 0.15 [0.01, 0.27] |
| RadAlphaNineThreeFiveZeroThreeKmRetLL | 0.45 [0.28, 0.59] | 0.45 [0.15, 0.64] |
| RadAlphaOneZeroZeroZeroFiveKmOpenHM | 0.86 [0.85, 0.87] | 0.86 [0.84, 0.87] |
| RadAlphaOneZeroZeroZeroFiveKmOpenLL | 0.95 [0.95, 0.96] | 0.95 [0.94, 0.96] |
| RadAlphaOneZeroZeroZeroFiveKmOpenLM | 0.91 [0.9, 0.91] | 0.91 [0.89, 0.92] |
| RadAlphaOneZeroZeroZeroFiveKmRetHM | 0.83 [0.82, 0.83] | 0.83 [0.81, 0.84] |
| RadAlphaOneZeroZeroZeroFiveKmRetLL | 0.69 [0.63, 0.73] | 0.69 [0.58, 0.75] |
| RadAlphaOneZeroZeroZeroFiveKmRetLM | 0.79 [0.77, 0.8] | 0.79 [0.75, 0.81] |
| RadAlphaOneZeroZeroZeroOneZeroKmOpenHM | 0.87 [0.86, 0.87] | 0.87 [0.85, 0.88] |
| RadAlphaOneZeroZeroZeroOneZeroKmOpenLL | 0.95 [0.95, 0.96] | 0.95 [0.94, 0.96] |
| RadAlphaOneZeroZeroZeroOneZeroKmOpenLM | 0.91 [0.9, 0.92] | 0.91 [0.89, 0.92] |
| RadAlphaOneZeroZeroZeroOneZeroKmRetHM | 0.84 [0.84, 0.85] | 0.84 [0.83, 0.85] |
| RadAlphaOneZeroZeroZeroOneZeroKmRetLM | 0.81 [0.8, 0.82] | 0.81 [0.79, 0.83] |
| RadAlphaOneZeroZeroZeroThreeKmOpenHM | 0.85 [0.85, 0.86] | 0.85 [0.84, 0.87] |
| RadAlphaOneZeroZeroZeroThreeKmOpenLL | 0.95 [0.95, 0.96] | 0.95 [0.94, 0.96] |
| RadAlphaOneZeroZeroZeroThreeKmOpenLM | 0.91 [0.9, 0.91] | 0.91 [0.89, 0.92] |
| RadAlphaOneZeroZeroZeroThreeKmRetHM | 0.83 [0.82, 0.83] | 0.83 [0.81, 0.84] |
| RadAlphaOneZeroZeroZeroThreeKmRetLL | 0.65 [0.58, 0.71] | 0.65 [0.54, 0.73] |
| RadAlphaOneZeroZeroZeroThreeKmRetLM | 0.78 [0.76, 0.79] | 0.78 [0.74, 0.8] |
| RadRateTbFiveKmOpenHM | 1.86 [1.69, 2.05] | 1.86 [1.47, 2.25] |
| RadRateTbFiveKmOpenLL | 0.08 [0.05, 0.12] | 0.08 [0.04, 0.15] |
| RadRateTbFiveKmRetHM | 2.61 [2.48, 2.75] | 2.61 [2.22, 3.01] |
| RadRateTbFiveKmRetLL | 5.24 [4.25, 6.63] | 5.24 [3.76, 7.62] |
| RadRateTbFiveKmRetLM | 3.64 [3.28, 4.05] | 3.64 [3.08, 4.73] |
| RadRateTbOneZeroKmOpenHM | 1.6 [1.42, 1.78] | 1.6 [1.25, 1.97] |
| RadRateTbOneZeroKmOpenLL | 0.07 [0.04, 0.11] | 0.07 [0.03, 0.14] |
| RadRateTbOneZeroKmOpenLM | 0.61 [0.48, 0.75] | 0.61 [0.39, 0.91] |
| RadRateTbOneZeroKmRetHM | 2.48 [2.35, 2.61] | 2.48 [2.07, 2.9] |
| RadRateTbOneZeroKmRetLL | 3.6 [2.77, 4.71] | 3.6 [2.22, 5.54] |
| RadRateTbOneZeroKmRetLM | 3.0 [2.74, 3.27] | 3.0 [2.58, 3.52] |
| RadRateTbThreeKmOpenHM | 2.09 [1.9, 2.3] | 2.09 [1.63, 2.54] |
| RadRateTbThreeKmOpenLL | 0.1 [0.07, 0.16] | 0.1 [0.05, 0.2] |
| RadRateTbThreeKmOpenLM | 0.98 [0.81, 1.16] | 0.98 [0.66, 1.45] |
| RadRateTbThreeKmRetHM | 2.66 [2.52, 2.79] | 2.66 [2.28, 3.04] |
| RadRateTbThreeKmRetLL | 6.39 [5.25, 7.68] | 6.39 [4.81, 8.95] |
| RadRateTbThreeKmRetLM | 3.8 [3.43, 4.26] | 3.8 [3.19, 5.1] |
| RangeDThreeHKmOpenHM | 40.4 [38.5, 42.2] | 40.4 [33.5, 47.6] |
| RangeDThreeHKmOpenLL | 84.7 [81.1, 87.6] | 84.7 [78.0, 90.9] |
| RangeDThreeHKmOpenLM | 61.6 [58.9, 63.7] | 61.6 [57.4, 65.6] |
| RangeDThreeHKmRetHM | 18.2 [17.3, 19.1] | 18.2 [14.4, 24.2] |
| RangeDThreeHKmRetLL | 7.0 [4.5, 11.8] | 7.0 [4.0, 14.6] |
| RangeDThreeHKmRetLM | 12.7 [11.2, 14.1] | 12.7 [9.8, 14.7] |
| RangeRThreeHKmOpenHM | 14.0 [13.5, 14.5] | 14.0 [12.7, 15.4] |
| RangeRThreeHKmOpenLL | 24.9 [23.9, 25.7] | 24.9 [23.0, 26.7] |
| RangeRThreeHKmOpenLM | 18.7 [18.1, 19.3] | 18.7 [17.5, 19.8] |
| RangeRThreeHKmRetHM | 10.9 [10.7, 11.1] | 10.9 [10.1, 12.1] |
| RangeRThreeHKmRetLL | 7.7 [6.0, 9.2] | 7.7 [5.0, 10.2] |
| RangeRThreeHKmRetLM | 9.6 [9.3, 9.9] | 9.6 [9.0, 10.0] |
| RangeSlopeDPathOpenHM | 0.9 [0.89, 0.92] | 0.9 [0.84, 0.95] |
| RangeSlopeDPathOpenLM | 0.97 [0.97, 0.98] | 0.97 [0.96, 0.98] |
| RangeSlopeDPathRetHM | 0.49 [0.47, 0.51] | 0.49 [0.42, 0.59] |
| RangeSlopeDPathRetLL | 0.39 [0.24, 0.55] | 0.39 [0.12, 0.67] |
| RangeSlopeDPathRetLM | 0.36 [0.33, 0.4] | 0.36 [0.3, 0.43] |
| RangeSlopeDTauOpenHM | 1.0 [0.97, 1.03] | 1.0 [0.91, 1.07] |
| RangeSlopeDTauOpenLL | 1.05 [1.02, 1.06] | 1.05 [1.01, 1.08] |
| RangeSlopeDTauOpenLM | 1.05 [1.03, 1.07] | 1.05 [1.02, 1.09] |
| RangeSlopeDTauRetHM | 0.5 [0.48, 0.53] | 0.5 [0.43, 0.6] |
| RangeSlopeDTauRetLM | 0.28 [0.22, 0.35] | 0.28 [0.17, 0.44] |
| RangeSlopeRPathOpenHM | 0.93 [0.92, 0.93] | 0.93 [0.9, 0.94] |
| RangeSlopeRPathOpenLL | 0.97 [0.97, 0.97] | 0.97 [0.97, 0.98] |
| RangeSlopeRPathOpenLM | 0.96 [0.96, 0.96] | 0.96 [0.95, 0.97] |
| RangeSlopeRPathRetHM | 0.77 [0.76, 0.77] | 0.77 [0.75, 0.79] |
| RangeSlopeRPathRetLL | 0.78 [0.75, 0.82] | 0.78 [0.69, 0.85] |
| RangeSlopeRPathRetLM | 0.74 [0.73, 0.75] | 0.74 [0.72, 0.78] |
| RangeSlopeRTauOpenHM | 1.02 [0.99, 1.04] | 1.02 [0.96, 1.06] |
| RangeSlopeRTauOpenLL | 1.03 [1.0, 1.04] | 1.03 [0.99, 1.06] |
| RangeSlopeRTauRetHM | 0.85 [0.84, 0.86] | 0.85 [0.81, 0.88] |
| RangeSlopeRTauRetLM | 0.81 [0.79, 0.84] | 0.81 [0.74, 0.9] |
| RateReliefAllHighMtn | 3.12 [3.02, 3.23] | 3.12 [2.78, 3.53] |
| RateReliefAllHills | 0.48 [0.39, 0.58] | 0.48 [0.3, 0.7] |
| RateReliefAllLowMtn | 2.62 [2.47, 2.77] | 2.62 [2.21, 3.0] |
| RateReliefAllPlains | 0.39 [0.26, 0.55] | 0.39 [0.15, 0.76] |
| RateReliefOpenHighMtn | 2.26 [2.15, 2.36] | 2.26 [1.92, 2.56] |
| RateReliefOpenHills | 0.12 [0.1, 0.15] | 0.12 [0.08, 0.18] |
| RateReliefOpenLowMtn | 0.96 [0.88, 1.06] | 0.96 [0.74, 1.25] |
| RateReliefOpenPlains | 0.12 [0.08, 0.18] | 0.12 [0.06, 0.23] |
| RateReliefRetHighMtn | 2.71 [2.62, 2.8] | 2.71 [2.34, 3.08] |
| RateReliefRetHills | 6.46 [5.6, 7.39] | 6.46 [5.18, 8.01] |
| RateReliefRetLowMtn | 3.35 [3.14, 3.58] | 3.35 [2.84, 4.18] |
| RateReliefRetPlains | 5.19 [4.18, 6.38] | 5.19 [3.23, 7.29] |
| RateTbAbsBtwHM | 3.44 [3.33, 3.55] | 3.44 [3.03, 3.93] |
| RateTbAbsBtwLL | 2.77 [2.26, 3.38] | 2.77 [2.02, 3.77] |
| RateTbAbsBtwLM | 3.6 [3.34, 3.85] | 3.6 [3.0, 4.17] |
| RateTbAbsOpenHM | 2.25 [2.14, 2.35] | 2.25 [1.91, 2.54] |
| RateTbAbsOpenLL | 0.12 [0.1, 0.15] | 0.12 [0.08, 0.17] |
| RateTbAbsOpenLM | 0.96 [0.87, 1.06] | 0.96 [0.73, 1.27] |
| RateTbAbsRetHM | 3.15 [3.03, 3.28] | 3.15 [2.74, 3.61] |
| RateTbAbsRetLL | 6.51 [5.74, 7.4] | 6.51 [5.33, 7.99] |
| RateTbAbsRetLM | 4.31 [4.02, 4.64] | 4.31 [3.64, 5.61] |
| RateTbAfterHM | 3.1 [3.0, 3.21] | 3.1 [2.76, 3.52] |
| RateTbAfterLL | 0.44 [0.36, 0.54] | 0.44 [0.27, 0.65] |
| RateTbAfterLM | 2.71 [2.55, 2.89] | 2.71 [2.22, 3.11] |
| RateTbAllHM | 3.1 [3.0, 3.21] | 3.1 [2.76, 3.52] |
| RateTbAllLL | 0.44 [0.36, 0.54] | 0.44 [0.27, 0.65] |
| RateTbAllLM | 2.71 [2.55, 2.89] | 2.71 [2.22, 3.11] |
| RateTbBeforeHM | 4.08 [3.93, 4.22] | 4.08 [3.17, 4.99] |
| RateTbBeforeLL | 4.72 [4.27, 5.14] | 4.72 [3.75, 5.64] |
| RateTbBeforeLM | 5.63 [5.32, 5.92] | 5.63 [5.07, 6.31] |
| RateTbBtwHM | 4.28 [4.13, 4.45] | 4.28 [3.73, 4.93] |
| RateTbBtwLL | 4.14 [3.41, 5.13] | 4.14 [3.0, 5.78] |
| RateTbBtwLM | 4.72 [4.42, 5.05] | 4.72 [4.16, 5.47] |
| RateTbOpenHM | 2.25 [2.14, 2.35] | 2.25 [1.91, 2.54] |
| RateTbOpenLL | 0.12 [0.1, 0.15] | 0.12 [0.08, 0.17] |
| RateTbOpenLM | 0.96 [0.88, 1.07] | 0.96 [0.73, 1.27] |
| RateTbRetHM | 2.69 [2.6, 2.78] | 2.69 [2.32, 3.06] |
| RateTbRetLL | 6.22 [5.42, 7.12] | 6.22 [5.03, 7.73] |
| RateTbRetLM | 3.68 [3.44, 3.94] | 3.68 [3.24, 4.63] |
| RateTbRetMatchedHM | 4.01 [3.93, 4.09] | 4.01 [3.67, 4.25] |
| RateTbRetMatchedLL | 4.42 [3.56, 5.41] | 4.42 [3.07, 6.15] |
| RateTbRetMatchedLM | 4.01 [3.76, 4.29] | 4.01 [3.58, 4.54] |
| RateTbWholeHM | 3.17 [3.07, 3.28] | 3.17 [2.82, 3.6] |
| RateTbWholeLM | 3.02 [2.86, 3.2] | 3.02 [2.58, 3.43] |
| RatioRetOpenReliefHighMtn | 1.2 [1.14, 1.26] | 1.2 [1.03, 1.41] |
| RatioRetOpenReliefHills | 53.9 [42.51, 69.24] | 53.9 [34.54, 87.75] |
| RatioRetOpenReliefLowMtn | 3.49 [3.11, 3.89] | 3.49 [2.53, 5.05] |
| RatioRetOpenReliefPlains | 42.09 [28.48, 66.43] | 42.09 [20.5, 96.04] |
| ReachMedianHFiveZeroKmOpenHM | 2.9 [2.8, 3.0] | 2.9 [2.7, 3.2] |
| ReachMedianHFiveZeroKmOpenLL | 2.1 [2.0, 2.1] | 2.1 [2.0, 2.2] |
| ReachMedianHFiveZeroKmOpenLM | 2.5 [2.4, 2.5] | 2.5 [2.4, 2.6] |
| ReachMedianHFiveZeroKmRetHM | 2.9 [2.8, 2.9] | 2.9 [2.6, 3.1] |
| ReachMedianHFiveZeroKmRetLM | 2.5 [2.2, 2.8] | 2.5 [2.1, 3.0] |
| ReachMedianHOneZeroKmOpenLL | 0.7 [0.7, 0.7] | 0.7 [0.6, 0.7] |
| ReachMedianHOneZeroKmRetHM | 0.8 [0.8, 0.8] | 0.8 [0.7, 0.9] |
| ReachMedianHOneZeroKmRetLL | 1.0 [0.9, 1.1] | 1.0 [0.8, 1.2] |
| ReachShareFiveZeroKmOpenHM | 0.19 [0.17, 0.2] | 0.19 [0.13, 0.26] |
| ReachShareFiveZeroKmOpenLL | 0.44 [0.41, 0.47] | 0.44 [0.38, 0.5] |
| ReachShareFiveZeroKmOpenLM | 0.22 [0.19, 0.25] | 0.22 [0.16, 0.29] |
| ReachShareFiveZeroKmRetHM | 0.12 [0.1, 0.13] | 0.12 [0.08, 0.18] |
| ReachShareOneZeroKmOpenHM | 0.83 [0.82, 0.85] | 0.83 [0.77, 0.89] |
| ReachShareOneZeroKmOpenLM | 0.93 [0.91, 0.94] | 0.93 [0.89, 0.95] |
| ReachShareOneZeroKmRetHM | 0.89 [0.89, 0.9] | 0.89 [0.83, 0.94] |
| ReachShareOneZeroKmRetLL | 0.31 [0.25, 0.38] | 0.31 [0.21, 0.41] |
| ReachShareOneZeroKmRetLM | 0.67 [0.63, 0.71] | 0.67 [0.51, 0.78] |
| RetDurAlphaFourSixHM | 0.77 [0.77, 0.78] | 0.77 [0.75, 0.8] |
| RetDurAlphaFourSixLL | 0.8 [0.71, 0.86] | 0.8 [0.68, 0.88] |
| RetDurAlphaFourSixLM | 0.75 [0.73, 0.76] | 0.75 [0.71, 0.8] |
| RetDurAlphaThreeFourHM | 0.66 [0.66, 0.67] | 0.66 [0.64, 0.69] |
| RetDurAlphaThreeFourLL | 0.68 [0.62, 0.74] | 0.68 [0.59, 0.75] |
| RetDurAlphaThreeFourLM | 0.67 [0.65, 0.69] | 0.67 [0.64, 0.71] |
| RetDurAlphaTwoThreeHM | 0.52 [0.52, 0.53] | 0.52 [0.5, 0.54] |
| RetDurAlphaTwoThreeLL | 0.51 [0.45, 0.58] | 0.51 [0.4, 0.61] |
| RetDurAlphaTwoThreeLM | 0.5 [0.48, 0.52] | 0.5 [0.46, 0.53] |
| RetraceOneDataAllAlps | 0.49 [0.48, 0.51] | 0.49 [0.46, 0.54] |
| RetraceOneDataAllLL | 0.27 [0.19, 0.35] | 0.27 [0.18, 0.42] |
| RetraceOneDataAllLM | 0.4 [0.38, 0.42] | 0.4 [0.34, 0.45] |
| RetraceOneDataAllPyr | 0.43 [0.39, 0.46] | 0.43 [0.36, 0.52] |
| RetraceOneDataOpenAlps | 0.44 [0.39, 0.5] | 0.44 [0.36, 0.53] |
| RetraceOneDataOpenLM | 0.4 [0.26, 0.54] | 0.4 [0.21, 0.63] |
| RetraceOneDataOpenPyr | 0.54 [0.33, 0.74] | 0.54 [0.26, 0.79] |
| RetraceOneDataRetAlps | 0.49 [0.48, 0.51] | 0.49 [0.46, 0.54] |
| RetraceOneDataRetLL | 0.26 [0.18, 0.36] | 0.26 [0.15, 0.42] |
| RetraceOneDataRetLM | 0.41 [0.38, 0.44] | 0.41 [0.34, 0.48] |
| RetraceOneDataRetPyr | 0.42 [0.38, 0.46] | 0.42 [0.35, 0.53] |
| RetraceOneDiffAllAlps | 0.15 [0.14, 0.16] | 0.15 [0.12, 0.19] |
| RetraceOneDiffAllLL | -0.07 [-0.17, 0.03] | -0.07 [-0.21, 0.09] |
| RetraceOneDiffOpenAlps | 0.13 [0.07, 0.18] | 0.13 [0.04, 0.22] |
| RetraceOneDiffOpenLL | 0.02 [-0.3, 0.54] | 0.02 [-0.35, 0.6] |
| RetraceOneDiffOpenLM | 0.08 [-0.07, 0.24] | 0.08 [-0.12, 0.32] |
| RetraceOneDiffOpenPyr | 0.22 [-0.01, 0.44] | 0.22 [-0.09, 0.49] |
| RetraceOneDiffRetAlps | 0.15 [0.14, 0.16] | 0.15 [0.12, 0.19] |
| RetraceOneNullAllAlps | 0.35 [0.34, 0.35] | 0.35 [0.33, 0.37] |
| RetraceOneNullAllLL | 0.34 [0.27, 0.41] | 0.34 [0.25, 0.45] |
| RetraceOneNullAllLM | 0.33 [0.31, 0.34] | 0.33 [0.3, 0.37] |
| RetraceOneNullAllPyr | 0.36 [0.34, 0.39] | 0.36 [0.32, 0.43] |
| RetraceOneNullOpenAlps | 0.32 [0.3, 0.34] | 0.32 [0.28, 0.37] |
| RetraceOneNullOpenLL | 0.3 [0.2, 0.42] | 0.3 [0.16, 0.49] |
| RetraceOneNullOpenLM | 0.32 [0.27, 0.37] | 0.32 [0.25, 0.4] |
| RetraceOneNullOpenPyr | 0.32 [0.25, 0.39] | 0.32 [0.22, 0.44] |
| RetraceOneNullRetAlps | 0.34 [0.34, 0.35] | 0.34 [0.32, 0.37] |
| RetraceOneNullRetLL | 0.38 [0.29, 0.49] | 0.38 [0.25, 0.56] |
| RetraceOneNullRetLM | 0.32 [0.3, 0.34] | 0.32 [0.29, 0.38] |
| RetraceOneNullRetPyr | 0.35 [0.32, 0.37] | 0.35 [0.31, 0.41] |
| RetraceOneRotAllAlps | 0.13 [0.13, 0.13] | 0.13 [0.13, 0.14] |
| RetraceOneRotAllLL | 0.14 [0.12, 0.18] | 0.14 [0.11, 0.2] |
| RetraceOneRotAllLM | 0.13 [0.13, 0.14] | 0.13 [0.12, 0.14] |
| RetraceOneRotAllPyr | 0.14 [0.13, 0.15] | 0.14 [0.12, 0.17] |
| RetraceOneRotOpenAlps | 0.16 [0.14, 0.18] | 0.16 [0.13, 0.19] |
| RetraceOneRotOpenLM | 0.14 [0.11, 0.18] | 0.14 [0.09, 0.21] |
| RetraceOneRotOpenPyr | 0.17 [0.11, 0.24] | 0.17 [0.1, 0.28] |
| RetraceOneRotRetLL | 0.14 [0.12, 0.18] | 0.14 [0.1, 0.19] |
| RetraceOneRotRetPyr | 0.13 [0.12, 0.14] | 0.13 [0.12, 0.15] |
| RetraceSliceFifteenTwentyAlps | 0.1 [0.09, 0.11] | 0.1 [0.06, 0.16] |
| RetraceSliceFifteenTwentyLM | 0.02 [-0.01, 0.05] | 0.02 [-0.04, 0.08] |
| RetraceSliceFifteenTwentyPyr | 0.01 [-0.04, 0.06] | 0.01 [-0.06, 0.13] |
| RetraceSliceFiveTenAlps | 0.23 [0.21, 0.24] | 0.23 [0.19, 0.26] |
| RetraceSliceFiveTenLL | -0.02 [-0.17, 0.13] | -0.02 [-0.24, 0.22] |
| RetraceSliceFiveTenLM | 0.14 [0.1, 0.18] | 0.14 [0.03, 0.22] |
| RetraceSliceFiveTenPyr | 0.11 [0.05, 0.17] | 0.11 [0.02, 0.25] |
| RetraceSliceTenFifteenAlps | 0.19 [0.17, 0.2] | 0.19 [0.14, 0.24] |
| RetraceSliceTenFifteenLL | -0.05 [-0.18, 0.08] | -0.05 [-0.24, 0.19] |
| RetraceSliceZeroFiveAlps | 0.09 [0.08, 0.1] | 0.09 [0.07, 0.11] |
| RetraceSliceZeroFiveLL | -0.09 [-0.2, 0.04] | -0.09 [-0.25, 0.14] |
| RetraceThreeDataAllAlps | 0.69 [0.68, 0.69] | 0.69 [0.65, 0.72] |
| RetraceThreeDataAllLL | 0.6 [0.49, 0.72] | 0.6 [0.45, 0.79] |
| RetraceThreeDataAllLM | 0.66 [0.63, 0.68] | 0.66 [0.6, 0.71] |
| RetraceThreeDataAllPyr | 0.67 [0.64, 0.7] | 0.67 [0.61, 0.76] |
| RetraceThreeDataOpenAlps | 0.65 [0.6, 0.7] | 0.65 [0.58, 0.74] |
| RetraceThreeDataOpenLM | 0.63 [0.46, 0.78] | 0.63 [0.4, 0.85] |
| RetraceThreeDataRetAlps | 0.68 [0.67, 0.7] | 0.68 [0.65, 0.72] |
| RetraceThreeDataRetLL | 0.59 [0.46, 0.73] | 0.59 [0.4, 0.8] |
| RetraceThreeDataRetLM | 0.66 [0.63, 0.69] | 0.66 [0.59, 0.72] |
| RetraceThreeDataRetPyr | 0.67 [0.63, 0.7] | 0.67 [0.6, 0.76] |
| RetraceThreeDiffAllAlps | 0.05 [0.04, 0.06] | 0.05 [0.02, 0.08] |
| RetraceThreeDiffAllLL | 0.0 [-0.12, 0.12] | 0.0 [-0.15, 0.21] |
| RetraceThreeDiffAllLM | 0.02 [-0.01, 0.06] | 0.02 [-0.04, 0.08] |
| RetraceThreeDiffAllPyr | 0.0 [-0.04, 0.04] | 0.0 [-0.06, 0.11] |
| RetraceThreeDiffOpenLL | 0.08 [-0.34, 0.48] | 0.08 [-0.4, 0.53] |
| RetraceThreeDiffOpenLM | 0.05 [-0.13, 0.22] | 0.05 [-0.22, 0.29] |
| RetraceThreeDiffRetAlps | 0.05 [0.04, 0.06] | 0.05 [0.02, 0.08] |
| RetraceThreeDiffRetLL | -0.07 [-0.2, 0.07] | -0.07 [-0.25, 0.12] |
| RetraceThreeDiffRetLM | 0.03 [-0.01, 0.07] | 0.03 [-0.06, 0.1] |
| RetraceThreeDiffRetPyr | 0.01 [-0.04, 0.05] | 0.01 [-0.07, 0.11] |
| RetraceThreeNullAllAlps | 0.64 [0.63, 0.64] | 0.64 [0.62, 0.66] |
| RetraceThreeNullAllLL | 0.6 [0.52, 0.67] | 0.6 [0.49, 0.72] |
| RetraceThreeNullAllLM | 0.63 [0.61, 0.66] | 0.63 [0.6, 0.69] |
| RetraceThreeNullAllPyr | 0.67 [0.64, 0.69] | 0.67 [0.62, 0.74] |
| RetraceThreeNullOpenAlps | 0.59 [0.56, 0.62] | 0.59 [0.54, 0.65] |
| RetraceThreeNullOpenLL | 0.53 [0.4, 0.67] | 0.53 [0.36, 0.76] |
| RetraceThreeNullOpenLM | 0.58 [0.51, 0.64] | 0.58 [0.48, 0.68] |
| RetraceThreeNullOpenPyr | 0.61 [0.5, 0.71] | 0.61 [0.45, 0.78] |
| RetraceThreeNullRetAlps | 0.63 [0.63, 0.64] | 0.63 [0.61, 0.66] |
| RetraceThreeNullRetLL | 0.66 [0.55, 0.77] | 0.66 [0.51, 0.83] |
| RetraceThreeNullRetLM | 0.62 [0.6, 0.65] | 0.62 [0.58, 0.7] |
| RetraceThreeNullRetPyr | 0.66 [0.63, 0.69] | 0.66 [0.61, 0.72] |
| RolledFactAlignNineThreeFiveZeroHM | 0.0118 [-0.0057, 0.0303] | 0.0118 [-0.0252, 0.0523] |
| RolledFactAlignNineThreeFiveZeroLL | 0.0013 [-0.001, 0.0036] | 0.0013 [-0.0022, 0.0055] |
| RolledFactAlignNineThreeFiveZeroLM | -0.0003 [-0.0268, 0.0211] | -0.0003 [-0.0373, 0.0382] |
| RolledFactAlignOneZeroZeroZeroHM | 0.0209 [0.0192, 0.0227] | 0.0209 [0.0176, 0.0247] |
| RolledFactAlignOneZeroZeroZeroLL | 0.0033 [0.0021, 0.0045] | 0.0033 [0.0017, 0.0055] |
| RolledFactAlignOneZeroZeroZeroLM | 0.0169 [0.0137, 0.0204] | 0.0169 [0.0109, 0.022] |
| RolledFactOwnNineThreeFiveZeroHM | 0.0011 [-0.0135, 0.015] | 0.0011 [-0.0351, 0.0349] |
| RolledFactOwnNineThreeFiveZeroLL | 0.0008 [-0.0006, 0.0021] | 0.0008 [-0.0014, 0.0032] |
| RolledFactOwnNineThreeFiveZeroLM | -0.0017 [-0.0222, 0.0164] | -0.0017 [-0.0326, 0.027] |
| RolledFactOwnOneZeroZeroZeroHM | 0.0202 [0.0189, 0.0218] | 0.0202 [0.0166, 0.0235] |
| RolledFactOwnOneZeroZeroZeroLM | 0.0127 [0.01, 0.0155] | 0.0127 [0.0077, 0.0171] |
| RolledFactRolledNineThreeFiveZeroHM | -0.0107 [-0.0239, 0.0016] | -0.0107 [-0.0323, 0.0066] |
| RolledFactRolledNineThreeFiveZeroLL | -0.0005 [-0.0025, 0.0012] | -0.0005 [-0.0036, 0.0021] |
| RolledFactRolledNineThreeFiveZeroLM | -0.0014 [-0.0157, 0.0116] | -0.0014 [-0.0266, 0.019] |
| RolledFactRolledOneZeroZeroZeroHM | -0.0007 [-0.0019, 0.0006] | -0.0007 [-0.0035, 0.0021] |
| RolledFactRolledOneZeroZeroZeroLL | -0.0022 [-0.003, -0.0013] | -0.0022 [-0.0038, -0.0008] |
| RolledFactRolledOneZeroZeroZeroLM | -0.0042 [-0.0066, -0.0019] | -0.0042 [-0.0078, -0.0005] |
| SameCDiffAllOneZeroLLHM | -0.36 [-0.38, -0.35] | -0.36 [-0.41, -0.31] |
| SameCDiffAllOneZeroLLLM | -0.18 [-0.19, -0.16] | -0.18 [-0.22, -0.13] |
| SameCDiffAllOneZeroLMHM | -0.19 [-0.21, -0.17] | -0.19 [-0.24, -0.13] |
| SameCDiffAllThreeZeroLLHM | -0.47 [-0.5, -0.45] | -0.47 [-0.54, -0.4] |
| SameCDiffAllThreeZeroLLLM | -0.22 [-0.25, -0.2] | -0.22 [-0.28, -0.16] |
| SameCDiffAllThreeZeroLMHM | -0.25 [-0.28, -0.22] | -0.25 [-0.33, -0.16] |
| SameCDiffSameOneZeroLLHM | -0.41 [-0.44, -0.38] | -0.41 [-0.47, -0.35] |
| SameCDiffSameOneZeroLLLM | -0.16 [-0.2, -0.13] | -0.16 [-0.24, -0.1] |
| SameCDiffSameOneZeroLMHM | -0.22 [-0.25, -0.18] | -0.22 [-0.29, -0.15] |
| SameCDiffSameThreeZeroLLHM | -0.51 [-0.57, -0.45] | -0.51 [-0.62, -0.41] |
| SameCDiffSameThreeZeroLLLM | -0.19 [-0.25, -0.15] | -0.19 [-0.33, -0.11] |
| SameCDiffSameThreeZeroLMHM | -0.28 [-0.34, -0.23] | -0.28 [-0.39, -0.17] |
| SameRateALLHM | 0.13 [0.09, 0.17] | 0.13 [0.07, 0.21] |
| SameRateALLLM | 0.12 [0.08, 0.17] | 0.12 [0.06, 0.21] |
| SameRateALMHM | 1.11 [0.93, 1.34] | 1.11 [0.78, 1.61] |
| SameRateBLLHM | 2.73 [2.43, 3.03] | 2.73 [2.29, 3.2] |
| SameRateBLLLM | 0.92 [0.7, 1.21] | 0.92 [0.53, 1.47] |
| SameRateBLMHM | 2.64 [2.36, 2.94] | 2.64 [2.17, 3.07] |
| SameRatioAllLLHM | 18.8 [15.4, 23.2] | 18.8 [12.5, 29.2] |
| SameRatioAllLLLM | 8.0 [6.4, 10.1] | 8.0 [5.0, 13.0] |
| SameRatioAllLMHM | 2.3 [2.1, 2.6] | 2.3 [1.7, 3.2] |
| SameRatioSameLLHM | 21.6 [16.1, 29.5] | 21.6 [12.6, 37.2] |
| SameRatioSameLLLM | 7.7 [5.0, 12.0] | 7.7 [3.6, 17.2] |
| SameRatioSameLMHM | 2.4 [1.9, 2.8] | 2.4 [1.6, 3.4] |
| SearchesPerHourHM | 6.4 [6.3, 6.5] | 6.4 [6.1, 6.6] |
| SearchesPerHourLL | 6.9 [6.7, 7.1] | 6.9 [6.6, 7.3] |
| SearchesPerHourLM | 5.9 [5.8, 6.1] | 5.9 [5.5, 6.4] |
| ShareBreakHM | 42.0 [42.0, 42.0] | 42.0 [41.0, 43.0] |
| ShareBreakLL | 52.0 [52.0, 53.0] | 52.0 [51.0, 54.0] |
| ShareBreakLM | 47.0 [46.0, 47.0] | 47.0 [45.0, 48.0] |
| ShareBtwLandFiveKmHM | 60.0 [58.0, 62.0] | 60.0 [51.0, 68.0] |
| ShareBtwLandFiveKmLL | 46.0 [35.0, 55.0] | 46.0 [31.0, 62.0] |
| ShareBtwLandFiveKmLM | 56.0 [52.0, 59.0] | 56.0 [45.0, 65.0] |
| ShareBtwLandThreeKmHM | 30.0 [29.0, 32.0] | 30.0 [21.0, 40.0] |
| ShareBtwLandThreeKmLL | 36.0 [27.0, 45.0] | 36.0 [23.0, 51.0] |
| ShareBtwLandThreeKmLM | 32.0 [29.0, 36.0] | 32.0 [21.0, 45.0] |
| ShareClimbHM | 27.0 [26.0, 27.0] | 27.0 [25.0, 28.0] |
| ShareClimbLL | 38.0 [37.0, 38.0] | 38.0 [37.0, 39.0] |
| ShareClimbLM | 34.0 [33.0, 34.0] | 34.0 [33.0, 35.0] |
| ShareGlideHM | 58.0 [58.0, 58.0] | 58.0 [57.0, 59.0] |
| ShareGlideLL | 48.0 [47.0, 48.0] | 48.0 [46.0, 49.0] |
| ShareGlideLM | 53.0 [53.0, 54.0] | 53.0 [52.0, 55.0] |
| ShareOpenLandThreeKmHM | 0.29 [0.16, 0.45] | 0.29 [0.08, 0.67] |
| ShareOpenLandThreeKmLL | 0.01 [0.0, 0.05] | 0.01 [0.0, 0.07] |
| ShareOutcomeDetourBtwHM | 51.0 [51.0, 52.0] | 51.0 [49.0, 53.0] |
| ShareOutcomeDetourBtwLL | 39.0 [32.0, 45.0] | 39.0 [29.0, 49.0] |
| ShareOutcomeDetourBtwLM | 44.0 [42.0, 46.0] | 44.0 [41.0, 48.0] |
| ShareOutcomeDetourOpenHM | 48.0 [47.0, 50.0] | 48.0 [46.0, 51.0] |
| ShareOutcomeDetourOpenLL | 37.0 [32.0, 43.0] | 37.0 [28.0, 46.0] |
| ShareOutcomeDetourOpenLM | 40.0 [37.0, 43.0] | 40.0 [35.0, 46.0] |
| ShareOutcomeDetourRetHM | 52.0 [52.0, 53.0] | 52.0 [51.0, 54.0] |
| ShareOutcomeDetourRetLL | 43.0 [39.0, 47.0] | 43.0 [37.0, 49.0] |
| ShareOutcomeDetourRetLM | 47.0 [45.0, 48.0] | 47.0 [44.0, 49.0] |
| ShareOutcomeOtherBtwHM | 13.0 [13.0, 14.0] | 13.0 [12.0, 15.0] |
| ShareOutcomeOtherBtwLL | 9.0 [5.0, 13.0] | 9.0 [3.0, 15.0] |
| ShareOutcomeOtherBtwLM | 13.0 [11.0, 14.0] | 13.0 [9.0, 16.0] |
| ShareOutcomeOtherOpenHM | 30.0 [29.0, 31.0] | 30.0 [28.0, 33.0] |
| ShareOutcomeOtherOpenLL | 30.0 [25.0, 35.0] | 30.0 [23.0, 39.0] |
| ShareOutcomeOtherOpenLM | 35.0 [32.0, 37.0] | 35.0 [30.0, 40.0] |
| ShareOutcomeOtherRetHM | 8.0 [8.0, 8.0] | 8.0 [7.0, 9.0] |
| ShareOutcomeOtherRetLL | 7.0 [6.0, 9.0] | 7.0 [4.0, 10.0] |
| ShareOutcomeOtherRetLM | 9.0 [8.0, 9.0] | 9.0 [7.0, 10.0] |
| ShareOutcomeReturnBtwHM | 36.0 [35.0, 36.0] | 36.0 [33.0, 38.0] |
| ShareOutcomeReturnBtwLL | 53.0 [46.0, 60.0] | 53.0 [41.0, 64.0] |
| ShareOutcomeReturnBtwLM | 43.0 [41.0, 45.0] | 43.0 [39.0, 48.0] |
| ShareOutcomeReturnOpenHM | 21.0 [20.0, 22.0] | 21.0 [19.0, 24.0] |
| ShareOutcomeReturnOpenLL | 32.0 [27.0, 39.0] | 32.0 [24.0, 42.0] |
| ShareOutcomeReturnOpenLM | 25.0 [23.0, 28.0] | 25.0 [21.0, 30.0] |
| ShareOutcomeReturnRetHM | 40.0 [39.0, 40.0] | 40.0 [38.0, 41.0] |
| ShareOutcomeReturnRetLL | 50.0 [46.0, 54.0] | 50.0 [44.0, 56.0] |
| ShareOutcomeReturnRetLM | 45.0 [43.0, 47.0] | 45.0 [42.0, 49.0] |
| ShareRuleAbsBtwHM | 27.6 [26.9, 28.3] | 27.6 [23.5, 32.4] |
| ShareRuleAbsBtwLM | 17.5 [16.2, 18.9] | 17.5 [12.6, 23.0] |
| ShareRuleAbsOpenHM | 17.2 [16.6, 18.0] | 17.2 [14.1, 21.0] |
| ShareRuleAbsOpenLL | 89.4 [87.4, 91.2] | 89.4 [85.1, 93.4] |
| ShareRuleAbsOpenLM | 47.5 [44.8, 50.2] | 47.5 [37.9, 58.8] |
| ShareRuleAbsRetHM | 55.2 [54.1, 56.2] | 55.2 [47.9, 61.8] |
| ShareRuleAbsRetLL | 8.7 [7.1, 10.3] | 8.7 [5.4, 12.4] |
| ShareRuleAbsRetLM | 35.0 [32.8, 37.3] | 35.0 [25.9, 42.1] |
| ShareRulePaperBtwHM | 39.4 [38.3, 40.5] | 39.4 [33.9, 46.0] |
| ShareRulePaperBtwLL | 3.0 [2.3, 3.7] | 3.0 [1.7, 4.5] |
| ShareRulePaperBtwLM | 25.9 [24.3, 27.5] | 25.9 [21.1, 30.7] |
| ShareRulePaperOpenHM | 17.3 [16.6, 18.0] | 17.3 [14.1, 21.0] |
| ShareRulePaperOpenLL | 89.4 [87.4, 91.2] | 89.4 [85.1, 93.4] |
| ShareRulePaperOpenLM | 47.6 [44.8, 50.3] | 47.6 [37.9, 58.8] |
| ShareRulePaperRetHM | 43.3 [42.0, 44.6] | 43.3 [34.9, 51.4] |
| ShareRulePaperRetLL | 7.6 [6.2, 9.1] | 7.6 [4.7, 10.9] |
| ShareRulePaperRetLM | 26.5 [24.6, 28.7] | 26.5 [17.6, 33.9] |
| ShareSearchLM | 13.0 [12.0, 13.0] | 13.0 [12.0, 14.0] |
| ShareTopologyBtwHM | 100.0 [99.0, 102.0] | 100.0 [96.0, 104.0] |
| ShareTopologyBtwLM | 106.0 [98.0, 114.0] | 106.0 [92.0, 123.0] |
| ShareTopologyOpenHM | 90.0 [88.0, 92.0] | 90.0 [86.0, 94.0] |
| ShareTopologyOpenLL | 73.0 [63.0, 83.0] | 73.0 [60.0, 88.0] |
| ShareTopologyOpenLM | 86.0 [80.0, 94.0] | 86.0 [78.0, 100.0] |
| ShareTopologyRetHM | 100.0 [99.0, 102.0] | 100.0 [95.0, 106.0] |
| TermBtwBreaksNineThreeFiveZeroLM | -0.002 [-0.009, 0.0] | -0.002 [-0.027, 0.003] |
| TermBtwBreaksOneZeroZeroZeroHM | 0.004 [0.004, 0.004] | 0.004 [0.004, 0.005] |
| TermBtwBreaksOneZeroZeroZeroLL | 0.006 [0.004, 0.01] | 0.006 [0.003, 0.012] |
| TermBtwFactorizationNineThreeFiveZeroHM | -0.009 [-0.027, 0.007] | -0.009 [-0.063, 0.029] |
| TermBtwFactorizationNineThreeFiveZeroLM | -0.099 [-0.309, 0.039] | -0.099 [-0.74, 0.236] |
| TermBtwFactorizationOneZeroZeroZeroHM | 0.023 [0.022, 0.024] | 0.023 [0.018, 0.028] |
| TermBtwFactorizationOneZeroZeroZeroLL | 0.01 [-0.006, 0.026] | 0.01 [-0.015, 0.035] |
| TermBtwFactorizationOneZeroZeroZeroLM | 0.019 [0.016, 0.024] | 0.019 [0.013, 0.027] |
| TermBtwIntermittencyNineThreeFiveZeroHM | 0.008 [0.006, 0.009] | 0.008 [0.005, 0.011] |
| TermBtwIntermittencyNineThreeFiveZeroLM | 0.003 [-0.002, 0.009] | 0.003 [-0.006, 0.012] |
| TermBtwIntermittencyOneZeroZeroZeroHM | 0.044 [0.043, 0.045] | 0.044 [0.04, 0.048] |
| TermBtwIntermittencyOneZeroZeroZeroLL | 0.052 [0.043, 0.063] | 0.052 [0.038, 0.066] |
| TermBtwIntermittencyOneZeroZeroZeroLM | 0.042 [0.039, 0.044] | 0.042 [0.038, 0.046] |
| TermBtwTopologyNineThreeFiveZeroLM | 1.84 [1.36, 2.993] | 1.84 [1.108, 4.509] |
| TermBtwTopologyOneZeroZeroZeroHM | 0.205 [0.198, 0.211] | 0.205 [0.18, 0.234] |
| TermBtwTopologyOneZeroZeroZeroLL | 0.24 [0.191, 0.295] | 0.24 [0.167, 0.337] |
| TermBtwTopologyOneZeroZeroZeroLM | 0.236 [0.22, 0.253] | 0.236 [0.207, 0.27] |
| TermBtwTotalLnNineThreeFiveZeroLM | 1.743 [1.276, 2.837] | 1.743 [1.074, 4.274] |
| TermBtwTotalLnOneZeroZeroZeroHM | 0.276 [0.269, 0.283] | 0.276 [0.247, 0.31] |
| TermBtwTotalLnOneZeroZeroZeroLL | 0.309 [0.256, 0.365] | 0.309 [0.233, 0.412] |
| TermBtwTotalLnOneZeroZeroZeroLM | 0.302 [0.285, 0.322] | 0.302 [0.269, 0.338] |
| TermFactorizationNineThreeFiveZeroHM | -0.005 [-0.013, 0.003] | -0.005 [-0.033, 0.021] |
| TermFactorizationNineThreeFiveZeroLM | -0.002 [-0.009, 0.005] | -0.002 [-0.016, 0.009] |
| TermFactorizationOneZeroZeroZeroHM | 0.021 [0.02, 0.021] | 0.021 [0.017, 0.024] |
| TermFactorizationOneZeroZeroZeroLM | 0.012 [0.011, 0.014] | 0.012 [0.009, 0.015] |
| TermIntermittencyNineThreeFiveZeroHM | 0.006 [0.006, 0.007] | 0.006 [0.004, 0.008] |
| TermIntermittencyNineThreeFiveZeroLL | 0.004 [0.001, 0.006] | 0.004 [0.001, 0.007] |
| TermIntermittencyNineThreeFiveZeroLM | 0.003 [0.0, 0.006] | 0.003 [-0.002, 0.008] |
| TermIntermittencyOneZeroZeroZeroAlps | 0.04 [0.039, 0.04] | 0.04 [0.037, 0.043] |
| TermIntermittencyOneZeroZeroZeroHM | 0.041 [0.04, 0.042] | 0.041 [0.038, 0.044] |
| TermIntermittencyOneZeroZeroZeroLL | 0.032 [0.031, 0.034] | 0.032 [0.03, 0.035] |
| TermIntermittencyOneZeroZeroZeroLM | 0.04 [0.039, 0.042] | 0.04 [0.038, 0.042] |
| TermIntermittencyOneZeroZeroZeroPyr | 0.053 [0.051, 0.056] | 0.053 [0.046, 0.058] |
| TermOpenBreaksOneZeroZeroZeroLL | 0.002 [0.002, 0.002] | 0.002 [0.002, 0.003] |
| TermOpenFactorizationNineThreeFiveZeroHM | 0.008 [0.005, 0.011] | 0.008 [0.003, 0.015] |
| TermOpenFactorizationOneZeroZeroZeroHM | 0.018 [0.017, 0.02] | 0.018 [0.016, 0.021] |
| TermOpenFactorizationOneZeroZeroZeroLM | 0.008 [0.007, 0.009] | 0.008 [0.007, 0.01] |
| TermOpenIntermittencyNineThreeFiveZeroHM | 0.009 [0.006, 0.011] | 0.009 [0.005, 0.012] |
| TermOpenIntermittencyNineThreeFiveZeroLL | 0.004 [0.002, 0.006] | 0.004 [0.001, 0.007] |
| TermOpenIntermittencyOneZeroZeroZeroHM | 0.044 [0.043, 0.045] | 0.044 [0.041, 0.047] |
| TermOpenIntermittencyOneZeroZeroZeroLL | 0.031 [0.03, 0.033] | 0.031 [0.029, 0.034] |
| TermOpenIntermittencyOneZeroZeroZeroLM | 0.04 [0.038, 0.041] | 0.04 [0.037, 0.043] |
| TermOpenTopologyNineThreeFiveZeroHM | 0.154 [0.14, 0.17] | 0.154 [0.125, 0.2] |
| TermOpenTopologyNineThreeFiveZeroLL | 0.014 [0.012, 0.017] | 0.014 [0.011, 0.019] |
| TermOpenTopologyNineThreeFiveZeroLM | 0.063 [0.051, 0.076] | 0.063 [0.041, 0.088] |
| TermOpenTopologyOneZeroZeroZeroHM | 0.096 [0.092, 0.1] | 0.096 [0.085, 0.107] |
| TermOpenTopologyOneZeroZeroZeroLL | 0.017 [0.016, 0.018] | 0.017 [0.015, 0.019] |
| TermOpenTopologyOneZeroZeroZeroLM | 0.045 [0.043, 0.048] | 0.045 [0.039, 0.053] |
| TermOpenTotalLnNineThreeFiveZeroHM | 0.171 [0.156, 0.189] | 0.171 [0.138, 0.221] |
| TermOpenTotalLnNineThreeFiveZeroLL | 0.019 [0.016, 0.023] | 0.019 [0.014, 0.025] |
| TermOpenTotalLnNineThreeFiveZeroLM | 0.072 [0.059, 0.089] | 0.072 [0.047, 0.102] |
| TermOpenTotalLnOneZeroZeroZeroHM | 0.162 [0.157, 0.167] | 0.162 [0.148, 0.177] |
| TermOpenTotalLnOneZeroZeroZeroLL | 0.052 [0.05, 0.055] | 0.052 [0.047, 0.057] |
| TermOpenTotalLnOneZeroZeroZeroLM | 0.097 [0.093, 0.101] | 0.097 [0.088, 0.107] |
| TermRetBreaksNineThreeFiveZeroHM | 0.001 [0.0, 0.001] | 0.001 [0.0, 0.002] |
| TermRetBreaksOneZeroZeroZeroHM | 0.003 [0.003, 0.003] | 0.003 [0.003, 0.004] |
| TermRetBreaksOneZeroZeroZeroLL | 0.009 [0.007, 0.012] | 0.009 [0.006, 0.014] |
| TermRetBreaksOneZeroZeroZeroLM | 0.005 [0.004, 0.005] | 0.005 [0.004, 0.006] |
| TermRetFactorizationNineThreeFiveZeroHM | -0.015 [-0.041, 0.006] | -0.015 [-0.126, 0.113] |
| TermRetFactorizationOneZeroZeroZeroHM | 0.021 [0.02, 0.022] | 0.021 [0.017, 0.024] |
| TermRetFactorizationOneZeroZeroZeroLL | 0.032 [0.018, 0.047] | 0.032 [0.013, 0.055] |
| TermRetFactorizationOneZeroZeroZeroLM | 0.021 [0.018, 0.024] | 0.021 [0.014, 0.028] |
| TermRetIntermittencyNineThreeFiveZeroHM | 0.006 [0.005, 0.007] | 0.006 [0.003, 0.008] |
| TermRetIntermittencyNineThreeFiveZeroLM | 0.0 [-0.004, 0.003] | 0.0 [-0.006, 0.007] |
| TermRetIntermittencyOneZeroZeroZeroHM | 0.038 [0.037, 0.039] | 0.038 [0.035, 0.041] |
| TermRetIntermittencyOneZeroZeroZeroLL | 0.052 [0.045, 0.058] | 0.052 [0.042, 0.061] |
| TermRetIntermittencyOneZeroZeroZeroLM | 0.041 [0.039, 0.043] | 0.041 [0.038, 0.045] |
| TermRetTopologyNineThreeFiveZeroHM | 1.863 [1.687, 2.086] | 1.863 [1.391, 2.838] |
| TermRetTopologyOneZeroZeroZeroHM | 0.131 [0.127, 0.135] | 0.131 [0.116, 0.149] |
| TermRetTopologyOneZeroZeroZeroLL | 0.299 [0.26, 0.344] | 0.299 [0.24, 0.375] |
| TermRetTopologyOneZeroZeroZeroLM | 0.179 [0.168, 0.192] | 0.179 [0.157, 0.215] |
| TermRetTotalLnNineThreeFiveZeroHM | 1.854 [1.678, 2.07] | 1.854 [1.396, 2.769] |
| TermRetTotalLnOneZeroZeroZeroHM | 0.193 [0.188, 0.198] | 0.193 [0.176, 0.212] |
| TermRetTotalLnOneZeroZeroZeroLL | 0.392 [0.345, 0.446] | 0.392 [0.321, 0.485] |
| TermRetTotalLnOneZeroZeroZeroLM | 0.245 [0.232, 0.26] | 0.245 [0.219, 0.289] |
| TermTopologyNineThreeFiveZeroLL | 0.02 [0.016, 0.025] | 0.02 [0.014, 0.03] |
| TermTopologyNineThreeFiveZeroLM | 0.421 [0.33, 0.544] | 0.421 [0.197, 0.794] |
| TermTopologyOneZeroZeroZeroAlps | 0.141 [0.137, 0.145] | 0.141 [0.125, 0.16] |
| TermTopologyOneZeroZeroZeroHM | 0.146 [0.142, 0.151] | 0.146 [0.131, 0.167] |
| TermTopologyOneZeroZeroZeroLL | 0.023 [0.021, 0.025] | 0.023 [0.019, 0.028] |
| TermTopologyOneZeroZeroZeroLM | 0.103 [0.097, 0.11] | 0.103 [0.085, 0.123] |
| TermTopologyOneZeroZeroZeroPyr | 0.223 [0.209, 0.237] | 0.223 [0.178, 0.252] |
| TermTotalLnNineThreeFiveZeroLL | 0.025 [0.02, 0.03] | 0.025 [0.018, 0.036] |
| TermTotalLnNineThreeFiveZeroLM | 0.422 [0.334, 0.542] | 0.422 [0.203, 0.784] |
| TermTotalLnOneZeroZeroZeroHM | 0.211 [0.207, 0.216] | 0.211 [0.194, 0.236] |
| TermTotalLnOneZeroZeroZeroLL | 0.059 [0.056, 0.062] | 0.059 [0.052, 0.067] |
| TermTotalLnOneZeroZeroZeroLM | 0.16 [0.153, 0.167] | 0.16 [0.139, 0.183] |
| ThermalOtherDayAlps | 14.5 [14.0, 15.0] | 14.5 [13.2, 16.1] |
| ThermalOtherDayLM | 6.4 [5.6, 7.4] | 6.4 [4.8, 8.8] |
| ThermalOtherDayPyr | 11.6 [9.8, 13.5] | 11.6 [8.7, 16.3] |
| ThermalOwnAlps | 17.3 [16.6, 18.0] | 17.3 [15.7, 19.0] |
| ThermalOwnInAlps | 29.2 [28.2, 30.3] | 29.2 [27.2, 31.2] |
| ThermalOwnInLL | 24.4 [0.0, 44.7] | 24.4 [0.0, 48.4] |
| ThermalOwnInLM | 17.5 [15.0, 20.1] | 17.5 [12.7, 21.7] |
| ThermalOwnInPyr | 33.6 [28.9, 38.7] | 33.6 [25.2, 42.0] |
| ThermalOwnLM | 8.3 [7.0, 9.7] | 8.3 [5.6, 10.9] |
| ThermalOwnMinusOtherDayAlps | 2.8 [2.3, 3.3] | 2.8 [1.9, 3.7] |
| ThermalOwnMinusOtherDayLL | 2.7 [-4.3, 9.9] | 2.7 [-12.0, 11.3] |
| ThermalOwnMinusOtherDayPyr | 6.3 [3.8, 9.0] | 6.3 [2.1, 11.8] |
| ThermalOwnMinusSameDayAlps | -0.2 [-0.8, 0.3] | -0.2 [-1.1, 0.6] |
| ThermalOwnMinusSameDayInLL | -13.9 [-31.3, 8.5] | -13.9 [-46.0, 10.0] |
| ThermalOwnMinusSameDayInPyr | 1.9 [-2.6, 6.3] | 1.9 [-7.8, 8.5] |
| ThermalOwnMinusSameDayLL | -4.4 [-10.9, 1.5] | -4.4 [-15.3, 3.6] |
| ThermalOwnMinusSameDayPyr | 0.7 [-1.8, 3.1] | 0.7 [-4.8, 4.4] |
| ThermalOwnPyr | 17.9 [15.1, 20.9] | 17.9 [13.3, 25.4] |
| ThermalRotatedAlps | 3.0 [2.8, 3.2] | 3.0 [2.7, 3.4] |
| ThermalRotatedLM | 2.0 [1.6, 2.6] | 2.0 [1.4, 3.0] |
| ThermalRotatedPyr | 3.6 [2.6, 5.0] | 3.6 [2.0, 6.2] |
| ThermalSameDayAlps | 17.5 [16.9, 18.1] | 17.5 [16.1, 19.3] |
| ThermalSameDayInAlps | 29.2 [28.3, 30.1] | 29.2 [27.3, 31.1] |
| ThermalSameDayInLM | 21.5 [19.0, 24.0] | 21.5 [17.4, 27.4] |
| ThermalSameDayInPyr | 31.6 [28.2, 35.3] | 31.6 [27.0, 38.6] |
| ThermalSameDayLM | 10.6 [9.2, 12.1] | 10.6 [8.4, 13.6] |
| ThermalSameDayPyr | 17.2 [14.9, 19.6] | 17.2 [13.6, 24.0] |
| VCrossTenDataAllAlps | -0.62 [-0.64, -0.61] | -0.62 [-0.66, -0.58] |
| VCrossTenDataAllLL | -0.52 [-0.69, -0.34] | -0.52 [-0.76, -0.25] |
| VCrossTenDataAllLM | -0.6 [-0.64, -0.55] | -0.6 [-0.68, -0.52] |
| VCrossTenDataAllPyr | -0.56 [-0.62, -0.49] | -0.56 [-0.71, -0.43] |
| VCrossTenDataRetAlps | -0.63 [-0.65, -0.62] | -0.63 [-0.67, -0.58] |
| VCrossTenDataRetLL | -0.45 [-0.68, -0.22] | -0.45 [-0.79, -0.07] |
| VCrossTenDataRetLM | -0.6 [-0.65, -0.55] | -0.6 [-0.69, -0.5] |
| VCrossTenDataRetPyr | -0.59 [-0.66, -0.51] | -0.59 [-0.75, -0.46] |
| VCrossTenNullAllAlps | -0.42 [-0.44, -0.4] | -0.42 [-0.46, -0.37] |
| VCrossTenNullAllLM | -0.43 [-0.49, -0.37] | -0.43 [-0.52, -0.3] |
| VCrossTenNullAllPyr | -0.32 [-0.39, -0.26] | -0.32 [-0.42, -0.21] |
| VCrossTenNullRetAlps | -0.45 [-0.47, -0.43] | -0.45 [-0.49, -0.4] |
| VCrossTenNullRetLL | -0.35 [-0.57, -0.12] | -0.35 [-0.67, -0.02] |
| VCrossTenNullRetLM | -0.46 [-0.53, -0.39] | -0.46 [-0.57, -0.33] |
| VCrossTenNullRetPyr | -0.39 [-0.47, -0.31] | -0.39 [-0.5, -0.25] |
| VRetraceOneDiffAllAlps | 0.15 [0.14, 0.16] | 0.15 [0.12, 0.19] |
| VRetraceOneDiffAllLL | -0.07 [-0.17, 0.03] | -0.07 [-0.21, 0.09] |
| VRetraceOneDiffRetAlps | 0.15 [0.14, 0.16] | 0.15 [0.12, 0.19] |
| WindAirCCalmHM | 0.33 [0.31, 0.34] | 0.33 [0.29, 0.37] |
| WindAirCCalmLL | 0.47 [0.4, 0.54] | 0.47 [0.35, 0.59] |
| WindAirCCalmLM | 0.4 [0.36, 0.43] | 0.4 [0.33, 0.46] |
| WindAirCFourHM | 0.27 [0.15, 0.39] | 0.27 [0.09, 0.47] |
| WindAirCFourLL | 0.52 [0.5, 0.53] | 0.52 [0.49, 0.54] |
| WindAirCFourLM | 0.4 [0.36, 0.44] | 0.4 [0.33, 0.48] |
| WindAirCThreeHM | 0.28 [0.24, 0.33] | 0.28 [0.21, 0.36] |
| WindAirCThreeLL | 0.5 [0.48, 0.53] | 0.5 [0.45, 0.55] |
| WindAirCThreeLM | 0.41 [0.37, 0.44] | 0.41 [0.35, 0.46] |
| WindAirCTwoHM | 0.31 [0.29, 0.33] | 0.31 [0.26, 0.37] |
| WindAirCTwoLL | 0.5 [0.45, 0.54] | 0.5 [0.43, 0.57] |
| WindAirCTwoLM | 0.38 [0.36, 0.41] | 0.38 [0.33, 0.44] |
| WindAirCalmHM | 3.15 [2.99, 3.3] | 3.15 [2.81, 3.48] |
| WindAirCalmLL | 1.56 [0.87, 2.33] | 1.56 [0.59, 2.78] |
| WindAirCalmLM | 2.36 [2.03, 2.72] | 2.36 [1.81, 2.97] |
| WindAirCtlCalmHM | 3.15 [2.99, 3.3] | 3.15 [2.81, 3.48] |
| WindAirCtlCalmLL | 1.56 [0.87, 2.33] | 1.56 [0.59, 2.78] |
| WindAirCtlCalmLM | 2.36 [2.03, 2.72] | 2.36 [1.81, 2.97] |
| WindAirCtlCovHM | 3.14 [3.0, 3.27] | 3.14 [2.84, 3.4] |
| WindAirCtlCovLL | 1.73 [1.56, 1.91] | 1.73 [1.5, 2.02] |
| WindAirCtlCovLM | 2.29 [2.11, 2.46] | 2.29 [1.94, 2.59] |
| WindAirCtlFourHM | 3.65 [2.24, 5.63] | 3.65 [1.7, 6.53] |
| WindAirCtlFourLL | 1.86 [1.66, 2.08] | 1.86 [1.57, 2.2] |
| WindAirCtlFourLM | 2.2 [1.8, 2.63] | 2.2 [1.56, 3.0] |
| WindAirCtlThreeHM | 3.2 [2.68, 3.76] | 3.2 [2.35, 4.02] |
| WindAirCtlThreeLL | 1.48 [1.22, 1.78] | 1.48 [1.08, 1.99] |
| WindAirCtlThreeLM | 2.15 [1.82, 2.47] | 2.15 [1.67, 2.67] |
| WindAirCtlTwoHM | 3.08 [2.86, 3.31] | 3.08 [2.66, 3.52] |
| WindAirCtlTwoLL | 1.73 [1.31, 2.18] | 1.73 [1.13, 2.41] |
| WindAirCtlTwoLM | 2.38 [2.07, 2.69] | 2.38 [1.85, 2.91] |
| WindAirFourHM | 3.65 [2.24, 5.63] | 3.65 [1.7, 6.53] |
| WindAirFourLL | 1.86 [1.66, 2.08] | 1.86 [1.57, 2.2] |
| WindAirFourLM | 2.2 [1.8, 2.63] | 2.2 [1.56, 3.0] |
| WindAirRatioHM | 1.96 [1.47, 2.79] | 1.96 [1.28, 3.38] |
| WindAirThreeHM | 3.2 [2.68, 3.76] | 3.2 [2.35, 4.02] |
| WindAirThreeLL | 1.48 [1.22, 1.78] | 1.48 [1.08, 1.99] |
| WindAirThreeLM | 2.15 [1.82, 2.47] | 2.15 [1.67, 2.67] |
| WindAirTwoHM | 3.08 [2.86, 3.31] | 3.08 [2.66, 3.52] |
| WindAirTwoLL | 1.73 [1.31, 2.18] | 1.73 [1.13, 2.41] |
| WindAirTwoLM | 2.38 [2.07, 2.69] | 2.38 [1.85, 2.91] |
| WindCovAirCTenHM | 0.32 [0.31, 0.33] | 0.32 [0.29, 0.36] |
| WindCovAirCTenLL | 0.51 [0.49, 0.52] | 0.51 [0.48, 0.53] |
| WindCovAirCTenLM | 0.4 [0.38, 0.42] | 0.4 [0.36, 0.44] |
| WindCovAirCThreeZeroHM | 0.13 [0.12, 0.15] | 0.13 [0.08, 0.19] |
| WindCovAirCThreeZeroLL | 0.35 [0.32, 0.39] | 0.35 [0.29, 0.41] |
| WindCovAirCThreeZeroLM | 0.19 [0.15, 0.22] | 0.19 [0.13, 0.26] |
| WindCovGroundCTenHM | 0.44 [0.42, 0.45] | 0.44 [0.4, 0.48] |
| WindCovGroundCTenLL | 0.85 [0.84, 0.85] | 0.85 [0.83, 0.86] |
| WindCovGroundCTenLM | 0.67 [0.65, 0.68] | 0.67 [0.62, 0.71] |
| WindCovGroundCThreeZeroHM | 0.23 [0.22, 0.25] | 0.23 [0.18, 0.3] |
| WindCovGroundCThreeZeroLL | 0.78 [0.76, 0.79] | 0.78 [0.75, 0.81] |
| WindCovGroundCThreeZeroLM | 0.52 [0.49, 0.55] | 0.52 [0.45, 0.59] |
| WindGCCalmHM | 0.4 [0.39, 0.42] | 0.4 [0.37, 0.44] |
| WindGCCalmLL | 0.63 [0.54, 0.69] | 0.63 [0.49, 0.73] |
| WindGCCalmLM | 0.51 [0.47, 0.55] | 0.51 [0.44, 0.59] |
| WindGCFourHM | 0.65 [0.55, 0.73] | 0.65 [0.48, 0.78] |
| WindGCFourLL | 0.88 [0.87, 0.88] | 0.88 [0.86, 0.89] |
| WindGCFourLM | 0.8 [0.78, 0.82] | 0.8 [0.76, 0.84] |
| WindGCThreeHM | 0.54 [0.5, 0.59] | 0.54 [0.47, 0.62] |
| WindGCThreeLL | 0.81 [0.8, 0.83] | 0.81 [0.79, 0.84] |
| WindGCThreeLM | 0.72 [0.7, 0.75] | 0.72 [0.68, 0.77] |
| WindGCTwoHM | 0.47 [0.45, 0.5] | 0.47 [0.42, 0.53] |
| WindGCTwoLL | 0.77 [0.74, 0.8] | 0.77 [0.72, 0.81] |
| WindGCTwoLM | 0.63 [0.61, 0.66] | 0.63 [0.58, 0.68] |
| WindGCalmHM | 2.69 [2.54, 2.84] | 2.69 [2.41, 2.99] |
| WindGCalmLL | 1.01 [0.51, 1.67] | 1.01 [0.31, 2.13] |
| WindGCalmLM | 1.74 [1.45, 2.07] | 1.74 [1.21, 2.3] |
| WindGFourHM | 1.16 [0.45, 1.99] | 1.16 [0.26, 2.44] |
| WindGFourLL | 0.06 [0.03, 0.1] | 0.06 [0.02, 0.13] |
| WindGFourLM | 0.31 [0.18, 0.5] | 0.31 [0.11, 0.62] |
| WindGThreeHM | 1.73 [1.38, 2.14] | 1.73 [1.14, 2.36] |
| WindGThreeLL | 0.22 [0.13, 0.33] | 0.22 [0.1, 0.41] |
| WindGTwoHM | 2.17 [1.96, 2.39] | 2.17 [1.77, 2.59] |
| WindGTwoLL | 0.36 [0.18, 0.6] | 0.36 [0.11, 0.73] |
| WindGTwoLM | 1.15 [0.92, 1.41] | 1.15 [0.76, 1.59] |
| WindGroundCalmHM | 2.69 [2.54, 2.84] | 2.69 [2.41, 2.99] |
| WindGroundCalmLL | 1.01 [0.51, 1.67] | 1.01 [0.31, 2.13] |
| WindGroundCalmLM | 1.74 [1.45, 2.07] | 1.74 [1.21, 2.3] |
| WindGroundFourHM | 1.16 [0.45, 1.99] | 1.16 [0.26, 2.44] |
| WindGroundFourLL | 0.06 [0.03, 0.1] | 0.06 [0.02, 0.13] |
| WindGroundFourLM | 0.31 [0.18, 0.5] | 0.31 [0.11, 0.62] |
| WindGroundThreeHM | 1.73 [1.38, 2.14] | 1.73 [1.14, 2.36] |
| WindGroundThreeLL | 0.22 [0.13, 0.33] | 0.22 [0.1, 0.41] |
| WindGroundTwoHM | 2.17 [1.96, 2.39] | 2.17 [1.77, 2.59] |
| WindGroundTwoLL | 0.36 [0.18, 0.6] | 0.36 [0.11, 0.73] |
| WindGroundTwoLM | 1.15 [0.92, 1.41] | 1.15 [0.76, 1.59] |
| WindNoiseCalmHM | 3.09 [2.95, 3.25] | 3.09 [2.79, 3.38] |
| WindNoiseCalmLM | 2.43 [2.1, 2.79] | 2.43 [1.87, 3.01] |
| WindNoiseCovHM | 3.09 [2.96, 3.21] | 3.09 [2.84, 3.33] |
| WindNoiseCovLL | 2.02 [1.86, 2.19] | 2.02 [1.76, 2.29] |
| WindNoiseCovLM | 2.41 [2.23, 2.57] | 2.41 [2.09, 2.74] |
| WindNoiseFourHM | 3.28 [1.93, 5.01] | 3.28 [1.4, 5.84] |
| WindNoiseFourLL | 2.06 [1.86, 2.31] | 2.06 [1.76, 2.38] |
| WindNoiseFourLM | 2.24 [1.83, 2.69] | 2.24 [1.56, 3.04] |
| WindNoiseThreeHM | 3.14 [2.67, 3.65] | 3.14 [2.4, 4.01] |
| WindNoiseThreeLL | 1.93 [1.64, 2.26] | 1.93 [1.47, 2.43] |
| WindNoiseThreeLM | 2.32 [1.98, 2.65] | 2.32 [1.82, 2.85] |
| WindNoiseTwoHM | 3.05 [2.84, 3.28] | 3.05 [2.63, 3.49] |
| WindNoiseTwoLL | 2.06 [1.58, 2.6] | 2.06 [1.37, 2.85] |
| WindNoiseTwoLM | 2.55 [2.25, 2.89] | 2.55 [1.98, 3.06] |
| WindRatioCalmHM | 2.7 [1.6, 5.2] | 2.7 [1.2, 8.5] |
| WindRatioCalmLM | 1.7 [1.0, 3.4] | 1.7 [0.7, 5.6] |
| WindRetGroundCalmHM | 4.0 [3.9, 4.1] | 4.0 [3.7, 4.3] |
| WindRetGroundCalmLL | 3.8 [2.9, 4.9] | 3.8 [2.5, 5.7] |
| WindRetGroundCalmLM | 3.7 [3.4, 4.0] | 3.7 [3.2, 4.2] |
| WindRetGroundFourHM | 4.1 [2.2, 6.0] | 4.1 [1.5, 6.9] |
| WindRetGroundThreeHM | 4.0 [3.5, 4.6] | 4.0 [3.2, 5.0] |
| WindRetGroundTopLL | 5.7 [4.0, 7.5] | 5.7 [3.3, 8.6] |
| WindRetGroundTopLM | 6.3 [4.7, 7.9] | 6.3 [3.5, 9.7] |
| WindRetGroundTwoHM | 3.9 [3.8, 4.1] | 3.9 [3.5, 4.3] |
| WindScaleRateDownHM | 3.03 [2.89, 3.16] | 3.03 [2.75, 3.3] |
| WindScaleRateDownLM | 1.88 [1.7, 2.04] | 1.88 [1.53, 2.2] |
| WindScaleRateNomHM | 3.14 [3.0, 3.27] | 3.14 [2.84, 3.4] |
| WindScaleRateNomLL | 1.73 [1.56, 1.91] | 1.73 [1.5, 2.02] |
| WindScaleRateNomLM | 2.29 [2.11, 2.46] | 2.29 [1.94, 2.59] |
| WindScaleRateUpHM | 3.25 [3.11, 3.38] | 3.25 [2.96, 3.53] |
| WindScaleRateUpLL | 3.61 [3.36, 3.87] | 3.61 [3.16, 4.08] |
| WindScaleRateUpLM | 2.99 [2.79, 3.19] | 2.99 [2.64, 3.37] |
| WindScaleRatioDownHM | 3.59 [3.09, 4.18] | 3.59 [2.8, 4.55] |
| WindScaleRatioNomHM | 1.81 [1.62, 2.02] | 1.81 [1.51, 2.15] |
| WindScaleRatioStdDownHM | 2.57 [1.79, 4.13] | 2.57 [1.53, 5.2] |
| WindScaleRatioStdNomHM | 1.96 [1.47, 2.79] | 1.96 [1.28, 3.38] |
| WindScaleRatioStdUpHM | 1.43 [1.11, 1.86] | 1.43 [1.01, 2.27] |
| ZetaDevFourHM | -0.05 [-0.05, -0.05] | -0.05 [-0.06, -0.04] |
| ZetaDevFourLM | -0.07 [-0.08, -0.07] | -0.07 [-0.09, -0.06] |
| ZetaFlatnessThreeThreeEightZeroHM | 1.83 [1.81, 1.85] | 1.83 [1.74, 1.92] |
| ZetaFlatnessThreeThreeEightZeroLL | 1.15 [1.13, 1.17] | 1.15 [1.11, 1.2] |
| ZetaFlatnessThreeThreeEightZeroLM | 1.64 [1.6, 1.68] | 1.64 [1.54, 1.74] |
| ZetaFlatnessThreeTwoZeroHM | 1.99 [1.97, 2.0] | 1.99 [1.94, 2.05] |
| ZetaFlatnessThreeTwoZeroLL | 1.63 [1.61, 1.65] | 1.63 [1.58, 1.68] |
| ZetaFlatnessThreeTwoZeroLM | 1.89 [1.88, 1.91] | 1.89 [1.85, 1.94] |

## Added

AirCalKHM, AirCalKLL, AirCalKLM, AirCalRateHM, AirCalRateLL, AirCalRateLM, AirCalRatioHM, AirCalRatioLM, AirCalRatioStdHM, AirCalRatioStdLM, AirNomRateHM, AirNomRateLL, AirNomRateLM, AirNomRatioHM, AirNomRatioLM, AirNomRatioStdHM, AirNomRatioStdLM, ThermalReuseCorridorNullAll, ThermalReuseCorridorNullAlps, ThermalReuseCorridorNullHM, ThermalReuseCorridorNullLL, ThermalReuseCorridorNullLM, ThermalReuseCorridorNullPyr, ThermalReuseDataAll, ThermalReuseDataAlps, ThermalReuseDataHM, ThermalReuseDataLL, ThermalReuseDataLM, ThermalReuseDataMinusCorridorNullAll, ThermalReuseDataMinusCorridorNullAlps, ThermalReuseDataMinusCorridorNullHM, ThermalReuseDataMinusCorridorNullLL, ThermalReuseDataMinusCorridorNullLM, ThermalReuseDataMinusCorridorNullPyr, ThermalReuseDataPyr, ThermalReuseNTbAll, ThermalReuseNTbAlps, ThermalReuseNTbHM, ThermalReuseNTbLL, ThermalReuseNTbLM, ThermalReuseNTbPyr, ThermalReuseOtherDayAll, ThermalReuseOtherDayAlps, ThermalReuseOtherDayHM, ThermalReuseOtherDayLL, ThermalReuseOtherDayLM, ThermalReuseOtherDayPyr, ThermalReuseSameDayAll, ThermalReuseSameDayAlps, ThermalReuseSameDayCorridorNullAll, ThermalReuseSameDayCorridorNullAlps, ThermalReuseSameDayCorridorNullHM, ThermalReuseSameDayCorridorNullLL, ThermalReuseSameDayCorridorNullLM, ThermalReuseSameDayCorridorNullPyr, ThermalReuseSameDayHM, ThermalReuseSameDayLL, ThermalReuseSameDayLM, ThermalReuseSameDayMinusCorridorNullAll, ThermalReuseSameDayMinusCorridorNullAlps, ThermalReuseSameDayMinusCorridorNullHM, ThermalReuseSameDayMinusCorridorNullLL, ThermalReuseSameDayMinusCorridorNullLM, ThermalReuseSameDayMinusCorridorNullPyr, ThermalReuseSameDayPyr

## Removed


