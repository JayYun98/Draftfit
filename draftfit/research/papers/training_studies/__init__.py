"""Versioned, independent CPU studies. Importing does not run any study."""

from . import adaptation, blocks, control, memory, objectives

STUDIES = {
    "2603.09527v2": adaptation.exercise_eda,
    "2609.07108v3": adaptation.exercise_cotrain,
    "2609.24150v2": objectives.exercise_acceptance,
    "2610.34103v3": adaptation.exercise_t2d,
    "2610.37778v1": objectives.exercise_mdraft,
    "2610.38331v2": objectives.exercise_soft_mtp,
    "2611.00588v1": objectives.exercise_tvp,
    "2611.02846v1": objectives.exercise_specopd,
    "2611.07959v1": objectives.exercise_cord,
    "2611.23463v1": adaptation.exercise_fact,
    "2611.25813v1": adaptation.exercise_gemma,
    "2611.31256v1": objectives.exercise_fredraft,
    "2611.31638v1": blocks.exercise_wavefront,
    "2611.33004v2": blocks.exercise_lego,
    "2611.34776v1": memory.exercise_dfly2,
    "2611.35534v1": memory.exercise_speczip,
    "2611.37561v2": adaptation.exercise_dmtp,
    "2611.38735v1": blocks.exercise_arbora,
    "2612.00081v1": control.exercise_workload,
    "2612.01990v1": control.exercise_rivet,
    "2612.02985v1": blocks.exercise_linear_spec,
    "2612.06227v1": blocks.exercise_headstart,
    "2612.08211v1": control.exercise_spirit,
    "2612.14420v1": memory.exercise_hidraft,
    "2612.16478v1": memory.exercise_opq,
}
