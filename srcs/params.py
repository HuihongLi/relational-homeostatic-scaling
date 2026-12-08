from dataclasses import dataclass

@dataclass
class Params:
    """Default model, stimulus and plasticity parameters (Table 1 of the manuscript).
    Couplings are total in-weights per postsynaptic neuron, in units of the threshold."""
    # network and neuron
    N_IN: int = 1000;  N_PER: int = 1000;  N_LAY: int = 10;  P_CON: float = 0.5
    GATE: float = 3.                      # J_EF
    NOISE: float = 0.169                  # sigma/V_th, where J_EF^0 = J_EF^*
    DELAY: float = 2;  TAU_M: float = 20.;  TAU_SYN: float = 10.;  THR: float = 1.;  REFR: float = 5
    FRAC_I: float = 0.25;  P_EI: float = 0.1;  TAU_SYN_I: float = 10.
    W_EI: float = 1.0                     # J_IE, E->I
    W_IE: float = 0.2                     # J_EI, I->E
    W_II: float = 0.5;  W_EE_REC: float = 0.3
    # plasticity. The traces are raw spike sums (~ r * TAU_TRACE), so ETA = 0.02 per Hz.
    KAPPA: float = 1.0;  TAU_TRACE: float = 1000.;  ETA: float = 0.02
    TAU_PRE_STDP: float = 20;  TAU_POST_STDP: float = 20;  DAPRE: float = 1e-5;  DAPOST_SCALE: float = 1.10
    # stimulus. Training is one unbroken stream of AR_DUR-ms epochs; the frozen test pads
    # the stimulus with T_PRE_EVAL / T_POST_EVAL ms of silence and ramps it with AR_TAU_ENV.
    AR_RATE: float = 30.;  AR_DUR: float = 500;  BG_RATE: float = 1.0
    AR_CV: float = 1.0;  AR_TAU_ENV: float = 20.;  AR_C_SHARED: float = 0.3;  AR_TAU_OU: float = 50.
    T_PRE_EVAL: int = 200;  T_POST_EVAL: int = 200
