"""fmcwsim — educational, block-by-block FMCW radar simulator.

Signal chain (modules are added one increment at a time; see docs/ROADMAP.md and docs/STAGE_STATE.json):
    Stage 1  waveform.py                         generator / VCO (NB-A), accepted
    Stage 2  transmitter.py, antenna.py,         ideal TX amplifier, complex envelope, ideal gain-only antenna,
             tx_chain.py                         integrated transmit chain (NB-B1)
    Stage 3  target.py                           increment 3.1: one stationary point target, lossless delayed
                                                 replica (NB-B2)
             radar_equation.py                   increment 3.2: echo power up to the radar's aperture plane (radar
                                                 range equation, sigma = |Gamma|^2 sigma_ref); no receive antenna,
                                                 no voltage
             moving_target.py                    increment 3.3: one point target at constant radial velocity
                                                 (exact / first-order / stop-and-hop delay, Doppler, phase lag
                                                 in repetition-local time)
             multi_target.py                     increment 3.4: several stationary targets, coherent superposition
                                                 at the aperture plane
             moving_scene.py                     increment 3.5: several moving targets (constant radial
                                                 velocities), coherent superposition at the aperture plane
             stage3.py                           increment 3.6: integrated interface Generator -> TX -> target
                                                 scene (simulate(config, t)); composes the blocks above
    Stage 4  receiver.py                         increment 4.1: receive antenna (A_e0, laws), available and
                                                 delivered port power, port power-wave phasor, far-field and
                                                 antenna-memory domain indicators (NB-B3 Part 1); no voltage,
                                                 noise, mixer or IF
             rx_chain.py                         increment 4.2: receiver-port voltage (delivered phasor, R_ref,
                                                 peak/RMS) and an ideal linear receive chain (power gains, losses,
                                                 impedance ratios, optional insertion phase) (NB-B3 Part 2); no
                                                 receiver delay, noise, mixer or IF
             rx_noise.py                         increment 4.3: thermal noise (classical, Planck diagnostic),
                                                 noise temperature and figure, passive loss, Friis cascade,
                                                 system temperature, noise power/PSD in B_n, RF SNR at the
                                                 antenna port (NB-B3 Part 3); no noise samples, no mixer or IF
             stage4.py                           increment 4.4: integrated interface Generator -> TX -> targets ->
                                                 RX (simulate(config, t)); composes stage3 and the three blocks
                                                 above, reference planes, mismatch refusal (NB-B3 Part 4)
    later    mixer, IF/filtering, ADC, DSP (Stages 5-8; not implemented)

Every numerical output of this package is SYNTHETIC.
"""
__version__ = "0.1.0"
