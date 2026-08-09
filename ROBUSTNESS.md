# Robustness notes

`evaluation.py` performs a simple evasion check by changing each labelled anomaly with up to 10% feature noise and a 0.9 or 1.1 scaling factor. It reports the fraction that then avoids the detector.

This is a useful baseline, not a full adversarial-security assessment. A real attacker may know the model, alter only selected traffic fields, or exploit concept drift. Re-evaluate with newer labelled traffic, monitor alert rates weekly, and retrain when the anomaly-rate change between comparable periods exceeds 20%.
