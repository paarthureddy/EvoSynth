"""
Latent-vector decoding.

A latent vector z in [0,1]^d is turned into real hyperparameter values:
categorical dimensions are binned as min(floor(z*K), K-1) (the index ConfigSpace
expects), all other dimensions are passed through as ConfigSpace's normalised
vector values. Dimension order is `list(space.keys())`.

Conditional spaces (e.g. the YAHPO rbv2_super space, where each learner's hyperparameters
are active only when that learner is chosen): the latent vector still has one dimension per
hyperparameter, and the dimensions of inactive hyperparameters are simply ignored, so the
returned dict holds only the active ones. Spaces without conditions (EvoSynth's own 8-D
space) take the original path and decode exactly as before.
"""
import numpy as np
import ConfigSpace.hyperparameters as CSH
from ConfigSpace import Configuration


def _snap(vector, space):
    valid_vec = np.copy(vector)
    for i, hp_name in enumerate(list(space.keys())):
        hp = space[hp_name]
        if isinstance(hp, CSH.CategoricalHyperparameter):
            num_choices = len(hp.choices)
            idx = int(np.floor(valid_vec[i] * num_choices))
            idx = min(idx, num_choices - 1)
            valid_vec[i] = float(idx)
    return valid_vec


def decode_vector_to_dict(vector, space):
    """Decode a latent vector into a {hyperparameter_name: value} dict (active hyperparameters only)."""
    valid_vec = _snap(vector, space)
    if not space.conditions:
        cfg = Configuration(space, vector=valid_vec)
        return {k: cfg[k] for k in list(space.keys())}
    return _decode_conditional(valid_vec, space)


def _decode_conditional(valid_vec, space):
    """Walk the hyperparameters in ConfigSpace's topological order and keep the active ones."""
    names = list(space.keys())
    values = {}
    for i, name in enumerate(names):
        hp = space[name]
        parents = space.parent_conditions_of[name]
        if parents and not all(_satisfied(c, values) for c in parents):
            continue
        values[name] = hp.to_value(valid_vec[i])
    return {k: (v.item() if isinstance(v, np.generic) else v) for k, v in values.items()}


def _satisfied(condition, values):
    """True if a (possibly compound) condition holds for the active values decoded so far."""
    from ConfigSpace.conditions import AndConjunction, OrConjunction
    if isinstance(condition, AndConjunction):
        return all(_satisfied(c, values) for c in condition.components)
    if isinstance(condition, OrConjunction):
        return any(_satisfied(c, values) for c in condition.components)
    if condition.parent.name not in values:
        return False                                  # parent inactive -> child inactive
    return bool(condition.satisfied_by_value(values))
