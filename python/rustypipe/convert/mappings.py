"""Safe loading of UDPipe 2 `mappings.pickle` files.

The pickle stores a `udpipe2_dataset.UDPipe2Dataset` object with nested
`_Factor` objects. Unpickling arbitrary files can execute code, so we use an
unpickler that only allows these two classes (as inert stand-ins) plus
`getattr` restricted to looking up `_Factor`.
"""

import pickle

FACTOR_NAMES = ["FORMS", "LEMMAS", "UPOS", "XPOS", "FEATS", "HEAD", "DEPREL", "DEPS", "MISC"]


class _Factor:
    pass


class _Dataset:
    _Factor = _Factor


def _restricted_getattr(obj, name):
    if obj is _Dataset and name == "_Factor":
        return _Factor
    raise pickle.UnpicklingError(f"Forbidden getattr({obj!r}, {name!r})")


class _RestrictedUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ("udpipe2_dataset", "UDPipe2Dataset"):
            return _Dataset
        if (module, name) == ("builtins", "getattr"):
            return _restricted_getattr
        raise pickle.UnpicklingError(f"Forbidden global {module}.{name}")


def load_mappings(path):
    """Load mappings.pickle into plain Python data (lists, dicts, strings)."""
    with open(path, "rb") as mappings_file:
        dataset = _RestrictedUnpickler(mappings_file).load()
    if not isinstance(dataset, _Dataset):
        raise ValueError(f"{path} does not contain UDPipe 2 mappings")

    factors = {}
    for name, factor in zip(FACTOR_NAMES, dataset._factors):
        entry = {"words": list(factor.words), "with_root": bool(factor.with_root)}
        if factor.characters:
            entry["alphabet"] = list(factor.alphabet)
        factors[name] = entry
        # The maps must be exactly the inverse of the lists; check it.
        if any(factor.words_map[word] != i for i, word in enumerate(factor.words)) or len(factor.words_map) != len(factor.words):
            raise ValueError(f"Inconsistent words_map for factor {name}")
        if factor.characters and (len(factor.alphabet_map) != len(factor.alphabet) or
                                  any(factor.alphabet_map[c] != i for i, c in enumerate(factor.alphabet))):
            raise ValueError(f"Inconsistent alphabet_map for factor {name}")

    variants = sorted(dataset._variant_map.items(), key=lambda item: item[1])
    if [index for _, index in variants] != list(range(len(variants))):
        raise ValueError("Variant ids are not contiguous")

    return {
        "factors": factors,
        "lr_allow_copy": bool(dataset._lr_allow_copy),
        "variants": [name for name, _ in variants],
        "embeddings_size": int(dataset._embeddings_size),
    }
