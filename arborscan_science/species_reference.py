"""Literature data only. This module does not supply production mechanical profiles."""

from copy import deepcopy
import json
import math
import sys
from pathlib import Path


_REFERENCE = json.loads(Path(__file__).with_name("by_species_v1.json").read_text(encoding="utf-8"))
_BY_NAME = {row["scientific_name"].casefold(): row for row in _REFERENCE["species"]}


def lookup_reference(scientific_name):
    """Look up one binomial, never substitute a genus, sibling species or hybrid."""
    if not isinstance(scientific_name, str):
        return None
    item = _BY_NAME.get(" ".join(scientific_name.split()).casefold())
    if item is None:
        return None
    return dict(status="research_only", field_validated=False, automatic_use=False,
                reference=deepcopy(item))


def latvian_stem_example(scientific_name, *, dbh_cm, stem_length_m):
    """Reproduce Silava (2017), p. 53, eq. 5. Both diameter and volume include bark.

    Use stem length, not projected height for inclined trees. Input validity
    alone does not establish that the tree lies within the model's sample.
    """
    item = lookup_reference(scientific_name)
    if item is None:
        raise ValueError("unsupported_species")
    for value in (dbh_cm, stem_length_m):
        if type(value) not in (int, float) or not 0 < value <= sys.float_info.max:
            raise ValueError("invalid_dimensions")
    if stem_length_m <= 1.3:
        raise ValueError("stem_too_short_for_dbh")
    group = item["reference"]["volume_group"]
    model = _REFERENCE["volume_model"]
    c = model["groups"][group]
    exponent = c["beta"] * math.log10(stem_length_m) + c["phi"]
    try:
        volume = c["psi"] * stem_length_m ** c["alpha"] * dbh_cm ** exponent
        cylinder = math.pi / 4 * (dbh_cm / 100) ** 2 * stem_length_m
        factor = volume / cylinder
    except (OverflowError, ZeroDivisionError) as error:
        raise ValueError("invalid_dimensions") from error
    if not all(math.isfinite(x) and x > 0 for x in (volume, factor)):
        raise ValueError("invalid_dimensions")
    return dict(status="research_only", automatic_use=False, field_validated=False,
                source=model["source"], group=group, volume_over_bark_m3=volume,
                form_factor=factor)
