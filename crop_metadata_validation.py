"""Guard the CSV-to-APO row mapping used by the reference crop algorithm."""
from decimal import Decimal, InvalidOperation


def validated_cell_ids(values, apo_count):
    ids = []
    for value in values:
        try:
            number = Decimal(str(value))
            if not number.is_finite() or number != number.to_integral_value() or number <= 0:
                raise ValueError('Cell IDs must be positive integers')
            ids.append(int(number))
        except (InvalidOperation, TypeError) as exc:
            raise ValueError('Invalid Cell ID in crop CSV') from exc
    if not ids or len(ids) != apo_count:
        raise ValueError('CSV and APO row counts must match and be nonzero')
    if ids != list(range(ids[0], ids[0] + len(ids))):
        raise ValueError('Crop requires unique consecutive Cell IDs in CSV row order')
    return ids
