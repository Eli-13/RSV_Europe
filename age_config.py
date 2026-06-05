"""
Age-group definitions shared across the project.

Two partitions of the population into age groups are used:

- age_groups_default — the 10 age groups of the transmission
  model, with fine resolution in the first year of life.
- age_groups_respicompass — the 6 coarser age bands used by
  RespiCompass for reporting hospitalisations. Model outputs are
  aggregated to these bands when comparing against the data.

Format
------
Each dictionary maps a human-readable label to a pair
(start, end) of age bounds, where each bound is a tuple
(years, months). The upper bound of the oldest group is
None (open-ended).

Example: ((0, 3), (0, 6)) means "from 3 months up to (but not
including) 6 months".

Helpers
-------
Two utilities convert between this (years, months) representation
and the total-months representation used internally by the
aggregation and redistribution routines:

- age_to_months — convert a single (years, months) pair into total
  months.
- convert_ranges_Y_to_M — convert an entire age-group dictionary
  from (years, months) bounds to total-months bounds, also
  returning the starting age of the open-ended group (if any).
"""

from typing import Dict, Optional, Tuple

age_groups_default = {
    "0y0m-0y3m":   ((0, 0),   (0, 3)),     # 0-3 months
    "0y3m-0y6m":   ((0, 3),   (0, 6)),     # 3-6 months
    "0y6m-1y0m":   ((0, 6),   (1, 0)),     # 6-12 months
    "1y0m-3y0m":   ((1, 0),   (3, 0)),     # 1-3 years
    "3y0m-5y0m":   ((3, 0),   (5, 0)),     # 3-5 years
    "5y0m-18y0m":  ((5, 0),   (18, 0)),    # 5-18 years
    "18y0m-65y0m": ((18, 0),  (65, 0)),    # 18-65 years
    "65y0m-75y0m": ((65, 0),  (75, 0)),    # 65-75 years
    "75y0m-85y0m": ((75, 0),  (85, 0)),    # 75-85 years
    "85y0m+":      ((85, 0),  None),       # 85+ years
}

age_groups_respicompass = {
    "0y0m-0y3m":  ((0, 0),   (0, 3)),      # 0-3 months
    "0y3m-0y6m":  ((0, 3),   (0, 6)),      # 3-6 months
    "0y6m-1y0m":  ((0, 6),   (1, 0)),      # 6-12 months
    "1y0m-5y0m":  ((1, 0),   (5, 0)),      # 1-5 years
    "5y0m-65y0m": ((5, 0),   (65, 0)),     # 5-65 years
    "65y0m+":     ((65, 0),  None),        # 65+ years
}


def age_to_months(years: int, months: int) -> int:
    """
    Converts an age expressed in years and months into total months.

    Args:
        years (int): The number of complete years.
        months (int): The number of additional months (0–11).

    Returns:
        int: The total age expressed in months.
    """
    return years * 12 + months


def convert_ranges_Y_to_M(age_dict: Dict[str, Tuple[Tuple[int, int], Optional[Tuple[int, int]]]]
                         ) -> Tuple[Dict[str, Tuple[int, Optional[int]]], Optional[int]]:
    """
    Converts a dictionary of age ranges from (years, months) format to total months.

    Args:
        age_dict (Dict[str, Tuple[Tuple[int, int], Optional[Tuple[int, int]]]]): 
            A dictionary where:
                - Keys (str) are age group labels.
                - Values are tuples:
                    - First element is a tuple (start_years, start_months).
                    - Second element is either: a tuple (end_years, end_months), or None (indicating an open-ended range).

    Returns:
        Tuple:
            - Dict[str, Tuple[int, Optional[int]]]: A dictionary with the same keys, where each value is a tuple:
                - First element: start age in total months.
                - Second element: end age in total months, or None if open-ended.
            - Optional[int]: The start age in months of the last open-ended group (if any), otherwise None.
    """
    converted = {}
    last_starting_age = None

    # Loop through each age group in the dictionary
    for key, ((start_y, start_m), end) in age_dict.items():
        # Convert start age from years and months to total months
        start = age_to_months(start_y, start_m)

        # If the age range has no upper bound (open-ended)
        if end is None:
            last_starting_age = start
            converted[key] = (start, None)
        else:
            # Convert end age to months and assign the full range
            end = age_to_months(*end)
            converted[key] = (start, end)

    return converted, last_starting_age