import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from segmented_sieve import primes_in_range

print(primes_in_range(900_000_000, 900_000_100))
print(primes_in_range(2**61 - 1, 2**61 - 1))
