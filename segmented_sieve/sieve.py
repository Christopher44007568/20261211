"""A stateless segmented prime sieve for closed integer intervals."""

__all__ = ["prime_set_in_range", "primes_in_range", "segmented_primes"]

from math import isqrt
import sys


_MAX_BASE_ODD_ENTRIES = 1 << 27


def _require_integer(name: str, value: object) -> None:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer")


def _base_primes(limit: int) -> list[int]:
    """Return all primes not greater than limit."""
    if limit < 2:
        return []

    # Index i represents the odd number 2 * i + 3.  A continuous base sieve
    # is limited by the addressable buffer size on the running interpreter.
    entry_count = (limit - 1) // 2
    if entry_count > _MAX_BASE_ODD_ENTRIES or entry_count >= sys.maxsize:
        raise MemoryError("base sieve exceeds the supported contiguous buffer size")
    composite = bytearray(entry_count)
    square_root = isqrt(limit)
    if square_root >= 3:
        for index in range((square_root - 3) // 2 + 1):
            if composite[index]:
                continue
            prime = 2 * index + 3
            first = (prime * prime - 3) // 2
            count = (len(composite) - 1 - first) // prime + 1
            composite[first::prime] = b"\x01" * count

    primes = [2]
    primes.extend(2 * index + 3 for index, marked in enumerate(composite) if not marked)
    return primes


def _deterministic_prime_64_bit(value: int) -> bool:
    """Exact primality check for values within the unsigned 64-bit range."""
    if value < 2:
        return False
    small_primes = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
    if value in small_primes:
        return True
    if any(value % prime == 0 for prime in small_primes):
        return False

    divisor = value - 1
    shift = 0
    while divisor % 2 == 0:
        shift += 1
        divisor //= 2

    # Jim Sinclair's seven-witness set is deterministic for n < 2^64.
    witnesses = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)
    for witness in witnesses:
        if witness % value == 0:
            continue
        remainder = pow(witness, divisor, value)
        if remainder in (1, value - 1):
            continue
        for _ in range(shift - 1):
            remainder = remainder * remainder % value
            if remainder == value - 1:
                break
        else:
            return False
    return True


def primes_in_range(low: int, high: int, *, segment_size: int = 1 << 19) -> list[int]:
    """Return all primes p such that low <= p <= high in ascending order."""
    _require_integer("low", low)
    _require_integer("high", high)
    _require_integer("segment_size", segment_size)
    if segment_size <= 0:
        raise ValueError("segment_size must be positive")
    if high < 2 or low > high:
        return []

    if low < 2:
        low = 2

    first_odd = low if low % 2 else low + 1
    if first_odd > high:
        return [2] if low == 2 else []

    last_odd = high if high % 2 else high - 1
    odd_candidate_count = (last_odd - first_odd) // 2 + 1
    base_limit = isqrt(high)
    if (base_limit - 1) // 2 > _MAX_BASE_ODD_ENTRIES:
        if odd_candidate_count <= 4096:
            if high >= 1 << 64:
                raise MemoryError(
                    "exact primality above the unsigned 64-bit range "
                    "requires an external big-integer primality kernel"
                )
            direct_primes = [
                value for value in range(first_odd, last_odd + 1, 2)
                if _deterministic_prime_64_bit(value)
            ]
            if low == 2:
                return [2, *direct_primes]
            return direct_primes
        raise MemoryError("base sieve exceeds the supported contiguous buffer size")

    primes: list[int] = []
    if low == 2:
        primes.append(2)

    base_primes = _base_primes(base_limit)
    remaining = odd_candidate_count

    for offset in range(0, remaining, segment_size):
        segment_first = first_odd + 2 * offset
        segment_count = min(segment_size, remaining - offset)
        segment_last = segment_first + 2 * (segment_count - 1)
        composite = bytearray(segment_count)

        for prime in base_primes:
            if prime < 3:
                continue
            square = prime * prime
            if square > segment_last:
                break

            first_multiple = max(square, ((segment_first + prime - 1) // prime) * prime)
            if first_multiple % 2 == 0:
                first_multiple += prime

            start_index = (first_multiple - segment_first) // 2
            count = (segment_count - 1 - start_index) // prime + 1
            composite[start_index::prime] = b"\x01" * count

        primes.extend(
            segment_first + 2 * index
            for index, marked in enumerate(composite)
            if not marked
        )

    return primes


# A readable alias for callers preferring the algorithm name.
segmented_primes = primes_in_range


def prime_set_in_range(
    low: int, high: int, *, segment_size: int = 1 << 19
) -> set[int]:
    """Return the same prime values as a set for set-based callers."""
    return set(primes_in_range(low, high, segment_size=segment_size))
