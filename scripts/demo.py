"""End-to-end demonstration of the reproducibility and safety guarantees."""

import os
import tempfile

from gradnoise import (
    LedgerError,
    ParameterServer,
    SyntheticData,
    run_noiseless_baseline,
)


def main() -> None:
    data = SyntheticData(num_samples=120, dimension=20, seed=31)

    first = ParameterServer(data, 4, seed=2024, noise_sigma=0.02).run(8)
    second = ParameterServer(
        SyntheticData(120, 20, seed=31), 4, seed=2024, noise_sigma=0.02
    ).run(8)
    print("independent runs bit-identical:", first == second)

    hetero = ParameterServer(
        data, 4, seed=7, scale_spec=lambda worker, coord: 0.01 * (1 + coord % 5)
    )
    hetero.run(4)
    print("heteroscedastic counters:", hetero.ledger.snapshot())

    exact_data = SyntheticData(20, dimension=4, seed=5, label_noise=0.0)
    zero_server = ParameterServer(
        exact_data,
        2,
        seed=9,
        noise_sigma=0.05,
        initial_weights=list(exact_data.true_weights),
    )
    before = list(zero_server.model.weights)
    zero_server.run_round()
    print("zero-gradient round still moved weights:",
          zero_server.model.weights != before)

    with tempfile.TemporaryDirectory() as tmp:
        ckpt = os.path.join(tmp, "ckpt.json")
        ledger_path = os.path.join(tmp, "ledger.json")
        server = ParameterServer(
            SyntheticData(120, 20, seed=31),
            4,
            seed=2024,
            noise_sigma=0.02,
            ledger_path=ledger_path,
            checkpoint_path=ckpt,
        )
        server.run(3)
        mark = server.ledger.high_water(0)
        server.reconnect_worker(0)
        server.run(5)
        print("reconnect resumed past counter:", mark,
              "->", server.ledger.high_water(0))
        try:
            server.ledger.consume(0, mark)
        except LedgerError:
            print("replay attempt correctly rejected: True")

    baseline = run_noiseless_baseline(data, 4, 8, 0.05)
    diff = max(
        abs(a - b)
        for row_a, row_b in zip(first, baseline)
        for a, b in zip(row_a, row_b)
    )
    print("noise perturbs trajectory, max diff vs baseline: %.6f" % diff)


if __name__ == "__main__":
    main()
