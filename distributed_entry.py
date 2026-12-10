"""Root entry point so ``torch.distributed.run`` can launch the package."""

from advbind.distributed_cli import main

if __name__ == "__main__":
    raise SystemExit(main())
