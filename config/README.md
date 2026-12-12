# CLI configuration

Entry points that use [`parse_args_with_config`](cli.py) read defaults from the
matching JSON file under this directory. For example, `Solver/train_rl.py` reads
`config/Solver/train_rl.json`. Values in the JSON object's `defaults` mapping
use argparse destination names such as `batch_size`.

Command-line options override configured defaults. Use `--config PATH` to load
a different JSON file. The selected file replaces the default JSON file. Fields
omitted from the selected file keep their argparse defaults. A non-null value
can satisfy a required option. A required option whose configured value is
`null` still needs a command-line value.

Entry points that call `save_startup_config` write a `startup_config.json`
snapshot with the config path, original command line, and effective arguments.
The unified trainer places it in the run directory. RQ2 and the first-panel
classifier place it under the run's `checkpoints/` directory.

The Pairwise and Fast–Slow entry points use their own argparse options.
See [Solver configuration and examples](../Solver/README.md#train-and-test)
and the [human benchmark modes](../Solver/README.md#human-benchmark).
