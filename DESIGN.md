# Design notes

## 1. What the program remembers, and what it recomputes

| Information | Saved in the checkpoint, or recomputed? | Why |
|---|---|---|
| Q table | Saved as floats, with null for illegal orders | This is what the learner has learned. Null keeps the file valid JSON; loading restores illegal entries to negative infinity. |
| State-action visit counts | Saved | The step size depends on visits to that pair, not just the total days. Resetting these counts would change later updates. |
| Total trained days | Saved | Train reports the total across sessions and loading checks the visit counts against it. |
| Current stock and episode day | Saved through InventoryEnv.get_state() | Resume must continue from the same point within the episode. |
| Demand generator state | Saved inside the environment state | The next demand must use the next random draw, not restart from the seed. |
| Agent generator state | Saved separately | Exploration has its own random stream, including random action choices. |
| Fee, seed, alpha, half-life, epsilon and gamma | Saved | They define the run and allow resume mismatches to be rejected. |
| Format version and payload checksum | Saved | Unknown versions and accidental file changes are rejected before training. |
| Legal-action mask and shop parameters | Recomputed from the supplied ShopParams and saved fee | They are fixed for this program version. A changed shop would need a checkpoint migration or a new version. |
| Greedy policy, exact score, optimum, regret and Q hash | Recomputed for evaluate | They follow from the saved Q table and model and do not need to affect training. |

The training loop follows the supplied run_q_learning ordering. It spawns separate environment and exploration seeds, uses the visit count before incrementing it to calculate alpha, and updates Q before a calendar reset. A truncated episode still includes the next state's value. After a reset, the demand generator continues without a new seed.

Saving only fee, seed and days would force the program to replay all previous days. That would cost more time as training grows and would break the no-replay requirement. Changes in the random-number handling or update order could also change the reconstructed table. Instead, loading restores the state directly and the loop executes only the requested additional days.

## 2. Tools and storage

**Checkpoint format:** I chose JSON with a version, payload and checksum. The tables are small, JSON can be inspected, and it does not execute Python objects when loading. An NPZ archive would store arrays more compactly, but the random generators and settings would still need metadata. JSON floats round-trip to the same binary floats in this environment. Positive infinite half-life is stored as the string `inf`; illegal Q entries use null. The file contains no non-standard JSON infinity values.

**Command line:** argparse handles subcommands, required arguments, numeric conversion and help using the standard library. Click was an alternative, but this program does not need its extra features or dependency. Omitted learning options use None internally so resume can distinguish omission from an explicit setting.

**Test tool:** pytest makes boundary cases and multiple settings easy to express with parameterized tests. unittest could also work without an extra dependency, but would require more repeated setup. Tests cover the supplied checks, byte-for-byte agreement with the reference training loop, save/load across episode boundaries, separate processes, no replay, corruption and error exits. They also check that existing files are preserved after failures.

**Dependency pinning:** requirements.txt records exact versions for NumPy, pytest and their dependency packages. NumPy provides the same table operations and random generators as the supplied core. I chose pip and a virtual environment because they are enough for this small package. A uv project and lockfile would also work, but would add another tool to install. I used Python 3.12 for testing.

**CI:** GitHub Actions runs the same test command on Python 3.12 on Windows and Linux for pushes and pull requests. A local test run alone would not show that a clean machine can install the pinned versions. Timing measurements are not used as pass/fail conditions because machines differ.

Training, checkpoint handling and command parsing are separate modules so storage errors do not change the learning equations. The supplied lab08_core.py is kept unchanged. The three learner functions come from my Lab 07 work, which also received AI assistance.

## 3. Failure behaviour

| Failure | What the program does | Which test covers it |
|---|---|---|
| Missing, truncated or unreadable checkpoint | Exits with a short stderr error, without training or writing output | test_missing_checkpoint, test_damaged_checkpoint, test_bad_checkpoint_cli |
| Unsupported version or checksum mismatch | Rejects the file before restoring the trainer | test_damaged_checkpoint, test_checksum, test_bad_checkpoint_cli |
| Wrong shape, invalid settings, inconsistent visits or damaged generator state | Rejects the payload even if its checksum was recomputed | test_invalid_payload_even_with_checksum |
| Missing argument or out-of-range value, including NaN | argparse returns a non-zero code with an error and creates no checkpoint | test_invalid_training_arguments, test_missing_training_arguments, test_invalid_compare_arguments |
| Resume setting mismatch | Exits before training; source and existing destination stay unchanged | test_resume_mismatch_preserves_files |
| Missing output directory | Reports the write error without a traceback | test_unwritable_output_parent |
| Failure while replacing an existing checkpoint | Keeps the old checkpoint and removes the temporary file | test_failed_replace_preserves_existing_file |

Serialization completes before replacement. The temporary file is created beside the destination, flushed and synced, then replaced with os.replace. This helps prevent a partial checkpoint from overwriting a good one. It does not guarantee recovery from every hardware or filesystem failure.

The program does not handle concurrent trainers writing to the same output. Atomic replacement prevents a partial file, but the last writer can still replace another writer's progress. Supporting that would need a lock or a check that the destination has not changed since loading. The checksum also does not prove who created a checkpoint: an editor can change the payload and recompute it.

## 4. AI-use declaration

I used Codex as a coding and learning assistant. It read the assignment and supplied core, created my public repository from the template, and transferred the three learner functions from Lab 07. It produced the training-state module, checkpoint handling, command-line entry point, tests, dependency pins and GitHub Actions workflow. It also drafted this DESIGN.md and the README and made the development commits.

Codex used Python 3.12 to install the dependencies and run tests. It checked that resumed training gives the same Q bytes as continuous training and that it matches the supplied training loop. It also tested separate command-line processes, invalid arguments, damaged files and preservation of existing checkpoints. The supplied lab08_core.py was not rewritten.

I use the explanations and code to understand how the learner continues after stopping. The parts I need to explain include the two random streams, visit-based alpha, episode truncation, checkpoint validation and atomic replacement. The AI assistance includes implementation and writing, not only grammar or calculation help. Any example results must come from running this program rather than being invented by the assistant.
