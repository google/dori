# Dori Agent CLI

The `dori_agent_cli` supports multiple agentic workflows:

- **Conflict Resolver**: Scans the provided `conflict_paths` (recursively, if
  configured) and automatically resolves diff3 style merge conflicts in all
  matched files. Note that the agent only modifies the files in your local
  workspace; you must review the changes and manually create a commit
  afterwards.
- **Build Error Fixer**: Analyzes logs and autonomously modifies files in your
  local workspace to fix build errors. Unlike the conflict resolver, it can
  automatically create a commit and push the changes if you configure the
  `upload_cl_remote` and `upload_cl_branch` setting.

## How to build

### Prerequisites

- [Bazel](https://bazel.build/install)

### Build the release package

```bash
bazel build --config=release //:dori_agent_cli_pkg
```

This produces `bazel-bin/dori_agent_cli_pkg.tar.gz`, a self-contained package
containing the `dori_agent_cli` binary.

> [!NOTE]
> Building `//:dori_agent_cli_pkg` without `--config=release` fails
> intentionally.

### Development builds and tests

```bash
# Run the CLI directly from the source tree.
bazel run //:dori_agent_cli -- --config=path/to/config.json

# Run all tests.
bazel test --test_output=errors --build_tests_only -- //... -//:requirements.test

# Integration tests in conflict_resolver_test are skipped unless an API key is
# provided.
bazel test //:conflict_resolver_test --test_arg=--api_key=<your_api_key>
```

## How to run

To run the agent CLI, you must provide a JSON configuration file specifying the
workflow and pass it via the `--config` flag to the provided binary:

```bash
dori_agent_cli --config=path/to/config.json
```

### Workflow Configuration

The configuration file defines a `workflow` array containing one or more agent
steps to execute sequentially. Each step requires the following fields:

- `step`: A free-text label describing the step (for your own reference).
- `agent`: The specific agent to run. Must be either `"conflict_resolver"` or
  `"build_error_fixer"`.
- `config`: Agent-specific configuration parameters.

### Custom Prompts

You can steer the agents by providing custom instructions:

- For `conflict_resolver`, add `"extra_instructions": "Your custom prompt"` to
  its `config` block.
- For `build_error_fixer`, add `"extra_prompt_path": "/path/to/prompt.txt"` to
  its `config` block.

### Example Configurations

**Example 1: Conflict Resolver Workflow**

```json
{
  "model_name": "gemini-3.5-flash",
  "workflow": [
    {
      "step": "Resolve Conflicts",
      "agent": "conflict_resolver",
      "config": {
        "conflict_paths": [
          "<file_or_dir_path>"
        ],
        "root_dir": "<dir_path>",
        "recursive": true
      }
    }
  ]
}
```

**Example 2: Build Error Fixer Workflow**

```json
{
  "model_name": "gemini-3.5-flash",
  "workflow": [
    {
      "step": "Fix Build Errors",
      "agent": "build_error_fixer",
      "config": {
        "build_command": "source build/envsetup.sh && lunch aosp_cf_x86_64_phone-trunk_staging-userdebug && m",
        "root_dir": "<dir_path>",
        "error_log_path": "<path_to_error_log>"
      }
    }
  ]
}
```

**Example 3: Chained Workflow (Conflict Resolution + Build Error Fixer)**

```json
{
  "model_name": "gemini-3.5-flash",
  "workflow": [
    {
      "step": "Resolve Conflicts",
      "agent": "conflict_resolver",
      "config": {
        "conflict_paths": [
          "<file_or_dir_path>"
        ],
        "root_dir": "<dir_path>",
        "recursive": true
      }
    },
    {
      "step": "Fix Build Errors",
      "agent": "build_error_fixer",
      "config": {
        "build_command": "source build/envsetup.sh && lunch aosp_cf_x86_64_phone-trunk_staging-userdebug && m",
        "root_dir": "<dir_path>",
        "error_log_path": "<path_to_error_log>"
      }
    }
  ]
}
```

By default, the agents run with your own credentials. If you want to use an API
key instead, add `"api_key": "<your_api_key>"` to the top-level of the
configuration JSON.

## Using Non-Gemini Models (LiteLLM)

Besides Gemini, the agents can run on any model supported by
[LiteLLM](https://docs.litellm.ai/docs/providers) using the following
arguments:

| Argument       | Description                                              |
| -------------- | -------------------------------------------------------- |
| `--model_name` | Model in LiteLLM's `<provider>/<model>` format.          |
| `--api_base`   | (Optional) Base URL of a custom endpoint.                |
| `--api_key`    | (Optional) API key, if the provider requires one.        |

> [!TIP]
> Although `--api_key` is available, setting the provider's environment variable
> (e.g. `OPENAI_API_KEY`) is recommended instead. LiteLLM reads it automatically
> and it avoids exposing the key in shell history and process listings.

For example, to run the conflict resolver with Gemma 4 on a local Ollama server:

```bash
dori_agent_cli \
  --model_name=ollama_chat/gemma4 \
  --api_base=http://localhost:11434 \
  --resolver_enable \
  --resolver_conflict_path=<file_or_dir_path> \
  --resolver_recursive
```

> [!NOTE]
> Dori is optimized for Gemini models. Results with other models may vary.

## Customized Playbooks

Dori Customized Playbooks allow you to define project-specific or
directory-specific rules to guide the agent during conflict resolution.
This ensures the agent adheres to your team's style guides, testing practices,
and gotchas.

### Where to Place Playbooks (Discovery Logic)

Dori discovers playbooks by traversing the directory tree **bottom-up** from
the conflict file directory up to your configured root search directory
(`--resolver_root_dir`).

During this traversal, the agent scans any `_agents/dori/` directory it
encounters along the path:

```text
my_project_root/
├── _agents/
│   └── dori/
│       └── global_style_rules.md  <-- Applies repository-wide
└── module_a/
    ├── _agents/
    │   └── dori/
    │       └── module_rules.md    <-- Applies specifically to module_a/
    └── src/
        └── ConflictFile.java
```

For each `.md` file discovered inside `_agents/dori/`, Dori evaluates the
[git wildmatch patterns](https://git-scm.com/docs/gitignore#_pattern_format)
defined in the file's YAML frontmatter (e.g., `globs: "*.java"`). If the
conflict file matches the globs, the playbook rules are stacked and loaded into
the prompt (closest rules take precedence).

### Enabling Playbooks

To enable playbook discovery and stacking, pass the `--resolver_enable_playbook`
flag when invoking the agent CLI binary:

```bash
dori_agent_cli --config=config.json --resolver_enable_playbook
```

### Interactive Human-in-the-Loop Review

When playbooks are enabled, Dori features a safety mechanism that allows you
to review and approve the discovered playbooks before the agent starts
executing. This prevents the agent from running with outdated or incorrect
rules.

*   **How it works:** If you are running in an interactive terminal (TTY) and
    playbooks are discovered for the conflict files, the CLI will print the
    stacked playbooks and block, prompting:
    `Do you approve these playbooks for this run? (y/N): `
*   **Approval:** Entering `y` or `yes` allows the agent to proceed.
*   **Rejection:** Entering `n` (or pressing Enter) aborts the execution
    immediately with exit code `1`, preventing the agent from running.
*   **CI/CD Bypass:** If running in a headless or automated environment (where
    `sys.stdin` is not a TTY), the interactive prompt is **automatically
    bypassed**, and the agent proceeds with the playbooks without blocking.
*   **Disabling Interactive Review:** If you want to use playbooks but bypass
    the prompt even in a TTY, you can set the interactive review flag to false:

    ```bash
    dori_agent_cli --config=config.json \
        --resolver_enable_playbook \
        --resolver_interactive_playbook_review=false
    ```

### Playbook Size Limit

By default, playbook file sizes are limited to **10KB** (~2,500 tokens / ~350
lines) to prevent LLM context window bloat. If your project requires larger
playbooks, pass `--resolver_max_playbook_size_kb=20` as a flag, or set
`"max_playbook_size_kb": 20` inside your workflow config JSON.
